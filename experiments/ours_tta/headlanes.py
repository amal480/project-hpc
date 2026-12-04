"""GRU heads on features: plain streaming heads, and the optional additions of phase_c.md 3.2 (head lanes).

HeadLanes.step() handles one time step for all lanes, so a live run (features just computed) and a run on saved
features use exactly the same code. A lane = (feature source, GRU option, head-update setting).
"""
import numpy as np
import torch
import torch.nn.functional as F

from common import FILES, WARM

BUF, EVERY, REPLAY, MIN_ACT, SNAP = 64, 4, 16, 4, 1e-4


def load_head(path, dev):
    from train_eval import GRUHead
    net = GRUHead(2048, 21)
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return net.eval().to(dev)


def load_heads(dev):
    """{name: (head, mu, sd)}: the joint head and the 3 fresh GRUs, each with its own normalisation."""
    def nm(k):
        z = np.load(FILES[k])
        return torch.tensor(z["mu"], device=dev), torch.tensor(z["sd"], device=dev)
    out = {"joint": (load_head(FILES["head_joint"], dev), *nm("norm_joint"))}
    for s in range(3):
        out[f"fresh{s}"] = (load_head(FILES[f"head_fresh{s}"], dev), *nm("norm_fresh"))
    return out


@torch.no_grad()
def run_head(h, feats, state=None, batch=256):
    """feats [L, T, 2048] -> (probabilities [L, T, 21], GRU state); causal, state carried by the caller."""
    net, mu, sd = h
    P, S = [], []
    for s in range(0, len(feats), batch):
        st = None if state is None else state[:, s:s + batch].contiguous()
        lg, hn = net((feats[s:s + batch] - mu) / sd, st)
        P.append(lg.float().softmax(-1)); S.append(hn)
    return torch.cat(P), torch.cat(S, 1)


def entropy(lg):
    return -(lg.softmax(-1) * lg.log_softmax(-1)).sum(-1)


def guard_mask(pred):
    """pred [a, 64] -> (selected steps, number of action steps): all action-predicted steps plus at most the same
    number of the most recent background-predicted steps."""
    act = pred > 0
    n = act.sum(1)
    bg = ~act
    rank = bg.flip(1).cumsum(1).flip(1)               # 1 = most recent background step
    return act | (bg & (rank <= n[:, None])), n


class HeadLanes:
    """lanes: dicts {src, policy, gru: none|reset|replay, head: None | {lr, lam, guard}, alpha, delay}."""

    def __init__(self, h, lanes, dev, fisher=None, floor=0.0):
        self.net, self.mu, self.sd = h
        self.dev, self.lanes, self.R = dev, lanes, len(lanes)
        self.net.gru.flatten_parameters()
        for p in self.net.parameters():
            p.requires_grad_(False)
        ln = self.net.proj[1]
        self.eps = ln.eps
        self.th0 = torch.cat([ln.weight, ln.bias]).clone()
        assert self.th0.numel() == 1024, self.th0.numel()
        self.fisher = torch.zeros(1024, device=dev) if fisher is None else torch.cat([f.flatten() for f in fisher])
        self.floor = floor
        self.src = torch.tensor([l["src"] for l in lanes], device=dev)
        self.src_np = np.array([l["src"] for l in lanes])
        self.epi = np.array([l["policy"] == "episodic" for l in lanes])
        self.reset_l = np.array([l["gru"] == "reset" for l in lanes])
        self.replay_l = np.array([l["gru"] == "replay" for l in lanes])
        self.upd_l = np.array([l["head"] is not None for l in lanes])
        hp = [l["head"] or {"lr": 0.0, "lam": 0.0, "guard": False} for l in lanes]
        t = lambda k, ty=torch.float32: torch.tensor([x[k] for x in hp], device=dev, dtype=ty)   # noqa: E731
        self.lr, self.lam, self.guard = t("lr"), t("lam"), t("guard", torch.bool)
        self.alpha = torch.tensor([l["alpha"] for l in lanes], device=dev)
        self.delay = torch.tensor([l["delay"] for l in lanes], device=dev)
        R = self.R
        self.th = self.th0.expand(R, 1024).clone()
        self.v = torch.zeros(R, 1024, device=dev)
        self.pend = self.th.clone()
        self.ptype = torch.zeros(R, dtype=torch.long, device=dev)            # 0 none, 1 update, 2 revert
        self.due = torch.zeros(R, dtype=torch.long, device=dev)
        self.low = torch.zeros(R, dtype=torch.long, device=dev)
        # head updates started, buffer steps selected, guard skips, collapse resets, cancelled
        self.cnt = torch.zeros(R, 5, dtype=torch.long, device=dev)
        self.prev_on = np.zeros(R, bool)
        self.now = 0

    STATE = ("th", "v", "pend", "ptype", "due", "low", "cnt")

    def state_dict(self):
        return {"now": self.now, "prev_on": self.prev_on.copy(), **{k: getattr(self, k).cpu() for k in self.STATE}}

    def load_state_dict(self, s):
        self.now, self.prev_on = s["now"], s["prev_on"].copy()
        for k in self.STATE:
            setattr(self, k, s[k].to(self.dev))

    def begin_video(self):
        """GRU memory and buffer reset for every lane; head state and alarm memory only for episodic lanes."""
        e = torch.as_tensor(self.epi, device=self.dev)
        e2 = e[:, None]
        self.cnt[:, 4] += (e & (self.ptype > 0)).long()
        self.th = torch.where(e2, self.th0, self.th)
        self.v = torch.where(e2, torch.zeros_like(self.v), self.v)
        self.ptype = torch.where(e, torch.zeros_like(self.ptype), self.ptype)
        self.low = torch.where(e, torch.zeros_like(self.low), self.low)
        self.prev_on[self.epi] = False
        self.h = torch.zeros(1, self.R, self.net.gru.hidden_size, device=self.dev)
        self.U = None                                  # un-scaled LayerNorm outputs per source, ring (first step)
        self.H = torch.zeros(self.R, BUF, self.net.gru.hidden_size, device=self.dev)   # memory before each step
        self.timer = np.zeros(self.R, int)
        self.t = 0

    def _ln(self, u, th):
        return torch.relu(u * th[..., :512] + th[..., 512:])

    def step(self, feat, level):
        """feat [nsrc, 2048] (raw features), level [nsrc] (alarm level after this step) -> probs [R, 21]."""
        t, dev = self.t, self.dev
        with torch.no_grad():
            if self.upd_l.any():                                              # due updates become live
                r = (self.ptype > 0) & (self.due <= self.now)
                self.th = torch.where(r[:, None], self.pend, self.th)
                self.ptype = torch.where(r, torch.zeros_like(self.ptype), self.ptype)
            u = F.layer_norm(self.net.proj[0]((feat - self.mu) / self.sd), (512,), eps=self.eps)
            k = t % BUF
            if self.U is None:
                self.U = torch.zeros(len(feat), BUF, 512, device=self.dev)
            self.U[:, k], self.H[:, k] = u, self.h[0]
            z, self.h = self.net.gru(self._ln(u[self.src], self.th)[:, None], self.h)
            probs = self.net.cls(z)[:, 0].float().softmax(-1)

        lev = np.asarray(level)[self.src_np]
        on = lev > 0
        if t >= WARM:
            change = on != self.prev_on
            self.prev_on = on.copy()
            self._memory(change, t)
            if self.upd_l.any():
                self._head_update(on, lev, t)
        self.t += 1
        self.now += 1
        return probs

    @torch.no_grad()
    def _memory(self, change, t):
        rs = change & self.reset_l
        if rs.any():
            self.h = torch.where(torch.as_tensor(rs, device=self.dev)[None, :, None], torch.zeros_like(self.h), self.h)
        wait = self.timer > 0
        self.timer = np.where(change & self.replay_l, REPLAY, np.where(wait, self.timer - 1, 0))
        fire = np.nonzero(wait & ~(change & self.replay_l) & (self.timer == 0))[0]
        if len(fire):
            i = torch.as_tensor(fire, device=self.dev)
            ring = (torch.arange(t - REPLAY + 1, t + 1, device=self.dev)) % BUF
            x = self._ln(self.U[self.src[i]][:, ring], self.th[i][:, None])
            _, hn = self.net.gru(x, torch.zeros(1, len(fire), self.net.gru.hidden_size, device=self.dev))
            self.h = self.h.clone()
            self.h[:, i] = hn

    def _head_update(self, on, lev, t):
        dev = self.dev
        upd = torch.as_tensor(self.upd_l, device=dev)
        on_t = torch.as_tensor(on, device=dev) & upd
        off = ~torch.as_tensor(on, device=dev) & upd
        z = torch.zeros_like(self.ptype)
        with torch.no_grad():
            cancel = (off & (self.ptype == 1)) | (on_t & (self.ptype == 2))
            self.ptype = torch.where(cancel, z, self.ptype)
            self.cnt[:, 4] += cancel.long()
            self.v = torch.where(off[:, None], torch.zeros_like(self.v), self.v)
            rev = off & (self.ptype == 0)
            a = self.alpha[:, None]
            back = a * self.th + (1 - a) * self.th0
            rel = (back - self.th0).norm(dim=1) / self.th0.norm()
            back = torch.where((rel < SNAP)[:, None], self.th0, back)
            self.pend = torch.where(rev[:, None], back, self.pend)
            self.ptype = torch.where(rev, z + 2, self.ptype)
            self.due = torch.where(rev, self.now + self.delay, self.due)
        ids = np.nonzero(on & self.upd_l)[0]
        if t + 1 < BUF or (t + 1) % EVERY or not len(ids):
            return
        i = torch.as_tensor(ids, device=dev)
        ring = (torch.arange(t - BUF + 1, t + 1, device=dev)) % BUF
        th = self.th[i].clone().requires_grad_(True)
        self.net.gru.train()                                                  # cuDNN backward needs train mode
        with torch.enable_grad():
            out, _ = self.net.gru(self._ln(self.U[self.src[i]][:, ring], th[:, None]),
                                  self.H[i, ring[0]][None].contiguous())
            lg = self.net.cls(out)
            H = entropy(lg)
            full = H.mean(1).detach()
            sel, nact = guard_mask(lg.detach().argmax(-1))
            g = self.guard[i]
            sel = torch.where(g[:, None], sel, torch.ones_like(sel))
            w = sel.float() / sel.sum(1, keepdim=True).clamp_min(1)
            loss = (H * w).sum() + (self.lam[i] * (self.fisher * (th - self.th0) ** 2).sum(1)).sum()
            grad, = torch.autograd.grad(loss, th)
        self.net.gru.eval()
        with torch.no_grad():
            free = self.ptype[i] == 0
            low = torch.where(free, torch.where(full < self.floor, self.low[i] + 1, z[i]), self.low[i])
            collapse = free & (low >= 3)
            skip = free & ~collapse & g & (nact < MIN_ACT)
            go = free & ~collapse & ~skip
            v = torch.where(go[:, None], 0.9 * self.v[i] + grad, self.v[i])
            v = torch.where(collapse[:, None], torch.zeros_like(v), v)
            scale = torch.as_tensor(np.where(lev[ids] == 2, 1.0, 0.5), device=dev, dtype=torch.float32)
            new = self.th[i] - (self.lr[i] * scale)[:, None] * v
            new = torch.where(collapse[:, None], self.th0, new)
            act = go | collapse
            self.pend[i] = torch.where(act[:, None], new, self.pend[i])
            self.ptype[i] = torch.where(act, z[i] + 1, self.ptype[i])
            self.due[i] = torch.where(act, self.now + self.delay[i], self.due[i])
            self.v[i] = v
            self.low[i] = torch.where(collapse, z[i], low)
            self.cnt[i, 0] += go.long()
            self.cnt[i, 1] += (sel.sum(1) * go).long()
            self.cnt[i, 2] += skip.long()
            self.cnt[i, 3] += collapse.long()


HEAD_CNT = ("head_updates_started", "head_steps_selected", "guard_skips", "collapse_resets", "head_cancelled")


@torch.no_grad()
def buffer_entropies(h, feats):
    """Mean entropy of every full 64-step buffer at the update times (every 4 steps), no adaptation.
    feats [T, 2048] -> numpy array. Used for the collapse floor."""
    net, mu, sd = h
    lg, _ = net((feats[None] - mu) / sd)
    H = entropy(lg[0].float()).cpu().numpy()
    return np.array([H[t - BUF + 1:t + 1].mean() for t in range(BUF - 1, len(H)) if (t + 1) % EVERY == 0])
