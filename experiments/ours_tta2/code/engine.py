"""(Copied unchanged from experiments/ours_tta/engine.py, where it passed the CPU unit tests; the docstring
mentions the old model but nothing in it depends on the model.)
Forward-only BN adaptation of the backbone with one private BN state per lane (phase_c.md 3.1).

A lane = one (method row, reset policy, condition/stream). All lanes of a group see one frame per time step and
never share statistics. Layers a lane does not adapt, before its first adapted stage, equal the source network,
so they are computed once per frame and shared ("all": nothing shared; "l24": stem + layer1; "l34": + layer2).

Per-lane BN in one call: [N, C, H, W] is viewed as [1, N*C, H, W] and given N*C running statistics to
F.batch_norm in evaluation mode, the same kernel as nn.BatchNorm2d.eval().
Order at step t: commit due updates -> predict with D (collecting BN-input moments) -> update() builds the
next T, available at step t + delay at the earliest.
"""
import contextlib

import numpy as np
import torch
import torch.nn.functional as F

START = {"all": 0, "l24": 2, "l34": 3}                # first adapted stage (0 stem, 1..4 = layer1..4)
VAR_FLOOR, SNAP = 1e-5, 1e-4


class Backbone:
    def __init__(self, net, dev, precision="amp"):
        self.net, self.dev, self.precision = net.eval().to(dev), torch.device(dev), precision
        for p in self.net.parameters():
            p.requires_grad_(False)
        self.apply_flags()
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
        n = self.net
        self.layers = [None, n.layer1, n.layer2, n.layer3, n.layer4]
        bns = [(0, n.bn1)]
        for s in range(1, 5):
            for b in self.layers[s]:
                bns += [(s, b.bn1), (s, b.bn2), (s, b.bn3)]
                if b.downsample is not None:
                    bns.append((s, b.downsample[1]))
        self.bns, self.idx, self.off, o = bns, {}, [], 0
        for i, (_, m) in enumerate(bns):
            self.idx[id(m)] = i
            self.off.append((o, o + m.num_features))
            o += m.num_features
        self.C = o
        self.Sm = torch.cat([m.running_mean for _, m in bns]).float().clone()
        self.Sv = torch.cat([m.running_var for _, m in bns]).float().clone()
        self.stage = torch.cat([torch.full((m.num_features,), s, device=self.dev) for s, m in bns])
        self.S1 = self.Sm.double()
        self.S2 = self.Sm.double() ** 2 + self.Sv.double()

    def apply_flags(self):
        """Process-wide cuDNN setting: plain "fp32" keeps PyTorch's default TF32 convolutions, "fp32_strict" doesn't."""
        if self.dev.type == "cuda":
            torch.backends.cudnn.allow_tf32 = self.precision != "fp32_strict"
            torch.backends.cuda.matmul.allow_tf32 = False

    def ctx(self):
        if self.precision == "amp" and self.dev.type == "cuda":
            return torch.autocast("cuda", dtype=torch.float16)
        return contextlib.nullcontext()

    def norm(self, u8):                                # uint8 [B, H, W, 3] -> normalised [B, 3, H, W]
        x = u8.to(self.dev, non_blocking=True).permute(0, 3, 1, 2).float() / 255
        return (x - self.mean) / self.std

    @torch.no_grad()
    def low(self, x, upto=2):
        """Source stem+layer1 (and layer2) outputs."""
        n = self.net
        with self.ctx():
            x1 = n.layer1(n.maxpool(n.relu(n.bn1(n.conv1(x)))))
            return x1, (n.layer2(x1) if upto >= 2 else None)

    @staticmethod
    def g_of(x1):
        x1 = x1.float()
        return torch.cat([x1.mean(dim=(2, 3)), x1.std(dim=(2, 3))], 1)

    @torch.no_grad()
    def source(self, u8, batch=128):
        """Unadapted network, as extract.TSN: (features [B, 2048], g [B, 512]) float32."""
        fe, g = [], []
        for s in range(0, len(u8), batch):
            x1, x2 = self.low(self.norm(u8[s:s + batch]))
            with self.ctx():
                f = self.net.layer4(self.net.layer3(x2)).mean(dim=(2, 3)).float()
            fe.append(f)
            g.append(self.g_of(x1))
        return torch.cat(fe), torch.cat(g)


class LaneGroup:
    """lanes: list of dicts {cond (index into the frame batch), layers, m, alpha, revert, delay, policy}.
    self.ids[k] = position in `lanes` of the k-th lane in this group's internal order."""

    STATE = ("T1", "T2", "beta", "at_src", "P1", "P2", "pbeta", "psnap", "ptype", "due", "Dm", "Dv", "cnt")

    def __init__(self, bb, lanes):
        self.bb = bb
        self.ids = sorted(range(len(lanes)), key=lambda i: START[lanes[i]["layers"]])
        L = [lanes[i] for i in self.ids]
        d = bb.dev
        self.n = len(L)
        st = [START[l["layers"]] for l in L]
        self.n0, self.n1 = sum(s == 0 for s in st), sum(s <= 2 for s in st)
        self.cond = torch.tensor([l["cond"] for l in L], device=d)
        self.m = torch.tensor([l["m"] for l in L], device=d, dtype=torch.float64)[:, None]
        self.alpha = torch.tensor([l["alpha"] for l in L], device=d, dtype=torch.float64)[:, None]
        self.can_revert = torch.tensor([bool(l["revert"]) for l in L], device=d)
        self.delay = torch.tensor([l["delay"] for l in L], device=d)
        self.episodic = torch.tensor([l["policy"] == "episodic" for l in L], device=d)
        # BN-prior rows (Schneider et al. single-sample setting): D = (N S + n F_t) / (N + n), n = 1, F_t = the current
        # frame's own moments; prior_n = 0 for every other row
        self.prior_n = torch.tensor([float(l.get("prior_n", 0)) for l in L], device=d, dtype=torch.float64)
        self.has_prior = bool((self.prior_n > 0).any())
        self.prior_active = torch.zeros(self.n, dtype=torch.bool, device=d)
        self.adapt = bb.stage[None] >= torch.tensor(st, device=d)[:, None]
        self.nadapt = self.adapt.sum(1).clamp_min(1)
        a = self.adapt.double()
        self.snorm = ((bb.S1 ** 2 + bb.S2 ** 2) * a).sum(1).sqrt()
        self.F1 = torch.zeros(self.n, bb.C, device=d)
        self.F2 = torch.zeros(self.n, bb.C, device=d)
        self.now = 0
        self.wb = {}
        C = bb.C
        self.T1, self.T2 = bb.S1.expand(self.n, C).clone(), bb.S2.expand(self.n, C).clone()
        self.P1, self.P2 = self.T1.clone(), self.T2.clone()
        self.beta = torch.zeros(self.n, device=d, dtype=torch.float64)
        self.pbeta = self.beta.clone()
        self.at_src = torch.ones(self.n, dtype=torch.bool, device=d)
        self.psnap = torch.zeros(self.n, dtype=torch.bool, device=d)
        self.ptype = torch.zeros(self.n, dtype=torch.long, device=d)        # 0 none, 1 adapt, 2 revert
        self.due = torch.zeros(self.n, dtype=torch.long, device=d)
        self.Dm, self.Dv = bb.Sm.expand(self.n, C).clone(), bb.Sv.expand(self.n, C).clone()
        # counters: adapt updates committed, revert updates committed, updates started, blocked by a pending
        # update, cancelled, steps predicted with statistics older than delay 1 would give
        self.cnt = torch.zeros(self.n, 6, dtype=torch.long, device=d)

    # -------------------------------------------------------------- state
    def state_dict(self):
        return {"now": self.now, **{k: getattr(self, k).cpu() for k in self.STATE}}

    def load_state_dict(self, s):
        self.now = s["now"]
        for k in self.STATE:
            setattr(self, k, s[k].to(self.bb.dev))

    def begin_video(self):
        """Episodic lanes go back to the source statistics; pending updates are cancelled."""
        e, e2 = self.episodic, self.episodic[:, None]
        S1, S2 = self.bb.S1[None], self.bb.S2[None]
        self.cnt[:, 4] += (e & (self.ptype > 0)).long()
        self.T1, self.T2 = torch.where(e2, S1, self.T1), torch.where(e2, S2, self.T2)
        self.beta = torch.where(e, torch.zeros_like(self.beta), self.beta)
        self.at_src = self.at_src | e
        self.ptype = torch.where(e, torch.zeros_like(self.ptype), self.ptype)
        self._mix()

    def reset_lanes(self, mask):
        """Episodic reset of the lanes in `mask` only (a new video starts in them); pending updates are cancelled."""
        e = mask & self.episodic
        e2 = e[:, None]
        S1, S2 = self.bb.S1[None], self.bb.S2[None]
        self.T1, self.T2 = torch.where(e2, S1, self.T1), torch.where(e2, S2, self.T2)
        self.beta = torch.where(e, torch.zeros_like(self.beta), self.beta)
        self.at_src = self.at_src | e
        self.ptype = torch.where(e, torch.zeros_like(self.ptype), self.ptype)
        self._mix()

    def _mix(self):
        """D from the mixed moments; exactly the source values for lanes at source / channels not adapted."""
        bb, b = self.bb, self.beta[:, None]
        d1 = (1 - b) * bb.S1 + b * self.T1
        d2 = (1 - b) * bb.S2 + b * self.T2
        var = (d2 - d1 * d1).clamp_min(VAR_FLOOR)
        use = self.adapt & ~self.at_src[:, None]
        self.Dm = torch.where(use, d1.float(), bb.Sm)
        self.Dv = torch.where(use, var.float(), bb.Sv)

    def commit(self):
        r = (self.ptype > 0) & (self.due <= self.now)
        r2 = r[:, None]
        self.T1, self.T2 = torch.where(r2, self.P1, self.T1), torch.where(r2, self.P2, self.T2)
        self.beta = torch.where(r, self.pbeta, self.beta)
        self.at_src = torch.where(r, self.psnap, self.at_src)
        self.cnt[:, 0] += (r & (self.ptype == 1)).long()
        self.cnt[:, 1] += (r & (self.ptype == 2)).long()
        self.ptype = torch.where(r, torch.zeros_like(self.ptype), self.ptype)
        self.cnt[:, 5] += (self.ptype > 0).long()
        self._mix()

    def distance(self):
        """RMS over adapted channels of (D_mean - S_mean)/source std and of (D_var - S_var)/S_var (S_var floored)."""
        sv, a = self.bb.Sv.clamp_min(VAR_FLOOR), self.adapt.float()
        dm = (((self.Dm - self.bb.Sm) ** 2 / sv * a).sum(1) / self.nadapt).sqrt()
        dv = ((((self.Dv - self.bb.Sv) / sv) ** 2 * a).sum(1) / self.nadapt).sqrt()
        return torch.stack([dm, dv])

    # ------------------------------------------------------------ forward
    def _bn(self, x, m):
        i = self.bb.idx[id(m)]
        N, C, H, W = x.shape
        a, b = self.bb.off[i]
        with torch.autocast(x.device.type, enabled=False):
            xf = x.float()
            self.F1[:N, a:b] = xf.mean((2, 3))
            self.F2[:N, a:b] = xf.square().mean((2, 3))
        if (i, N) not in self.wb:
            self.wb[(i, N)] = (m.weight.repeat(N), m.bias.repeat(N))
        w, bias = self.wb[(i, N)]
        mean, var = self.Dm[:N, a:b], self.Dv[:N, a:b]
        if self.has_prior:
            act = self.prior_active[:N]
            if bool(act.any()):
                nn_ = self.prior_n[:N, None]
                d1 = (nn_ * self.bb.S1[a:b] + self.F1[:N, a:b].double()) / (nn_ + 1)
                d2 = (nn_ * self.bb.S2[a:b] + self.F2[:N, a:b].double()) / (nn_ + 1)
                v = (d2 - d1 * d1).clamp_min(VAR_FLOOR)
                mean = torch.where(act[:, None], d1.float(), mean)
                var = torch.where(act[:, None], v.float(), var)
        y = F.batch_norm(x.reshape(1, N * C, H, W), mean.reshape(-1), var.reshape(-1), w, bias, False, 0.0, m.eps)
        return y.view(N, C, H, W)

    def _layer(self, x, layer):
        for b in layer:
            idn = x
            y = b.relu(self._bn(b.conv1(x), b.bn1))
            y = b.relu(self._bn(b.conv2(y), b.bn2))
            y = self._bn(b.conv3(y), b.bn3)
            if b.downsample is not None:
                idn = self._bn(b.downsample[0](x), b.downsample[1])
            x = b.relu(y + idn)
        return x

    @torch.no_grad()
    def predict(self, x, src1=None, src2=None, prior_active=None):
        """x: normalised frames, one per condition [K, 3, H, W]; src1/src2: source layer1/layer2 outputs [K, ...];
        prior_active [n] bool (group order): BN-prior lanes that use the current frame's moments at this step.
        Returns features [n, 2048] in this group's order."""
        if self.has_prior:
            self.prior_active = (prior_active if prior_active is not None else torch.zeros_like(self.prior_active)) & (self.prior_n > 0)
        self.commit()
        n, h = self.bb.net, None
        c = self.cond
        with self.bb.ctx():
            if self.n0:
                h = n.maxpool(n.relu(self._bn(n.conv1(x[c[:self.n0]]), n.bn1)))
                h = self._layer(h, n.layer1)
            if self.n1 > self.n0:
                s = src1[c[self.n0:self.n1]]
                h = s if h is None else torch.cat([h, s])
            if self.n1:
                h = self._layer(h, n.layer2)
            if self.n > self.n1:
                s = src2[c[self.n1:]]
                h = s if h is None else torch.cat([h, s])
            h = self._layer(self._layer(h, n.layer3), n.layer4)
            return h.mean(dim=(2, 3)).float()

    @torch.no_grad()
    def update(self, on, beta, warm):
        """After predicting step t. on [n] bool: adapt (alarm on / always on); beta [n]: value for this level.
        warm: bool for all lanes, or a [n] bool mask (lanes in their warm-up / idle lanes make no change)."""
        if isinstance(warm, torch.Tensor):
            live = ~warm
            on = on & live
        else:
            live = None
        if live is not None or not warm:
            bb = self.bb
            z = torch.zeros_like(self.ptype)
            cancel = (~on & (self.ptype == 1)) | (on & (self.ptype == 2))
            if live is not None:
                cancel = cancel & live
            self.ptype = torch.where(cancel, z, self.ptype)
            free = self.ptype == 0
            a = on & free
            r = ~on & free & ~self.at_src & self.can_revert
            if live is not None:
                r = r & live
            F1 = torch.where(self.adapt, self.F1.double(), bb.S1)
            F2 = torch.where(self.adapt, self.F2.double(), bb.S2)
            A1, A2 = (1 - self.m) * self.T1 + self.m * F1, (1 - self.m) * self.T2 + self.m * F2
            R1 = self.alpha * self.T1 + (1 - self.alpha) * bb.S1
            R2 = self.alpha * self.T2 + (1 - self.alpha) * bb.S2
            rel = (((R1 - bb.S1) ** 2 + (R2 - bb.S2) ** 2) * self.adapt).sum(1).sqrt() / self.snorm
            snap = r & (rel < SNAP)
            s2, a2, r2 = snap[:, None], a[:, None], r[:, None]
            R1, R2 = torch.where(s2, bb.S1, R1), torch.where(s2, bb.S2, R2)
            self.P1 = torch.where(a2, A1, torch.where(r2, R1, self.P1))
            self.P2 = torch.where(a2, A2, torch.where(r2, R2, self.P2))
            self.pbeta = torch.where(a, beta, torch.where(r, self.beta, self.pbeta))
            self.psnap = torch.where(a | r, snap, self.psnap)
            self.ptype = torch.where(a, z + 1, torch.where(r, z + 2, self.ptype))
            self.due = torch.where(a | r, self.now + self.delay, self.due)
            self.cnt[:, 2] += (a | r).long()
            self.cnt[:, 3] += (on & ~free).long()
            self.cnt[:, 4] += cancel.long()
        self.now += 1


CNT_NAMES = ("bn_adapt_commits", "bn_revert_commits", "bn_updates_started", "bn_blocked_by_pending",
             "bn_cancelled", "steps_with_pending_update")


def numpy_bool(x, dev):
    return torch.as_tensor(np.asarray(x), device=dev)
