"""Engines for redesign #2.

MixGroupL4 (rows A, B): version 2's MixGroup (engine3, unchanged) plus a per-lane flag l4src: in every BN layer of
layer4 such lanes use the source statistics exactly (as N = 0), whatever their N. Lanes without the flag, and every
layer outside layer4, run engine3's code unchanged (unit test: bitwise equal to engine3).

VittaLanes (row C, ViTTA made causal): one private copy of all backbone weights per lane (lane = video slot), stacked
[L, ...] and run with torch.func.vmap. BN layers always normalise with the source running statistics (ViTTA fix_BNS).
Per step t, for lanes with upd = True (t >= warm-up):
  1. forward with gradients; at every BN layer of layer3 and layer4 (downsample BNs included) take the BN OUTPUT
     (ViTTA default before_norm = False) of the current frame: per-channel mean and biased variance over H x W;
  2. running estimates: first adapted step mu = F, then mu = 0.1 F + 0.9 mu_prev.detach() (variance likewise);
  3. loss = sum over layers of [mean_c |var - var_src| + mean_c |mu - mu_src|] (ViTTA l1_loss, reduction mean,
     var term first, layers summed in order);
  4. one SGD step on all backbone parameters, as torch.optim.SGD(lr 5e-5, momentum 0.9, dampening 0,
     weight_decay 5e-4, nesterov False): d = g + wd p; buf = d (first step) else 0.9 buf + d; p -= lr buf;
then (all lanes) a no-grad forward with the current weights gives the step's features (ViTTA: inference after
adapting). Lanes with upd = False change nothing. reset_lanes: weights = source, momentum buffer and running
estimates cleared (episodic). The GRU head is never updated (the runner runs it).
"""
import contextlib

import torch
import torch.nn as nn
from torch.func import functional_call, grad_and_value, vmap

from engine3 import CNT, MixGroup  # noqa: F401  (version 2, unchanged)


class MixGroupL4(MixGroup):
    def __init__(self, bb, lanes):
        super().__init__(bb, lanes)
        self.l4 = torch.tensor([bool(l.get("l4src", False)) for l in lanes], device=bb.dev)
        self.has_l4 = bool(self.l4.any())
        self.stage_of = [s for s, _ in bb.bns]

    def _bn(self, x, m):
        if self.has_l4 and self.stage_of[self.bb.idx[id(m)]] == 4:
            N0, on0 = self.N, self.any_on
            n = x.shape[0]
            N = N0.clone()
            N[:n] = torch.where(self.l4[:n], torch.zeros_like(N0[:n]), N0[:n])
            self.N, self.any_on = N, bool((N[:n] > 0).any())
            try:
                return super()._bn(x, m)
            finally:
                self.N, self.any_on = N0, on0
        return super()._bn(x, m)


class _Feat(nn.Module):
    """Backbone features exactly as Backbone.source: layer4 output averaged over H x W (no avgpool module)."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        n = self.net
        h = n.maxpool(n.relu(n.bn1(n.conv1(x))))
        return n.layer4(n.layer3(n.layer2(n.layer1(h)))).mean(dim=(2, 3))


def hooked_bns(net, blocks=("layer3", "layer4")):
    """BN layers whose output ViTTA aligns: every BatchNorm2d whose name contains a chosen block (official
    choose_layers + substring match), in named_modules order."""
    return [(n, m) for n, m in net.named_modules() if isinstance(m, nn.BatchNorm2d) and any(b in n for b in blocks)]


@contextlib.contextmanager
def deterministic():
    old = torch.backends.cudnn.deterministic
    torch.backends.cudnn.deterministic = True
    try:
        yield
    finally:
        torch.backends.cudnn.deterministic = old


class VittaLanes:
    def __init__(self, bb, lanes, row, src_stats):
        """lanes: [{"cond": index into the frame batch}]; row: ROW_C settings; src_stats: [(mean, var)] per hooked BN
        layer (float32 tensors on the device, hooked_bns order)."""
        self.bb, d = bb, bb.dev
        self.n = len(lanes)
        self.cond = torch.tensor([l["cond"] for l in lanes], device=d)
        self.lr, self.mom, self.wd, self.damp = float(row["lr"]), float(row["momentum"]), float(row["weight_decay"]), float(row["dampening"])
        require_ok = not row["nesterov"] and row["stat_on"] == "bn_output" and row["steps_per_frame"] == 1
        assert require_ok, "unsupported ViTTA setting"
        self.ema = float(row["ema"])
        self.mod = _Feat(bb.net)
        self.bns = [m for _, m in hooked_bns(bb.net, tuple(row["blocks"]))]
        assert len(self.bns) == len(src_stats)
        self.src = [(a.to(d).float(), b.to(d).float()) for a, b in src_stats]
        self.P0 = {k: v.detach().clone() for k, v in self.mod.named_parameters()}
        self.B0 = {k: v for k, v in self.mod.named_buffers()}
        self.P = {k: v[None].repeat(self.n, *[1] * v.dim()).clone() for k, v in self.P0.items()}
        self.buf = {k: torch.zeros_like(v) for k, v in self.P.items()}
        self.has_buf = torch.zeros(self.n, dtype=torch.bool, device=d)
        self.mu = [torch.zeros(self.n, a.numel(), device=d) for a, _ in self.src]
        self.var = [torch.zeros(self.n, a.numel(), device=d) for a, _ in self.src]
        self.ema_on = torch.zeros(self.n, dtype=torch.bool, device=d)
        self.upd = torch.zeros(self.n, dtype=torch.bool, device=d)
        self.cnt = torch.zeros(self.n, len(CNT), dtype=torch.long, device=d)
        self.losses = None                 # last step's loss per lane (diagnostic)
        self._gv = vmap(grad_and_value(self._loss, has_aux=True))
        self._pred = vmap(self._fwd)

    # -------------------------------------------------------------- functional pieces (one lane)
    def _fwd(self, p, x):
        return functional_call(self.mod, (p, self.B0), (x[None],))[0]

    def _loss(self, p, x, mu_prev, var_prev, a):
        outs = []
        hs = [m.register_forward_hook(lambda m_, i_, o: outs.append(o)) for m in self.bns]
        try:
            functional_call(self.mod, (p, self.B0), (x[None],))
        finally:
            for h in hs:
                h.remove()
        loss = 0.0
        mus, vars_ = [], []
        for o, (sm, sv), mp, vp in zip(outs, self.src, mu_prev, var_prev):
            o = o[0]
            fm = o.mean((1, 2))
            fv = o.var((1, 2), unbiased=False)
            mu = a * fm + (1 - a) * mp.detach()
            var = a * fv + (1 - a) * vp.detach()
            loss = loss + ((var - sv).abs().mean() + (mu - sm).abs().mean())
            mus.append(mu.detach())
            vars_.append(var.detach())
        return loss, (mus, vars_)

    # -------------------------------------------------------------- runner interface
    def reset_lanes(self, mask):
        if not bool(mask.any()):
            return
        for k in self.P:
            m = mask.view(-1, *[1] * (self.P[k].dim() - 1))
            self.P[k] = torch.where(m, self.P0[k][None], self.P[k])
            self.buf[k] = torch.where(m, torch.zeros_like(self.buf[k]), self.buf[k])
        self.has_buf = self.has_buf & ~mask
        self.ema_on = self.ema_on & ~mask
        for i in range(len(self.mu)):
            self.mu[i] = torch.where(mask[:, None], torch.zeros_like(self.mu[i]), self.mu[i])
            self.var[i] = torch.where(mask[:, None], torch.zeros_like(self.var[i]), self.var[i])

    def set_step(self, N, upd):
        self.upd = upd.clone()
        self.cnt[:, 0] += (~upd).long()
        self.cnt[:, 3] += upd.long()

    def adapt(self, x):
        """One ViTTA step for lanes with upd (x: normalised frames already gathered per lane, [n, 3, H, W])."""
        u = self.upd
        a = torch.where(self.ema_on, torch.full_like(u, self.ema, dtype=torch.float32), torch.ones_like(u, dtype=torch.float32))
        g, (loss, (mus, vars_)) = self._gv(self.P, x, self.mu, self.var, a)
        self.losses = loss.detach()
        self.last_grads = g
        with torch.no_grad():
            self.sgd(g, u)
            for i in range(len(self.mu)):
                self.mu[i] = torch.where(u[:, None], mus[i], self.mu[i])
                self.var[i] = torch.where(u[:, None], vars_[i], self.var[i])
            self.ema_on = self.ema_on | u

    @torch.no_grad()
    def sgd(self, g, u):
        """torch.optim.SGD step (momentum, dampening, weight decay, no nesterov) for the lanes in u only."""
        for k in self.P:
            p, b = self.P[k], self.buf[k]
            m = u.view(-1, *[1] * (p.dim() - 1))
            dp = g[k].add(p, alpha=self.wd)
            nb = torch.where(self.has_buf.view_as(m), b.mul(self.mom).add(dp, alpha=1 - self.damp), dp)
            self.buf[k] = torch.where(m, nb, b)
            self.P[k] = torch.where(m, p.add(self.buf[k], alpha=-self.lr), p)
        self.has_buf = self.has_buf | u

    def predict(self, x):
        """x: normalised frames [K, 3, H, W] (one per slot); returns features [n, 2048] in lane order."""
        xl = x[self.cond]
        with deterministic():
            if bool(self.upd.any()):
                self.adapt(xl)
            with torch.no_grad():
                return self._pred(self.P, xl).float()

    def weights_equal_source(self):
        return all(torch.equal(self.P[k], self.P0[k][None].expand_as(self.P[k])) for k in self.P)
