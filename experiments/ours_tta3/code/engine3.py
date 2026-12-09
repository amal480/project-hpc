"""Version-2 BN mixing with one private state per lane (lane = video slot x row); the backbone wrapper (Backbone) is
group 1's, unchanged.

At every BN layer and step, per lane: F = first/second moments over H x W of this frame's BN input (float32, as group 1).
  N = 0       -> source statistics exactly (mean S_m, variance S_v).
  N > 0       -> D1 = (N S1 + X1) / (N + 1), D2 = (N S2 + X2) / (N + 1), variance = max(D2 - D1^2, 1e-5),
                 with X = F ("frame" lanes) or X = T ("average" lanes). Same formula and operation order as group 1's
                 BN-prior row (ours_tta2/code/engine.py, LaneGroup._bn).
  "average" lanes: T starts at the source moments (reset_lanes) and, on steps with upd = True (every step after the
                 warm-up), T <- (1 - 0.05) T + 0.05 F before it is used at that step (so it includes the current frame).
F of a layer comes from the network as run at that step (earlier layers already use the step's statistics), as in
group 1. Nothing else changes: no weights, no affine values, no buffers.
"""
import numpy as np
import torch
import torch.nn.functional as F

from c3 import M_AVG
from engine import VAR_FLOOR, Backbone  # noqa: F401  (group 1)

CNT = ("steps_source", "steps_N16", "steps_N8", "steps_other_N")


class MixGroup:
    def __init__(self, bb, lanes):
        """lanes: list of dicts {"cond": index into the frame batch, "average": bool}."""
        self.bb, d, C = bb, bb.dev, bb.C
        self.n = len(lanes)
        self.cond = torch.tensor([l["cond"] for l in lanes], device=d)
        self.avg = torch.tensor([bool(l["average"]) for l in lanes], device=d)
        self.has_avg = bool(self.avg.any())
        self.F1 = torch.zeros(self.n, C, device=d)
        self.F2 = torch.zeros(self.n, C, device=d)
        self.T1 = bb.S1.expand(self.n, C).clone()
        self.T2 = bb.S2.expand(self.n, C).clone()
        self.N = torch.zeros(self.n, device=d, dtype=torch.float64)
        self.upd = torch.zeros(self.n, dtype=torch.bool, device=d)
        self.any_on = self.any_upd = False
        self.cnt = torch.zeros(self.n, len(CNT), dtype=torch.long, device=d)
        self.wb = {}
        self.trace = None                  # tests only: list of (layer index, mean, var) used

    def reset_lanes(self, mask):
        """Episodic reset of the lanes in mask (a new video starts there): T = source moments."""
        m2 = mask[:, None]
        self.T1 = torch.where(m2, self.bb.S1[None], self.T1)
        self.T2 = torch.where(m2, self.bb.S2[None], self.T2)

    def set_step(self, N, upd):
        """N [n] float64 (0 = source), upd [n] bool (average lanes update T at this step)."""
        self.N = N
        self.upd = upd & self.avg
        self.any_on = bool((N > 0).any())
        self.any_upd = self.has_avg and bool(self.upd.any())
        on = N > 0
        self.cnt[:, 0] += (~on).long()
        self.cnt[:, 1] += (N == 16).long()
        self.cnt[:, 2] += (N == 8).long()
        self.cnt[:, 3] += (on & (N != 16) & (N != 8)).long()

    def _bn(self, x, m):
        bb = self.bb
        i = bb.idx[id(m)]
        n, C, H, W = x.shape
        a, b = bb.off[i]
        xf = x.float()
        self.F1[:n, a:b] = xf.mean((2, 3))
        self.F2[:n, a:b] = xf.square().mean((2, 3))
        if (i, n) not in self.wb:
            self.wb[(i, n)] = (m.weight.repeat(n), m.bias.repeat(n))
        w, bias = self.wb[(i, n)]
        mean, var = bb.Sm[a:b].expand(n, C), bb.Sv[a:b].expand(n, C)
        if self.any_upd:
            u = self.upd[:n, None]
            self.T1[:n, a:b] = torch.where(u, (1 - M_AVG) * self.T1[:n, a:b] + M_AVG * self.F1[:n, a:b].double(), self.T1[:n, a:b])
            self.T2[:n, a:b] = torch.where(u, (1 - M_AVG) * self.T2[:n, a:b] + M_AVG * self.F2[:n, a:b].double(), self.T2[:n, a:b])
        if self.any_on:
            x1, x2 = self.F1[:n, a:b].double(), self.F2[:n, a:b].double()
            if self.has_avg:
                av = self.avg[:n, None]
                x1, x2 = torch.where(av, self.T1[:n, a:b], x1), torch.where(av, self.T2[:n, a:b], x2)
            nn_ = self.N[:n, None]
            d1 = (nn_ * bb.S1[a:b] + x1) / (nn_ + 1)
            d2 = (nn_ * bb.S2[a:b] + x2) / (nn_ + 1)
            v = (d2 - d1 * d1).clamp_min(VAR_FLOOR)
            on = (self.N[:n] > 0)[:, None]
            mean = torch.where(on, d1.float(), mean)
            var = torch.where(on, v.float(), var)
        if self.trace is not None:
            self.trace.append((i, mean.clone(), var.clone()))
        y = F.batch_norm(x.reshape(1, n * C, H, W), mean.reshape(-1), var.reshape(-1), w, bias, False, 0.0, m.eps)
        return y.view(n, C, H, W)

    def _layer(self, x, layer):
        for blk in layer:
            idn = x
            y = blk.relu(self._bn(blk.conv1(x), blk.bn1))
            y = blk.relu(self._bn(blk.conv2(y), blk.bn2))
            y = self._bn(blk.conv3(y), blk.bn3)
            if blk.downsample is not None:
                idn = self._bn(blk.downsample[0](x), blk.downsample[1])
            x = blk.relu(y + idn)
        return x

    @torch.no_grad()
    def predict(self, x):
        """x: normalised frames [K, 3, H, W] (one per slot); returns features [n, 2048] in lane order."""
        net = self.bb.net
        with self.bb.ctx():
            h = net.maxpool(net.relu(self._bn(net.conv1(x[self.cond]), net.bn1)))
            for L in (net.layer1, net.layer2, net.layer3, net.layer4):
                h = self._layer(h, L)
            return h.mean(dim=(2, 3)).float()


def as_np(t):
    return t.detach().cpu().numpy() if isinstance(t, torch.Tensor) else np.asarray(t)
