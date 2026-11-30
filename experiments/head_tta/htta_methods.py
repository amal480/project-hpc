"""Head-level TTA methods on the stored feat_last features (PROTOCOL.md section 4).

All methods see the stream causally. The prediction for a step is always made before any update that
uses that step. Gradient methods (TENT, EATA, EATA-C) collect a window of W past steps (their "batch"),
then make one update on it after predicting all of its steps; windows do not overlap, so every step is
used for at most one update, as every test sample is in the papers. The GRU memory is carried across
windows (detached) and reset at the start of every video, as in training.

Parameters adapted: the affine parameters of the head's only normalisation layer (LayerNorm in proj,
512 + 512 values). Everything else is frozen.

Equation numbers refer to:
  TENT    Wang et al., ICLR 2021
  EATA    Niu et al., ICML 2022, as restated in Tan et al. (EATA-C), TPAMI 2025, Eqs. (2)-(10)
  EATA-C  Tan et al., TPAMI 2025 (arXiv 2403.11491 v2), Eqs. (11)-(16)
  LAME    Boudiaf et al., CVPR 2022 (official code fiveai/LAME, src/adaptation/lame.py)
"""
import copy
import math

import numpy as np
import torch
import torch.nn.functional as F

from htta_data import N_CLS

LN = ("proj.1.weight", "proj.1.bias")


def entropy(logits):
    return -(logits.softmax(-1) * logits.log_softmax(-1)).sum(-1)


# ---------------------------------------------------------------- no adaptation
class NoAdapt:
    name = "noadapt"
    stateful = False

    def __init__(self, **hp):
        self.hp = hp
        self.stats = {}

    def reset(self, head):
        self.head = head.eval()

    @torch.no_grad()
    def video(self, x):
        """x: normalised features [T, D] on the GPU -> probabilities [T, 21]."""
        return self.head(x[None])[0][0].softmax(-1)


# ------------------------------------------------------------- gradient methods
class GradMethod(NoAdapt):
    stateful = True

    def reset(self, head):
        self.net = copy.deepcopy(head)
        self.net.gru.flatten_parameters()
        named = dict(self.net.named_parameters())
        for p in self.net.parameters():
            p.requires_grad_(False)
        self.params = [named[n] for n in LN]
        for p in self.params:
            p.requires_grad_(True)
        self.theta0 = [p.detach().clone() for p in self.params]
        self.opt = torch.optim.SGD(self.params, lr=self.hp["lr"], momentum=0.9)
        self.net.train()                       # cuDNN GRU backward needs train mode ...
        self.net.proj[3].eval()                # ... the full network has no dropout
        if not self.stats:                     # counters run over the whole stream, across resets
            self.stats = {"windows": 0, "updates": 0, "steps_seen": 0, "steps_selected": 0, "resets": 0}
        else:
            self.stats["resets"] += 1

    def video(self, x):
        W, h, out = self.hp["win"], None, []
        for s in range(0, len(x), W):
            p, h = self.window(x[s:s + W][None], h)
            out.append(p)
            self.stats["windows"] += 1
            self.stats["steps_seen"] += min(W, len(x) - s)
        return torch.cat(out)

    def step(self, loss):
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        self.opt.step()
        self.stats["updates"] += 1

    def fisher_reg(self):
        """EATA Eq. (8): R = sum_i w(theta_i) (theta_i - theta_i^o)^2, with w from Eq. (10)."""
        return sum((f * (p - p0) ** 2).sum() for f, p, p0 in zip(self.fisher, self.params, self.theta0))


class Tent(GradMethod):
    """TENT: minimise the mean prediction entropy H(y) = -sum_c p(y_c) log p(y_c) of the batch
    (TENT Eq. 2) w.r.t. the normalisation affine parameters."""
    name = "tent"

    def window(self, xw, h):
        logits, h1 = self.net(xw, h)
        lg = logits[0]
        self.stats["steps_selected"] += len(lg)
        self.step(entropy(lg).mean())
        return lg.detach().softmax(-1), h1.detach()


class Eata(GradMethod):
    """EATA, objective Eq. (9): min S(x) E(x) + beta R(theta, theta^o), with
    S(x) = S_ent(x) S_div(x)                                    Eq. (7)
    S_ent(x) = 1/exp(E(x) - E0) * 1{E(x) < E0}                  Eq. (3)
    S_div(x) = 1{|cos(f(x), m^{t-1})| < eps}                    Eq. (6)
    m^t = mean selected prediction (t = 1), else alpha*ybar + (1-alpha) m^{t-1}, alpha = 0.1
    R from Eqs. (8), (10). Order of operations as in the official code (mr-eggplant/EATA, eata.py):
    entropy filter, then the redundancy filter among the reliable samples, m updated with the samples
    passing both, no update if none is selected."""
    name = "eata"

    def __init__(self, fisher=None, **hp):
        super().__init__(**hp)
        self.fisher = fisher
        self.e0 = hp["e0_frac"] * math.log(N_CLS)

    def reset(self, head):
        super().reset(head)
        self.m = None

    def select(self, H, p):
        keep = H.detach() < self.e0
        if self.m is not None:
            keep = keep & (F.cosine_similarity(self.m[None], p, dim=1).abs() < self.hp["eps"])
        if keep.any():
            mean = p[keep].mean(0)
            self.m = mean if self.m is None else 0.9 * self.m + 0.1 * mean
        self.stats["steps_selected"] += int(keep.sum())
        return keep

    def window(self, xw, h):
        logits, h1 = self.net(xw, h)
        lg = logits[0]
        H = entropy(lg)
        p = lg.detach().softmax(-1)
        keep = self.select(H, p)
        if keep.any():
            Hs = H[keep]
            loss = (Hs * torch.exp(-(Hs.detach() - self.e0))).mean()
            if self.hp["beta"] > 0:
                loss = loss + self.hp["beta"] * self.fisher_reg()
            self.step(loss)
        return p, h1.detach()


class EataC(Eata):
    """EATA-C, objective Eq. (15):
        min S_c(x) [ L_c(x) + alpha C(x) E(x; Theta_sub) ] + beta R(theta, theta^o)
    L_c(x)  = KL(y_sub || y_fuse)                               Eq. (11)
    y_fuse  = (y + (1 - p) y_sub) / (2 - p)                     Eq. (12), y (full network) detached
    C(x)    = +1 if argmax y = argmax y_sub, else -1            Eq. (14)  (min-max entropy, Eq. 13)
    S_c(x)  = S_div(x) 1{E(x; Theta) < E0}                      Eq. (16)  (no exp weight)
    The full network is run without gradient and gives the prediction; the sub-network (sampled anew for
    every window) is run with gradient on the window, and the loss is averaged over the selected steps."""
    name = "eatac"

    def window(self, xw, h):
        drop = self.net.proj[3]
        with torch.no_grad():
            logits, h1 = self.net(xw, h)                     # full network
        lg = logits[0]
        H = entropy(lg)
        y = lg.softmax(-1)
        keep = self.select(H, y)
        if keep.any():
            drop.p = self.hp["drop"]
            drop.train()                                     # sub-network: random units dropped
            ls, _ = self.net(xw, h)
            drop.eval()
            ys, lys = ls[0].softmax(-1), ls[0].log_softmax(-1)
            pf = self.hp["p_fuse"]
            fuse = (y + (1 - pf) * ys) / (2 - pf)
            lc = (ys * (lys - torch.log(fuse.clamp_min(1e-12)))).sum(-1)
            C = torch.where(y.argmax(-1) == ys.argmax(-1), 1.0, -1.0)
            es = -(ys * lys).sum(-1)
            loss = (lc + self.hp["alpha"] * C * es)[keep].mean()
            if self.hp["beta"] > 0:
                loss = loss + self.hp["beta"] * self.fisher_reg()
            self.step(loss)
            self.stats["disagree"] = self.stats.get("disagree", 0) + int((C[keep] < 0).sum())
        return y, h1.detach()


def compute_fisher(head, xs, win, q=2000, seed=0):
    """EATA Eq. (10): w_i = 1/Q sum_q (d/d theta_i CE(f(x_q), yhat_q))^2 with hard pseudo-labels of the
    source model, on clean in-distribution data. As in the official code, the squared gradient of the
    batch-mean loss is averaged over batches; a batch here is a window of `win` consecutive steps run from
    the source model's memory. xs: list of normalised clean held-out validation videos [T, D]; windows
    are drawn at random (RandomState(seed)) until q steps are covered."""
    net = copy.deepcopy(head)
    net.gru.flatten_parameters()
    named = dict(net.named_parameters())
    for p in net.parameters():
        p.requires_grad_(False)
    params = [named[n] for n in LN]
    for p in params:
        p.requires_grad_(True)
    cand = []
    for i, x in enumerate(xs):
        net.eval()
        with torch.no_grad():
            z, _ = net.gru(net.proj(x[None]))
        for s in range(0, len(x) - win + 1, win):
            cand.append((i, s, None if s == 0 else z[0, s - 1].view(1, 1, -1).clone()))
    order = np.random.RandomState(seed).permutation(len(cand))
    net.train()
    net.proj[3].eval()
    fis = [torch.zeros_like(p) for p in params]
    n = steps = 0
    for j in order:
        if steps >= q:
            break
        i, s, h0 = cand[j]
        lg = net(xs[i][s:s + win][None], h0)[0][0]
        loss = F.cross_entropy(lg, lg.argmax(-1).detach())
        for p in params:
            p.grad = None
        loss.backward()
        for f, p in zip(fis, params):
            f += p.grad.detach() ** 2
        n += 1
        steps += win
    return [f / n for f in fis], {"windows": n, "steps": steps}


# ------------------------------------------------------------------------ LAME
class Lame(NoAdapt):
    """LAME (official code): for a batch with source probabilities p_i and L2-normalised penultimate
    features f_i, minimise  sum_i KL(z_i || p_i) - lambda sum_ij w_ij z_i^T z_j  by the bound updates
        z_i <- softmax(log p_i + lambda sum_j w_ij z_j),  lambda = 1,
    from z = p, at most 100 iterations, stopping when |E - E_old| <= 1e-8 |E_old| with
        E = sum_i [ -log(p_i) z_i - lambda (W z)_i z_i + z_i log z_i ]   (code's entropy_energy).
    Affinity (code): rbf  w_ij = exp(-|f_i - f_j|^2 / (2 sigma^2)), sigma = mean over i of the distance
    to its k-th nearest point (top-k includes i itself); or kNN  w_ij = 1 if j is among the k nearest
    neighbours of i (self excluded), not symmetrised (LAME_FORCE_SYMMETRY = False).
    Streaming: the batch for step t is the window of the last W steps of the current video (t included);
    the output for step t is z_t. Penultimate features = GRU memory (input of the classifier)."""
    name = "lame"

    @torch.no_grad()
    def video(self, x):
        z, _ = self.head.gru(self.head.proj(x[None]))
        p = self.head.cls(z)[0].softmax(-1)
        f = F.normalize(z[0], dim=-1)
        return lame_sliding(p, f, self.hp["win"], self.hp["k"], self.hp["affinity"])


@torch.no_grad()
def lame_sliding(p, f, W, k, affinity, chunk=2048, max_steps=100, t_from=0):
    """Outputs z_t for t >= t_from (window = steps t-W+1..t). t_from > 0 is used only for timing."""
    T = len(p)
    out = torch.empty_like(p)
    for c0 in range(t_from, T, chunk):
        t = torch.arange(c0, min(T, c0 + chunk), device=p.device)
        idx = t[:, None] - (W - 1) + torch.arange(W, device=p.device)[None]      # [B, W], last = t
        valid = idx >= 0
        idc = idx.clamp_min(0)
        P, Fe = p[idc], f[idc]                                                  # [B, W, K], [B, W, D]
        nv = valid.sum(1)                                                       # points per window
        vv = valid[:, :, None] & valid[:, None, :]
        dist = torch.cdist(Fe, Fe).masked_fill(~vv, float("inf"))               # Euclidean, as in the code
        if affinity == "rbf":
            kk = torch.minimum(torch.full_like(nv, k), nv)                      # top-k incl. self
            kth = dist.sort(-1).values.gather(-1, (kk - 1)[:, None, None].expand(-1, W, 1))[..., 0]
            sigma = (kth.masked_fill(~valid, 0).sum(1) / nv)[:, None, None]
            K = torch.exp(-dist.masked_fill(~vv, 0) ** 2 / (2 * sigma.clamp_min(1e-12) ** 2))
            K = K.masked_fill(~vv, 0)
        elif affinity == "knn":
            nn_ = torch.minimum(torch.full_like(nv, k + 1), nv)                 # k neighbours + self
            rank = dist.argsort(-1).argsort(-1)                                 # 0 = self
            K = ((rank >= 1) & (rank < nn_[:, None, None]) & vv).float()
        else:
            raise ValueError(affinity)
        unary = -torch.log(P + 1e-10)
        Y = (-unary).softmax(-1)
        active = nv > 1                     # a single point has no neighbours: keep p (sigma would be 0)
        oldE = torch.zeros(len(t), device=p.device)
        vm = valid[..., None].float()
        for i in range(max_steps):
            if not active.any():
                break
            pair = K @ Y                    # energy uses this (pre-update) pairwise term, as the code does
            Yn = (-unary + pair).softmax(-1)
            Y = torch.where(active[:, None, None], Yn, Y)
            E =((unary * Y - pair * Y + Y * torch.log(Y.clamp_min(1e-20))) * vm).sum((1, 2))
            if i > 1:
                conv = (E - oldE).abs() <= 1e-8 * oldE.abs()
                active = active & ~conv
            oldE = torch.where(active, E, oldE)
        out[t] = Y[:, -1]
    return out


METHODS = {"noadapt": NoAdapt, "lame": Lame, "tent": Tent, "eata": Eata, "eatac": EataC}
