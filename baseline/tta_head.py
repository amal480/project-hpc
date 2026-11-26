"""Tier A: existing test-time adaptation methods applied to the streaming head.

The backbone features are the stored ones (frozen backbone). Every method sees
the test stream one 0.25 s step at a time through stream.run (past only), and
updates a private copy of the head; the live head receives the new parameters
when the update finishes (see stream.py).

Methods (head LayerNorm affine parameters, 1,024 values, unless noted):
  none   no adaptation
  tent   entropy of the buffered predictions (TENT, ICLR 2021)
  eata   entropy-selected + redundancy-filtered + weighted entropy, plus Fisher
         anti-forgetting (EATA, ICML 2022; the base paper EATA-C builds on it)
  sar    entropy filter + sharpness-aware update + reset on collapse (SAR, ICLR 2023)
  rdumb  ETA loss (EATA without Fisher) + reset to source every 1000 updates (RDumb, NeurIPS 2023)
  lame   output-only correction on a sliding window, kNN affinity on GRU memory (LAME, CVPR 2022)

Shared streaming settings: one update every N = 4 steps on a buffer of the last
16 steps, run from the live GRU memory just before the buffer; SGD, momentum 0.9.

Usage:
  python tta_head.py --methods tent eata --conds motion_blur --seeds 0 --lr 1e-3
Writes results/tta_head/<method>_lr<lr>_<mode>_<cond>_s<seed>.json and per-step
probabilities to D:/TTA/runs/tta_head/ (float16), skipping finished runs.
"""
import argparse
import json
import math
import os
from paths import ROOT
import time

import numpy as np
import torch
import torch.nn.functional as F

from common import CONDITIONS, DEV, MAIN, RESULTS, load_feats, load_head, map_score, setup
from stream import Adapter, NoAdapt, build_videos, run

N_CLS = 21
E0 = 0.4 * math.log(N_CLS)          # entropy threshold used by EATA / SAR / RDumb
LN = ["proj.1.weight", "proj.1.bias"]


def entropy(logits):
    p = logits.softmax(-1)
    return -(p * logits.log_softmax(-1)).sum(-1)


# ------------------------------------------------------------ gradient TTA
class GradAdapter(Adapter):
    name = "grad"

    def __init__(self, lr, every=4, buf=16, momentum=0.9):
        self.lr, self.every, self.buf, self.momentum = lr, every, buf, momentum

    def reset(self, head):
        super().reset(head)
        self.work.gru.flatten_parameters()
        named = dict(self.work.named_parameters())
        for p in self.work.parameters():
            p.requires_grad_(False)
        self.params = [named[n] for n in LN]
        for p in self.params:
            p.requires_grad_(True)
        self.theta0 = [p.detach().clone() for p in self.params]
        self.opt = torch.optim.SGD(self.params, lr=self.lr, momentum=self.momentum)
        self.work.train()                 # cuDNN GRU backward needs train mode ...
        self.work.proj[3].eval()          # ... dropout stays off
        self.n_upd = 0

    def reset_to_source(self):
        with torch.no_grad():
            for p, p0 in zip(self.params, self.theta0):
                p.copy_(p0)
        self.opt = torch.optim.SGD(self.params, lr=self.lr, momentum=self.momentum)

    def buffer_logits(self, x, hs, t):
        s = t + 1 - self.buf
        h0 = hs[s - 1].view(1, 1, -1).detach() if s > 0 else None
        return self.work(x[s:t + 1][None], h0)[0][0]

    def loss(self, logits):
        raise NotImplementedError

    def observe(self, t, x, g, hs, busy):
        if busy or t + 1 < self.buf or (t + 1) % self.every:
            return None
        loss = self.loss(self.buffer_logits(x, hs, t))
        if loss is None:
            return None
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()
        self.n_upd += 1
        return {n: p for n, p in zip(LN, self.params)}


class Tent(GradAdapter):
    name = "tent"

    def loss(self, logits):
        return entropy(logits).mean()


class Eata(GradAdapter):
    """Selection by entropy (< E0) and redundancy (cosine to running mean prob < eps),
    weight exp(-(H - E0)), plus lambda * sum F (theta - theta0)^2."""
    name = "eata"

    def __init__(self, lr, fisher=None, lam=2000.0, eps=0.5, use_fisher=True, **kw):
        super().__init__(lr, **kw)
        self.fisher, self.lam, self.eps, self.use_fisher = fisher, lam, eps, use_fisher

    def reset(self, head):
        super().reset(head)
        self.mprob = None

    def select(self, logits):
        H = entropy(logits)
        keep = H < E0
        p = logits.softmax(-1).detach()
        if self.mprob is not None:
            keep &= F.cosine_similarity(p, self.mprob[None], dim=-1).abs() < self.eps
        if keep.any():
            mp = p[keep].mean(0)
            self.mprob = mp if self.mprob is None else 0.9 * self.mprob + 0.1 * mp
        return H, keep

    def loss(self, logits):
        H, keep = self.select(logits)
        if not keep.any():
            return None
        Hs = H[keep]
        loss = (Hs * torch.exp(-(Hs.detach() - E0))).mean()
        if self.use_fisher:
            loss = loss + self.lam * sum((f * (p - p0) ** 2).sum()
                                         for f, p, p0 in zip(self.fisher, self.params, self.theta0))
        return loss


class RDumb(Eata):
    """ETA loss (EATA without Fisher) + full reset to the source every `period` updates."""
    name = "rdumb"

    def __init__(self, lr, period=1000, **kw):
        super().__init__(lr, use_fisher=False, **kw)
        self.period = period

    def observe(self, t, x, g, hs, busy):
        out = super().observe(t, x, g, hs, busy)
        if out is not None and self.n_upd % self.period == 0:
            self.reset_to_source()
            self.mprob = None
            out = {n: p for n, p in zip(LN, self.params)}
        return out


class Sar(GradAdapter):
    """Entropy filter, sharpness-aware two-step update (rho 0.05), reset when the
    EMA of the second-step loss falls below 0.2 (collapse)."""
    name = "sar"

    def __init__(self, lr, rho=0.05, reset_thr=0.2, **kw):
        super().__init__(lr, **kw)
        self.rho, self.reset_thr = rho, reset_thr

    def reset(self, head):
        super().reset(head)
        self.ema = None

    def observe(self, t, x, g, hs, busy):
        if busy or t + 1 < self.buf or (t + 1) % self.every:
            return None
        H = entropy(self.buffer_logits(x, hs, t))
        keep = H < E0
        if not keep.any():
            return None
        self.opt.zero_grad()
        H[keep].mean().backward()
        grads = [p.grad.detach().clone() for p in self.params]
        norm = torch.sqrt(sum((g_ ** 2).sum() for g_ in grads)) + 1e-12
        eps = [self.rho * g_ / norm for g_ in grads]
        with torch.no_grad():                           # climb to the sharp point
            for p, e in zip(self.params, eps):
                p.add_(e)
        self.opt.zero_grad()
        H2 = entropy(self.buffer_logits(x, hs, t))
        keep2 = H2 < E0
        if keep2.any():
            loss2 = H2[keep2].mean()
            loss2.backward()
        with torch.no_grad():                           # back to the original point
            for p, e in zip(self.params, eps):
                p.sub_(e)
        if keep2.any():
            self.opt.step()
            v = float(loss2)
            self.ema = v if self.ema is None else 0.9 * self.ema + 0.1 * v
            if self.ema < self.reset_thr:
                self.reset_to_source()
                self.ema = None
        self.n_upd += 1
        return {n: p for n, p in zip(LN, self.params)}


# ------------------------------------------------------------- output only
class Lame(NoAdapt):
    """LAME on a sliding window of the last `win` steps: kNN affinity between GRU
    memory states, Laplacian-regularised assignment, output for the newest step."""
    name = "lame"

    def __init__(self, win=16, k=5, iters=10):
        self.win, self.k, self.iters = win, k, iters

    def new_video(self):
        self.P = []

    def correct(self, t, prob, hs):
        self.P.append(prob)
        self.P = self.P[-self.win:]
        n = len(self.P)
        if n <= self.k:
            return prob
        P = torch.stack(self.P)
        f = F.normalize(hs[-n:], dim=-1)
        sim = f @ f.T
        sim.fill_diagonal_(-1)
        W = torch.zeros_like(sim).scatter_(1, sim.topk(self.k, dim=1).indices, 1.0)
        W = (W + W.T) / 2
        logP = torch.log(P + 1e-8)
        Z = P
        for _ in range(self.iters):
            Z = (logP + W @ Z).softmax(-1)
        return Z[-1]


# ----------------------------------------------------------------- fisher
def compute_fisher(head, S, buf=16):
    """Diagonal Fisher of the LayerNorm parameters on held-out clean validation video:
    squared gradient of cross-entropy with the head's own pseudo-labels, per 16-step
    window run from the live memory (same shape as an adaptation update), averaged."""
    import copy
    net = copy.deepcopy(head)
    net.gru.flatten_parameters()
    named = dict(net.named_parameters())
    for p in net.parameters():
        p.requires_grad_(False)
    params = [named[n] for n in LN]
    for p in params:
        p.requires_grad_(True)
    fis = [torch.zeros_like(p) for p in params]
    n = 0
    xs = load_feats(MAIN, "clean", S["held_vids"])
    for v, x_np in xs.items():
        x = (torch.tensor(x_np, device=DEV).float() - S["mu"]) / S["sd"]
        net.eval()
        with torch.no_grad():
            z, _ = net.gru(net.proj(x[None]))                  # memory after each step
        net.train(); net.proj[3].eval()
        for s in range(buf, len(x) - buf + 1, buf):
            logits = net(x[s:s + buf][None], z[0, s - 1].view(1, 1, -1))[0][0]
            loss = F.cross_entropy(logits, logits.argmax(-1).detach())
            net.zero_grad()
            for p in params:
                p.grad = None
            loss.backward()
            for f, p in zip(fis, params):
                f += p.grad.detach() ** 2
            n += 1
    return [f / max(n, 1) for f in fis]


# -------------------------------------------------------------------- main
DEFAULT_LR = {"tent": 1e-3, "eata": 1e-3, "sar": 1e-3, "rdumb": 1e-3}


def make(method, lr, fisher):
    if method == "none":
        return NoAdapt()
    if method == "lame":
        return Lame()
    if method == "tent":
        return Tent(lr)
    if method == "eata":
        return Eata(lr, fisher=fisher)
    if method == "sar":
        return Sar(lr)
    if method == "rdumb":
        return RDumb(lr)
    raise ValueError(method)


def diagnostics(probs, ys, ms, cmask, vids):
    """Background share of predictions vs ground truth, overall and per quarter of the
    stream (videos concatenated in order), plus mAP on clean / corrupted steps."""
    pred_bg = np.concatenate([probs[v].argmax(1)[ms[v]] == 0 for v in vids])
    gt_bg = np.concatenate([ys[v][ms[v], 0] > 0 for v in vids])
    q = np.array_split(np.arange(len(pred_bg)), 4)
    out = {"pred_bg_pct": 100 * float(pred_bg.mean()), "gt_bg_pct": 100 * float(gt_bg.mean()),
           "pred_bg_pct_quarters": [100 * float(pred_bg[i].mean()) for i in q],
           "mean_max_prob": float(np.mean(np.concatenate([probs[v].max(1)[ms[v]] for v in vids])))}
    for part, sel in (("corrupted", True), ("clean", False)):
        mm = {v: ms[v] & (cmask[v] == sel) for v in vids}
        if sum(m.sum() for m in mm.values()) > 0:
            out[f"mAP_{part}_steps"] = map_score(probs, ys, mm, vids)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", default=["none", "tent", "eata", "sar", "rdumb", "lame"])
    ap.add_argument("--conds", nargs="+", default=CONDITIONS)
    ap.add_argument("--modes", nargs="+", default=["persistent"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--lr", type=float, default=None, help="override every gradient method's lr")
    ap.add_argument("--runs", default=os.path.join(ROOT, "runs/tta_head"))
    args = ap.parse_args()
    out_dir = os.path.join(RESULTS, "tta_head")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(args.runs, exist_ok=True)
    S = setup()
    vids = S["test_vids"]
    for seed in args.seeds:
        head0 = load_head(MAIN, seed)
        fisher = None
        for mode in args.modes:
            for cond in args.conds:
                if mode != "persistent" and cond == "clean":
                    continue
                data = None
                for method in args.methods:
                    lr = args.lr if args.lr is not None else DEFAULT_LR.get(method, 0.0)
                    tag = f"{method}_lr{lr:g}_{mode}_{cond}_s{seed}"
                    path = os.path.join(out_dir, tag + ".json")
                    if os.path.exists(path):
                        continue
                    if data is None:
                        data = build_videos(S, cond, mode, with_g=False)
                    videos, ys, ms, cmask = data
                    if method == "eata" and fisher is None:
                        fisher = compute_fisher(head0, S)
                    head = load_head(MAIN, seed)
                    t0 = time.time()
                    probs, stats = run(head, make(method, lr, fisher), videos, S["mu"], S["sd"])
                    res = {"method": method, "lr": lr, "mode": mode, "cond": cond, "seed": seed,
                           "mAP": map_score(probs, ys, ms, vids), "sec": time.time() - t0,
                           **stats, **diagnostics(probs, ys, ms, cmask, vids)}
                    with open(path, "w") as f:
                        json.dump(res, f, indent=2)
                    np.savez_compressed(os.path.join(args.runs, tag + ".npz"),
                                        **{v: probs[v].astype(np.float16) for v in vids})
                    print(f"{tag:<45} mAP {res['mAP']:5.1f}  bg pred {res['pred_bg_pct']:4.1f}% "
                          f"(gt {res['gt_bg_pct']:4.1f}%)  upd {res['updates']} "
                          f"{res['update_ms_mean']:.1f}ms  late {res['late_updates_pct']:.1f}%  "
                          f"({res['sec']:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
