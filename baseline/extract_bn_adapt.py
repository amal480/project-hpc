"""Tier B: test-time adaptation inside the backbone.

Re-runs the Kinetics TSN ResNet-50 on the test videos (24 fps grid, last frame of
each 0.25 s step), with the BatchNorm layers adapting to the incoming test frames,
and saves the per-step features (or, with --heads, only the head probabilities).

Variants (all state reset to the source model at the start of each video):
  ema0.1     BN statistics: running estimate, momentum 0.1 (about 10 steps = 2.5 s)
  ema0.01    BN statistics: running estimate, momentum 0.01 (about 100 steps = 25 s;
             DUA-style, without DUA's augmentations)
  prior16    BN statistics: current frame mixed with the source statistics, prior
             strength N = 16 (Schneider et al., NeurIPS 2020, batch size 1)
  tent       TENT as in its paper: BN statistics from the test stream (ema0.01) and
             the BN affine parameters (gamma, beta) of the whole backbone updated by
             entropy minimisation (Wang et al., ICLR 2021)
  eata       EATA as in its paper: same, with reliable (entropy < 0.4 ln C) and
             non-redundant step selection, entropy weighting and the Fisher
             anti-forgetting penalty on gamma/beta (Niu et al., ICML 2022; EATA-C base)
Gradient variants: one update every 4 steps on the last 16 frames of the stream
(the streaming "batch"), loss through the frozen GRU head (seed 0) run from its
live memory, SGD with momentum 0.9, lr 2.5e-4 (the papers' ResNet-50 value).
All updates use only the current and past frames (causal).

Streams per test video: clean and the 5 corruptions (persistent) by default; with
--streams all also switch_<corruption> (clean until the middle step, corrupted after;
the middle is int(0.5 * T), as in stream.make_stream).
Default variants: ema0.01, prior16, tent, eata (ema0.1 available). Every stream adapts independently: each
(variant, stream) row has its own BN statistics and its own gamma/beta.

Output: <out>/<variant>/<stream>/<video>.npy (float16 [T, 2048]) unless --no-feats;
with --heads, <out>/probs/<video>.npz with "<variant>|<stream>|s<seed>" arrays.
Usage: python extract_bn_adapt.py [--limit 2]
"""
import argparse
import json
import math
import os
from paths import ROOT
import time
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from extract_features import (CONDITIONS, DEFOCUS_RADIUS, MOTION_LEN, Backbones, VideoChunks,
                              collate, corrupt_all, disk_kernel)
from extract_resnet_k400 import load_tsn_resnet

FPS, PER_STEP = 24, 6
CORR = CONDITIONS[1:]
STREAMS = ["clean"] + CORR + [f"switch_{c}" for c in CORR]
# name: (BN-statistics momentum or prior weight, keep running state, gradient method)
VARIANTS = {"ema0.1": (0.1, True, None), "ema0.01": (0.01, True, None),
            "prior16": (1 / 17, False, None),
            "tent": (0.01, True, "tent"), "eata": (0.01, True, "eata")}
EVERY, BUF, LR, MOMENTUM = 4, 16, 2.5e-4, 0.9
N_CLS = 21
E0 = 0.4 * math.log(N_CLS)
EATA_EPS, EATA_LAMBDA = 0.5, 2000.0


class StreamBN(nn.Module):
    """BatchNorm where every row of the batch is an independent stream with its own
    statistics (estimated from that stream's frames) and its own affine parameters.

    ctx_rows: which state row each batch element belongs to (default: row i = element i)
    ctx_update: update the running statistics from this batch (prediction pass) or
                use them as they are (gradient pass on buffered frames)."""

    def __init__(self, bn, m, persist):
        super().__init__()
        self.eps = bn.eps
        self.register_buffer("w_s", bn.weight.detach().float().clone())
        self.register_buffer("b_s", bn.bias.detach().float().clone())
        self.register_buffer("mu_s", bn.running_mean.detach().float().clone())
        self.register_buffer("var_s", bn.running_var.detach().float().clone())
        self.m = m.view(-1, 1).float()           # [B, 1] momentum / prior weight
        self.persist = persist.view(-1, 1)       # [B, 1] keep a running state?
        self.ctx_rows, self.ctx_update = None, True
        self.reset()

    def reset(self):
        B = self.m.shape[0]
        self.mu_r = self.mu_s.expand(B, -1).clone()
        self.var_r = self.var_s.expand(B, -1).clone()
        self.w = self.w_s.expand(B, -1).clone().requires_grad_(True)
        self.b = self.b_s.expand(B, -1).clone().requires_grad_(True)
        self.vw = torch.zeros_like(self.w)       # SGD momentum buffers
        self.vb = torch.zeros_like(self.b)

    def forward(self, x):
        if self.ctx_update:
            var_f, mu_f = torch.var_mean(x.detach().float(), dim=(2, 3), unbiased=False)
            m = self.m
            mu = (1 - m) * self.mu_r + m * mu_f
            var = (1 - m) * self.var_r + m * var_f + m * (1 - m) * (mu_f - self.mu_r) ** 2
            self.mu_r = torch.where(self.persist, mu, self.mu_r)
            self.var_r = torch.where(self.persist, var, self.var_r)
            w, b = self.w, self.b
        else:
            r = self.ctx_rows
            mu, var, w, b = self.mu_r[r], self.var_r[r], self.w[r], self.b[r]
        scale = w / torch.sqrt(var + self.eps)                     # [N, C]
        shift = b - mu * scale
        return x * scale[..., None, None].to(x.dtype) + shift[..., None, None].to(x.dtype)


def wrap_bn(module, m, persist):
    for name, child in module.named_children():
        if isinstance(child, nn.BatchNorm2d):
            setattr(module, name, StreamBN(child, m, persist))
        else:
            wrap_bn(child, m, persist)


class AdaptiveTSN:
    def __init__(self, weights, device, variants):
        self.variants = variants
        self.net = load_tsn_resnet(weights).eval().to(device)
        for p in self.net.parameters():
            p.requires_grad_(False)
        ms, ps = [], []
        for v, (m, p, _) in variants.items():
            ms += [m] * len(STREAMS)
            ps += [p] * len(STREAMS)
        self.B = len(ms)
        wrap_bn(self.net, torch.tensor(ms, device=device), torch.tensor(ps, device=device))
        self.bns = [mod for mod in self.net.modules() if isinstance(mod, StreamBN)]
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    def reset(self):
        for b in self.bns:
            b.reset()

    def set_ctx(self, rows=None, update=True):
        for b in self.bns:
            b.ctx_rows, b.ctx_update = rows, update

    def preprocess(self, frames):                # [S, 3, H, W] in [0, 1] -> [S, 3, 224, 224]
        x = Backbones.resize_crop(frames.float(), 256)
        top = (256 - 224) // 2
        return ((x[..., top:top + 224, top:top + 224] - self.mean) / self.std).half()

    def features(self, x):
        n = self.net
        with torch.autocast("cuda", dtype=torch.float16):
            x = n.maxpool(n.relu(n.bn1(n.conv1(x))))
            x = n.layer4(n.layer3(n.layer2(n.layer1(x))))
            return x.mean(dim=(2, 3)).float()

    @torch.no_grad()
    def __call__(self, x):                       # preprocessed [S, ...] -> [V * S, 2048]
        self.set_ctx(None, True)
        return self.features(x.repeat(len(self.variants), 1, 1, 1))


def load_fisher(path, bns, device):
    """Diagonal Fisher of every BN gamma/beta (made by compute_fisher_bn.py), in module order."""
    f = torch.load(path, map_location=device)
    assert len(f) == len(bns), (len(f), len(bns))
    return [(fw.float().to(device), fb.float().to(device)) for fw, fb in f]


class GradAdapter:
    """TENT / EATA on the backbone BN gamma/beta of the rows of one variant."""

    def __init__(self, model, head, mu, sd, method, rows, fisher, chunk):
        self.model, self.head, self.mu, self.sd = model, head, mu, sd
        self.method, self.rows, self.fisher, self.chunk = method, rows, fisher, chunk
        self.reset()

    def reset(self):
        self.mprob = [None] * len(self.rows)
        self.n_upd = 0
        self.n_sel = 0

    def loss_rows(self, logits, idx):
        """Sum over rows of each row's loss (so each row gets its own gradient)."""
        H = -(logits.softmax(-1) * logits.log_softmax(-1)).sum(-1)            # [R, L]
        if self.method == "tent":
            return H.mean(1).sum()
        total = logits.new_zeros(())
        p = logits.softmax(-1).detach()
        for j, i in enumerate(idx):
            keep = H[j] < E0
            if self.mprob[i] is not None:
                keep &= F.cosine_similarity(p[j], self.mprob[i][None], dim=-1).abs() < EATA_EPS
            if keep.any():
                mp = p[j][keep].mean(0)
                self.mprob[i] = mp if self.mprob[i] is None else 0.9 * self.mprob[i] + 0.1 * mp
                Hs = H[j][keep]
                total = total + (Hs * torch.exp(-(Hs.detach() - E0))).mean()
                self.n_sel += int(keep.sum())
        return total

    def update(self, buf, hist):
        """buf: deque of the last BUF preprocessed frames, each [S, 3, 224, 224];
        hist: deque of GRU states, hist[0] = state just before the buffer, each [B, H]."""
        S = buf[0].shape[0]
        frames = torch.stack(list(buf), 1)                                   # [S, L, ...]
        h0_all = hist[0]
        for c0 in range(0, S, self.chunk):
            idx = list(range(c0, min(S, c0 + self.chunk)))
            rows = self.rows[idx]
            x = frames[idx].flatten(0, 1)                                    # [R*L, ...]
            self.model.set_ctx(rows.repeat_interleave(BUF), False)
            f = self.model.features(x).view(len(idx), BUF, -1)
            z = (f - self.mu) / self.sd
            logits, _ = self.head(z, h0_all[rows][None].contiguous())
            loss = self.loss_rows(logits.float(), idx)
            if self.method == "eata":
                for bn, (fw, fb) in zip(self.model.bns, self.fisher):
                    loss = loss + EATA_LAMBDA * (
                        (fw * (bn.w[rows] - bn.w_s) ** 2).sum()
                        + (fb * (bn.b[rows] - bn.b_s) ** 2).sum())
            if loss.requires_grad:
                loss.backward()
        self.model.set_ctx(None, True)
        with torch.no_grad():                    # SGD with momentum, only this variant's rows
            for bn in self.model.bns:
                for p, v in ((bn.w, bn.vw), (bn.b, bn.vb)):
                    if p.grad is not None:
                        g = p.grad[self.rows]
                        v[self.rows] = MOMENTUM * v[self.rows] + g
                        p[self.rows] -= LR * v[self.rows]
                        p.grad = None
        self.n_upd += 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", default=os.path.join(ROOT, "videos/test"), help="folder of test .mp4 files")
    ap.add_argument("--lengths", default=None,
                    help="json {video: steps}; default: read from the stored clean features")
    ap.add_argument("--feat", default=os.path.join(ROOT, "features"))
    ap.add_argument("--out", default=os.path.join(ROOT, "features/bn"))
    ap.add_argument("--weights", default=os.path.join(ROOT, "weights/tsn_r50_k400.pth"))
    ap.add_argument("--heads", default=None,
                    help="folder with head_*_s{0,1,2}.pt, norm_*.npz and fisher_bn.pt: also "
                         "save head probabilities to <out>/probs/<video>.npz")
    ap.add_argument("--variants", nargs="+", default=["ema0.01", "prior16", "tent", "eata"],
                    help=f"any of {list(VARIANTS)}")
    ap.add_argument("--streams", default="persistent", choices=["persistent", "all"],
                    help="persistent: clean + 5 corruptions; all: also the 5 switch streams")
    ap.add_argument("--chunk", type=int, default=4,
                    help="streams per backward pass in gradient updates (memory vs speed)")
    ap.add_argument("--no-feats", action="store_true", help="do not save features (Kaggle)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shard", default="0/1", help="i/n: process every n-th video from i (one per GPU)")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--source-check", action="store_true",
                    help="momentum 0 (source statistics): must reproduce the stored features")
    args = ap.parse_args()
    global STREAMS
    STREAMS = ["clean"] + CORR + ([f"switch_{c}" for c in CORR] if args.streams == "all" else [])
    variants = {"source": (0.0, True, None)} if args.source_check else \
        {k: VARIANTS[k] for k in args.variants}
    grad_methods = [k for k, v in variants.items() if v[2]]
    dev = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(dev)
    torch.manual_seed(0)
    model = AdaptiveTSN(args.weights, dev, variants)
    S = len(STREAMS)
    kernels = {"motion": torch.full((1, MOTION_LEN), 1.0 / MOTION_LEN, device=dev),
               "defocus": disk_kernel(DEFOCUS_RADIUS, dev)}

    heads, adapters = None, []
    if args.heads or grad_methods:
        assert args.heads, "gradient variants need --heads (head, normalisation, fisher_bn.pt)"
        from train_eval import GRUHead
        hp = sorted(f for f in os.listdir(args.heads) if f.startswith("head_") and "_s" in f)
        heads = []
        for f in hp:
            h = GRUHead(2048, N_CLS).to(dev)
            h.load_state_dict(torch.load(os.path.join(args.heads, f), map_location=dev))
            for p in h.parameters():
                p.requires_grad_(False)
            heads.append(h.eval())
        z = np.load(next(os.path.join(args.heads, f) for f in os.listdir(args.heads)
                         if f.startswith("norm_")))
        mu = torch.tensor(z["mu"], device=dev)
        sd = torch.tensor(np.sqrt(z["var"]), device=dev)
        os.makedirs(os.path.join(args.out, "probs"), exist_ok=True)
        print(f"{len(heads)} heads: {hp}", flush=True)
        if grad_methods:
            ad_head = GRUHead(2048, N_CLS).to(dev)               # seed-0 head, train mode for
            ad_head.load_state_dict(heads[0].state_dict())      # cuDNN GRU backward,
            for p in ad_head.parameters():                      # dropout off, frozen
                p.requires_grad_(False)
            ad_head.train(); ad_head.proj[3].eval()
            fisher = load_fisher(os.path.join(args.heads, "fisher_bn.pt"), model.bns, dev) \
                if "eata" in grad_methods else None
            names = list(variants)
            for gm in grad_methods:
                k = names.index(gm)
                rows = torch.arange(k * S, (k + 1) * S, device=dev)
                adapters.append(GradAdapter(model, ad_head, mu, sd, variants[gm][2], rows,
                                            fisher, args.chunk))
            print(f"gradient variants: {grad_methods} (update every {EVERY} steps on {BUF} frames, "
                  f"lr {LR})", flush=True)

    def out_path(var, stream, vid):
        return os.path.join(args.out, var, stream, vid + ".npy")

    def finished(v):
        if heads is not None and not os.path.exists(os.path.join(args.out, "probs", v + ".npz")):
            return False
        return args.no_feats or all(os.path.exists(out_path(a, s, v))
                                    for a in variants for s in STREAMS)

    if args.lengths:
        with open(args.lengths) as f:
            T_ref = json.load(f)
    else:
        ref = os.path.join(args.feat, "resnet50_k400_24fps_last", "clean")
        T_ref = {f[:-4]: len(np.load(os.path.join(ref, f), mmap_mode="r"))
                 for f in os.listdir(ref) if f.startswith("video_test_")}
    vids = sorted(f[:-4] for f in os.listdir(args.videos) if f.endswith(".mp4"))
    vids = [v for v in vids if v in T_ref]
    if args.limit:
        vids = vids[:args.limit]
    si, sn = map(int, args.shard.split("/"))
    vids = vids[si::sn]
    todo = [v for v in vids if not finished(v)]
    if not args.no_feats:
        for a in variants:
            for s in STREAMS:
                os.makedirs(os.path.join(args.out, a, s), exist_ok=True)
    print(f"{len(todo)} test videos, {S} streams x {len(variants)} variants {list(variants)}",
          flush=True)

    # one decode worker: videos arrive in order and chunks are processed as they come,
    # so the adaptation state (reset at each new video) follows the stream exactly
    loader = torch.utils.data.DataLoader(
        VideoChunks([(v, os.path.join(args.videos, v + ".mp4"), True) for v in todo],
                    keep=1.0 / FPS),
        batch_size=1, collate_fn=collate, num_workers=1, prefetch_factor=4)
    done, t0, cur = 0, time.time(), None
    for vid, frames, jpegs, is_last in loader:
        if vid != cur:
            cur, n_frames, step, feats = vid, 0, 0, []
            mid = int(T_ref[vid] * 0.5)
            model.reset()
            for a in adapters:
                a.reset()
            buf = deque(maxlen=BUF)
            hist = deque(maxlen=BUF + 1)                     # GRU states after each step
            h_live = None
        if frames is not None:
            x = torch.from_numpy(frames).to(dev).permute(0, 3, 1, 2).float() / 255
            jp = torch.from_numpy(jpegs).to(dev).permute(0, 3, 1, 2).float() / 255
            ver = corrupt_all(x, jp, kernels)
            for n in range(x.shape[0]):
                n_frames += 1
                if n_frames % PER_STEP:
                    continue                    # only the last frame of each step is used
                fr = {c: ver[c][n] for c in CONDITIONS}
                batch = [fr[s] if not s.startswith("switch_") else
                         (fr["clean"] if step < mid else fr[s[len("switch_"):]]) for s in STREAMS]
                xp = model.preprocess(torch.stack(batch))
                f = model(xp)                                   # [V*S, 2048]
                feats.append(f.half().cpu())
                if adapters:
                    if not hist:
                        hist.append(torch.zeros(model.B, 1024, device=dev))
                    with torch.no_grad():
                        _, h_live = heads[0](((f - mu) / sd)[:, None], h_live)
                    hist.append(h_live[0])
                    buf.append(xp)
                    if len(buf) == BUF and (step + 1) % EVERY == 0:
                        for a in adapters:
                            a.update(buf, hist)
                step += 1
        if not is_last:
            continue
        F_ = torch.stack(feats, 1) if feats else torch.zeros(model.B, 0, 2048, dtype=torch.float16)
        if not args.no_feats:
            for i, a in enumerate(variants):
                for j, s in enumerate(STREAMS):
                    np.save(out_path(a, s, vid), F_[i * S + j].numpy())
        if heads is not None and F_.shape[1] > 0:
            probs = {}
            with torch.no_grad():
                for i, a in enumerate(variants):
                    for j, s in enumerate(STREAMS):
                        xn = (F_[i * S + j].to(dev).float()[None] - mu) / sd
                        for k, h in enumerate(heads):
                            probs[f"{a}|{s}|s{k}"] = \
                                h(xn)[0][0].softmax(-1).half().cpu().numpy()
            np.savez_compressed(os.path.join(args.out, "probs", vid + ".npz"), **probs)
        done += 1
        el = time.time() - t0
        upd = "".join(f"  {a.method} upd {a.n_upd}" + (f" sel {a.n_sel}" if a.method == "eata" else "")
                      for a in adapters)
        print(f"[{done}/{len(todo)}] {vid} {step} steps (ref {T_ref[vid]})  {el / 60:.1f} min, "
              f"~{el / done * (len(todo) - done) / 60:.0f} min left{upd}", flush=True)
    print("all done", flush=True)


if __name__ == "__main__":
    main()
