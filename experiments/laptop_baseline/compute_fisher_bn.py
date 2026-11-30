"""Fisher importance of every backbone BatchNorm gamma/beta, for EATA on the backbone.

As in EATA: squared gradient of the cross-entropy between the model's predictions
and its own pseudo-labels (argmax), on a small set of clean in-distribution data,
averaged over batches. Here the in-distribution data are the 20 held-out clean
validation videos (never used to train the head), and a "batch" is a 16-step
window of the stream (the same shape as an adaptation update), passed through the
source backbone and the seed-0 GRU head started from its memory at the window start.

Output: <out>/fisher_bn.pt, a list (one entry per BN layer, in module order) of
(fisher_gamma, fisher_beta) tensors.
Usage: python compute_fisher_bn.py [--windows 400]
"""
import argparse
import os
from paths import ROOT
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import MAIN, RESULTS, load_feats, load_head, setup
from extract_bn_adapt import BUF, FPS, PER_STEP
from extract_features import Backbones, VideoChunks, collate
from extract_resnet_k400 import load_tsn_resnet


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", default=os.path.join(ROOT, "videos/validation"))
    ap.add_argument("--weights", default=os.path.join(ROOT, "weights/tsn_r50_k400.pth"))
    ap.add_argument("--windows", type=int, default=400, help="total 16-step windows")
    ap.add_argument("--out", default=RESULTS)
    args = ap.parse_args()
    dev = torch.device("cuda")
    S = setup()
    held = S["held_vids"]
    mu, sd = S["mu"], S["sd"]

    net = load_tsn_resnet(args.weights).to(dev).eval()          # source BN statistics
    bns = [m for m in net.modules() if isinstance(m, nn.BatchNorm2d)]
    for p in net.parameters():
        p.requires_grad_(False)
    for b in bns:
        b.weight.requires_grad_(True)
        b.bias.requires_grad_(True)
    head = load_head(MAIN, 0)
    for p in head.parameters():
        p.requires_grad_(False)
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)

    # GRU memory along each held-out video, from the stored clean features
    xs = load_feats(MAIN, "clean", held)
    states, windows = {}, {}
    per_vid = max(1, args.windows // len(held))
    rng = np.random.RandomState(0)
    for v, x in xs.items():
        with torch.no_grad():
            z = (torch.tensor(x, device=dev).float()[None] - mu) / sd
            states[v] = head.gru(head.proj(z))[0][0]                # [T, H] state after step t
        starts = np.arange(BUF, len(x) - BUF + 1, BUF)
        windows[v] = set(rng.choice(starts, min(per_vid, len(starts)), replace=False).tolist())
    head.train(); head.proj[3].eval()                               # cuDNN GRU backward

    fis = [(torch.zeros_like(b.weight), torch.zeros_like(b.bias)) for b in bns]
    n, t0 = 0, time.time()
    loader = torch.utils.data.DataLoader(
        VideoChunks([(v, os.path.join(args.videos, v + ".mp4"), False) for v in held],
                    keep=1.0 / FPS), batch_size=1, collate_fn=collate, num_workers=1)
    cur = None
    for vid, frames, _, is_last in loader:
        if vid != cur:
            cur, n_frames, step, keep = vid, 0, 0, {}
            need = {s + i for s in windows[vid] for i in range(BUF)}
        if frames is not None:
            x = torch.from_numpy(frames).to(dev).permute(0, 3, 1, 2).float() / 255
            for k in range(x.shape[0]):
                n_frames += 1
                if n_frames % PER_STEP:
                    continue
                if step in need:
                    f = Backbones.resize_crop(x[k:k + 1], 256)
                    top = (256 - 224) // 2
                    keep[step] = ((f[..., top:top + 224, top:top + 224] - mean) / std).half()
                step += 1
        if not is_last:
            continue
        T = len(states[vid])
        for s in sorted(windows[vid]):
            if s + BUF > T or any(s + i not in keep for i in range(BUF)):
                continue
            frames16 = torch.cat([keep[s + i] for i in range(BUF)])
            with torch.autocast("cuda", dtype=torch.float16):
                f = net(frames16).float()
            logits = head(((f - mu) / sd)[None], states[vid][s - 1].view(1, 1, -1))[0][0]
            loss = F.cross_entropy(logits.float(), logits.argmax(-1).detach())
            for b in bns:
                b.weight.grad = None
                b.bias.grad = None
            loss.backward()
            for (fw, fb), b in zip(fis, bns):
                fw += b.weight.grad.detach() ** 2
                fb += b.bias.grad.detach() ** 2
            n += 1
        print(f"{vid}: {n} windows so far, {time.time() - t0:.0f}s", flush=True)
    fis = [(fw / n, fb / n) for fw, fb in fis]
    path = os.path.join(args.out, "fisher_bn.pt")
    torch.save([(fw.cpu(), fb.cpu()) for fw, fb in fis], path)
    allv = torch.cat([torch.cat([fw, fb]) for fw, fb in fis])
    print(f"saved {path}: {len(fis)} BN layers, {allv.numel()} parameters, {n} windows; "
          f"mean {allv.mean():.2e}, max {allv.max():.2e}")


if __name__ == "__main__":
    main()
