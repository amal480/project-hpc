"""Supervised upper bound: how much of the corruption drop can be recovered at all
if the head is fine-tuned WITH true labels on corrupted video?

Two-fold over the test videos: fine-tune on corrupted half A, evaluate on half B,
then swap; predictions from both folds are pooled into one mAP over all test videos.
  * LN only : update only the head's LayerNorm (the 1,024 parameters the method adapts)
  * full    : update the whole head
The "clean" row fine-tunes on clean test video: the gain there is plain
validation->test domain fit, not corruption recovery.

Gap recovered = (fine-tuned - no adaptation) / (clean no adaptation - no adaptation).

Usage: python upper_bound.py [--seeds 3]
"""
import argparse
import copy
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn

from common import (CONDITIONS, DEV, MAIN, RESULTS, labelled, load_feats, load_head,
                    map_score, predict_batch, setup)

VARIANTS = {"LN only": 5e-3, "full": 1e-4}       # learning rates


def finetune(net, xs, ys, ms, mu, sd, variant, iters, batch=32, clip=128, warm=32, seed=0):
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    net = copy.deepcopy(net)
    params = list(net.proj[1].parameters()) if variant == "LN only" else list(net.parameters())
    for p in net.parameters():
        p.requires_grad_(False)
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.Adam(params, lr=VARIANTS[variant])
    vids = list(xs)
    net.train()
    for _ in range(iters):
        xb, yb, mb = [], [], []
        for v in rng.choice(vids, batch):
            x, y, m = xs[v], ys[v], ms[v]
            if len(x) < clip:
                pad = clip - len(x)
                x = np.pad(x, ((pad, 0), (0, 0))); y = np.pad(y, ((pad, 0), (0, 0)))
                m = np.pad(m, (pad, 0))
            s = rng.randint(0, len(x) - clip + 1)
            xb.append(x[s:s + clip]); yb.append(y[s:s + clip]); mb.append(m[s:s + clip])
        x = (torch.tensor(np.stack(xb), device=DEV) - mu) / sd
        y = torch.tensor(np.stack(yb), device=DEV)
        m = torch.tensor(np.stack(mb), device=DEV)
        m[:, :warm] = False
        logits, _ = net(x)
        target = y / y.sum(-1, keepdim=True).clamp(min=1)
        loss = -(target * logits.log_softmax(-1)).sum(-1)
        loss = (loss * m).sum() / m.sum().clamp(min=1)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
    return net.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MAIN)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--iters", type=int, default=600)
    args = ap.parse_args()
    S = setup(args.model)
    vids = S["test_vids"]
    perm = np.random.RandomState(1).permutation(len(vids))
    half = len(vids) // 2
    folds = [[vids[i] for i in perm[:half]], [vids[i] for i in perm[half:]]]

    data = {}
    for cond in CONDITIONS:
        xs = load_feats(args.model, cond, vids)
        ys, ms = labelled(xs, S["test_segs"], len(S["classes"]))
        data[cond] = (xs, ys, ms)

    res = {c: {"none": [], **{v: [] for v in VARIANTS}} for c in CONDITIONS}
    for seed in range(args.seeds):
        head = load_head(args.model, seed)
        for cond in CONDITIONS:
            xs, ys, ms = data[cond]
            t0 = time.time()
            p0 = {v: predict_batch(head, xs[v], S["mu"], S["sd"]) for v in vids}
            res[cond]["none"].append(map_score(p0, ys, ms))
            for variant in VARIANTS:
                probs = {}
                for k in (0, 1):
                    tr, ev = folds[k], folds[1 - k]
                    net = finetune(head, {v: xs[v] for v in tr}, ys, ms, S["mu"], S["sd"],
                                   variant, args.iters, seed=seed)
                    probs.update({v: predict_batch(net, xs[v], S["mu"], S["sd"]) for v in ev})
                res[cond][variant].append(map_score(probs, ys, ms))
            print(f"seed {seed} {cond:<13} none {res[cond]['none'][-1]:5.1f}  "
                  + "  ".join(f"{v} {res[cond][v][-1]:5.1f}" for v in VARIANTS)
                  + f"  ({time.time() - t0:.0f}s)", flush=True)

    clean0 = float(np.mean(res["clean"]["none"]))
    summary = {}
    print(f"\nSupervised upper bound, {args.model}, mean of {args.seeds} seeds")
    print(f"{'condition':<14}{'no adapt':>9}" + "".join(f"{v:>10}" for v in VARIANTS)
          + "".join(f"{'gap rec. ' + v:>18}" for v in VARIANTS))
    for cond in CONDITIONS:
        m0 = float(np.mean(res[cond]["none"]))
        row = {"none": m0, "none_std": float(np.std(res[cond]["none"]))}
        line = f"{cond:<14}{m0:>9.1f}"
        rec = ""
        for v in VARIANTS:
            mv = float(np.mean(res[cond][v]))
            row[v], row[v + "_std"] = mv, float(np.std(res[cond][v]))
            line += f"{mv:>10.1f}"
            if cond != "clean":
                r = 100 * (mv - m0) / max(clean0 - m0, 1e-6)
                row["gap_recovered_pct_" + v] = r
                rec += f"{r:>17.0f}%"
            else:
                rec += f"{'-':>18}"
        summary[cond] = row
        print(line + rec)
    with open(os.path.join(RESULTS, f"upper_bound_{args.model}.json"), "w") as f:
        json.dump({"seeds": args.seeds, "iters": args.iters, "lr": VARIANTS,
                   "per_seed": res, "summary": summary}, f, indent=2)


if __name__ == "__main__":
    main()
