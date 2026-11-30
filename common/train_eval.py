"""Train a GRU streaming head on clean THUMOS'14 validation features and
evaluate per-step mAP on clean and corrupted test features.

Protocol (standard for THUMOS'14 online action detection):
  * train on the 200 validation videos (20 held out to pick the best epoch),
  * test on the test videos,
  * one label per 0.25 s step, taken at the step centre,
  * steps inside "Ambiguous" segments are ignored,
  * mAP = mean over the 20 action classes of per-step average precision.

Also reports the shift score d_t from the method (running test mean vs
source statistics), to check whether it separates clean from corrupted video.

Usage: python train_eval.py --model resnet50   (or x3d_s)
"""
import argparse
import glob
import json
import os
from paths import ROOT
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score

STEP = 0.25
CONDITIONS = ["clean", "noise", "motion_blur", "defocus_blur", "low_light", "jpeg"]


# ------------------------------------------------------------------ labels
def load_classes(data):
    names = []
    with open(os.path.join(data, "annotations", "Class_Index_Detection.txt")) as f:
        for line in f:
            if line.strip():
                names.append(line.split()[1])
    return names


def load_segments(ann_dir, suffix, classes):
    """Returns {video: [(class_index or -1 for Ambiguous, start, end), ...]}."""
    segs = {}
    for path in glob.glob(os.path.join(ann_dir, f"*_{suffix}.txt")):
        name = os.path.basename(path)[: -len(f"_{suffix}.txt")]
        cls = -1 if name == "Ambiguous" else classes.index(name)
        with open(path) as f:
            for line in f:
                p = line.split()
                if len(p) >= 3:
                    segs.setdefault(p[0], []).append((cls, float(p[1]), float(p[2])))
    return segs


def step_labels(n_steps, segs, n_cls):
    """Multi-hot targets [n, n_cls+1] (column 0 = background) and a valid mask."""
    y = np.zeros((n_steps, n_cls + 1), np.float32)
    valid = np.ones(n_steps, bool)
    t = (np.arange(n_steps) + 0.5) * STEP
    for cls, s, e in segs:
        inside = (t >= s) & (t <= e)
        if cls < 0:
            valid &= ~inside
        else:
            y[inside, cls + 1] = 1
    y[y[:, 1:].sum(1) == 0, 0] = 1
    return y, valid


# ------------------------------------------------------------------- model
class GRUHead(nn.Module):
    """Small streaming head: projection + LayerNorm, GRU memory, classifier."""

    def __init__(self, d_in, n_out, d_proj=512, d_hid=1024, drop=0.2):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(d_in, d_proj), nn.LayerNorm(d_proj),
                                  nn.ReLU(), nn.Dropout(drop))
        self.gru = nn.GRU(d_proj, d_hid, batch_first=True)
        self.cls = nn.Linear(d_hid, n_out)

    def forward(self, x, h=None):
        z, h = self.gru(self.proj(x), h)
        return self.cls(z), h


# -------------------------------------------------------------------- data
def load_split(feat_dir, model, cond, videos):
    return {v: np.load(os.path.join(feat_dir, model, cond, v + ".npy")).astype(np.float32)
            for v in videos}


def train_head(train_x, train_y, train_m, held, args, mu, sd, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = "cuda"
    n_out = next(iter(train_y.values())).shape[1]
    net = GRUHead(next(iter(train_x.values())).shape[1], n_out).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr, weight_decay=1e-4)
    vids = list(train_x)
    L, warm = args.clip, args.warm
    best, best_state = -1.0, None
    for ep in range(args.epochs):
        net.train()
        for _ in range(args.iters):
            xb, yb, mb = [], [], []
            for v in np.random.choice(vids, args.batch):
                x, y, m = train_x[v], train_y[v], train_m[v]
                if len(x) < L:
                    pad = L - len(x)
                    x = np.pad(x, ((pad, 0), (0, 0)))
                    y = np.pad(y, ((pad, 0), (0, 0)))
                    m = np.pad(m, (pad, 0))
                s = np.random.randint(0, len(x) - L + 1)
                xb.append(x[s:s + L]); yb.append(y[s:s + L]); mb.append(m[s:s + L])
            x = (torch.tensor(np.stack(xb), device=dev) - mu) / sd
            y = torch.tensor(np.stack(yb), device=dev)
            m = torch.tensor(np.stack(mb), device=dev)
            m[:, :warm] = False                      # loss only on warmed-up memory
            logits, _ = net(x)
            target = y / y.sum(-1, keepdim=True).clamp(min=1)   # padded steps have no label
            loss = -(target * logits.log_softmax(-1)).sum(-1)
            loss = (loss * m).sum() / m.sum().clamp(min=1)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        score = evaluate(net, *held, mu, sd)["mAP"]
        if score > best:
            best, best_state = score, {k: v.detach().clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    return net, best


@torch.no_grad()
def predict(net, x, mu, sd):
    net.eval()
    xt = (torch.tensor(x, device="cuda")[None] - mu) / sd
    return net(xt)[0][0].softmax(-1).cpu().numpy()


def evaluate(net, xs, ys, ms, mu, sd):
    probs, labels = [], []
    for v in xs:
        p = predict(net, xs[v], mu, sd)
        probs.append(p[ms[v]]); labels.append(ys[v][ms[v]])
    p, y = np.concatenate(probs), np.concatenate(labels)
    aps = [average_precision_score(y[:, c], p[:, c]) for c in range(1, y.shape[1])
           if y[:, c].sum() > 0]
    return {"mAP": float(np.mean(aps)) * 100, "steps": int(len(p))}


# ------------------------------------------------------------ shift score
def shift_scores(xs, mu_s, var_s, m=0.02):
    """d_t = mean_j (mu_hat_tj - mu_sj)^2 / var_sj, with an EMA test mean."""
    out = []
    for x in xs.values():
        mu_hat = mu_s.copy()
        for f in x:
            mu_hat = (1 - m) * mu_hat + m * f
            out.append(float(np.mean((mu_hat - mu_s) ** 2 / var_s)))
    return np.array(out)


# -------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True,
                    choices=["resnet50", "x3d_s", "resnet50_k400_mid", "resnet50_k400_last",
                             "resnet50_k400_24fps_centre", "resnet50_k400_24fps_last"])
    ap.add_argument("--data", default=ROOT)
    ap.add_argument("--feat", default=os.path.join(ROOT, "features"))
    ap.add_argument("--out", default="results")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--clip", type=int, default=128)
    ap.add_argument("--warm", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    classes = load_classes(args.data)
    val_segs = load_segments(os.path.join(args.data, "annotations", "validation", "annotation"),
                             "val", classes)
    test_segs = load_segments(os.path.join(args.data, "annotations", "test",
                                           "TH14_Temporal_Annotations_Test", "annotations",
                                           "annotation"), "test", classes)
    fdir = os.path.join(args.feat, args.model)
    val_vids = sorted(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(fdir, "clean", "video_validation_*.npy")))
    test_vids = sorted(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(fdir, "clean", "video_test_*.npy")))
    rng = np.random.RandomState(0)
    n_held = min(20, max(1, len(val_vids) // 10))
    held_vids = sorted(rng.choice(val_vids, n_held, replace=False))
    train_vids = [v for v in val_vids if v not in held_vids]
    print(f"{args.model}: train {len(train_vids)}, held-out {len(held_vids)}, test {len(test_vids)} videos")

    def labelled(xs, segs):
        ys, ms = {}, {}
        for v, x in xs.items():
            ys[v], ms[v] = step_labels(len(x), segs.get(v, []), len(classes))
        return ys, ms

    tr_x = load_split(args.feat, args.model, "clean", train_vids)
    tr_y, tr_m = labelled(tr_x, val_segs)
    he_x = load_split(args.feat, args.model, "clean", held_vids)
    he_y, he_m = labelled(he_x, val_segs)

    allf = np.concatenate(list(tr_x.values()))
    mu_np, var_np = allf.mean(0), allf.var(0) + 1e-6
    mu = torch.tensor(mu_np, device="cuda")
    sd = torch.tensor(np.sqrt(var_np), device="cuda")

    results = {"model": args.model, "test_videos": len(test_vids), "seeds": args.seeds,
               "conditions": {}}
    test = {}
    for cond in CONDITIONS:
        x = load_split(args.feat, args.model, cond, test_vids)
        y, m = labelled(x, test_segs)
        test[cond] = (x, y, m)

    per_seed = {c: [] for c in CONDITIONS}
    for seed in range(args.seeds):
        t0 = time.time()
        net, held_map = train_head(tr_x, tr_y, tr_m, (he_x, he_y, he_m), args, mu, sd, seed)
        for cond in CONDITIONS:
            per_seed[cond].append(evaluate(net, *test[cond], mu, sd)["mAP"])
        print(f"seed {seed}: held-out mAP {held_map:.1f}; "
              + ", ".join(f"{c} {per_seed[c][-1]:.1f}" for c in CONDITIONS)
              + f"  ({time.time() - t0:.0f}s)", flush=True)
        torch.save(net.state_dict(), os.path.join(args.out, f"head_{args.model}_s{seed}.pt"))
        if seed == 0:
            torch.save(net.state_dict(), os.path.join(args.out, f"head_{args.model}.pt"))

    # shift score: threshold = 99th percentile on held-out clean validation video
    d_in = shift_scores(he_x, mu_np, var_np)
    thr = float(np.percentile(d_in, 99))
    clean_map = float(np.mean(per_seed["clean"]))
    for cond in CONDITIONS:
        d = shift_scores(test[cond][0], mu_np, var_np)
        maps = per_seed[cond]
        results["conditions"][cond] = {
            "mAP_mean": float(np.mean(maps)), "mAP_std": float(np.std(maps)),
            "drop_vs_clean": float(np.mean(maps)) - clean_map,
            "shift_score_mean": float(d.mean()),
            "steps_flagged_pct": float((d > thr).mean() * 100),
        }
    results["shift_threshold_p99_heldout_clean"] = thr
    results["shift_score_heldout_clean_mean"] = float(d_in.mean())
    with open(os.path.join(args.out, f"results_{args.model}.json"), "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n{args.model}  (mean of {args.seeds} seeds)")
    print(f"{'condition':<14}{'mAP':>8}{'drop':>8}{'shift score':>13}{'flagged %':>11}")
    for cond, r in results["conditions"].items():
        print(f"{cond:<14}{r['mAP_mean']:>8.1f}{r['drop_vs_clean']:>8.1f}"
              f"{r['shift_score_mean']:>13.3f}{r['steps_flagged_pct']:>11.1f}")


if __name__ == "__main__":
    main()
