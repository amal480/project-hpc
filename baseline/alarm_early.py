"""Shift alarm read from an early backbone layer (ResNet-50 layer1 statistics,
saved by extract_resnet_k400.py), compared with the same alarm read from the
final feature. AUROC per step, clean test vs corrupted test, after 40 warm-up
steps (0.5 = coin flip, 1.0 = perfect).

Usage: python alarm_early.py                 (24 fps grid, default)
       python alarm_early.py --grid 20fps    (original 20 fps grid)
"""
import argparse
import glob
import os
from paths import ROOT

import numpy as np
from sklearn.metrics import roc_auc_score

F = os.path.join(ROOT, "features")
CONDS = ["noise", "motion_blur", "defocus_blur", "low_light", "jpeg"]
GRIDS = {
    "24fps": {"final feature (last frame)": "resnet50_k400_24fps_last",
              "early layer (layer1 stats)": "resnet50_k400_24fps_early"},
    "20fps": {"final feature (last frame)": "resnet50_k400_last",
              "early layer (layer1 stats)": "resnet50_k400_early"},
}
ap = argparse.ArgumentParser()
ap.add_argument("--grid", choices=list(GRIDS), default="24fps")
SOURCES = GRIDS[ap.parse_args().grid]


def source_stats(name):
    n, s, s2 = 0, 0, 0
    for p in glob.glob(f"{F}/{name}/clean/video_validation_*.npy"):
        x = np.load(p).astype(np.float64)
        n += len(x); s += x.sum(0); s2 += (x ** 2).sum(0)
    mu = s / n
    return mu, s2 / n - mu ** 2 + 1e-6


def scores(x, mu, var, m=0.02, warm=40):
    mh, vh, out = mu.copy(), var.copy(), []
    for i, f in enumerate(x):
        mh = (1 - m) * mh + m * f
        vh = (1 - m) * vh + m * (f - mh) ** 2
        if i >= warm:
            out.append([np.mean((mh - mu) ** 2 / var), np.mean(np.abs(np.log(vh / var)))])
    return np.array(out).reshape(-1, 2)


first = next(iter(SOURCES.values()))
test = sorted(os.path.basename(p) for p in glob.glob(f"{F}/{first}/clean/video_test_*.npy"))
print(f"AUROC clean vs corrupted (Kinetics ResNet-50, {first})")
print(f"{'signal':<44}" + "".join(f"{c:>14}" for c in CONDS))
for label, name in SOURCES.items():
    mu, var = source_stats(name)
    clean = np.concatenate([scores(np.load(f"{F}/{name}/clean/{v}").astype(np.float64), mu, var)
                            for v in test])
    rows = {0: [], 1: []}
    for c in CONDS:
        cor = np.concatenate([scores(np.load(f"{F}/{name}/{c}/{v}").astype(np.float64), mu, var)
                              for v in test])
        y = np.r_[np.zeros(len(clean)), np.ones(len(cor))]
        for k in (0, 1):
            rows[k].append(roc_auc_score(y, np.r_[clean[:, k], cor[:, k]]))
    for k, what in ((0, "average moved"), (1, "spread changed")):
        print(f"{label + ': ' + what:<44}" + "".join(f"{a:>14.2f}" for a in rows[k]), flush=True)
