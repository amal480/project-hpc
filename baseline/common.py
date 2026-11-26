"""Shared setup for the adaptation experiments.

Uses exactly the same video split, feature normalisation and labels as
train_eval.py, so a head saved there can be loaded and evaluated here.
"""
import glob
import os

import numpy as np
import torch
from sklearn.metrics import average_precision_score

from train_eval import CONDITIONS, GRUHead, load_classes, load_segments, step_labels

_LOCAL = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
DATA = _LOCAL if os.path.isdir(os.path.join(_LOCAL, "annotations")) else "D:/TTA"     # SSD copy first
FEAT = (os.path.join(_LOCAL, "features") if os.path.isdir(os.path.join(_LOCAL, "features"))
        else "D:/TTA/features")
RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
MAIN = "resnet50_k400_24fps_last"      # main baseline features (24 fps, last frame)
EARLY = "resnet50_k400_24fps_early"    # early-layer statistics on the same grid
DEV = os.environ.get("TTA_DEV", "cuda")   # set TTA_DEV=cpu to run on the CPU

__all__ = ["CONDITIONS", "DATA", "FEAT", "RESULTS", "MAIN", "EARLY", "DEV", "setup",
           "load_feats", "labelled", "load_head", "map_score", "predict_batch"]


def setup(model=MAIN, data=DATA, feat=FEAT):
    """Video lists, annotations and source normalisation, as in train_eval.py."""
    classes = load_classes(data)
    ann = os.path.join(data, "annotations")
    val_segs = load_segments(os.path.join(ann, "validation", "annotation"), "val", classes)
    test_segs = load_segments(os.path.join(ann, "test", "TH14_Temporal_Annotations_Test",
                                           "annotations", "annotation"), "test", classes)
    fdir = os.path.join(feat, model)
    val_vids = sorted(os.path.basename(p)[:-4]
                      for p in glob.glob(os.path.join(fdir, "clean", "video_validation_*.npy")))
    test_vids = sorted(os.path.basename(p)[:-4]
                       for p in glob.glob(os.path.join(fdir, "clean", "video_test_*.npy")))
    rng = np.random.RandomState(0)
    n_held = min(20, max(1, len(val_vids) // 10))
    held_vids = sorted(rng.choice(val_vids, n_held, replace=False))
    train_vids = [v for v in val_vids if v not in held_vids]

    cache = os.path.join(RESULTS, f"norm_{model}.npz")
    if os.path.exists(cache):
        z = np.load(cache)
        mu_np, var_np = z["mu"], z["var"]
    else:
        allf = np.concatenate(list(load_feats(model, "clean", train_vids, feat).values())).astype(np.float32)
        mu_np, var_np = allf.mean(0), allf.var(0) + 1e-6
        os.makedirs(RESULTS, exist_ok=True)
        np.savez(cache, mu=mu_np, var=var_np)
    return {"classes": classes, "val_segs": val_segs, "test_segs": test_segs,
            "train_vids": train_vids, "held_vids": held_vids, "test_vids": test_vids,
            "mu_np": mu_np, "var_np": var_np,
            "mu": torch.tensor(mu_np, device=DEV), "sd": torch.tensor(np.sqrt(var_np), device=DEV)}


def load_feats(name, cond, vids, feat=FEAT, dtype=np.float16):
    """Kept as stored (float16) to halve RAM; converted to float32 on the GPU when used."""
    return {v: np.load(os.path.join(feat, name, cond, v + ".npy")).astype(dtype) for v in vids}


def labelled(xs, segs, n_cls):
    ys, ms = {}, {}
    for v, x in xs.items():
        ys[v], ms[v] = step_labels(len(x), segs.get(v, []), n_cls)
    return ys, ms


def load_head(model=MAIN, seed=0, d_in=2048, n_out=21):
    net = GRUHead(d_in, n_out).to(DEV)
    net.load_state_dict(torch.load(os.path.join(RESULTS, f"head_{model}_s{seed}.pt"),
                                   map_location=DEV))
    return net.eval()


@torch.no_grad()
def predict_batch(net, x, mu, sd):
    """Whole-video forward pass (no adaptation). x: [T, D] numpy -> probs [T, K+1]."""
    net.eval()
    xt = (torch.tensor(x, device=DEV).float()[None] - mu) / sd
    return net(xt)[0][0].softmax(-1).cpu().numpy()


def map_score(probs, ys, ms, vids=None):
    """Per-step mAP (x100) over action classes; probs/ys/ms are dicts keyed by video."""
    vids = list(probs) if vids is None else vids
    p = np.concatenate([probs[v][ms[v]] for v in vids])
    y = np.concatenate([ys[v][ms[v]] for v in vids])
    aps = [average_precision_score(y[:, c], p[:, c]) for c in range(1, y.shape[1])
           if y[:, c].sum() > 0]
    return float(np.mean(aps)) * 100
