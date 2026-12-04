"""Data, labels, heads and metrics for head-level TTA on the stored features (PROTOCOL.md).

Same split, labels, normalisation and heads as SPEC check 3 (experiments/features/check_map.py), which
reuses common/train_eval.py (unchanged copy of the laptop baseline):
  * GRU head trained on clean validation feat_last (180 videos; 20 held out with RandomState(0)),
  * input standardisation mu/sd from the clean features of those 180 training videos,
  * one label per 0.25 s step (step centre), Ambiguous steps ignored, T from the feature files.
"""
import glob
import os
import sys

import numpy as np
import torch
from sklearn.metrics import average_precision_score

HERE = os.path.dirname(os.path.abspath(__file__))
TTA = HERE
while not os.path.exists(os.path.join(TTA, "SPEC.md")):
    TTA = os.path.dirname(TTA)
sys.path.insert(0, os.path.join(TTA, "common"))
from train_eval import GRUHead, load_classes, load_segments, step_labels   # noqa: E402

DATA = os.path.join(TTA, "data")
SM = os.path.join(TTA, "experiments", "source_model", "out")
# Source model (env HTTA_SOURCE). "b" (default, chosen 2026-11-30, experiments/source_model/RESULTS.md): the
# seed-0 fine-tuned backbone's features, its joint head (seed 0) with the stage-1 normalisation it was trained
# with, new split. "k400_old": frozen K400 features, SPEC check-3 heads, old split, normalisation recomputed
# from the 180 training videos (the setting of PROTOCOL.md's first unit tests).
SOURCES = {
    "b": {"feat": os.path.join(DATA, "features_b", "feat_last"),
          "split": os.path.join(TTA, "splits", "heldout20.txt"),
          "heads": {0: os.path.join(SM, "ckpt_b_head_s0.pt")},
          "norm": os.path.join(SM, "head_a_norm.npz")},
    "k400_old": {"feat": os.path.join(DATA, "features", "feat_last"),
                 "split": os.path.join(TTA, "splits", "old_heldout20_randomstate0.txt"),
                 "heads": {s: os.path.join(TTA, "experiments", "features", "out", "heads", f"head_feat_last_s{s}.pt")
                           for s in range(3)},
                 "norm": None},
}
SOURCE = os.environ.get("HTTA_SOURCE", "b")
_S = SOURCES[SOURCE]
FEAT = _S["feat"]
SPLIT_FILE = _S["split"]
CACHE = os.path.join(HERE, "out") if SOURCE == "k400_old" else os.path.join(HERE, "out", SOURCE)  # norm, Fisher, locks
DEV = "cuda"
N_CLS = 21                                  # background + 20 actions

# SPEC section 4 (same lists as experiments/features/corruptions.py; copied to avoid importing skimage here)
TEST_TYPES = ["gaussian_noise", "shot_noise", "impulse_noise", "salt_noise", "pepper_noise",
              "defocus_blur", "motion_blur", "zoom_blur", "rain", "contrast", "jpeg", "h265_abr"]
TUNE_TYPES = ["gaussian_noise", "defocus_blur", "motion_blur", "rain", "contrast", "jpeg", "h265_abr"]
LEVELS = (3, 5)
FAMILIES = {"noise": ["gaussian_noise", "shot_noise", "impulse_noise", "salt_noise", "pepper_noise"],
            "blur": ["defocus_blur", "motion_blur", "zoom_blur"],
            "weather_digital": ["rain", "contrast"],
            "compression": ["jpeg", "h265_abr"]}


def corrupted_conditions(split):
    types = TEST_TYPES if split == "test" else TUNE_TYPES
    return [f"{t}_s{lv}" for t in types for lv in LEVELS]


def setup():
    classes = load_classes(DATA)
    ann = os.path.join(DATA, "annotations")
    val_segs = load_segments(os.path.join(ann, "validation", "annotation"), "val", classes)
    test_segs = load_segments(os.path.join(ann, "test", "TH14_Temporal_Annotations_Test", "annotations",
                                           "annotation"), "test", classes)
    cdir = os.path.join(FEAT, "clean")
    val_vids = sorted(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(cdir, "video_validation_*.npy")))
    test_vids = sorted(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(cdir, "video_test_*.npy")))
    held = sorted(l.strip() for l in open(SPLIT_FILE) if l.strip())     # read from the file, never re-derived
    assert len(held) == 20 and set(held) <= set(val_vids)
    train = [v for v in val_vids if v not in held]
    os.makedirs(CACHE, exist_ok=True)
    norm = _S["norm"] or os.path.join(CACHE, "norm_feat_last.npz")
    if os.path.exists(norm):
        z = np.load(norm)
        mu, sd = z["mu"], z["sd"]
    else:                                   # exactly as check_map.py (k400_old only)
        assert _S["norm"] is None
        allf = np.concatenate([np.load(os.path.join(cdir, v + ".npy")).astype(np.float32) for v in train])
        mu, sd = allf.mean(0), np.sqrt(allf.var(0) + 1e-6)
        np.savez(norm, mu=mu, sd=sd)
    return {"classes": classes, "segs": {"val": val_segs, "test": test_segs},
            "vids": {"val": val_vids, "test": test_vids}, "held": held, "train": train,
            "mu": torch.tensor(mu, device=DEV), "sd": torch.tensor(sd, device=DEV)}


def load_cond(cond, vids):
    return {v: np.load(os.path.join(FEAT, cond, v + ".npy")) for v in vids}


def labelled(lengths, segs, n_cls=20):
    ys, ms = {}, {}
    for v, T in lengths.items():
        ys[v], ms[v] = step_labels(T, segs.get(v, []), n_cls)
    return ys, ms


def load_head(seed):
    if seed not in _S["heads"]:
        raise NotImplementedError(f"source {SOURCE}: no head for seed {seed} yet (only {sorted(_S['heads'])}); "
                                  f"seeds 1-2 for source b are still to be decided")
    net = GRUHead(2048, N_CLS).to(DEV)
    net.load_state_dict(torch.load(_S["heads"][seed], map_location=DEV, weights_only=True))
    return net.eval()


# ------------------------------------------------------------------ streams
def make_stream(clean, cor, stream):
    """(features [T, D], corrupted mask [T]). switch: clean first half, corrupted from int(T/2) on."""
    T = len(cor)
    if stream == "persistent":
        return cor, np.ones(T, bool)
    if stream == "switch":
        k = T // 2
        return np.concatenate([clean[:k], cor[k:]]), np.arange(T) >= k
    raise ValueError(stream)


# ------------------------------------------------------------------ metrics
def _map(P, Y):
    aps = [average_precision_score(Y[:, c], P[:, c]) for c in range(1, Y.shape[1]) if Y[:, c].sum() > 0]
    return 100.0 * float(np.mean(aps))


def ece(conf, correct, bins=15):
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        s = (conf > lo) & (conf <= hi)
        if s.any():
            e += s.mean() * abs(conf[s].mean() - correct[s].mean())
    return 100.0 * float(e)


def metrics(probs, ys, ms, vids, cmask=None):
    """Per-step mAP over the 20 actions (Ambiguous steps ignored), plus decision-level rates from the
    argmax prediction: background share, missed-action rate (action steps predicted background),
    false-alarm rate (background steps predicted as an action), top-1 ECE (15 bins)."""
    P = np.concatenate([probs[v][ms[v]] for v in vids]).astype(np.float64)
    Y = np.concatenate([ys[v][ms[v]] for v in vids])
    pred = P.argmax(1)
    gt_bg = Y[:, 0] > 0
    q = np.array_split(np.arange(len(pred)), 4)
    out = {"mAP": _map(P, Y), "steps": int(len(P)),
           "pred_bg_pct": 100.0 * float((pred == 0).mean()), "gt_bg_pct": 100.0 * float(gt_bg.mean()),
           "missed_action_pct": 100.0 * float((pred[~gt_bg] == 0).mean()),
           "false_alarm_pct": 100.0 * float((pred[gt_bg] != 0).mean()),
           "pred_bg_pct_quarters": [100.0 * float((pred[i] == 0).mean()) for i in q],
           "ece_top1": ece(P.max(1), Y[np.arange(len(Y)), pred] > 0)}
    if cmask is not None:
        for part, sel in (("clean", False), ("corrupted", True)):
            mm = np.concatenate([cmask[v][ms[v]] == sel for v in vids])
            if mm.any():
                out[f"mAP_{part}_part"] = _map(P[mm], Y[mm])
                out[f"pred_bg_pct_{part}_part"] = 100.0 * float((pred[mm] == 0).mean())
    return out


def environment():
    import cv2
    return {"python": sys.version.split()[0], "torch": torch.__version__, "cuda": torch.version.cuda,
            "numpy": np.__version__, "opencv": cv2.__version__, "gpu": torch.cuda.get_device_name(0)}
