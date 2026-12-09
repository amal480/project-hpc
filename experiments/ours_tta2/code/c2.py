"""Shared pieces for tta.md (ours_tta2): paths, model files, hashes, alarm, streams, labels, metrics, bootstrap."""
import hashlib
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
O2 = os.path.dirname(HERE)
TTA = O2
while not os.path.exists(os.path.join(TTA, "SPEC.md")):
    TTA = os.path.dirname(TTA)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(TTA, "experiments", "features"))
OUT, RES = os.path.join(O2, "out"), os.path.join(O2, "results")
DATA = os.path.join(TTA, "data")
EX = os.path.join(TTA, "experiments", "extract_new")
RUNS = os.path.join(TTA, "experiments", "joint_source", "out", "runs")
FS = os.path.join(EX, "out", "features_source")                     # test, 25 conditions (source model)
FV = os.path.join(EX, "out", "features_val_clean")                  # clean validation, 5 models
K400 = os.path.join(DATA, "weights", "tsn_r50_k400.pth")
MODELS = {"source": os.path.join(RUNS, "final_s0"), **{f"fold{k}": os.path.join(RUNS, f"cv_L0.0001_fold{k}") for k in range(4)}}
MODEL_FILES = ("backbone.pt", "head.pt", "norm.npz")
TYPES = ["gaussian_noise", "shot_noise", "impulse_noise", "salt_noise", "pepper_noise", "defocus_blur", "motion_blur",
         "zoom_blur", "rain", "contrast", "jpeg", "h265_abr"]
G1_ORDER = ["gaussian_noise", "defocus_blur", "rain", "jpeg", "shot_noise", "motion_blur", "contrast", "h265_abr",
            "impulse_noise", "zoom_blur", "salt_noise", "pepper_noise"]
assert sorted(G1_ORDER) == sorted(TYPES)
GROUPS = {  # name: (stream, conditions); this job runs g1 only (later jobs pass --groups)
    # interleaved order (relaunch of 2026-12-04): clean first, then the corruption families alternate
    "g1_persistent_s5": ("persistent", ["clean"] + [f"{t}_s5" for t in G1_ORDER]),
    "g2_persistent_s3": ("persistent", [f"{t}_s3" for t in TYPES]),
    "g3_transient_s5": ("transient", [f"{t}_s5" for t in TYPES]),
    "g4_switch_s5": ("switch", [f"{t}_s5" for t in TYPES]),
    "g5a_transient_s3": ("transient", [f"{t}_s3" for t in TYPES]),
    "g5b_switch_s3": ("switch", [f"{t}_s3" for t in TYPES])}
WARM, RHO, M, ALPHA = 8, 0.05, 0.05, 0.9
DEADLINE_MS = 250.0
LANE_CAP = 240                                                       # lanes per forward (memory); may be lowered on OOM


class CheckFailed(RuntimeError):
    pass


def require(ok, msg):
    if not ok:
        raise CheckFailed(msg)


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def code_files():
    return sorted(os.path.join(HERE, f) for f in os.listdir(HERE) if f.endswith((".py", ".sh")))


def code_hash():
    h = hashlib.sha256()
    for p in code_files() + [os.path.join(TTA, "experiments", "features", f) for f in ("extract.py", "corruptions.py")]:
        h.update(os.path.basename(p).encode() + sha256(p).encode())
    return h.hexdigest()


def obj_hash(o):
    return hashlib.sha256(json.dumps(o, sort_keys=True, default=float).encode()).hexdigest()


def jdump(p, o):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p + ".tmp", "w") as fh:
        json.dump(o, fh, indent=1, default=float)
    os.replace(p + ".tmp", p)


def jload(p, d=None):
    return json.load(open(p)) if os.path.exists(p) else d


def model_hashes():
    return {m: {f: sha256(os.path.join(d, f)) for f in MODEL_FILES} for m, d in MODELS.items()}


def check_models():
    """Source and fold model files must equal experiments/extract_new/results/baseline.json."""
    b = jload(os.path.join(EX, "results", "baseline.json"))
    h = model_hashes()
    require(all(h["source"][f] == b["source_model"]["files"][f] for f in MODEL_FILES), "source model hash differs from BASELINE.md")
    for k in range(4):
        require(all(h[f"fold{k}"][f] == b["fold_models_lr1e-4"][f"fold{k}"]["files"][f] for f in MODEL_FILES),
                f"fold{k} model hash differs from BASELINE.md")
    return h


LENGTHS = {}


def n_steps(v):
    if not LENGTHS:
        L = jload(os.path.join(EX, "results", "lengths.json"))
        LENGTHS.update(L["test"]); LENGTHS.update(L["validation"])
    return LENGTHS[v]


def split_dir(v):
    return "validation" if v.startswith("video_validation_") else "test"


def videos():
    fm = jload(os.path.join(EX, "results", "fold_membership.json"))
    te = sorted(f[:-4] for f in os.listdir(os.path.join(DATA, "videos", "test")) if f.endswith(".mp4"))
    va = sorted(f[:-4] for f in os.listdir(os.path.join(DATA, "videos", "validation")) if f.endswith(".mp4"))
    return {"test": te, "validation": va, "folds": fm}


def saved_feat(model, cond, v, kind="feat_last"):
    """Saved features: the source model's test features, or a model's clean validation features."""
    if v.startswith("video_test_"):
        require(model == "source", "test features exist only for the source model")
        return np.load(os.path.join(FS, kind, cond, v + ".npy"))
    require(cond == "clean", "validation features are clean only")
    return np.load(os.path.join(FV, model, kind, v + ".npy"))


# --------------------------------------------------------------------- labels
_L = {}


def labels(v):
    """(Y [T, 21], valid [T]); scoring only, never adaptation."""
    from train_eval import load_classes, load_segments, step_labels
    if not _L:
        cl = load_classes(DATA)
        ann = os.path.join(DATA, "annotations")
        _L["validation"] = load_segments(os.path.join(ann, "validation", "annotation"), "val", cl)
        _L["test"] = load_segments(os.path.join(ann, "test", "TH14_Temporal_Annotations_Test", "annotations", "annotation"), "test", cl)
    return step_labels(n_steps(v), _L[split_dir(v)].get(v, []), 20)


# --------------------------------------------------------------------- streams
def corrupted_mask(T, stream):
    t = np.arange(T)
    if stream == "persistent":
        return np.ones(T, bool)
    if stream == "switch":
        return t >= T // 2
    if stream == "transient":
        return (t >= T // 3) & (t < (2 * T) // 3)
    raise ValueError(stream)


def stream_parts(T, stream):
    if stream == "persistent":
        return [("all", 0, T, True)]
    if stream == "switch":
        return [("clean1", 0, T // 2, False), ("corrupted", T // 2, T, True)]
    return [("clean1", 0, T // 3, False), ("corrupted", T // 3, (2 * T) // 3, True), ("clean2", (2 * T) // 3, T, False)]


# --------------------------------------------------------------------- alarm (copied from ours_tta/common.py)
class AlarmScore:
    """d_t = mean_j (mu_hat_j - mu_s_j)^2 / var_s_j, mu_hat = bias-corrected average of g_t (rate rho)."""

    def __init__(self, mu_s, var_s, rho):
        self.mu_s, self.var_s, self.rho = mu_s, var_s, rho
        self.reset()

    def reset(self):
        self.m, self.n = np.zeros_like(self.mu_s), 0

    def step(self, g):
        self.n += 1
        self.m = (1 - self.rho) * self.m + self.rho * g
        mu_hat = self.m / (1 - (1 - self.rho) ** self.n)
        return float(np.mean((mu_hat - self.mu_s) ** 2 / self.var_s))

    def video(self, g, reset=True):
        if reset:
            self.reset()
        return np.array([self.step(x) for x in np.asarray(g, np.float64)])


class AlarmLevel:
    """Levels 0/1/2. Up after 4 steps in a row >= the new threshold; down after 8 steps in a row < 0.8 x the
    current level's threshold, to the level matching d_t. Counters start at 0 in every video; the first WARM
    steps never change the level."""

    def __init__(self, mild, strong):
        self.th = (None, mild, strong)
        self.level = 0
        self.begin_video(True)

    def begin_video(self, reset):
        if reset:
            self.level = 0
        self.t = self.cm = self.cs = self.cd = 0

    def step(self, x):
        _, mild, strong = self.th
        if self.t >= WARM:
            self.cm = self.cm + 1 if x >= mild else 0
            self.cs = self.cs + 1 if x >= strong else 0
            if self.level < 2 and self.cs >= 4:
                self.level, self.cd = 2, 0
            elif self.level < 1 and self.cm >= 4:
                self.level, self.cd = 1, 0
            elif self.level > 0:
                self.cd = self.cd + 1 if x < 0.8 * self.th[self.level] else 0
                if self.cd >= 8:
                    self.level, self.cd = (2 if x >= strong else 1 if x >= mild else 0), 0
        self.t += 1
        return self.level

    def video(self, d, reset=True):
        self.begin_video(reset)
        return np.array([self.step(x) for x in d], np.int8)


def alarm_reference(model, train):
    """mu_s, var_s (floored at 1% of the median) of g = stats_last[:, :512] over the model's clean training videos."""
    n, s1, s2 = 0, 0.0, 0.0
    for v in train:
        g = saved_feat(model, "clean", v, "stats_last")[:, :512].astype(np.float64)
        n, s1, s2 = n + len(g), s1 + g.sum(0), s2 + (g ** 2).sum(0)
    mu = s1 / n
    var = np.maximum(s2 / n - mu ** 2, 0)
    return mu, np.maximum(var, 0.01 * np.median(var))


def alarm_thresholds(model, train, mu, var, pcts=(95, 99)):
    """Mild threshold = percentile of the causal d_t over the model's clean training videos (episodic, WARM skipped)."""
    a = AlarmScore(mu, var, RHO)
    d = np.concatenate([a.video(saved_feat(model, "clean", v, "stats_last")[:, :512])[WARM:] for v in train])
    return {str(p): float(np.percentile(d, p)) for p in pcts}


# --------------------------------------------------------------------- metrics (as experiments/joint_source/code/js.py)
def metrics(P, Y):
    from sklearn.metrics import average_precision_score
    aps = {c: 100 * float(average_precision_score(Y[:, c], P[:, c])) for c in range(1, Y.shape[1]) if Y[:, c].sum() > 0}
    pred = P.argmax(1)
    hit = Y[np.arange(len(Y)), pred] > 0
    rec = [float((pred[Y[:, c] > 0] == c).mean()) for c in range(Y.shape[1]) if Y[:, c].sum() > 0]
    return {"mAP": float(np.mean(list(aps.values()))), "accuracy": 100 * float(hit.mean()),
            "class_balanced_accuracy": 100 * float(np.mean(rec)), "pred_bg_pct": 100 * float((pred == 0).mean()),
            "true_bg_pct": 100 * float((Y[:, 0] > 0).mean()), "steps": int(len(Y)), "class_ap": aps}


def score(probs, vids, masks=None):
    """probs {video: [T, 21]}; Ambiguous steps ignored; masks restricts the scored steps."""
    P, Y = [], []
    for v in vids:
        y, m = labels(v)
        if masks is not None:
            m = m & masks[v]
        P.append(probs[v][m].astype(np.float64)); Y.append(y[m])
    return metrics(np.concatenate(P), np.concatenate(Y))


def boot_map(P, Y, vi, W, dev, chunk=50):
    """(copied from ours_tta/report.py, tested against scikit-learn) mAP x100 under per-video integer weights."""
    import torch
    vi = torch.as_tensor(vi, device=dev)
    W = torch.as_tensor(W, device=dev, dtype=torch.float32)
    tot, n = (torch.zeros(len(W), device=dev, dtype=torch.float64) for _ in range(2))
    for c in range(P.shape[1]):
        p = torch.as_tensor(P[:, c], device=dev)
        s, o = p.sort(descending=True)
        y = torch.as_tensor(Y[:, c], device=dev)[o].float()
        if float(y.sum()) == 0:
            continue
        last = torch.ones_like(s, dtype=torch.bool)
        last[:-1] = s[1:] != s[:-1]
        last = last.nonzero()[:, 0]
        v = vi[o]
        for b in range(0, len(W), chunk):
            w = W[b:b + chunk][:, v]
            tp = (w * y).cumsum(1)[:, last]
            al = w.cumsum(1)[:, last]
            pos = tp[:, -1]
            d = torch.diff(tp, dim=1, prepend=torch.zeros_like(tp[:, :1]))
            ap = (d * tp / al.clamp_min(1)).double().sum(1) / pos.clamp_min(1)
            tot[b:b + chunk] += torch.where(pos > 0, ap, torch.zeros_like(ap))
            n[b:b + chunk] += (pos > 0).double()
    return (100 * tot / n.clamp_min(1)).cpu().numpy()
