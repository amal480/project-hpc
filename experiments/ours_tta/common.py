"""Paths, constants, hashes, alarm, streams, labels and metrics for phase_c.md (see DESIGN.md)."""
import hashlib
import json
import os
import sys

os.environ.setdefault("HTTA_SOURCE", "b")
HERE = os.path.dirname(os.path.abspath(__file__))
TTA = HERE
while not os.path.exists(os.path.join(TTA, "SPEC.md")):
    TTA = os.path.dirname(TTA)
for _p in ("common", "experiments/features", "experiments/head_tta"):
    sys.path.insert(0, os.path.join(TTA, _p))
sys.path.insert(0, HERE)

import numpy as np                                                    # noqa: E402

OUT, RES = os.path.join(HERE, "out"), os.path.join(HERE, "results")
DATA = os.path.join(TTA, "data")
FEATB = os.path.join(DATA, "features_b")
SM = os.path.join(TTA, "experiments", "source_model", "out")
FILES = {"backbone": os.path.join(SM, "ckpt_b_backbone_s0.pt"),
         "head_joint": os.path.join(SM, "ckpt_b_head_s0.pt"), "norm_joint": os.path.join(SM, "head_a_norm.npz"),
         "head_fresh0": os.path.join(SM, "head_b_s0.pt"), "head_fresh1": os.path.join(SM, "head_b_s1.pt"),
         "head_fresh2": os.path.join(SM, "head_b_s2.pt"), "norm_fresh": os.path.join(SM, "head_b_norm.npz"),
         "train180": os.path.join(TTA, "splits", "train180.txt"),
         "heldout20": os.path.join(TTA, "splits", "heldout20.txt")}
CODE = [os.path.join(HERE, f) for f in ("common.py", "engine.py", "headlanes.py", "frames.py", "runner.py",
                                        "tuning.py", "stage0.py", "tests.py", "report.py", "driver.py")] + \
       [os.path.join(TTA, p) for p in ("common/train_eval.py", "experiments/features/extract.py",
                                       "experiments/features/corruptions.py", "experiments/head_tta/htta_data.py",
                                       "experiments/head_tta/htta_methods.py")]
TEST_TYPES = ["gaussian_noise", "shot_noise", "impulse_noise", "salt_noise", "pepper_noise", "defocus_blur",
              "motion_blur", "zoom_blur", "rain", "contrast", "jpeg", "h265_abr"]
TUNE_TYPES = ["gaussian_noise", "defocus_blur", "motion_blur", "rain", "contrast", "jpeg", "h265_abr"]
VAL_CORR = [f"{t}_s{l}" for t in TUNE_TYPES for l in (3, 5)]
VAL_CONDS = ["clean"] + VAL_CORR
WARM = 8                                             # steps at each video start: no alarm change/adapt/revert
POLICIES = ("continual", "episodic")
STEP_S = 0.25
DEADLINE_MS = 250.0


class CheckFailed(RuntimeError):
    """A phase_c.md section 8 stop condition: controlled stop, never retried."""


def require(ok, msg):
    if not ok:
        raise CheckFailed(msg)


# --------------------------------------------------------------------- files
def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def code_hash():
    h = hashlib.sha256()
    for p in CODE:
        h.update(os.path.relpath(p, TTA).encode() + sha256(p).encode())
    return h.hexdigest()


def obj_hash(o):
    return hashlib.sha256(json.dumps(o, sort_keys=True).encode()).hexdigest()


def write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w") as fh:
        json.dump(obj, fh, indent=1, default=float)
    os.replace(path + ".tmp", path)


def write_text(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w") as fh:
        fh.write(text)
    os.replace(path + ".tmp", path)


def read_lines(path):
    return [l.strip() for l in open(path) if l.strip()]


def videos():
    tr, he = sorted(read_lines(FILES["train180"])), sorted(read_lines(FILES["heldout20"]))
    te = sorted(f[:-4] for f in os.listdir(os.path.join(FEATB, "feat_last", "clean")) if f.startswith("video_test_"))
    return {"train": tr, "heldout": he, "test": te}


def split_dir(video):
    return "validation" if video.startswith("video_validation_") else "test"


def saved(kind, cond, video):
    return np.load(os.path.join(FEATB, kind, cond, video + ".npy"))


def n_steps(video):
    return np.load(os.path.join(FEATB, "feat_last", "clean", video + ".npy"), mmap_mode="r").shape[0]


_LAB = {}


def labels(video):
    """(Y [T, 21], valid [T]) from common/train_eval.py. Used for scoring only, never for adaptation."""
    from train_eval import load_classes, load_segments, step_labels
    if not _LAB:
        ann = os.path.join(DATA, "annotations")
        cl = load_classes(DATA)
        _LAB["classes"] = cl
        _LAB["validation"] = load_segments(os.path.join(ann, "validation", "annotation"), "val", cl)
        _LAB["test"] = load_segments(os.path.join(ann, "test", "TH14_Temporal_Annotations_Test", "annotations",
                                                  "annotation"), "test", cl)
    return step_labels(n_steps(video), _LAB[split_dir(video)].get(video, []), len(_LAB["classes"]))


# ------------------------------------------------------------------- streams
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
    """[(name, start, end, corrupted)] in order."""
    if stream == "persistent":
        return [("all", 0, T, True)]
    if stream == "switch":
        return [("clean1", 0, T // 2, False), ("corrupted", T // 2, T, True)]
    return [("clean1", 0, T // 3, False), ("corrupted", T // 3, (2 * T) // 3, True), ("clean2", (2 * T) // 3, T, False)]


# --------------------------------------------------------------------- alarm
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

    def video(self, g, reset):
        if reset:
            self.reset()
        return np.array([self.step(x) for x in np.asarray(g, np.float64)])


class AlarmLevel:
    """Levels 0/1/2 (none/mild/strong). Up after 4 steps in a row >= the new threshold; down after 8 steps in a
    row < 0.8 x the current level's threshold, to the level matching d_t. The counters start at 0 in every video
    (the first WARM steps are never counted)."""

    def __init__(self, mild, strong):
        self.th = (None, mild, strong)
        self.level = 0
        self.begin_video(False)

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

    def video(self, d, reset):
        self.begin_video(reset)
        return np.array([self.step(x) for x in d], np.int8)


def alarm_reference(train):
    """mu_s, var_s of g over clean train-180 steps (stats_last[:, :512] = layer1 mean, layer1 std)."""
    n, s1, s2 = 0, 0.0, 0.0
    for v in train:
        g = saved("stats_last", "clean", v)[:, :512].astype(np.float64)
        n, s1, s2 = n + len(g), s1 + g.sum(0), s2 + (g ** 2).sum(0)
    mu = s1 / n
    var = np.maximum(s2 / n - mu ** 2, 0)
    return mu, np.maximum(var, 0.01 * np.median(var))


def alarm_thresholds(train, mu_s, var_s, rhos, pcts):
    """{policy|rho|pct: mild threshold}: percentile of causal d_t over clean train-180, skipping WARM steps."""
    th = {}
    for pol in POLICIES:
        for rho in rhos:
            a, ds = AlarmScore(mu_s, var_s, rho), []
            for v in train:
                ds.append(a.video(saved("stats_last", "clean", v)[:, :512], pol == "episodic")[WARM:])
            ds = np.concatenate(ds)
            for p in pcts:
                th[f"{pol}|{rho}|{p}"] = float(np.percentile(ds, p))
    return th


# ------------------------------------------------------------------- metrics
def class_ap(P, Y):
    from sklearn.metrics import average_precision_score
    return {c: 100 * float(average_precision_score(Y[:, c], P[:, c])) for c in range(1, Y.shape[1]) if Y[:, c].sum() > 0}


def score(probs, vids, masks=None):
    """Existing protocol metrics (experiments/head_tta/htta_data.metrics) + per-class AP.
    probs: {video: [T, 21]}; masks: {video: bool [T]} restricts the scored steps."""
    import htta_data as H
    ys, ms = {}, {}
    for v in vids:
        y, m = labels(v)
        ys[v], ms[v] = y, (m if masks is None else m & masks[v])
    n = sum(int(ms[v].sum()) for v in vids)
    if n == 0:
        return {"steps": 0}
    Y = np.concatenate([ys[v][ms[v]] for v in vids])
    if Y[:, 1:].sum() == 0 or (Y[:, 0] > 0).sum() == 0 or n < 4:
        P = np.concatenate([probs[v][ms[v]] for v in vids])
        ap = class_ap(P, Y)
        return {"steps": n, "mAP": float(np.mean(list(ap.values()))) if ap else None, "class_ap": ap,
                "pred_bg_pct": 100 * float((P.argmax(1) == 0).mean()), "gt_bg_pct": 100 * float((Y[:, 0] > 0).mean())}
    out = H.metrics(probs, ys, ms, vids)
    out["class_ap"] = class_ap(np.concatenate([probs[v][ms[v]] for v in vids]).astype(np.float64), Y)
    return out


def mean_map(probs, vids):
    """Fast mAP only (same classes and definition as score())."""
    Y, P = [], []
    for v in vids:
        y, m = labels(v)
        Y.append(y[m]); P.append(probs[v][m])
    return float(np.mean(list(class_ap(np.concatenate(P).astype(np.float64), np.concatenate(Y)).values())))
