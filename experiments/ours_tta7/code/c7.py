"""Shared pieces for ours_tta7: test run of Smooth-ML (chosen in ours_tta6 on held-out corruptions).
Reuses unchanged: ours_tta5 (c5.ROWS["smooth_ml"], alarm5, runner6), ours_tta3 (CONDS, GROUP, test units of NoAdapt,
BN-prior N=16 and Boost), ours_tta2 (frames, scoring, boot_map, Unit). New here: the source model's multi-layer alarm
reference (ref7), the reuse guard, the shard split, the analysis and the report.
"""
import hashlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
O7 = os.path.dirname(HERE)
OUT7, RES7 = os.path.join(O7, "out"), os.path.join(O7, "results")
EXP = os.path.dirname(O7)
O5C = os.path.join(EXP, "ours_tta5", "code")

# Two GPUs: shard "a" also runs the unit tests and the smoke test; the shard that finishes last does the analysis.
SHARD = os.environ.get("O7_SHARD", "all")
SHARD_CONDS = {
    "a": ["clean", "gaussian_noise_s5", "rain_s5", "shot_noise_s5", "contrast_s5", "h265_abr_s5", "salt_noise_s5"],
    "b": ["defocus_blur_s5", "jpeg_s5", "motion_blur_s5", "impulse_noise_s5", "zoom_blur_s5", "pepper_noise_s5"],
}
assert SHARD in ("a", "b", "all"), SHARD
os.environ["O2_FRAMES"] = os.path.join(OUT7, "frames" if SHARD == "all" else f"frames_{SHARD}")   # before c5 / frames
sys.path.insert(0, O5C)
sys.path.insert(0, HERE)

import c5  # noqa: E402
from c5 import FOLDS, LAYERS, ROWS, sha256, TTA  # noqa: E402,F401
from c3 import CONDS, GROUP  # noqa: E402

SHARD_CONDS["all"] = list(CONDS)
assert sorted(SHARD_CONDS["a"] + SHARD_CONDS["b"]) == sorted(CONDS)

ROW = {"smooth_ml": ROWS["smooth_ml"]}           # the only new row reported on test
# Run configuration = ours_tta5's runner call exactly (all 5 ours_tta5 rows, default slots = 48 for 212 videos, 240 lanes):
# Smooth-ML alone (48 lanes) differs from it by ~1e-6 (other GPU kernels for another batch size; unit test), so the job
# runs the 5-row configuration and reads Smooth-ML from it. Boost-ML and Smooth are computed only to keep the lane layout;
# they are never analysed or reported. BN-prior and Boost are recomputed live and compared with ours_tta3's saved outputs.
ROWS_RUN = ROWS
OLD = ["noadapt", "bnprior16", "bnprior_boost"]  # reused from ours_tta3's test units
ORDER = OLD + ["smooth_ml"]
NAMES = {"noadapt": "NoAdapt", "bnprior16": "BN-prior N=16", "bnprior_boost": "Boost", "smooth_ml": "Smooth-ML"}
PAIRS = [("smooth_ml", "bnprior_boost"), ("smooth_ml", "bnprior16")]
BOOT_B, BOOT_SEED = 1000, 0
SLOTS = 48                                       # = the runner's default for 212 videos and 5 rows (240 // 5), as ours_tta3
LIMIT_H = 24.0
O3U = os.path.join(EXP, "ours_tta3", "out", "units")
O6_LAT = os.path.join(EXP, "ours_tta6", "results", "latency.json")
REF_SRC = os.path.join(OUT7, "alarm_reference_ml_source.npz")
REF_SRC_JSON = os.path.join(RES7, "alarm_reference_ml_source.json")
O3_FILES = ["probs/noadapt.npy", "probs/bnprior16.npy", "probs/bnprior_boost.npy", "alarm.npz", "meta.json", "DONE.json"]


def own_files():
    return sorted(os.path.join(HERE, f) for f in os.listdir(HERE) if f.endswith((".py", ".sh")))


def code_hash7():
    h = hashlib.sha256()
    for p in own_files():
        h.update(os.path.relpath(p, TTA).encode() + sha256(p).encode())
    h.update(c5.code_hash().encode())
    return h.hexdigest()


def o3unit(cond):
    return os.path.join(O3U, f"{GROUP}__{cond}")
