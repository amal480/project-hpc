"""Shared pieces for ours_tta6: held-out corruption development (choose between Boost and the three ours_tta5 rows).
Reuses the ours_tta5 code unchanged (c5, alarm5, runner6; through them ours_tta3 / ours_tta2). Only new here: the 4
development corruptions (devcorr.py), their frame preparation (frames6.py), the checks, the selection rule and the
report. Validation videos only; no test video, no test corruption.
"""
import hashlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
O6 = os.path.dirname(HERE)
OUT6, RES6 = os.path.join(O6, "out"), os.path.join(O6, "results")
EXP = os.path.dirname(O6)
O5C = os.path.join(EXP, "ours_tta5", "code")
REFSRC = os.path.join(O6, "reference_src")
# Two-GPU split (amendment 1): shard "a" = fold0/fold1 units, also runs the checks and the smoke test; shard "b" =
# fold2/fold3 units; "all" = everything in one process. Each shard has its own temporary frame folder.
SHARD = os.environ.get("O6_SHARD", "all")
SHARD_FOLDS = {"all": ["fold0", "fold1", "fold2", "fold3"], "a": ["fold0", "fold1"], "b": ["fold2", "fold3"]}
assert SHARD in SHARD_FOLDS, SHARD
os.environ["O2_FRAMES"] = os.path.join(OUT6, "frames" if SHARD == "all" else f"frames_{SHARD}")   # before c5 / frames
sys.path.insert(0, O5C)
sys.path.insert(0, HERE)

import c5  # noqa: E402
from c5 import FOLDS, NAMES, ROWS, sha256, TTA  # noqa: E402,F401

DEV = ["speckle_noise", "gaussian_blur", "spatter", "saturate"]
LEVEL = 5
DEV_CONDS = [f"{n}_s{LEVEL}" for n in DEV]
ORDER = ["noadapt", "bnprior16", "bnprior_boost", "boost_ml", "smooth", "smooth_ml"]
CANDIDATES = ["boost_ml", "smooth", "smooth_ml"]
BASE = "bnprior_boost"
BOOT_B, BOOT_SEED = 10000, 0
SMOKE_LIMIT_H = 12.0
FLAG_DROP = 3.0              # flag a corruption if NoAdapt drops less than this (mAP) below clean
NAMES = dict(NAMES, bnprior_boost="Boost")
REF_ML_JSON = os.path.join(EXP, "ours_tta5", "results", "alarm_reference_ml.json")
O5_FROZEN = os.path.join(EXP, "ours_tta5", "results", "frozen_config.json")
O5_CLEAN = os.path.join(EXP, "ours_tta5", "results", "clean_check.json")
O5_UNITS = os.path.join(EXP, "ours_tta5", "out", "units")


def own_files():
    return sorted(os.path.join(HERE, f) for f in os.listdir(HERE) if f.endswith((".py", ".sh")))


def code_hash6():
    """This job's code + the reused ours_tta5/3/2 code (c5.code_hash) + the ImageNet-C reference copy."""
    h = hashlib.sha256()
    for p in own_files() + [os.path.join(REFSRC, "hendrycks_make_imagenet_c.py")]:
        h.update(os.path.relpath(p, TTA).encode() + sha256(p).encode())
    h.update(c5.code_hash().encode())
    return h.hexdigest()
