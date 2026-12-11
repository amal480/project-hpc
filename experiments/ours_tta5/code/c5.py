"""Shared pieces for ours_tta5 (clean check of Boost-ML, Smooth, Smooth-ML). Extends ours_tta3: models, videos,
labels, metrics, alarm classes, frames, Backbone and the BN mixing (engine3) are imported unchanged; NoAdapt, BN-prior
N=16 and BN-prior + alarm boost are ours_tta3's rows."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
O5 = os.path.dirname(HERE)
OUT, RES = os.path.join(O5, "out"), os.path.join(O5, "results")
EXP = os.path.dirname(O5)
O3C, O2C = os.path.join(EXP, "ours_tta3", "code"), os.path.join(EXP, "ours_tta2", "code")
O3U = os.path.join(EXP, "ours_tta3", "out", "units")
os.environ.setdefault("O2_FRAMES", os.path.join(OUT, "frames"))       # before c3 (which would point at ours_tta3)
sys.path.insert(0, O2C)
sys.path.insert(0, O3C)
sys.path.insert(0, HERE)

import hashlib  # noqa: E402

import c3  # noqa: E402,F401
from c3 import (MODELS, WARM, RHO, CheckFailed, require, sha256, jdump, jload, obj_hash, ALARM_REF, ROWS_TEST,  # noqa: E402,F401
                check_models, model_hashes, n_steps, videos, score, labels, corrupted_mask, saved_feat,
                AlarmScore, AlarmLevel, n_schedule)
from c2 import TTA  # noqa: E402

FOLDS = [f"fold{k}" for k in range(4)]
LAYERS = ["layer1", "layer2", "layer3"]          # alarm layers of the ML rows (outputs of the unadapted network)
G3_FROZEN_CODE = "4c4a3051b800963aec2b8233e36b88aa457e7d36e6edfb18c38b733a4fe64a4c"
REF_ML = os.path.join(OUT, "alarm_reference_ml.npz")

# Rows. kind "levels": N = row["N"][level] with the alarm level after step t-1 (ours_tta3 n_schedule);
# kind "smooth": N = 16 - 8 clip((s - mild) / (strong - mild), 0, 1) with the score s after step t-1 (t-1 >= 8).
# alarm "l1" = ours_tta3's layer1 alarm (group-1 reference and thresholds); "ml" = combined layer1-3 score r_t.
ROWS = {
    "bnprior16": dict(ROWS_TEST["bnprior16"], kind="levels", alarm="l1"),
    "bnprior_boost": dict(ROWS_TEST["bnprior_boost"], kind="levels", alarm="l1"),
    "boost_ml": {"N": [16, 16, 8], "target": "frame", "kind": "levels", "alarm": "ml"},
    "smooth": {"N_hi": 16, "N_lo": 8, "target": "frame", "kind": "smooth", "alarm": "l1"},
    "smooth_ml": {"N_hi": 16, "N_lo": 8, "target": "frame", "kind": "smooth", "alarm": "ml"},
}
NAMES = {"noadapt": "NoAdapt", "bnprior16": "BN-prior N=16", "bnprior_boost": "Boost (BN-prior + alarm boost)",
         "boost_ml": "Boost-ML", "smooth": "Smooth", "smooth_ml": "Smooth-ML"}
CLEAN_LIMIT = 0.5
LAPTOP_FOLD0 = {"p99_layer1": 2.995, "p99_layer2": 2.353, "p99_layer3": 1.508, "mild": 1.140, "steps": 128451}


def code_files():
    own = sorted(os.path.join(HERE, f) for f in os.listdir(HERE) if f.endswith((".py", ".sh")))
    o3 = sorted(os.path.join(O3C, f) for f in os.listdir(O3C) if f.endswith((".py", ".sh")))
    o2 = sorted(os.path.join(O2C, f) for f in os.listdir(O2C) if f.endswith((".py", ".sh")))
    return own + o3 + o2 + [os.path.join(TTA, "experiments", "features", f) for f in ("extract.py", "corruptions.py")]


def code_hash():
    h = hashlib.sha256()
    for p in code_files():
        h.update(os.path.relpath(p, TTA).encode() + sha256(p).encode())
    return h.hexdigest()
