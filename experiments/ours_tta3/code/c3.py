"""Shared pieces for version 2 (ours_tta3). Everything about models, videos, labels, metrics, the alarm and frames is
imported unchanged from experiments/ours_tta2/code (group 1); only paths, the code hash and the row definitions are new."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
O3 = os.path.dirname(HERE)
OUT, RES = os.path.join(O3, "out"), os.path.join(O3, "results")
O2C = os.path.join(os.path.dirname(O3), "ours_tta2", "code")
O2OUT = os.path.join(os.path.dirname(O3), "ours_tta2", "out")
os.environ.setdefault("O2_FRAMES", os.path.join(OUT, "frames"))       # frames.py writes here, not into ours_tta2/out
sys.path.insert(0, O2C)
sys.path.insert(0, HERE)

import hashlib  # noqa: E402

import c2  # noqa: E402,F401  (group-1 shared module, unchanged)
from c2 import (MODELS, TTA, TYPES, G1_ORDER, WARM, RHO, CheckFailed, require, sha256, jdump, jload, obj_hash,  # noqa: E402,F401
                check_models, model_hashes, n_steps, videos, score, labels, boot_map, corrupted_mask, saved_feat,
                AlarmScore, AlarmLevel)

M_AVG = 0.05                       # running-average rate of V2-average (as m in group 1)
GROUP = "g1v2_persistent_s5"
CONDS = ["clean"] + [f"{t}_s5" for t in G1_ORDER]                    # group-1 order
G1_UNITS = os.path.join(O2OUT, "v3", "units")                        # group-1 outputs (comparison only)
ALARM_REF = os.path.join(O2OUT, "v3", "alarm_reference_live.npz")    # group-1 alarm reference, reused unchanged

# Rows. N = [N while the alarm level is none, mild, strong] (0 = source statistics exactly); target: "frame" = the
# current frame's own moments, "average" = running average of the frame moments. NoAdapt is the source pass.
ROWS_TEST = {
    "bnprior16": {"N": [16, 16, 16], "target": "frame"},
    "v2": {"N": [0, 16, 8], "target": "frame"},
    "v2_average": {"N": [0, 16, 8], "target": "average"},
    "v2_no_levels": {"N": [0, 16, 16], "target": "frame"},
    "bnprior_boost": {"N": [16, 16, 8], "target": "frame"},
}
ROWS_FORCED = {                     # clean check (b): each setting on all the time from step 8
    "forced_frame16": {"N": [16, 16, 16], "target": "frame"},
    "forced_frame8": {"N": [8, 8, 8], "target": "frame"},
    "forced_average16": {"N": [16, 16, 16], "target": "average"},
    "forced_average8": {"N": [8, 8, 8], "target": "average"},
}
NAMES = {"noadapt": "NoAdapt", "bnprior16": "BN-prior N=16", "v2": "V2 (main)", "v2_average": "V2-average",
         "v2_no_levels": "V2-no-levels", "bnprior_boost": "BN-prior + alarm boost",
         "forced_frame16": "forced on: current frame, N=16", "forced_frame8": "forced on: current frame, N=8",
         "forced_average16": "forced on: running average, N=16", "forced_average8": "forced on: running average, N=8"}
CLEAN_LIMIT, FORCED_LIMIT = 0.5, 2.0
BOOT_PAIRS = [("v2", "noadapt"), ("v2", "bnprior16"), ("bnprior_boost", "bnprior16"), ("v2", "v2_average"),
              ("v2", "v2_no_levels")]


def code_files():
    own = sorted(os.path.join(HERE, f) for f in os.listdir(HERE) if f.endswith((".py", ".sh")))
    g1 = sorted(os.path.join(O2C, f) for f in os.listdir(O2C) if f.endswith((".py", ".sh")))
    return own + g1 + [os.path.join(TTA, "experiments", "features", f) for f in ("extract.py", "corruptions.py")]


def code_hash():
    h = hashlib.sha256()
    for p in code_files():
        h.update(os.path.relpath(p, TTA).encode() + sha256(p).encode())
    return h.hexdigest()


def n_schedule(row, level):
    """N used at each step of one video. level[t] = alarm level after step t (group-1 AlarmLevel, 99th percentile);
    delay 1: the level after step t-1 decides step t (level before step 0 = none). Steps t < WARM use the source."""
    import numpy as np
    used = np.r_[0, np.asarray(level[:-1], np.int64)] if len(level) else np.zeros(0, np.int64)
    N = np.asarray(row["N"], np.float64)[used]
    N[:WARM] = 0
    return N
