"""Shared pieces for redesign #2 (ours_tta4). Models, videos, labels, metrics, alarm, frames, Backbone and the BN mixing
are imported unchanged from ours_tta2 (group 1) and ours_tta3 (version 2); only paths, rows and the code hash are new."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
O4 = os.path.dirname(HERE)
OUT, RES = os.path.join(O4, "out"), os.path.join(O4, "results")
EXP = os.path.dirname(O4)
O3C, O2C = os.path.join(EXP, "ours_tta3", "code"), os.path.join(EXP, "ours_tta2", "code")
O3U = os.path.join(EXP, "ours_tta3", "out", "units")                   # version-2 outputs (comparison rows, reused)
os.environ.setdefault("O2_FRAMES", os.path.join(OUT, "frames"))       # set before c3 (which would point at ours_tta3)
sys.path.insert(0, O2C)
sys.path.insert(0, O3C)
sys.path.insert(0, HERE)

import hashlib  # noqa: E402

import c3  # noqa: E402,F401  (version-2 shared module, unchanged)
from c3 import (MODELS, G1_ORDER, WARM, RHO, CheckFailed, require, sha256, jdump, jload, obj_hash,  # noqa: E402,F401
                check_models, model_hashes, n_steps, videos, score, labels, boot_map, corrupted_mask, saved_feat,
                AlarmScore, AlarmLevel, ALARM_REF, n_schedule)
from c2 import TTA  # noqa: E402

CONDS = ["clean"] + [f"{t}_s5" for t in G1_ORDER]                    # group-1 / version-2 order
G3 = "g1v2_persistent_s5"                                            # version-2 test units (comparison rows)
G3_FROZEN_CODE = "4c4a3051b800963aec2b8233e36b88aa457e7d36e6edfb18c38b733a4fe64a4c"
GROUP_AB, GROUP_C = "r2ab_persistent_s5", "r2c_persistent_s5"

# Comparison rows: reused from version 2 (bit-identical by construction; checked in the driver).
ROWS_CMP = ["noadapt", "bnprior16", "bnprior_boost"]
# Option 1 (forward only). N = [N while the alarm level is none, mild, strong], target = current frame's moments,
# l4src = every BN layer of layer4 always uses the source statistics.
ROWS_AB = {
    "a_bnprior_l4src": {"N": [16, 16, 16], "target": "frame", "l4src": True},
    "b_boost_l4src": {"N": [16, 16, 8], "target": "frame", "l4src": True},
}
ROWS_FORCED = {"forced_b_strong": {"N": [8, 8, 8], "target": "frame", "l4src": True}}   # clean check: B's strong setting
# Option 2: ViTTA (Lin et al., CVPR 2023) made causal. Settings: job text + official code (results/DESIGN.md).
VITTA = {"lr": 5e-5, "momentum": 0.9, "weight_decay": 5e-4, "dampening": 0.0, "nesterov": False, "ema": 0.1,
         "blocks": ["layer3", "layer4"], "stat_on": "bn_output", "loss": "sum over layers of mean_c|var-var_src| + mean_c|mu-mu_src|",
         "params": "all backbone parameters", "bn_mode": "source running statistics (eval)", "steps_per_frame": 1}
ROW_C = {"c_vitta": {"N": [0, 0, 0], "kind": "vitta", **VITTA}}
NAMES = {"noadapt": "NoAdapt", "bnprior16": "BN-prior N=16", "bnprior_boost": "BN-prior + alarm boost",
         "a_bnprior_l4src": "A: BN-prior-L4src", "b_boost_l4src": "B: Boost-L4src", "c_vitta": "C: ViTTA-causal",
         "forced_b_strong": "forced on: B strong (current frame N=8, layer4 source)"}
CLEAN_LIMIT, FORCED_LIMIT, LAT_LIMIT_MS = 0.5, 2.0, 250.0
BOOT_PAIRS = [("a_bnprior_l4src", "bnprior16"), ("b_boost_l4src", "bnprior16"), ("b_boost_l4src", "bnprior_boost"),
              ("c_vitta", "bnprior16"), ("c_vitta", "noadapt"), ("c_vitta", "b_boost_l4src")]
C_LANES = 16                       # ViTTA lanes per forward (memory; halved on out-of-memory, min 4)
VSTATS = os.path.join(OUT, "vitta_source_stats.npz")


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
