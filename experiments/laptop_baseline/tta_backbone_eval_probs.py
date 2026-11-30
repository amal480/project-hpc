"""Tier B evaluation from saved head probabilities (Kaggle path; no features needed).

Reads <probs>/<video>.npz written by extract_bn_adapt.py --heads, with keys
"<variant>|<stream>|s<seed>", and reports per variant and stream (mean of seeds):
mAP, mAP on the clean / corrupted parts of switch streams, background share.

Usage: python tta_backbone_eval_probs.py --probs <dir> --ann <annotations dir> --out results.json
"""
import argparse
import glob
import json
import os

import numpy as np

from train_eval import load_classes, load_segments, step_labels
from common import map_score
from tta_head import diagnostics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probs", required=True)
    ap.add_argument("--ann", required=True, help="folder containing annotations/ (as in D:/TTA)")
    ap.add_argument("--out", default="tta_backbone.json")
    args = ap.parse_args()
    classes = load_classes(args.ann)            # reads <ann>/annotations/Class_Index_Detection.txt
    segs = load_segments(os.path.join(args.ann, "annotations", "test", "TH14_Temporal_Annotations_Test",
                                      "annotations", "annotation"), "test", classes)
    files = sorted(glob.glob(os.path.join(args.probs, "*.npz")))
    data = {os.path.basename(f)[:-4]: dict(np.load(f)) for f in files}
    vids = sorted(data)
    keys = sorted(data[vids[0]])
    combos = sorted({tuple(k.split("|")[:2]) for k in keys})
    seeds = sorted({k.split("|")[2] for k in keys})
    ys, ms = {}, {}
    for v in vids:
        T = len(next(iter(data[v].values())))
        ys[v], ms[v] = step_labels(T, segs.get(v, []), len(classes))
    print(f"{len(vids)} videos, {len(combos)} variant/stream pairs, seeds {seeds}")
    res = {}
    for var, stream in combos:
        per = []
        for s in seeds:
            probs = {v: data[v][f"{var}|{stream}|{s}"].astype(np.float32) for v in vids}
            cmask = {}
            for v in vids:
                T = len(probs[v])
                if stream == "clean":
                    cmask[v] = np.zeros(T, bool)
                elif stream.startswith("switch_"):
                    cmask[v] = np.arange(T) >= int(T * 0.5)
                else:
                    cmask[v] = np.ones(T, bool)
            per.append({"mAP": map_score(probs, ys, ms, vids),
                        **diagnostics(probs, ys, ms, cmask, vids)})
        ks = [k for k in per[0] if isinstance(per[0][k], float)]
        r = {k: float(np.mean([p[k] for p in per])) for k in ks}
        r["mAP_std"] = float(np.std([p["mAP"] for p in per]))
        res.setdefault(var, {})[stream] = r
        extra = "".join(f"  {k[4:-6]} {r[k]:5.1f}" for k in ("mAP_clean_steps", "mAP_corrupted_steps")
                        if k in r and stream.startswith("switch_"))
        print(f"{var:<9}{stream:<22} mAP {r['mAP']:5.1f} ± {r['mAP_std']:.1f}  "
              f"bg pred {r['pred_bg_pct']:4.1f}%{extra}", flush=True)
    with open(args.out, "w") as f:
        json.dump({"videos": len(vids), "results": res}, f, indent=2)


if __name__ == "__main__":
    main()
