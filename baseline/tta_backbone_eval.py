"""Tier B evaluation: the trained head (unchanged) on features from a backbone whose
BatchNorm statistics adapt to the test stream (made by extract_bn_adapt.py).

For each variant and stream, mean of the 3 seed heads:
  * mAP over all steps
  * for switch streams, mAP on the clean part and on the corrupted part
  * background share of predictions (collapse check)
"source" = stored features (no adaptation), for reference.

Usage: python tta_backbone_eval.py
Writes results/tta_backbone.json
"""
import argparse
import json
import os
from paths import ROOT

import numpy as np

from common import CONDITIONS, MAIN, RESULTS, labelled, load_feats, load_head, map_score, \
    predict_batch, setup
from stream import make_stream
from tta_head import diagnostics

CORR = CONDITIONS[1:]
STREAMS = ["clean"] + CORR + [f"switch_{c}" for c in CORR]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bn", default=os.path.join(ROOT, "features/bn"))
    ap.add_argument("--variants", nargs="+", default=["source", "ema0.1", "ema0.01", "prior16"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    args = ap.parse_args()
    S = setup()
    vids = S["test_vids"]
    heads = [load_head(MAIN, s) for s in args.seeds]
    clean = load_feats(MAIN, "clean", vids)
    ys, ms = labelled(clean, S["test_segs"], len(S["classes"]))
    res = {}
    for var in args.variants:
        res[var] = {}
        for stream in STREAMS:
            cond = stream.replace("switch_", "")
            if var == "source":
                cor = clean if cond == "clean" else load_feats(MAIN, cond, vids)
                mode = "switch" if stream.startswith("switch_") else "persistent"
                xs, cmask = {}, {}
                for v in vids:
                    xs[v], cmask[v] = make_stream(clean[v], cor[v], mode)
            else:
                xs = {v: np.load(os.path.join(args.bn, var, stream, v + ".npy")).astype(np.float32)
                      for v in vids}
                cmask = {}
                for v in vids:
                    T = len(xs[v])
                    if stream == "clean":
                        cmask[v] = np.zeros(T, bool)
                    elif stream.startswith("switch_"):
                        cmask[v] = np.arange(T) >= int(T * 0.5)
                    else:
                        cmask[v] = np.ones(T, bool)
            per = []
            for head in heads:
                probs = {v: predict_batch(head, xs[v], S["mu"], S["sd"]) for v in vids}
                per.append({"mAP": map_score(probs, ys, ms, vids),
                            **diagnostics(probs, ys, ms, cmask, vids)})
            keys = [k for k in per[0] if isinstance(per[0][k], float)]
            r = {k: float(np.mean([p[k] for p in per])) for k in keys}
            r["mAP_std"] = float(np.std([p["mAP"] for p in per]))
            res[var][stream] = r
            extra = "".join(f"  {k[4:-6]} {r[k]:5.1f}" for k in ("mAP_clean_steps", "mAP_corrupted_steps")
                            if k in r and stream.startswith("switch_"))
            print(f"{var:<9}{stream:<22} mAP {r['mAP']:5.1f} ± {r['mAP_std']:.1f}  "
                  f"bg pred {r['pred_bg_pct']:4.1f}%{extra}", flush=True)
    with open(os.path.join(RESULTS, "tta_backbone.json"), "w") as f:
        json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
