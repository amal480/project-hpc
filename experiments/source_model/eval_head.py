"""Evaluate a saved GRU head on stored clean features: held-out (split file) and clean test mAP.

Used for the joint stage-2 head (train.md, after the full run): ckpt_b_head_s0.pt with the stage-1 mu/sd on the
(b) features. Same evaluate() as check_map.py (common/train_eval.py).

  .venv/bin/python experiments/source_model/eval_head.py --feat data/features_b --head out/ckpt_b_head_s0.pt \
      --norm out/head_a_norm.npz --name joint_b_s0
"""
import argparse
import datetime
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
TTA = HERE
while not os.path.exists(os.path.join(TTA, "SPEC.md")):
    TTA = os.path.dirname(TTA)
sys.path.insert(0, os.path.join(TTA, "common"))
sys.path.insert(0, os.path.join(TTA, "experiments", "features"))
from train_eval import GRUHead, evaluate, load_classes, load_segments, step_labels   # noqa: E402
from check_map import environment, feat_info, read_split, split_info                  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat", required=True)
    ap.add_argument("--head", required=True)
    ap.add_argument("--norm", required=True)
    ap.add_argument("--split-file", default=os.path.join(TTA, "splits", "heldout20.txt"))
    ap.add_argument("--name", required=True)
    a = ap.parse_args()
    data = os.path.join(TTA, "data")
    classes = load_classes(data)
    segs = {"val": load_segments(os.path.join(data, "annotations", "validation", "annotation"), "val", classes),
            "test": load_segments(os.path.join(data, "annotations", "test", "TH14_Temporal_Annotations_Test",
                                               "annotations", "annotation"), "test", classes)}
    cdir = os.path.join(a.feat, "feat_last", "clean")
    val = sorted(f[:-4] for f in os.listdir(cdir) if f.startswith("video_validation_"))
    test = sorted(f[:-4] for f in os.listdir(cdir) if f.startswith("video_test_"))
    held, _ = read_split(a.split_file, val)
    z = np.load(a.norm)
    mu, sd = torch.tensor(z["mu"], device="cuda"), torch.tensor(z["sd"], device="cuda")
    net = GRUHead(2048, len(classes) + 1).cuda()
    net.load_state_dict(torch.load(a.head, map_location="cuda", weights_only=True))
    res = {"env": environment(), "name": a.name, "date": datetime.date.today().isoformat(), "head": a.head,
           "norm": a.norm, **split_info(a.split_file), **feat_info(a.feat)}
    for part, vids, sg in (("heldout", held, segs["val"]), ("test_clean", test, segs["test"])):
        xs = {v: np.load(os.path.join(cdir, v + ".npy")).astype(np.float32) for v in vids}
        ys, ms = {}, {}
        for v, x in xs.items():
            ys[v], ms[v] = step_labels(len(x), sg.get(v, []), len(classes))
        res[f"{part}_mAP"] = evaluate(net, xs, ys, ms, mu, sd)["mAP"]
        print(f"{a.name}: {part} mAP {res[f'{part}_mAP']:.2f} ({len(vids)} videos)", flush=True)
    json.dump(res, open(os.path.join(HERE, "results", f"eval_{a.name}.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
