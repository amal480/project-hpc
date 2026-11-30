"""GRU head training and no-adaptation mAP (SPEC.md §8 checks 3 and 4; train.md source-model heads).

Reuses common/train_eval.py unchanged (labels, GRU head, training, per-step mAP, hyper-parameters, seeds 0..2).
The held-out split is read from a file (--split-file); it is never re-derived in code (train.md Step 0):
  splits/heldout20.txt                    new split, all 20 classes (default)
  splits/old_heldout20_randomstate0.txt   old split of SPEC checks 3-4 ("K400, old split")
Training videos = the other validation videos (checked against splits/train180.txt for the new split).
Labels use T from the feature files (len(x)).

Usage (inside the container, from ~/tta):
  # train.md: clean only, any features folder, outputs under a name
  .venv/bin/python experiments/features/check_map.py --kind feat_last --clean-only --name k400 \
      --feat data/features --out experiments/source_model/results --heads experiments/source_model/out
  # SPEC checks 3-4 as first run (old split, all 25 test conditions)
  .venv/bin/python experiments/features/check_map.py --kind feat_last --split-file splits/old_heldout20_randomstate0.txt
Outputs: <out>/check_map_<name>.json, <heads>/head_<name>_s<seed>.pt, <heads>/head_<name>_norm.npz (mu, sd).
<name> defaults to --kind (the old file names).
"""
import argparse
import datetime
import glob
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
TTA = HERE
while not os.path.exists(os.path.join(TTA, "SPEC.md")):
    TTA = os.path.dirname(TTA)
sys.path.insert(0, os.path.join(TTA, "common"))
sys.path.insert(0, HERE)
import corruptions as C                                            # noqa: E402
from train_eval import evaluate, load_classes, load_segments, step_labels, train_head   # noqa: E402

OLD_CLEAN = {"feat_last": 51.8, "feat_centre": 50.2}               # laptop features, old split
SPLITS = os.path.join(TTA, "splits")
OLD_SPLIT = os.path.join(SPLITS, "old_heldout20_randomstate0.txt")


def environment():
    """Environment block required by ~/tta/CLAUDE.md at the top of every results JSON."""
    import cv2
    return {"python": sys.version.split()[0], "torch": torch.__version__, "cuda": torch.version.cuda,
            "numpy": np.__version__, "opencv": cv2.__version__, "gpu": torch.cuda.get_device_name(0)}


def read_split(path, val_vids):
    """(held-out, train) from a split file; train = the other validation videos."""
    held = [l.strip() for l in open(path) if l.strip()]
    assert len(set(held)) == len(held) and set(held) <= set(val_vids), f"bad split file {path}"
    train = [v for v in val_vids if v not in set(held)]
    tfile = os.path.join(os.path.dirname(path), "train180.txt")
    if os.path.basename(path) == "heldout20.txt" and os.path.exists(tfile):
        assert [l.strip() for l in open(tfile) if l.strip()] == train, "train180.txt does not match heldout20.txt"
    return sorted(held), train


def split_info(path):
    rel = os.path.relpath(os.path.abspath(path), TTA)
    return {"split_file": rel, "split_sha256": hashlib.sha256(open(path, "rb").read()).hexdigest(),
            "split_label": "K400, old split" if os.path.abspath(path) == OLD_SPLIT else "new split (train.md Step 0)"}


def feat_info(feat):
    m = os.path.join(feat, "meta.json")
    if not os.path.exists(m):
        return {"feat": os.path.relpath(os.path.abspath(feat), TTA)}
    meta = json.load(open(m))
    return {"feat": os.path.relpath(os.path.abspath(feat), TTA), "feat_spec_sha256": meta.get("spec_sha256"),
            "feat_backbone": meta.get("backbone")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True, choices=["feat_last", "feat_centre"])
    ap.add_argument("--feat", default=os.path.join(TTA, "data", "features"), help="features folder")
    ap.add_argument("--data", default=os.path.join(TTA, "data"))
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    ap.add_argument("--heads", default=os.path.join(HERE, "out", "heads"))
    ap.add_argument("--split-file", default=os.path.join(SPLITS, "heldout20.txt"))
    ap.add_argument("--clean-only", action="store_true", help="evaluate clean test only")
    ap.add_argument("--name", default="", help="output name (default: --kind)")
    # same defaults as common/train_eval.py
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--clip", type=int, default=128)
    ap.add_argument("--warm", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--conditions", default="",
                    help="only (re-)evaluate these test conditions with the saved heads (--heads) and update the "
                         "results JSON in place; replaced entries are kept under 'superseded'")
    args = ap.parse_args()
    args.name = args.name or args.kind
    if args.conditions:
        return update_conditions(args)
    os.makedirs(args.out, exist_ok=True)
    os.makedirs(args.heads, exist_ok=True)

    classes = load_classes(args.data)
    val_segs = load_segments(os.path.join(args.data, "annotations", "validation", "annotation"), "val", classes)
    test_segs = load_segments(os.path.join(args.data, "annotations", "test", "TH14_Temporal_Annotations_Test",
                                           "annotations", "annotation"), "test", classes)
    cdir = os.path.join(args.feat, args.kind, "clean")
    val_vids = sorted(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(cdir, "video_validation_*.npy")))
    test_vids = sorted(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(cdir, "video_test_*.npy")))
    held_vids, train_vids = read_split(args.split_file, val_vids)

    def load(cond, vids):
        return {v: np.load(os.path.join(args.feat, args.kind, cond, v + ".npy")).astype(np.float32) for v in vids}

    def labelled(xs, segs):
        ys, ms = {}, {}
        for v, x in xs.items():
            ys[v], ms[v] = step_labels(len(x), segs.get(v, []), len(classes))
        return ys, ms

    tr_x = load("clean", train_vids); tr_y, tr_m = labelled(tr_x, val_segs)
    he_x = load("clean", held_vids); he_y, he_m = labelled(he_x, val_segs)
    allf = np.concatenate(list(tr_x.values()))
    mu_np, sd_np = allf.mean(0), np.sqrt(allf.var(0) + 1e-6)
    mu = torch.tensor(mu_np, device="cuda")
    sd = torch.tensor(sd_np, device="cuda")
    np.savez(os.path.join(args.heads, f"head_{args.name}_norm.npz"), mu=mu_np, sd=sd_np)
    print(f"{args.name} ({args.kind}, {args.feat}): train {len(train_vids)}, held-out {len(held_vids)}, "
          f"test {len(test_vids)} videos; split {args.split_file}", flush=True)

    nets, held = [], []
    for seed in range(args.seeds):
        t0 = time.time()
        net, hm = train_head(tr_x, tr_y, tr_m, (he_x, he_y, he_m), args, mu, sd, seed)
        nets.append(net); held.append(hm)
        torch.save(net.state_dict(), os.path.join(args.heads, f"head_{args.name}_s{seed}.pt"))
        print(f"seed {seed}: held-out mAP {hm:.1f} ({time.time() - t0:.0f}s)", flush=True)

    res = {"env": environment(), "name": args.name, "kind": args.kind, "date": datetime.date.today().isoformat(),
           **split_info(args.split_file), **feat_info(args.feat),
           "seeds": args.seeds, "train_videos": len(train_vids), "heldout_videos": held_vids,
           "test_videos": len(test_vids), "held_out_mAP": held,
           "held_out_mAP_mean": float(np.mean(held)), "held_out_mAP_std": float(np.std(held)),
           "hyper": {k: getattr(args, k) for k in ("epochs", "iters", "batch", "clip", "warm", "lr")},
           "old_clean_mAP": OLD_CLEAN[args.kind], "conditions": {}}
    conds = ["clean"] if args.clean_only else C.conditions("test")
    for cond in conds:
        x = load(cond, test_vids); y, m = labelled(x, test_segs)
        maps = [evaluate(net, x, y, m, mu, sd)["mAP"] for net in nets]
        res["conditions"][cond] = {"mAP_mean": float(np.mean(maps)), "mAP_std": float(np.std(maps)), "per_seed": maps}
        print(f"  {cond:20s} mAP {np.mean(maps):5.1f} +- {np.std(maps):.1f}  " + " ".join(f"{v:.1f}" for v in maps),
              flush=True)
        del x, y, m

    clean = res["conditions"]["clean"]["mAP_mean"]
    for r in res["conditions"].values():
        r["drop_vs_clean"] = r["mAP_mean"] - clean
    path = os.path.join(args.out, f"check_map_{args.name}.json")
    json.dump(res, open(path, "w"), indent=2)

    print(f"\n{args.name}: held-out mAP {np.mean(held):.1f} +- {np.std(held):.1f}, "
          f"clean test mAP {clean:.1f} +- {res['conditions']['clean']['mAP_std']:.1f}")
    if not args.clean_only:
        print(f"CHECK 4 ({args.kind}): no-adaptation mAP, mean of {args.seeds} seeds")
        print(f"{'corruption':16s} {'level 3':>8s} {'level 5':>8s}   (drop vs clean)")
        for t in C.TEST_TYPES:
            a, b = res["conditions"][f"{t}_s3"], res["conditions"][f"{t}_s5"]
            print(f"{t:16s} {a['mAP_mean']:8.1f} {b['mAP_mean']:8.1f}   ({a['drop_vs_clean']:+.1f} / {b['drop_vs_clean']:+.1f})")
        for lv in C.LEVELS:
            print(f"mean of 12 at level {lv}: "
                  f"{np.mean([res['conditions'][f'{t}_s{lv}']['mAP_mean'] for t in C.TEST_TYPES]):.1f}")
    print(f"saved {path}")


def update_conditions(args):
    """Evaluate the saved heads (same seeds, same clean normalisation) on some conditions only."""
    from train_eval import GRUHead
    path = os.path.join(args.out, f"check_map_{args.name}.json")
    res = json.load(open(path))
    split = os.path.join(TTA, res["split_file"]) if "split_file" in res else OLD_SPLIT   # old results: old split
    classes = load_classes(args.data)
    test_segs = load_segments(os.path.join(args.data, "annotations", "test", "TH14_Temporal_Annotations_Test",
                                           "annotations", "annotation"), "test", classes)
    cdir = os.path.join(args.feat, args.kind, "clean")
    val_vids = sorted(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(cdir, "video_validation_*.npy")))
    test_vids = sorted(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(cdir, "video_test_*.npy")))
    held, train_vids = read_split(split, val_vids)
    allf = np.concatenate([np.load(os.path.join(cdir, v + ".npy")).astype(np.float32) for v in train_vids])
    mu = torch.tensor(allf.mean(0), device="cuda")
    sd = torch.tensor(np.sqrt(allf.var(0) + 1e-6), device="cuda")
    nets = []
    for seed in range(res["seeds"]):
        net = GRUHead(allf.shape[1], len(classes) + 1).cuda()
        net.load_state_dict(torch.load(os.path.join(args.heads, f"head_{args.name}_s{seed}.pt"), weights_only=True))
        nets.append(net)
    # sanity: the reloaded heads must reproduce the stored clean mAP
    conds = ["clean"] + [c for c in args.conditions.split(",") if c]
    clean = res["conditions"]["clean"]["mAP_mean"]
    for cond in conds:
        xs = {v: np.load(os.path.join(args.feat, args.kind, cond, v + ".npy")).astype(np.float32) for v in test_vids}
        ys, ms = {}, {}
        for v, x in xs.items():
            ys[v], ms[v] = step_labels(len(x), test_segs.get(v, []), len(classes))
        maps = [evaluate(net, xs, ys, ms, mu, sd)["mAP"] for net in nets]
        r = {"mAP_mean": float(np.mean(maps)), "mAP_std": float(np.std(maps)), "per_seed": maps,
             "drop_vs_clean": float(np.mean(maps)) - clean,
             "evaluated": datetime.date.today().isoformat()}
        if cond == "clean":
            print(f"  clean (reloaded heads): {r['mAP_mean']:.2f}  stored: {clean:.2f}", flush=True)
            assert abs(r["mAP_mean"] - clean) < 0.05, "reloaded heads do not reproduce the stored clean mAP"
            continue
        if cond in res["conditions"]:
            res.setdefault("superseded", {})[cond] = res["conditions"][cond]
        res["conditions"][cond] = r
        print(f"  {cond:20s} mAP {r['mAP_mean']:5.1f} +- {r['mAP_std']:.1f}  ({r['drop_vs_clean']:+.1f} vs clean)  "
              + " ".join(f"{v:.1f}" for v in maps), flush=True)
    res.setdefault("env_updates", []).append({"date": datetime.date.today().isoformat(),
                                              "conditions": conds[1:], "env": environment()})
    json.dump(res, open(path, "w"), indent=2)
    print(f"updated {path}")


if __name__ == "__main__":
    main()
