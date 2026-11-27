"""SPEC.md section 8, checks 3 and 4: clean and corrupted (no adaptation) mAP on the new features.

Reuses baseline/train_eval.py unchanged (labels, GRU head, training, per-step mAP, hyper-parameters,
seeds 0..2, the same 20 held-out validation videos), so numbers are comparable with the old results:
old clean mAP 51.8 (last frame) and 50.2 (centre frame), mean of 3 seeds.

Labels use T from the feature files (len(x)), i.e. the new step counts.

Usage (inside the container, from ~/tta):
  .venv/bin/python extract/check_map.py --kind feat_last
  .venv/bin/python extract/check_map.py --kind feat_centre
"""
import argparse
import datetime
import glob
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
TTA = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(TTA, "baseline"))
sys.path.insert(0, HERE)
import corruptions as C                                            # noqa: E402
from train_eval import evaluate, load_classes, load_segments, step_labels, train_head   # noqa: E402

OLD_CLEAN = {"feat_last": 51.8, "feat_centre": 50.2}


def environment():
    """Environment block required by ~/tta/CLAUDE.md at the top of every results JSON."""
    import cv2
    return {"python": sys.version.split()[0], "torch": torch.__version__, "cuda": torch.version.cuda,
            "numpy": np.__version__, "opencv": cv2.__version__, "gpu": torch.cuda.get_device_name(0)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True, choices=["feat_last", "feat_centre"])
    ap.add_argument("--feat", default=os.path.join(TTA, "data", "features"))
    ap.add_argument("--data", default=os.path.join(TTA, "data"))
    ap.add_argument("--out", default=os.path.join(TTA, "results"))
    ap.add_argument("--heads", default=os.path.join(TTA, "out", "check_map"))
    # same defaults as baseline/train_eval.py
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
    rng = np.random.RandomState(0)                                 # as train_eval.py
    held_vids = sorted(rng.choice(val_vids, min(20, max(1, len(val_vids) // 10)), replace=False))
    train_vids = [v for v in val_vids if v not in held_vids]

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
    mu = torch.tensor(allf.mean(0), device="cuda")
    sd = torch.tensor(np.sqrt(allf.var(0) + 1e-6), device="cuda")
    print(f"{args.kind}: train {len(train_vids)}, held-out {len(held_vids)}, test {len(test_vids)} videos; "
          f"held-out = {held_vids[:3]}...", flush=True)

    nets, held = [], []
    for seed in range(args.seeds):
        t0 = time.time()
        net, hm = train_head(tr_x, tr_y, tr_m, (he_x, he_y, he_m), args, mu, sd, seed)
        nets.append(net); held.append(hm)
        torch.save(net.state_dict(), os.path.join(args.heads, f"head_{args.kind}_s{seed}.pt"))
        print(f"seed {seed}: held-out mAP {hm:.1f} ({time.time() - t0:.0f}s)", flush=True)

    res = {"env": environment(), "kind": args.kind, "date": datetime.date.today().isoformat(), "seeds": args.seeds,
           "train_videos": len(train_vids), "test_videos": len(test_vids), "held_out_mAP": held,
           "old_clean_mAP": OLD_CLEAN[args.kind], "conditions": {}}
    for cond in C.conditions("test"):
        x = load(cond, test_vids); y, m = labelled(x, test_segs)
        maps = [evaluate(net, x, y, m, mu, sd)["mAP"] for net in nets]
        res["conditions"][cond] = {"mAP_mean": float(np.mean(maps)), "mAP_std": float(np.std(maps)), "per_seed": maps}
        print(f"  {cond:20s} mAP {np.mean(maps):5.1f} +- {np.std(maps):.1f}  " + " ".join(f"{v:.1f}" for v in maps),
              flush=True)
        del x, y, m

    clean = res["conditions"]["clean"]["mAP_mean"]
    for r in res["conditions"].values():
        r["drop_vs_clean"] = r["mAP_mean"] - clean
    path = os.path.join(args.out, f"check_map_{args.kind}.json")
    json.dump(res, open(path, "w"), indent=2)

    print(f"\nCHECK 3 ({args.kind}): clean mAP {clean:.1f} (old {OLD_CLEAN[args.kind]})")
    print(f"CHECK 4 ({args.kind}): no-adaptation mAP, mean of {args.seeds} seeds")
    print(f"{'corruption':16s} {'level 3':>8s} {'level 5':>8s}   (drop vs clean)")
    for t in C.TEST_TYPES:
        a, b = res["conditions"][f"{t}_s3"], res["conditions"][f"{t}_s5"]
        print(f"{t:16s} {a['mAP_mean']:8.1f} {b['mAP_mean']:8.1f}   ({a['drop_vs_clean']:+.1f} / {b['drop_vs_clean']:+.1f})")
    for lv in C.LEVELS:
        print(f"mean of 12 at level {lv}: {np.mean([res['conditions'][f'{t}_s{lv}']['mAP_mean'] for t in C.TEST_TYPES]):.1f}")
    print(f"saved {path}")


def update_conditions(args):
    """Evaluate the saved heads (same seeds, same clean normalisation) on some conditions only."""
    from train_eval import GRUHead
    path = os.path.join(args.out, f"check_map_{args.kind}.json")
    res = json.load(open(path))
    classes = load_classes(args.data)
    val_segs = load_segments(os.path.join(args.data, "annotations", "validation", "annotation"), "val", classes)
    test_segs = load_segments(os.path.join(args.data, "annotations", "test", "TH14_Temporal_Annotations_Test",
                                           "annotations", "annotation"), "test", classes)
    cdir = os.path.join(args.feat, args.kind, "clean")
    val_vids = sorted(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(cdir, "video_validation_*.npy")))
    test_vids = sorted(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(cdir, "video_test_*.npy")))
    held = sorted(np.random.RandomState(0).choice(val_vids, min(20, max(1, len(val_vids) // 10)), replace=False))
    train_vids = [v for v in val_vids if v not in held]
    allf = np.concatenate([np.load(os.path.join(cdir, v + ".npy")).astype(np.float32) for v in train_vids])
    mu = torch.tensor(allf.mean(0), device="cuda")
    sd = torch.tensor(np.sqrt(allf.var(0) + 1e-6), device="cuda")
    nets = []
    for seed in range(res["seeds"]):
        net = GRUHead(allf.shape[1], len(classes) + 1).cuda()
        net.load_state_dict(torch.load(os.path.join(args.heads, f"head_{args.kind}_s{seed}.pt"), weights_only=True))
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
