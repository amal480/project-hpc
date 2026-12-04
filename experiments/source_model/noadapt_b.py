"""No-adaptation numbers with source model (b) (decided 2026-11-30), next to frozen K400.

Heads, each with the normalisation it was trained with:
  joint   ckpt_b_head_s0.pt + head_a_norm.npz          on data/features_b   (main head)
  fresh   head_b_s{0,1,2}.pt + head_b_norm.npz          on data/features_b   (mean +- std over 3)
  k400    head_k400_newsplit_s{0,1,2}.pt + its norm     on data/features     (frozen K400, new split)
Conditions: test clean + 12 types x levels 3, 5 (212 videos); validation clean + 7 tuning types x levels 3, 5
(all 200 videos, the TTA tuning set; the heads were trained on 180 of them, clean), plus the 20 held-out
videos alone. Per condition: per-step mAP (as common/train_eval.evaluate), predicted background share
(argmax = background) and the true background share.

  .venv/bin/python experiments/source_model/noadapt_b.py [--conds clean]
Writes results/noadapt_b.json and results/noadapt_b.md.
"""
import argparse
import datetime
import json
import os
import sys

import numpy as np
import torch
from sklearn.metrics import average_precision_score

HERE = os.path.dirname(os.path.abspath(__file__))
TTA = HERE
while not os.path.exists(os.path.join(TTA, "SPEC.md")):
    TTA = os.path.dirname(TTA)
sys.path.insert(0, os.path.join(TTA, "common"))
sys.path.insert(0, os.path.join(TTA, "experiments", "features"))
from train_eval import GRUHead, load_classes, load_segments, step_labels   # noqa: E402
from check_map import environment                                          # noqa: E402
import corruptions as C                                                    # noqa: E402

OUT = os.path.join(HERE, "out")
DATA = os.path.join(TTA, "data")


def heads():
    def h(path, norm, feat):
        return {"head": os.path.join(OUT, path), "norm": os.path.join(OUT, norm), "feat": os.path.join(DATA, feat)}
    return {"joint": [h("ckpt_b_head_s0.pt", "head_a_norm.npz", "features_b")],
            "fresh": [h(f"head_b_s{s}.pt", "head_b_norm.npz", "features_b") for s in range(3)],
            "k400": [h(f"head_k400_newsplit_s{s}.pt", "head_k400_newsplit_norm.npz", "features") for s in range(3)]}


@torch.no_grad()
def probs(net, x, mu, sd):
    xt = (torch.tensor(x, device="cuda").float()[None] - mu) / sd
    return net(xt)[0][0].softmax(-1).cpu().numpy()


def score(P, Y):
    aps = [average_precision_score(Y[:, c], P[:, c]) for c in range(1, Y.shape[1]) if Y[:, c].sum() > 0]
    pred = P.argmax(1)
    return {"mAP": 100 * float(np.mean(aps)), "pred_bg_pct": 100 * float((pred == 0).mean()),
            "gt_bg_pct": 100 * float((Y[:, 0] > 0).mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conds", default="", help="restrict to these conditions (comma-separated), e.g. clean")
    a = ap.parse_args()
    only = set(filter(None, a.conds.split(",")))
    classes = load_classes(DATA)
    ann = os.path.join(DATA, "annotations")
    segs = {"test": load_segments(os.path.join(ann, "test", "TH14_Temporal_Annotations_Test", "annotations",
                                               "annotation"), "test", classes),
            "val": load_segments(os.path.join(ann, "validation", "annotation"), "val", classes)}
    cdir = os.path.join(DATA, "features_b", "feat_last", "clean")
    vids = {"test": sorted(f[:-4] for f in os.listdir(cdir) if f.startswith("video_test_")),
            "val": sorted(f[:-4] for f in os.listdir(cdir) if f.startswith("video_validation_"))}
    held = sorted(l.strip() for l in open(os.path.join(TTA, "splits", "heldout20.txt")) if l.strip())
    conds = {"test": C.conditions("test"), "val": C.conditions("validation")}
    H = heads()
    nets = {}
    for k, hs in H.items():
        nets[k] = []
        for h in hs:
            net = GRUHead(2048, len(classes) + 1).cuda()
            net.load_state_dict(torch.load(h["head"], map_location="cuda", weights_only=True))
            z = np.load(h["norm"])
            nets[k].append((net.eval(), torch.tensor(z["mu"], device="cuda"), torch.tensor(z["sd"], device="cuda"),
                            h["feat"]))
    res = {"env": environment(), "date": datetime.datetime.now().isoformat(timespec="seconds"),
           "heads": H, "split_file": "splits/heldout20.txt", "test": {}, "val": {}, "val_heldout": {}}
    for split in ("test", "val"):
        for cond in conds[split]:
            if only and cond not in only:
                continue
            row, row_h = {}, {}
            for k, lst in nets.items():
                rs, rs_h = [], []
                for net, mu, sd, feat in lst:
                    Ps, Ys, Ph, Yh = [], [], [], []
                    for v in vids[split]:
                        x = np.load(os.path.join(feat, "feat_last", cond, v + ".npy"))
                        y, m = step_labels(len(x), segs[split].get(v, []), len(classes))
                        p = probs(net, x, mu, sd)
                        Ps.append(p[m]); Ys.append(y[m])
                        if split == "val" and v in held:
                            Ph.append(p[m]); Yh.append(y[m])
                    rs.append(score(np.concatenate(Ps), np.concatenate(Ys)))
                    if split == "val":
                        rs_h.append(score(np.concatenate(Ph), np.concatenate(Yh)))
                row[k] = rs
                if split == "val":
                    row_h[k] = rs_h
            res[split][cond] = row
            if split == "val":
                res["val_heldout"][cond] = row_h
            j, f, k4 = row["joint"][0], [r["mAP"] for r in row["fresh"]], [r["mAP"] for r in row["k400"]]
            print(f"{split:4s} {cond:20s} joint {j['mAP']:5.1f} (bg {j['pred_bg_pct']:5.1f}% / gt {j['gt_bg_pct']:.1f}%)  "
                  f"fresh {np.mean(f):5.1f} +- {np.std(f):.1f}  k400 {np.mean(k4):5.1f} +- {np.std(k4):.1f}", flush=True)
    json.dump(res, open(os.path.join(HERE, "results", "noadapt_b.json"), "w"), indent=1)
    write_md(res)


def write_md(res):
    def cells(row):
        j = row["joint"][0]
        f = [r["mAP"] for r in row["fresh"]]
        k = [r["mAP"] for r in row["k400"]]
        fb = np.mean([r["pred_bg_pct"] for r in row["fresh"]])
        kb = np.mean([r["pred_bg_pct"] for r in row["k400"]])
        return (f"{j['mAP']:.1f} | {np.mean(f):.1f} ± {np.std(f):.1f} | {np.mean(k):.1f} ± {np.std(k):.1f} | "
                f"{j['pred_bg_pct']:.1f} | {fb:.1f} | {kb:.1f} | {j['gt_bg_pct']:.1f}")
    hdr = ("| Condition | joint (b) mAP | fresh GRU (b) mAP | K400 mAP | joint pred bg % | fresh pred bg % | "
           "K400 pred bg % | true bg % |", "|---|---|---|---|---|---|---|---|")
    L = ["# No-adaptation numbers, source (b)", "",
         "joint = seed-0 joint head (main); fresh = 3 fresh-GRU heads on the (b) features (mean ± std); K400 = "
         "frozen K400 + GRU, new split, 3 seeds. pred bg % = share of valid steps whose argmax is background.", ""]
    for split, title in (("test", "Test (212 videos)"), ("val", "Validation (all 200 videos)"),
                         ("val_heldout", "Validation, 20 held-out videos")):
        if not res[split]:
            continue
        L += [f"## {title}: per condition", "", *hdr]
        for c, row in res[split].items():
            L.append(f"| {c} | {cells(row)} |")
        types = sorted({c.rsplit('_s', 1)[0] for c in res[split] if c != "clean"},
                       key=lambda t: C.TEST_TYPES.index(t))
        if types:
            L += ["", f"## {title}: per corruption type (mean of levels 3 and 5)", "",
                  "| Type | joint (b) mAP | fresh GRU (b) mAP | K400 mAP | joint pred bg % | true bg % |",
                  "|---|---|---|---|---|---|"]
            for t in types:
                rows = [res[split][f"{t}_s{lv}"] for lv in C.LEVELS if f"{t}_s{lv}" in res[split]]
                j = np.mean([r["joint"][0]["mAP"] for r in rows])
                f = np.mean([np.mean([x["mAP"] for x in r["fresh"]]) for r in rows])
                k = np.mean([np.mean([x["mAP"] for x in r["k400"]]) for r in rows])
                jb = np.mean([r["joint"][0]["pred_bg_pct"] for r in rows])
                gb = np.mean([r["joint"][0]["gt_bg_pct"] for r in rows])
                L.append(f"| {t} | {j:.1f} | {f:.1f} | {k:.1f} | {jb:.1f} | {gb:.1f} |")
            for lv in C.LEVELS:
                cs = [f"{t}_s{lv}" for t in types if f"{t}_s{lv}" in res[split]]
                L.append(f"| **mean, level {lv}** | {np.mean([res[split][c]['joint'][0]['mAP'] for c in cs]):.1f} | "
                         f"{np.mean([np.mean([x['mAP'] for x in res[split][c]['fresh']]) for c in cs]):.1f} | "
                         f"{np.mean([np.mean([x['mAP'] for x in res[split][c]['k400']]) for c in cs]):.1f} | "
                         f"{np.mean([res[split][c]['joint'][0]['pred_bg_pct'] for c in cs]):.1f} | "
                         f"{np.mean([res[split][c]['joint'][0]['gt_bg_pct'] for c in cs]):.1f} |")
        L.append("")
    open(os.path.join(HERE, "results", "noadapt_b.md"), "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
