"""Step 0b: per-condition table of group 1 (saved outputs only, no GPU)."""
import json, os
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "../../ours_tta2/results/test_g1_persistent_s5.json")
OUT = os.path.join(HERE, "../results/group1_per_condition.md")
d = json.load(open(SRC))["rows"]
conds = list(d)
rows = [("noadapt", "NoAdapt"), ("ours", "Ours (group 1)"), ("bnprior16", "BN-prior N=16")]
clean_na = d["clean"]["noadapt"]["all"]["mAP"]
L = ["# Group 1 per condition: NoAdapt, Ours, BN-prior N=16",
     "", "From `experiments/ours_tta2/results/test_g1_persistent_s5.json` (212 test videos, persistent, level 5).",
     "Recovered % = (row mAP - NoAdapt mAP) / (NoAdapt clean mAP - NoAdapt mAP) x 100, per condition; "
     "not defined for clean. Acc = accuracy, CBA = class-balanced accuracy, bg = predicted background % "
     f"(true background {d['clean']['noadapt']['all']['true_bg_pct']:.1f}%).", ""]
hdr = "| Condition |" + "".join(f" {n} mAP | Acc | CBA | bg % | recovered % |" for _, n in rows)
L += [hdr, "|---|" + "---|" * (5 * len(rows))]
acc = {k: [] for k, _ in rows}
for c in conds:
    na = d[c]["noadapt"]["all"]["mAP"]
    cells = []
    for k, _ in rows:
        a = d[c][k]["all"]
        rec = None if c == "clean" else (a["mAP"] - na) / (clean_na - na) * 100
        if c != "clean": acc[k].append((a["mAP"], a["accuracy"], a["class_balanced_accuracy"], a["pred_bg_pct"], rec))
        cells.append(f" {a['mAP']:.2f} | {a['accuracy']:.1f} | {a['class_balanced_accuracy']:.1f} | {a['pred_bg_pct']:.1f} | "
                     + ("-" if rec is None else f"{rec:+.1f}") + " |")
    L.append(f"| {c} |" + "".join(cells))
cells = []
for k, _ in rows:
    m = [sum(x[i] for x in acc[k]) / len(acc[k]) for i in range(5)]
    cells.append(f" **{m[0]:.2f}** | {m[1]:.1f} | {m[2]:.1f} | {m[3]:.1f} | {m[4]:+.1f} |")
L.append("| **mean of 12** |" + "".join(cells))
L += ["", "Mean recovered % is the mean of the 12 per-condition values (not computed from the mean mAP)."]
open(OUT, "w").write("\n".join(L) + "\n")
print("\n".join(L))
