"""Full clean-check table (no GPU): every setting x 4 folds + mean, from results/clean_check.json and the units' meta.json.
Written after the gate stopped the run; reads saved outputs only, changes nothing."""
import json, os
O3 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
cc = json.load(open(os.path.join(O3, "results", "clean_check.json")))
NAMES = {"noadapt": "NoAdapt", "bnprior16": "BN-prior N=16", "v2": "V2 (main)", "v2_average": "V2-average",
         "v2_no_levels": "V2-no-levels", "bnprior_boost": "BN-prior + alarm boost",
         "forced_frame16": "forced: current frame N=16", "forced_frame8": "forced: current frame N=8",
         "forced_average16": "forced: running average N=16", "forced_average8": "forced: running average N=8"}
F = sorted(cc["per_fold"])
lim = {**{n: (x["limit"], x["loss"], "a") for n, x in cc["check_a"].items()}, **{n: (x["limit"], x["loss"], "b") for n, x in cc["check_b"].items()}}
meta = {f: json.load(open(os.path.join(O3, "out", "units", f"clean_{f}", "meta.json"))) for f in F}
def adapted(f, n):
    if n == "noadapt":
        return 0.0
    c = meta[f]["counters"][n]
    tot = sum(c.values())
    return 100 * (tot - c["steps_source"]) / tot
L = ["# Clean check: full table (4 fold models x 50 unseen clean validation videos)", "",
     "Adapted % = share of all steps (warm-up included) that used N > 0, from the run's own step counters. "
     "Alarm on % (after the 8-step warm-up) is the same for every row of a fold, since the alarm uses the source pass.", "",
     "Margin = limit - loss (positive = passed by that much; negative = failed by that much). Limits: (a) 0.5 mAP, (b) 2.0 mAP.", ""]
keys = [("mAP", "mAP", 2), ("Accuracy %", "accuracy", 2), ("Class-balanced accuracy %", "class_balanced_accuracy", 2),
        ("Predicted background %", "pred_bg_pct", 2)]
rows = ["noadapt"] + list(cc["check_a"]) + list(cc["check_b"])
L += ["## Summary (mean of 4 folds)", "", "| Setting | Check | mAP | Loss | Limit | Margin | Pass | Acc % | CB acc % | Pred bg % | Adapted % |",
      "|---|---|---|---|---|---|---|---|---|---|---|"]
mean = lambda n, k: sum(cc["per_fold"][f][n][k] for f in F) / len(F)
for n in rows:
    l = lim.get(n)
    chk = "-" if not l else f"({l[2]})"
    los, li, mg, ps = ("-", "-", "-", "-") if not l else (f"{l[1]:+.2f}", f"{l[0]}", f"{l[0]-l[1]:+.2f}", "yes" if l[1] <= l[0] else "**NO**")
    L.append(f"| {NAMES[n]} | {chk} | {mean(n,'mAP'):.2f} | {los} | {li} | {mg} | {ps} | {mean(n,'accuracy'):.2f} | "
             f"{mean(n,'class_balanced_accuracy'):.2f} | {mean(n,'pred_bg_pct'):.2f} | {sum(adapted(f,n) for f in F)/4:.2f} |")
tb = sum(cc["per_fold"][f]["noadapt"]["true_bg_pct"] for f in F) / 4
L += ["", f"True background share: {tb:.2f}% (mean of folds).", ""]
for title, k, d in keys:
    L += [f"## {title} per fold", "", "| Setting | " + " | ".join(F) + " | mean |", "|---|" + "---|" * (len(F) + 1)]
    for n in rows:
        L.append(f"| {NAMES[n]} | " + " | ".join(f"{cc['per_fold'][f][n][k]:.{d}f}" for f in F) + f" | {mean(n,k):.{d}f} |")
    L.append("")
L += ["## Adapted % per fold", "", "| Setting | " + " | ".join(F) + " | mean |", "|---|" + "---|" * (len(F) + 1)]
for n in rows:
    L.append(f"| {NAMES[n]} | " + " | ".join(f"{adapted(f,n):.2f}" for f in F) + f" | {sum(adapted(f,n) for f in F)/4:.2f} |")
L += ["", "## Alarm on clean unseen video per fold (after warm-up)", "", "| Fold | On % | Mild % | Strong % | Starts per hour |", "|---|---|---|---|---|"]
for f in F:
    a = cc["per_fold"][f]["alarm"]
    L.append(f"| {f} | {a['on_pct']:.2f} | {a['mild_pct']:.2f} | {a['strong_pct']:.2f} | {a['starts_per_hour']:.1f} |")
a = cc["alarm_mean"]
L.append(f"| mean | {a['on_pct']:.2f} | {a['mild_pct']:.2f} | {a['strong_pct']:.2f} | {a['starts_per_hour']:.1f} |")
open(os.path.join(O3, "results", "clean_check_full.md"), "w").write("\n".join(L) + "\n")
print("\n".join(L))
