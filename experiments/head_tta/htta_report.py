"""Tables for PROTOCOL.md section 8 from experiments/head_tta/results/{val,test}/*.json -> results/report.md.

Test tables: per corruption at levels 3 and 5, mean of 12, family means and clean, mAP mean +- std over
3 seeds, for every (method, setting, reset policy), per stream; plus background share, missed-action
rate, false-alarm rate and ECE (means of 12 at each level).
"""
import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from htta_data import FAMILIES, LEVELS, TEST_TYPES                   # noqa: E402
from htta_run import RES                                             # noqa: E402

ROWS = ["noadapt|paper|none", "lame|paper|none", "lame|tuned|none"] + \
       [f"{m}|{s}|{p}" for m in ("tent", "eata", "eatac") for p in ("continual", "episodic") for s in ("paper", "tuned")]


def load(split):
    d = os.path.join(RES, split)
    return [json.load(open(os.path.join(d, f))) for f in sorted(os.listdir(d)) if f.endswith(".json")] \
        if os.path.isdir(d) else []


def main():
    out = ["# Head-level TTA results", ""]
    cpath = os.path.join(RES, "chosen.json")
    if os.path.exists(cpath):
        ch = json.load(open(cpath))
        out += ["## Tuning (validation, seed 0, persistent, 7 types x levels 3+5, mean mAP of 14)", "",
                "| Method | Policy | Chosen setting | val mAP | paper setting val mAP |", "|---|---|---|---|---|"]
        for m in ("lame", "tent", "eata", "eatac"):
            for pol, c in ch[m].items():
                out.append(f"| {m} | {pol} | `{json.dumps(c['hp'])}` | {c['val_mAP_mean14']:.2f} | "
                           f"{c['paper_val_mAP_mean14']:.2f} |")
        val = [r for r in load("val") if r["method"] == "noadapt"]
        if val:
            out.append(f"\nNoAdapt on the same 14 validation conditions: {np.mean([r['mAP'] for r in val]):.2f}\n")

    rs = load("test")
    if not rs:
        out.append("No test results yet.")
    agg = defaultdict(lambda: defaultdict(list))         # (row, stream) -> cond -> [run results]
    for r in rs:
        agg[(f"{r['method']}|{r['setting']}|{r['policy']}", r["stream"])][r["cond"]].append(r)

    def cell(rows, key="mAP"):
        v = [x[key] for x in rows]
        return (float(np.mean(v)), float(np.std(v)), len(v)) if v else (np.nan, np.nan, 0)

    for stream in ("persistent", "switch"):
        for lv in LEVELS:
            cols = TEST_TYPES
            out += [f"## Test, {stream} stream, level {lv}: mAP (mean +- std over seeds)", "",
                    "| Method | " + " | ".join(c.replace("_", " ") for c in cols) + " | **Mean 12** | "
                    + " | ".join(FAMILIES) + (" | clean |" if stream == "persistent" else " |"),
                    "|" + "---|" * (len(cols) + len(FAMILIES) + 2 + (stream == "persistent"))]
            for row in ROWS:
                a = agg.get((row, stream))
                if not a:
                    continue
                per = {t: cell(a.get(f"{t}_s{lv}", [])) for t in cols}
                seeds = sorted({x["seed"] for t in cols for x in a.get(f"{t}_s{lv}", [])})
                m12 = [np.mean([next(x["mAP"] for x in a[f"{t}_s{lv}"] if x["seed"] == s) for t in cols])
                       for s in seeds if all(any(x["seed"] == s for x in a.get(f"{t}_s{lv}", [])) for t in cols)]
                fam = {f: np.mean([per[t][0] for t in ts]) for f, ts in FAMILIES.items()}
                line = f"| {row.replace('|', ' / ')} | " + " | ".join(f"{per[t][0]:.1f} +- {per[t][1]:.1f}" for t in cols)
                line += f" | **{np.mean(m12):.1f} +- {np.std(m12):.1f}** | " if m12 else " | - | "
                line += " | ".join(f"{fam[f]:.1f}" for f in FAMILIES)
                if stream == "persistent":
                    c = cell(a.get("clean", []))
                    line += f" | {c[0]:.1f} +- {c[1]:.1f}"
                out.append(line + " |")
            out += ["", f"Decision-level rates, {stream}, level {lv} (mean over 12 corruptions and seeds):", "",
                    "| Method | pred background % | GT background % | missed action % | false alarm % | ECE % |"
                    + (" mAP clean part | mAP corrupted part |" if stream == "switch" else ""),
                    "|---|---|---|---|---|---|" + ("---|---|" if stream == "switch" else "")]
            for row in ROWS:
                a = agg.get((row, stream))
                if not a:
                    continue
                xs = [x for t in TEST_TYPES for x in a.get(f"{t}_s{lv}", [])]
                if not xs:
                    continue
                f = lambda k: np.mean([x[k] for x in xs if k in x])         # noqa: E731
                line = (f"| {row.replace('|', ' / ')} | {f('pred_bg_pct'):.1f} | {f('gt_bg_pct'):.1f} | "
                        f"{f('missed_action_pct'):.1f} | {f('false_alarm_pct'):.1f} | {f('ece_top1'):.1f} |")
                if stream == "switch":
                    line += f" {f('mAP_clean_part'):.1f} | {f('mAP_corrupted_part'):.1f} |"
                out.append(line)
            out.append("")
    path = os.path.join(RES, "report.md")
    open(path, "w").write("\n".join(out) + "\n")
    print("\n".join(out))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
