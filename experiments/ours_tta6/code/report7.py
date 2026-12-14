"""results/REPORT.md for ours_tta6 (written from the JSON files in results/)."""
import os
import time

from c6 import BASE, CANDIDATES, DEV_CONDS, FLAG_DROP, FOLDS, NAMES, ORDER, RES6, code_hash6, sha256
from c5 import jload


def f2(x):
    return "-" if x is None else f"{x:.2f}"


def write(status, reason, frozen, gpu):
    cfg = jload(frozen, {})
    ch, sm, R, lat = (jload(os.path.join(RES6, x), {}) for x in ("checks.json", "smoke.json", "results.json", "latency.json"))
    L = ["# ours_tta6: held-out corruption development (Boost vs Boost-ML, Smooth, Smooth-ML)", "",
         f"Written {time.strftime('%F %T')} (container clock, UTC). Status **{status}**" + (f": {reason}" if reason else "") + ".", "",
         f"Design: `experiments/ours_tta6/results/DESIGN.md`. Frozen config SHA-256 `{sha256(frozen) if cfg else '-'}`; code "
         f"`{code_hash6()[:12]}`. GPU {gpu}. Validation videos only (each fold model on its 50 unseen validation videos); "
         "4 development corruptions at level 5, none of them a test corruption; no test video, no test corruption.", ""]
    if cfg:
        d = cfg["data"]
        L += ["Corruptions: " + "; ".join(f"`{c}` {d['sources'][c.rsplit('_s', 1)[0]]}, parameter {d['params'][c.rsplit('_s', 1)[0]]}"
                                          for c in DEV_CONDS) + ".", "", "Example frames (middle step of the shortest fold0 unseen "
              "video): `results/examples/*.png`.", ""]
    L += ["## 1. Checks", ""]
    if ch.get("tests"):
        L += ["| Check | Result | Detail |", "|---|---|---|"] + [f"| {k} | {'pass' if v['pass'] else '**FAIL**'} | {v['detail']} |"
                                                              for k, v in ch["tests"].items()]
    else:
        L.append("Not run.")
    L += ["", "## 2. Smoke test and time estimate", ""]
    if sm:
        L += [f"fold0, videos {', '.join(sm['videos'])}, every development corruption. Estimate **{sm['estimate_h']:.1f} h** "
              f"({sm['formula']}; GPU {sm['gpu_h']:.1f} h, frame preparation {sm['prep_h_8_workers']:.1f} h with 8 workers, "
              f"pessimistic sum {sm['pessimistic_h']:.1f} h; limit {sm['limit_h']:.0f} h). GPU step with 240 lanes "
              f"{1000 * sm['t_step_full_lanes_s']:.1f} ms; source pass {1000 * sm['t_source_per_frame_s']:.2f} ms per frame.", "",
              "| Corruption | Frame preparation s per step (1 worker) | Smoke wall time s |", "|---|---|---|"]
        for c, x in sm["per_corruption"].items():
            L.append(f"| {c} | {x['prep_s_per_step']:.3f} | {x['wall_s']:.0f} |")
    else:
        L.append("Not run.")
    if R:
        M = R["mean"]
        L += ["", "## 3. Results (mean of the 4 fold models; each fold's metric on its 50 unseen videos)", ""]
        for k, t in (("mAP", "mAP"), ("accuracy", "Accuracy %"), ("class_balanced_accuracy", "Class-balanced accuracy %"),
                     ("pred_bg_pct", "Predicted background %")):
            L += [f"### {t}", "", "| Row | " + " | ".join(DEV_CONDS) + " | **mean of 4** |", "|---|" + "---|" * (len(DEV_CONDS) + 1)]
            for n in ORDER:
                L.append(f"| {NAMES[n]} | " + " | ".join(f2(M[c][n][k]) for c in DEV_CONDS) + f" | **{f2(M['mean'][n][k])}** |")
            L.append("")
        L += ["### Recovery: row - NoAdapt (mAP points)", "", "| Row | " + " | ".join(DEV_CONDS) + " | mean of 4 |",
              "|---|" + "---|" * (len(DEV_CONDS) + 1)]
        for n in ORDER[1:]:
            L.append(f"| {NAMES[n]} | " + " | ".join(f"{R['recovery'][c][n]:+.2f}" for c in DEV_CONDS) + f" | {R['recovery']['mean'][n]:+.2f} |")
        L += ["", f"### NoAdapt drop below clean (clean = ours_tta5 NoAdapt, same models and videos, mean {list(R['flags'].values())[0]['noadapt_clean']:.2f}); "
              f"flag if < {FLAG_DROP:.0f} mAP", "", "| Corruption | NoAdapt | Drop | Flag |", "|---|---|---|---|"]
        for c, x in R["flags"].items():
            L.append(f"| {c} | {x['noadapt']:.2f} | {x['drop']:.2f} | {'**FLAG: barely drops** (kept; the rule stays as written)' if x['flag'] else '-'} |")
        L += ["", "## 4. Selection rule", "",
              f"Score = mAP averaged over the 4 development corruptions and the 4 folds. Gain vs Boost with a paired bootstrap over "
              f"the 200 (fold, video) pairs ({R['boot_draws']:,} draws, seed {R['boot_seed']}, same draws for every row; draws with an "
              f"empty fold: {R['boot_draws_with_an_empty_fold']}). A row replaces Boost only if the 95% CI lower bound of its gain is > 0.", "",
              "| Row | Score | Gain vs Boost | 95% CI | CI lower bound > 0 |", "|---|---|---|---|---|",
              f"| Boost | {M['mean'][BASE]['mAP']:.2f} | - | - | - |"]
        for n in CANDIDATES:
            b = R["bootstrap"][n]
            L.append(f"| {NAMES[n]} | {b['score']:.2f} | {b['gain']:+.2f} | [{b['ci95'][0]:+.2f}, {b['ci95'][1]:+.2f}] | {'yes' if b['qualifies'] else 'no'} |")
        L += ["", f"**Outcome of the rule: {R['outcome']}.**", "",
              "## 5. Alarm coverage (steps after the warm-up, mean of 4 folds)", "",
              "Boost / Boost-ML: share of steps at level mild / strong. Smooth rows: 'mild' = 8 < N < 16, 'strong' = N = 8, and mean N.", "",
              "| Corruption | Boost mild % | Boost strong % | Boost-ML mild % | Boost-ML strong % | Smooth mean N | Smooth-ML mean N | "
              "Smooth mild / strong % | Smooth-ML mild / strong % |", "|---|---|---|---|---|---|---|---|---|"]
        for c in DEV_CONDS:
            a = R["alarm_mean"][c]
            L.append(f"| {c} | {a['bnprior_boost']['mild_pct']:.1f} | {a['bnprior_boost']['strong_pct']:.1f} | {a['boost_ml']['mild_pct']:.1f} | "
                     f"{a['boost_ml']['strong_pct']:.1f} | {a['smooth']['mean_N']:.2f} | {a['smooth_ml']['mean_N']:.2f} | "
                     f"{a['smooth']['mild_pct']:.1f} / {a['smooth']['strong_pct']:.1f} | {a['smooth_ml']['mild_pct']:.1f} / {a['smooth_ml']['strong_pct']:.1f} |")
        L += ["", "## 6. Per fold", ""]
        for c in DEV_CONDS:
            L += [f"### {c}", "", "| Row | " + " | ".join(f"{f} mAP" for f in FOLDS) + " | " + " | ".join(f"{f} acc / cb-acc / bg %" for f in FOLDS) + " |",
                  "|---|" + "---|" * (2 * len(FOLDS))]
            for n in ORDER:
                P = R["per_fold"][c]
                L.append(f"| {NAMES[n]} | " + " | ".join(f2(P[f][n]["mAP"]) for f in FOLDS) + " | " +
                         " | ".join(f"{P[f][n]['accuracy']:.1f} / {P[f][n]['class_balanced_accuracy']:.1f} / {P[f][n]['pred_bg_pct']:.1f}" for f in FOLDS) + " |")
            L += ["", "| Alarm | " + " | ".join(FOLDS) + " |", "|---|" + "---|" * len(FOLDS)]
            for n, k in (("bnprior_boost", "mild_pct"), ("bnprior_boost", "strong_pct"), ("boost_ml", "mild_pct"), ("boost_ml", "strong_pct"),
                         ("smooth", "mean_N"), ("smooth_ml", "mean_N")):
                L.append(f"| {NAMES[n]} {k} | " + " | ".join(f"{R['alarm'][c][f][n][k]:.2f}" for f in FOLDS) + " |")
            L.append("")
    else:
        L += ["", "## 3. Results", "", "Not run."]
    L += ["", "## 7. Latency (batch 1, ms per step)", ""]
    if lat:
        L += [f"{lat['includes']} Model {lat['model']}, {lat['condition']} frames of {lat['video']}; 1,000 steps after 100 warm-up steps. "
              f"GPU load before: {lat['gpu_before']}; after: {lat['gpu_after']}.", "", "| Row | p50 | p95 | p99 | max |", "|---|---|---|---|---|"]
        for n, x in lat["rows"].items():
            L.append(f"| {NAMES[n]} | {x['p50']:.1f} | {x['p95']:.1f} | {x['p99']:.1f} | {x['max']:.1f} |")
    else:
        L.append("Not run.")
    L += ["", "Report and stop: no test-video runs. Safe to commit: `experiments/ours_tta6/code/`, `reference_src/` and `results/`; never `out/`."]
    open(os.path.join(RES6, "REPORT.md"), "w").write("\n".join(L) + "\n")
