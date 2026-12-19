"""results/REPORT.md for upper_bound (from the JSON files in results/)."""
import os
import time

from ub import CONDS, FROZEN, NAMES, RESU, code_hash, jload, sha256

ROWS = ["source", "bnprior16", "bnprior_boost", "smooth_ml", "A", "B"]


def f2(x):
    return "-" if x is None else f"{x:.2f}"


def write(status, reason):
    cfg = jload(FROZEN, {})
    R = jload(os.path.join(RESU, "test_results.json"), {})
    L = ["# upper_bound: reference models trained with labels (NOT test-time adaptation)", "",
         f"Written {time.strftime('%F %T')} (container clock, UTC). Status **{status}**" + (f": {reason}" if reason else "") + ".", "",
         f"Design: `experiments/upper_bound/results/DESIGN.md`. Frozen config SHA-256 `{sha256(FROZEN) if cfg else '-'}`; code `{code_hash()[:12]}`.", "",
         "**A and B use labels. They are references, not TTA methods, and are never presented as ours.** Nothing in our method is chosen, "
         "tuned or changed because of their numbers. A = **oracle (knows the corruption types)**: trained on clean + the 11 per-frame test "
         "corruption types at level 5 (validation videos only; H.265 not trained, still evaluated). B = held-out augmentation: clean + "
         "the 4 ours_tta6 development corruptions. Both start from the source model and use its recipe unchanged.", ""]
    L += ["## 1. Checks, smoke tests, training", ""]
    for m in ("A", "B"):
        ch, sm, tr, sa = (jload(os.path.join(RESU, f"{k}_{m}.json"), {}) for k in ("checks", "smoke", "training", "sanity"))
        L += [f"### Model {m}: {NAMES[m]}", ""]
        if ch.get("tests"):
            L += ["| Test | Result | Detail |", "|---|---|---|"] + [f"| {k} | {'pass' if v['pass'] else '**FAIL**'} | {v['detail']} |" for k, v in ch["tests"].items()]
        if sm:
            L += ["", f"Smoke test (4 videos, 30 iterations; scoring on the 2 shortest validation videos; outputs deleted): phase J "
                  f"{sm['phase_j_data_s_per_it']:.2f} s data wait + {sm['phase_j_gpu_s_per_it']:.2f} s GPU per iteration; evaluation "
                  f"{1000 * sm['t_frame_eval_s']:.2f} ms per frame. Time estimate {sm['estimate_h']:.1f} h (limit {sm['limit_h']:.0f} h): {sm['formula']}."]
        if tr:
            L += ["", f"Training: {tr['seconds'] / 60:.0f} min ({tr['train_videos']} videos; BN mix share {tr['bn_mix_share']}; window share "
                  f"{tr['phase_j']['window_condition_share']}). Phase J {tr['phase_j']['data_s_per_it']:.2f} s data + {tr['phase_j']['gpu_s_per_it']:.2f} s "
                  f"GPU per iteration. Loss, last 100 iterations: all windows {tr['phase_j']['loss_last100']:.4f}; clean windows "
                  f"{f2(tr.get('loss_clean_windows_last100'))} (source run: 0.0999, all clean). By condition: "
                  + ", ".join(f"{c} {f2(x)}" for c, x in (tr.get("loss_last100_by_condition") or {}).items())
                  + f". Frozen parts unchanged: {tr['frozen_check']}."]
            if tr.get("loss_curve"):
                cv = tr["loss_curve"]
                L += ["", "Loss curve (mean of 100 iterations): " + ", ".join(f"{(i + 1) * 100}: {sum(cv[i * 100:(i + 1) * 100]) / len(cv[i * 100:(i + 1) * 100]):.3f}"
                                                                           for i in range((len(cv) + 99) // 100))]
        if sa:
            L += ["", f"Clean validation sanity check (the training videos; not a held-out score): source {sa['source']['mAP']:.2f}, "
                  f"{m} {sa[m]['mAP']:.2f}; drop {sa['drop']:.2f} (limit {sa['limit']}): {'pass' if sa['pass'] else '**FAIL**'}."]
        L.append("")
    if not R:
        L += ["## 2. Test results", "", "Not run."]
    else:
        L += ["## 2. Test results (212 test videos, persistent, level 5; NoAdapt rows for the source model, A and B)", "",
              "BN-prior, Boost (ours_tta3) and Smooth-ML (ours_tta7) are read from their saved test outputs, not re-run.", "", "### mAP", "",
              "| Condition | " + " | ".join(NAMES[n] for n in ROWS) + " |", "|---|" + "---|" * len(ROWS)]
        for c in CONDS:
            L.append(f"| {c} | " + " | ".join(f2(R['rows'][c][n]['mAP']) for n in ROWS) + " |")
        L.append("| **mean of 12** | " + " | ".join(f"**{R['mean12'][n]['mAP']:.2f}**" for n in ROWS) + " |")
        L += ["", "### Gap recovered % = (row - NoAdapt) / (clean NoAdapt - NoAdapt) x 100 (clean NoAdapt = the source model's clean test mAP)", "",
              "| Condition | " + " | ".join(NAMES[n] for n in ROWS[1:]) + " |", "|---|" + "---|" * (len(ROWS) - 1)]
        for c in CONDS[1:]:
            L.append(f"| {c} | " + " | ".join(f"{R['rows'][c][n]['recovered_pct']:.1f}" for n in ROWS[1:]) + " |")
        L.append("| **mean of 12** | " + " | ".join(f"**{R['mean12'][n]['recovered_pct']:.1f}**" for n in ROWS[1:]) + " |")
        for k, t in (("accuracy", "Accuracy %"), ("class_balanced_accuracy", "Class-balanced accuracy %"), ("pred_bg_pct", "Predicted background %")):
            L += ["", f"### {t}", "", "| Condition | " + " | ".join(NAMES[n] for n in ROWS) + " |", "|---|" + "---|" * len(ROWS)]
            for c in CONDS:
                L.append(f"| {c} | " + " | ".join(f2(R['rows'][c][n][k]) for n in ROWS) + " |")
            L.append("| **mean of 12** | " + " | ".join(f"**{R['mean12'][n][k]:.2f}**" for n in ROWS) + " |")
        L += ["", "## 3. Paired video bootstrap (1,000 resamples, seed 0; 95% intervals over test videos)", "",
              "| Part | Comparison | Difference (mAP) | 95% CI | Verdict |", "|---|---|---|---|---|"]
        for b in R["bootstrap"]:
            L.append(f"| {b['part']} | {NAMES[b['a']]} - {NAMES[b['b']]} | {b['diff']:+.2f} | [{b['ci95'][0]:+.2f}, {b['ci95'][1]:+.2f}] | {b['verdict']} |")
        L += ["", "## 4. Guard and consistency", "",
              "| Condition | Source row = ours_tta3 NoAdapt (bitwise) | Saved results reproduced (NoAdapt, BN-prior, Boost, Smooth-ML mAP) | Minutes | GPU |",
              "|---|---|---|---|---|"]
        for c in CONDS:
            cs = R["consistency_with_saved_results"][c]
            L.append(f"| {c} | {R['guard'][c]['bitwise']} | {all(abs(x - y) < 1e-9 for x, y in cs.values())} | {R['eval_minutes'][c]:.1f} | {R['eval_gpu'][c]} |")
    L += ["", "Report and stop. Commit only `experiments/upper_bound/code/`, `experiments/upper_bound/results/` and `experiments/HISTORY.md`."]
    open(os.path.join(RESU, "REPORT.md"), "w").write("\n".join(L) + "\n")
