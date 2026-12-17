"""results/REPORT.md for ours_tta7 (from the JSON files in results/, or a given analysis for the smoke test)."""
import os
import time

from c7 import CONDS, NAMES, OLD, ORDER, RES7, REF_SRC_JSON, code_hash7, sha256
from c5 import jload


def f2(x):
    return "-" if x is None else f"{x:.2f}"


def write(status, reason, frozen, gpu, res=None, path=None):
    cfg = jload(frozen, {})
    ref, ch, sm = jload(REF_SRC_JSON, {}), jload(os.path.join(RES7, "checks.json"), {}), jload(os.path.join(RES7, "smoke.json"), {})
    if res is None:
        res = jload(os.path.join(RES7, "test_results.json"), {})
    conds = [c for c in CONDS if c in res.get("rows", {})]
    cor = [c for c in conds if c != "clean"]
    L = ["# ours_tta7: test run of Smooth-ML (confirmation run)", "",
         f"Written {time.strftime('%F %T')} (container clock, UTC). Status **{status}**" + (f": {reason}" if reason else "") + ".", "",
         f"Design: `experiments/ours_tta7/results/DESIGN.md`. Frozen config SHA-256 `{sha256(frozen) if cfg else '-'}`; code "
         f"`{code_hash7()[:12]}`. Smooth-ML was chosen in ours_tta6 on held-out corruptions and validation videos; it is our method "
         "whatever this test result is. Nothing was tuned, changed or re-run because of a test result.", "",
         "Source model, 212 test videos, persistent streams, clean + 12 corruptions at level 5. NoAdapt, BN-prior N=16 and Boost are "
         "ours_tta3's test outputs, reused behind a bitwise guard (this job's live NoAdapt and layer-1 alarm equal ours_tta3's).", ""]
    L += ["## 1. Source model multi-layer alarm reference (stage 1; clean validation videos only)", ""]
    if ref:
        s = ref["source"]
        L += [f"200 videos, {s['steps']:,} steps. p99: layer1 {s['p99']['layer1']:.4f}, layer2 {s['p99']['layer2']:.4f}, layer3 "
              f"{s['p99']['layer3']:.4f}; mild {s['mild']:.4f}, strong {s['strong']:.4f}. Layer-1 p99 vs group 1's source threshold "
              f"{ref['group1_layer1_threshold_source']:.6f}: relative difference {ref['layer1_rel_diff']:.1e} (limit 1e-6) -> "
              f"{'pass' if ref['check_layer1'] else 'FAIL'}. The same code reproduces ours_tta5's fold0 reference bitwise: "
              f"{ref['fold0_reproduces_ours_tta5']}. File SHA-256 `{ref['sha256']}`.", ""]
    else:
        L += ["Not computed.", ""]
    L += ["## 2. Unit tests and smoke test", ""]
    if ch.get("tests"):
        L += ["| Test | Result | Detail |", "|---|---|---|"] + [f"| {k} | {'pass' if v['pass'] else '**FAIL**'} | {v['detail']} |"
                                                              for k, v in ch["tests"].items()]
    if sm:
        L += ["", f"Smoke test (2 shortest validation videos, clean, whole path; outputs deleted): unit {sm['unit_s']:.0f} s, report "
              f"written: {sm['report_written']}. Time estimate {sm['estimate_h']:.1f} h on 2 GPUs ({sm['estimate_h_one_gpu']:.1f} h on one; "
              f"limit {sm['limit_h']:.0f} h): {sm['formula']}."]
    if not res.get("rows"):
        L += ["", "## 3. Test results", "", "Not run."]
    else:
        R = res["rows"]
        L += ["", "## 3. Test results (212 videos, persistent, level 5)", "", "### mAP", "",
              "| Condition | " + " | ".join(NAMES[n] for n in ORDER) + " |", "|---|" + "---|" * len(ORDER)]
        for c in conds:
            L.append(f"| {c} | " + " | ".join(f2(R[c][n]["mAP"]) for n in ORDER) + " |")
        if "mean12" in res:
            M = res["mean12"]
            L.append("| **mean of 12** | " + " | ".join(f"**{M[n]['mAP']:.2f}**" for n in ORDER) + " |")
            L += ["", "### Gap recovered % = (row - NoAdapt) / (NoAdapt clean - NoAdapt) x 100", "",
                  "| Condition | " + " | ".join(NAMES[n] for n in ORDER[1:]) + " |", "|---|" + "---|" * (len(ORDER) - 1)]
            for c in cor:
                L.append(f"| {c} | " + " | ".join(f"{R[c][n]['recovered_pct']:.1f}" for n in ORDER[1:]) + " |")
            L.append("| **mean of 12** | " + " | ".join(f"**{M[n]['recovered_pct']:.1f}**" for n in ORDER[1:]) + " |")
        for k, t in (("accuracy", "Accuracy %"), ("class_balanced_accuracy", "Class-balanced accuracy %"), ("pred_bg_pct", "Predicted background %")):
            L += ["", f"### {t}", "", "| Condition | " + " | ".join(NAMES[n] for n in ORDER) + " |", "|---|" + "---|" * len(ORDER)]
            for c in conds:
                L.append(f"| {c} | " + " | ".join(f2(R[c][n][k]) for n in ORDER) + " |")
            if "mean12" in res:
                L.append("| **mean of 12** | " + " | ".join(f"**{res['mean12'][n][k]:.2f}**" for n in ORDER) + " |")
        L += ["", "## 4. Paired video bootstrap (1,000 resamples, seed 0; 95% intervals over test videos)", "",
              "| Part | Comparison | Difference (mAP) | 95% CI | Verdict |", "|---|---|---|---|---|"]
        for b in res["bootstrap"]:
            L.append(f"| {b['part']} | {NAMES[b['a']]} - {NAMES[b['b']]} | {b['diff']:+.2f} | [{b['ci95'][0]:+.2f}, {b['ci95'][1]:+.2f}] | {b['verdict']} |")
        L += ["", "## 5. Alarm coverage of Smooth-ML (steps after the warm-up)", "",
              "'mild' = 8 < N < 16, 'strong' = N = 8. Boost's layer-1 alarm levels (ours_tta3) for comparison.", "",
              "| Condition | Mean N | 8 < N < 16 % | N = 8 % | N = 16 % | Boost mild % | Boost strong % |", "|---|---|---|---|---|---|---|"]
        for c in conds:
            a, b = res["alarm"][c], res["boost_alarm"].get(c)
            L.append(f"| {c} | {a['mean_N']:.2f} | {a['mild_pct']:.1f} | {a['strong_pct']:.1f} | {a['none_pct']:.1f} | "
                     f"{f2(b['mild_pct']) if b else '-'} | {f2(b['strong_pct']) if b else '-'} |")
        if res.get("guard"):
            L += ["", "## 6. Reuse guard and consistency", "", "| Condition | NoAdapt bitwise | Layer-1 level bitwise | Layer-1 score bitwise | "
                  "Reused mAPs = ours_tta3's analysis | Unit minutes | GPU |", "|---|---|---|---|---|---|---|"]
            for c in conds:
                g, cs = res["guard"][c], res["ours_tta3_consistency"].get(c, {})
                okc = all(abs(x - y) < 1e-9 for x, y in cs.values()) if cs else None
                L.append(f"| {c} | {g['noadapt_bitwise']} | {g['level99_bitwise']} | {g['d_bitwise']} | {okc} | {res['unit_minutes'][c]:.1f} | {res['unit_gpu'][c]} |")
        lat = res.get("latency_ours_tta6", {}).get("rows", {})
        if lat:
            L += ["", "## 7. Latency (quoted from ours_tta6, not re-measured; batch 1, fold0 model, shared GPU)", "",
                  "| Row | p50 ms | p95 ms |", "|---|---|---|"]
            for n in ORDER:
                if n in lat:
                    L.append(f"| {NAMES[n]} | {lat[n]['p50']:.1f} | {lat[n]['p95']:.1f} |")
    L += ["", "Report and stop. Commit only `experiments/ours_tta7/code/`, `experiments/ours_tta7/results/` and `experiments/HISTORY.md`."]
    p = path or os.path.join(RES7, "REPORT.md")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    open(p, "w").write("\n".join(L) + "\n")
    _ = OLD
