"""Analysis and reports of redesign #2: results/REPORT_AB.md (after A/B) and results/FINAL_REPORT.md. Only what ran is
reported. Comparison rows (NoAdapt, BN-prior N=16, boost) are read from version 2's units (bit-identical reuse)."""
import os
import time

import numpy as np

from c4 import (BOOT_PAIRS, CONDS, G3, GROUP_AB, GROUP_C, NAMES, O3U, OUT, RES, ROW_C, ROWS_AB, ROWS_CMP, boot_map,
                code_hash, jload, labels, score, sha256)

U = os.path.join(OUT, "units")
ORDER = ["noadapt", "bnprior16", "bnprior_boost", "a_bnprior_l4src", "b_boost_l4src", "c_vitta"]
KEYS = ("mAP", "accuracy", "class_balanced_accuracy", "pred_bg_pct")


def _done(d):
    return os.path.exists(os.path.join(d, "DONE.json"))


def analyse(conds=CONDS, udir=U, cmp_dir=O3U, with_cmp=True, dev="cuda"):
    from report3 import alarm_share
    from runner2 import Unit
    src = {}                                                     # row -> {cond: Unit}
    for c in conds:
        ab, cu, g3 = os.path.join(udir, f"{GROUP_AB}__{c}"), os.path.join(udir, f"{GROUP_C}__{c}"), os.path.join(cmp_dir, f"{G3}__{c}")
        if with_cmp and _done(g3):
            u = Unit(g3)
            for n in ROWS_CMP:
                src.setdefault(n, {})[c] = u
        if _done(ab):
            u = Unit(ab)
            for n in u.meta["rows"]:
                src.setdefault(n, {})[c] = u
            if not with_cmp:
                src.setdefault("noadapt", {})[c] = u
        if _done(cu):
            src.setdefault("c_vitta", {})[c] = Unit(cu)
    rows = [n for n in ORDER if n in src and all(c in src[n] for c in conds)]
    vids = src[rows[0]][conds[0]].vids
    for n in rows:
        for c in conds:
            require_same = src[n][c].vids == vids
            assert require_same, f"video lists differ ({n}, {c})"
    res = {"conds": conds, "rows_present": rows, "rows": {c: {} for c in conds}, "alarm_b": {}, "c_adapted_pct": {}}
    for c in conds:
        for n in rows:
            s = score(src[n][c].probs(n), vids)
            s.pop("class_ap", None)
            res["rows"][c][n] = s
        if "b_boost_l4src" in rows:
            res["alarm_b"][c] = alarm_share(src["b_boost_l4src"][c])
        if "c_vitta" in rows:
            k = src["c_vitta"][c].meta["counters"]["c_vitta"]
            res["c_adapted_pct"][c] = 100 * k["steps_other_N"] / max(1, k["steps_other_N"] + k["steps_source"])
    cor = [c for c in conds if c != "clean"]
    if "clean" in conds and cor:
        na_clean = res["rows"]["clean"]["noadapt"]["mAP"]
        for c in cor:
            na = res["rows"][c]["noadapt"]["mAP"]
            for n in rows:
                res["rows"][c][n]["recovered_pct"] = (res["rows"][c][n]["mAP"] - na) / (na_clean - na) * 100
        res["mean12"] = {n: {k: float(np.mean([res["rows"][c][n][k] for c in cor])) for k in KEYS + ("recovered_pct",)} for n in rows}
    lab = [labels(v) for v in vids]
    Y = np.concatenate([y[m] for y, m in lab])[:, 1:]
    vi = np.concatenate([np.full(int(m.sum()), i) for i, (_, m) in enumerate(lab)])
    W = np.concatenate([np.ones((1, len(vids)), int),
                        np.random.RandomState(0).multinomial(len(vids), np.full(len(vids), 1 / len(vids)), size=1000)])
    cache = {}

    def bm(n, cs):
        k = (n, tuple(cs))
        if k not in cache:
            cache[k] = np.mean([boot_map(np.concatenate([src[n][c].probs(n)[v][m] for v, (_, m) in zip(vids, lab)])[:, 1:], Y, vi, W, dev)
                                for c in cs], 0)
        return cache[k]
    res["bootstrap"] = []
    parts = ([("mean of the 12 corruptions", cor)] if len(cor) == 12 else []) + ([("clean", ["clean"])] if "clean" in conds else [])
    for part, cs in parts:
        for a, b in BOOT_PAIRS:
            if a in rows and b in rows:
                dd = bm(a, cs) - bm(b, cs)
                lo, hi = np.percentile(dd[1:], [2.5, 97.5])
                res["bootstrap"].append({"part": part, "a": a, "b": b, "diff": float(dd[0]), "ci95": [float(lo), float(hi)],
                                         "verdict": "a better" if lo > 0 else "a worse" if hi < 0 else "no clear difference"})
    return res


def f(x, d=2):
    return "-" if x is None else f"{x:.{d}f}"


def build(status, reason="", T_override=None, path=None):
    L = []
    cfg = jload(os.path.join(RES, "frozen_config.json"), {})
    ch = jload(os.path.join(RES, "checks.json"), {})
    vs = jload(os.path.join(RES, "vitta_source_stats.json"))
    lat = jload(os.path.join(RES, "latency.json"))
    cc = jload(os.path.join(RES, "clean_check.json"))
    cons = jload(os.path.join(RES, "comparison_consistency.json"), {})
    est = jload(os.path.join(RES, "c_estimate.json"))
    t0 = jload(os.path.join(OUT, "started.json"), {}).get("t", time.time())
    T = T_override
    if T is None:
        conds = [c for c in CONDS if _done(os.path.join(U, f"{GROUP_AB}__{c}"))]
        if len(conds) == len(CONDS):
            T = analyse(CONDS)
    L += ["# Redesign #2: layer4 at source (A, B) and causal ViTTA (C) (ours_tta4)", "",
          f"Written {time.strftime('%F %T')} (container clock, UTC). Status **{status}**" + (f": {reason}" if reason else "") + ".", "",
          "Design and every open choice: `experiments/ours_tta4/results/DESIGN.md`. Frozen config SHA-256: "
          f"`{sha256(os.path.join(RES, 'frozen_config.json')) if cfg else '-'}`; code `{code_hash()[:12]}`. "
          "Nothing was chosen on test videos or corrupted data; no setting was changed after freezing.", ""]
    if cc and cc.get("dropped"):
        L += ["**Dropped rows (failed a check; not run on the test set):** " +
              "; ".join(f"{NAMES[n]} ({why})" for n, why in cc["dropped"].items()) + ".", ""]
    L += ["## 1. Unit tests (GPU)", ""]
    if ch.get("tests"):
        L += ["| Test | Result | Detail |", "|---|---|---|"] + [f"| {k} | {'pass' if v['pass'] else '**FAIL**'} | {v['detail']} |" for k, v in ch["tests"].items()]
    else:
        L.append("Not run.")
    L += ["", "## 2. ViTTA source statistics (row C)", ""]
    if vs:
        L += [f"File `{vs['file']}` (SHA-256 `{vs['sha256'][:16]}…`), {len(next(iter(vs['models'].values()))['layers'])} BN layers "
              "(layer3 + layer4, downsample BNs included), BN outputs, per-frame mean / biased variance over H x W averaged over frames.", "",
              "| Model | Training videos | Frames |", "|---|---|---|"] + [f"| {m} | {x['videos']} | {x['frames']} |" for m, x in vs["models"].items()]
    else:
        L.append("Not computed.")
    L += ["", "## 3. Clean checks (4 fold models, each on its 50 unseen clean validation videos; mean of 4)", ""]
    if cc:
        L += ["| Row | Check | Mean mAP | Loss vs NoAdapt | Limit | Margin | Pass | Acc % | Class-bal acc % | Pred bg % | fold0 | fold1 | fold2 | fold3 |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        F = sorted(cc["per_fold"])
        m = cc["mean"]
        L.append(f"| NoAdapt | - | {f(m['noadapt']['mAP'])} | - | - | - | - | {f(m['noadapt']['accuracy'])} | "
                 f"{f(m['noadapt']['class_balanced_accuracy'])} | {f(m['noadapt']['pred_bg_pct'])} | " +
                 " | ".join(f(cc['per_fold'][k]['noadapt']['mAP']) for k in F) + " |")
        for n in ("a_bnprior_l4src", "b_boost_l4src", "forced_b_strong", "c_vitta"):
            x = cc["checks"][n]
            L.append(f"| {NAMES[n]} | {x['kind']} | {f(m[n]['mAP'])} | {x['loss']:+.2f} | {x['limit']} | {x['limit'] - x['loss']:+.2f} | "
                     f"{'yes' if x['pass'] else '**NO**'} | {f(m[n]['accuracy'])} | {f(m[n]['class_balanced_accuracy'])} | "
                     f"{f(m[n]['pred_bg_pct'])} | " + " | ".join(f(cc['per_fold'][k][n]['mAP']) for k in F) + " |")
        x = cc["checks"]["c_latency"]
        L += ["", f"C latency check: p99 {x['p99_ms']:.1f} ms per step (limit {x['limit']:.0f} ms): {'pass' if x['pass'] else '**FAIL**'}.",
              f"Alarm on clean unseen video (mean of 4 folds, after warm-up): on {cc['alarm_mean']['on_pct']:.2f}% "
              f"(mild {cc['alarm_mean']['mild_pct']:.2f}%, strong {cc['alarm_mean']['strong_pct']:.2f}%)."]
    else:
        L.append("Not run.")
    L += ["", "## 4. Latency (batch 1, one lane, per step)", ""]
    if lat:
        L += ["| Row | p50 ms | p95 ms | p99 ms | worst ms |", "|---|---|---|---|---|"]
        L += [f"| {k} | {v['p50']:.1f} | {v['p95']:.1f} | {v['p99']:.1f} | {v['max']:.1f} |" for k, v in lat["rows"].items()]
        L += ["", f"On `{lat['video']}` (clean validation frames). Includes: {lat['includes']}. GPU {lat['gpu']}; load before / after: "
              f"{lat['gpu_before']} / {lat['gpu_after']} (shared GPU: other users' jobs affect these times)."]
    else:
        L.append("Not run.")
    L += ["", "## 5. Test: 212 test videos, persistent, clean + 12 corruptions at level 5", ""]
    if T is None:
        L.append("Not run" + (" (stopped)." if status == "STOPPED" else "."))
    else:
        rows = T["rows_present"]
        if "c_vitta" not in rows and (not cc or "c_vitta" not in cc.get("dropped", {})):
            L += ["Row C not finished yet (A and B first, as the job asks).", ""]
        hdr, sep = "| Condition | " + " | ".join(NAMES[n] for n in rows) + " |", "|---|" + "---|" * len(rows)
        for title, key, d in (("mAP", "mAP", 2), ("Recovered % = (row - NoAdapt) / (NoAdapt clean - NoAdapt) x 100", "recovered_pct", 1),
                              ("Accuracy %", "accuracy", 1), ("Class-balanced accuracy %", "class_balanced_accuracy", 1),
                              (f"Predicted background % (true background {T['rows']['clean']['noadapt']['true_bg_pct']:.1f}%)", "pred_bg_pct", 1)):
            L += [f"### {title}", "", hdr, sep]
            for c in T["conds"]:
                L.append(f"| {c} | " + " | ".join(f(T['rows'][c][n].get(key), d) for n in rows) + " |")
            if "mean12" in T:
                L.append("| **mean of 12** | " + " | ".join(f"**{f(T['mean12'][n][key], d)}**" for n in rows) + " |")
            L.append("")
        L.append("Mean recovered % = mean of the 12 per-condition values.")
        if T["alarm_b"]:
            L += ["", "### Alarm shares for B (99th-percentile thresholds, steps after the warm-up; identical to version 2)", "",
                  "| Condition | On % | None % | Mild % | Strong % | Starts per hour |", "|---|---|---|---|---|---|"]
            for c, a in T["alarm_b"].items():
                L.append(f"| {c} | {a['on_pct']:.1f} | {a['none_pct']:.1f} | {a['mild_pct']:.1f} | {a['strong_pct']:.1f} | {a['starts_per_hour']:.1f} |")
        if T["bootstrap"]:
            L += ["", "### Paired video bootstrap (1,000 resamples, seed 0; 95% intervals over the 212 test videos)", "",
                  "| Part | Comparison | Difference (mAP) | 95% interval | Result |", "|---|---|---|---|---|"]
            for b in T["bootstrap"]:
                L.append(f"| {b['part']} | {NAMES[b['a']]} - {NAMES[b['b']]} | {b['diff']:+.2f} | [{b['ci95'][0]:+.2f}, {b['ci95'][1]:+.2f}] | {b['verdict']} |")
        L.append("")
    L += ["## 6. Comparison rows reused from version 2", "",
          "NoAdapt, BN-prior N=16 and BN-prior + alarm boost are version 2's saved outputs (ours_tta3, frozen code "
          "`4c4a3051b800`), read unchanged; file hashes in `results/comparison_rows.json`. Check per test unit: this job's live "
          "NoAdapt probabilities and alarm levels bitwise equal to version 2's.", ""]
    if cons:
        L += ["| Condition | NoAdapt bitwise equal | Alarm levels identical |", "|---|---|---|"]
        L += [f"| {c} | {x['noadapt_bitwise_equal']} | {x['alarm_levels_identical']} |" for c, x in cons.items()]
    L += ["", "## 7. Row C: time estimate and run", ""]
    if est:
        L.append(f"Timing run ({est['time']}, GPU {est['gpu']}, load {est['gpu_load']}): {est['ms_per_lane_step']:.1f} ms per lane-step "
                 f"at {est['lanes']} lanes -> estimate {est['estimate_gpu_hours_total']:.1f} GPU-hours for the 13 test units.")
        rows_ = []
        for c in CONDS:
            dn = jload(os.path.join(U, f"{GROUP_C}__{c}", "DONE.json"))
            if dn:
                rows_.append(f"| {c} | {dn.get('gpu', '?')} | {dn.get('worker', '?')} | {dn['seconds'] / 3600:.2f} |")
        if rows_:
            L += ["", "| Condition | GPU | Worker | Hours |", "|---|---|---|---|"] + rows_
    else:
        L.append("Not yet.")
    L += ["", "## 8. Run", "", f"- Wall time since the job started: {(time.time() - t0) / 3600:.2f} h.",
          "- Probabilities stored in float16 (as versions 1 and 2).",
          "- Safe to commit: `experiments/ours_tta4/code/` and the small files in `experiments/ours_tta4/results/`; never `out/`."]
    open(path or os.path.join(RES, "FINAL_REPORT.md"), "w").write("\n".join(L) + "\n")


_ = (ROW_C, ROWS_AB)
