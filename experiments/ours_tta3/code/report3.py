"""Analysis of the version-2 test stage and results/FINAL_REPORT.md. Only what ran is reported."""
import os
import time

import numpy as np

from c3 import (BOOT_PAIRS, CONDS, GROUP, NAMES, OUT, RES, ROWS_FORCED, ROWS_TEST, WARM, boot_map, code_hash, jdump, jload,
                labels, score, sha256)

U = os.path.join(OUT, "units")
MAIN = ["noadapt"] + list(ROWS_TEST)


def alarm_share(u):
    lv = u.alarm("level99")
    L = np.concatenate([lv[v][WARM:] for v in u.vids])
    starts = sum(int(((lv[v][WARM + 1:] > 0) & (lv[v][WARM:-1] == 0)).sum() + (lv[v][WARM] > 0)) for v in u.vids if len(lv[v]) > WARM)
    return {"on_pct": 100 * float((L > 0).mean()), "none_pct": 100 * float((L == 0).mean()), "mild_pct": 100 * float((L == 1).mean()),
            "strong_pct": 100 * float((L == 2).mean()), "starts_per_hour": starts / (sum(u.T) * 0.25 / 3600)}


def analyse(dev="cuda", udir=U, conds=CONDS):
    from runner2 import Unit
    CONDS = conds
    Us = {c: Unit(os.path.join(udir, f"{GROUP}__{c}")) for c in CONDS}
    res = {"group": GROUP, "rows": {}, "alarm": {}, "counters": {}}
    for c, u in Us.items():
        res["rows"][c] = {}
        for n in MAIN:
            s = score(u.probs(n), u.vids)
            s.pop("class_ap", None)
            res["rows"][c][n] = s
        res["alarm"][c] = alarm_share(u)
        res["counters"][c] = u.meta["counters"]
    na_clean = res["rows"]["clean"]["noadapt"]["mAP"]
    cor = CONDS[1:]
    for c in cor:
        na = res["rows"][c]["noadapt"]["mAP"]
        for n in MAIN:
            res["rows"][c][n]["recovered_pct"] = (res["rows"][c][n]["mAP"] - na) / (na_clean - na) * 100
    res["mean12"] = {n: {k: float(np.mean([res["rows"][c][n][k] for c in cor]))
                         for k in ("mAP", "accuracy", "class_balanced_accuracy", "pred_bg_pct", "recovered_pct")} for n in MAIN}
    # paired video bootstrap (1,000 resamples, seed 0), as group 1
    vids = Us["clean"].vids
    lab = [labels(v) for v in vids]
    Y = np.concatenate([y[m] for y, m in lab])[:, 1:]
    vi = np.concatenate([np.full(int(m.sum()), i) for i, (_, m) in enumerate(lab)])
    W = np.concatenate([np.ones((1, len(vids)), int),
                        np.random.RandomState(0).multinomial(len(vids), np.full(len(vids), 1 / len(vids)), size=1000)])
    cache = {}

    def bm(n, cs):
        k = (n, tuple(cs))
        if k not in cache:
            cache[k] = np.mean([boot_map(np.concatenate([Us[c].probs(n)[v][m] for v, (_, m) in zip(vids, lab)])[:, 1:], Y, vi, W, dev)
                                for c in cs], 0)
        return cache[k]
    res["bootstrap"] = []
    for part, cs in (("mean of the 12 corruptions", cor), ("clean", ["clean"])):
        for a, b in BOOT_PAIRS:
            dd = bm(a, cs) - bm(b, cs)
            lo, hi = np.percentile(dd[1:], [2.5, 97.5])
            res["bootstrap"].append({"part": part, "a": a, "b": b, "diff": float(dd[0]), "ci95": [float(lo), float(hi)],
                                     "verdict": "a better" if lo > 0 else "a worse" if hi < 0 else "no clear difference"})
    return res


def f(x, d=2):
    return "-" if x is None else f"{x:.{d}f}"


def build(status, reason, T_smoke=None, path=None):
    L = []
    cfg = jload(os.path.join(RES, "frozen_config.json"), {})
    ch = jload(os.path.join(RES, "checks.json"), {})
    lat = jload(os.path.join(RES, "latency.json"))
    cc = jload(os.path.join(RES, "clean_check.json"))
    cons = jload(os.path.join(RES, "group1_consistency.json"), {})
    t0 = jload(os.path.join(OUT, "started.json"), {}).get("t", time.time())
    done_test = all(os.path.exists(os.path.join(U, f"{GROUP}__{c}", "DONE.json")) for c in CONDS)
    T = T_smoke
    if done_test and T is None:
        p = os.path.join(RES, f"test_{GROUP}.json")
        if not os.path.exists(p):
            jdump(p, analyse())
        T = jload(p)
    L += ["# Version 2: alarm + BN-prior-style mixing (ours_tta3)", "",
          f"Written {time.strftime('%F %T')} (container clock). Status **{status}**" + (f": {reason}" if reason else "") + ".", "",
          "Design and every open choice: `experiments/ours_tta3/results/DESIGN.md`. Frozen config SHA-256: "
          f"`{sha256(os.path.join(RES, 'frozen_config.json')) if cfg else '-'}`; code `{code_hash()[:12]}`. "
          "Nothing was chosen on test videos or corrupted data; V2 is the main method whatever the results.", ""]
    L += ["## 1. Unit tests (GPU)", ""]
    if ch.get("tests"):
        L += ["| Test | Result | Detail |", "|---|---|---|"]
        L += [f"| {k} | {'pass' if v['pass'] else '**FAIL**'} | {v['detail']} |" for k, v in ch["tests"].items()]
    else:
        L.append("Not run.")
    L += ["", "## 2. Clean checks (4 fold models, each on its 50 unseen clean validation videos; mean of 4)", ""]
    if cc:
        L += [f"Result: **{'passed' if cc['pass'] else 'FAILED'}**.", "",
              "| Row | Mean mAP | Loss vs NoAdapt | Limit | Pass | fold0 | fold1 | fold2 | fold3 |", "|---|---|---|---|---|---|---|---|---|"]
        L.append(f"| NoAdapt | {f(cc['mean_mAP']['noadapt'])} | - | - | - | " +
                 " | ".join(f(cc['per_fold'][k]['noadapt']['mAP']) for k in sorted(cc['per_fold'])) + " |")
        for part, key in (("(a)", "check_a"), ("(b)", "check_b")):
            for n, x in cc[key].items():
                L.append(f"| {part} {NAMES[n]} | {f(cc['mean_mAP'][n])} | {x['loss']:+.2f} | {x['limit']} | {'yes' if x['pass'] else '**NO**'} | " +
                         " | ".join(f(cc['per_fold'][k][n]['mAP']) for k in sorted(cc['per_fold'])) + " |")
        a = cc["alarm_mean"]
        L += ["", f"Alarm on clean unseen video (99th percentile, mean of 4 folds, after the warm-up): on {a['on_pct']:.2f}% of steps "
              f"(mild {a['mild_pct']:.2f}%, strong {a['strong_pct']:.2f}%), {a['starts_per_hour']:.1f} starts per hour."]
    else:
        L.append("Not run.")
    L += ["", "## 3. Test: 212 test videos, persistent streams, clean + 12 corruptions at level 5", ""]
    if T is None:
        L.append("Not run" + (" (a test or check failed; no setting was changed)." if status == "STOPPED" else "."))
    else:
        R, M = T["rows"], T["mean12"]
        CONDS_ = list(R)
        hdr = "| Condition | " + " | ".join(NAMES[n] for n in MAIN) + " |"
        sep = "|---|" + "---|" * len(MAIN)
        for title, key, d in (("mAP", "mAP", 2), ("Recovered % = (row - NoAdapt) / (NoAdapt clean - NoAdapt) x 100", "recovered_pct", 1),
                              ("Accuracy %", "accuracy", 1), ("Class-balanced accuracy %", "class_balanced_accuracy", 1),
                              ("Predicted background % (true background "
                               f"{R['clean']['noadapt']['true_bg_pct']:.1f}%)", "pred_bg_pct", 1)):
            L += [f"### {title}", "", hdr, sep]
            for c in CONDS_:
                L.append(f"| {c} | " + " | ".join(f(R[c][n].get(key), d) if key in R[c][n] else "-" for n in MAIN) + " |")
            L.append("| **mean of 12** | " + " | ".join(f"**{f(M[n][key], d)}**" for n in MAIN) + " |")
            L.append("")
        L += ["Mean recovered % = mean of the 12 per-condition values.", "", "### Alarm (99th-percentile thresholds; steps after the warm-up)", "",
              "| Condition | On % | None % | Mild % | Strong % | Starts per hour | Alarm levels identical to group 1 % |", "|---|---|---|---|---|---|---|"]
        for c in CONDS_:
            a = T["alarm"][c]
            L.append(f"| {c} | {a['on_pct']:.1f} | {a['none_pct']:.1f} | {a['mild_pct']:.1f} | {a['strong_pct']:.1f} | "
                     f"{a['starts_per_hour']:.1f} | {f((cons.get(c) or {}).get('alarm_levels_identical_pct'), 2)} |")
        L += ["", "### Paired video bootstrap (1,000 resamples, seed 0; 95% intervals over test videos)", "",
              "| Part | Comparison | Difference (mAP) | 95% interval | Result |", "|---|---|---|---|---|"]
        for b in T["bootstrap"]:
            L.append(f"| {b['part']} | {NAMES[b['a']]} - {NAMES[b['b']]} | {b['diff']:+.2f} | [{b['ci95'][0]:+.2f}, {b['ci95'][1]:+.2f}] | {b['verdict']} |")
        L += ["", "Where the interval includes 0 the difference is not shown.", ""]
    L += ["## 4. Latency (batch 1, per step)", ""]
    if lat:
        L += ["| Row | p50 ms | p95 ms | p99 ms | worst ms |", "|---|---|---|---|---|"]
        L += [f"| {k} | {v['p50']:.1f} | {v['p95']:.1f} | {v['p99']:.1f} | {v['max']:.1f} |" for k, v in lat["rows"].items()]
        L += ["", f"Includes: {lat['includes']}. GPU load before / after: {lat['gpu_before']} / {lat['gpu_after']}."]
    else:
        L.append("Not run.")
    L += ["", "## 5. Consistency with group 1 (diagnostic only, never used for a choice)", "",
          "Same models, frames and alarm code as group 1, so the alarm levels, NoAdapt and BN-prior N=16 should repeat group 1.", "",
          "| Condition | Alarm levels identical % | NoAdapt max probability difference | BN-prior N=16 max probability difference |", "|---|---|---|---|"]
    for c in CONDS:
        x = cons.get(c)
        if x:
            L.append(f"| {c} | {f(x['alarm_levels_identical_pct'], 3)} | {x['noadapt_max_prob_diff']:.1e} | {x['bnprior16_max_prob_diff']:.1e} |")
    L += ["", "## 6. Run", "", f"- Wall time {(time.time() - t0) / 3600:.2f} h; GPU {os.environ.get('O3_GPU', '?')}.",
          "- Probabilities are stored in float16 (as group 1).",
          "- Safe to commit: `experiments/ours_tta3/code/` and the small files in `experiments/ours_tta3/results/`; never `out/`."]
    open(path or os.path.join(RES, "FINAL_REPORT.md"), "w").write("\n".join(L) + "\n")


_ = ROWS_FORCED
