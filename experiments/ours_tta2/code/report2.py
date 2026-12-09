"""Analysis of finished test groups and FINAL_REPORT.md (tta.md section 7). Only what this job ran is reported."""
import json
import os
import time

import numpy as np

from c2 import (GROUPS, MODELS, RES, TTA, TYPES, WARM, jdump, jload, labels, score, stream_parts, boot_map, sha256)
from runner2 import Unit

NAMES = {"noadapt": "NoAdapt", "ema": "AlwaysOn-EMA", "prior": "AlwaysOn-prior", "ours": "Ours",
         "ours_no_levels": "Ours-no-levels", "ours_no_revert": "Ours-no-revert", "sens_layers34": "Ours, layers 3-4 only",
         "sens_m0.01": "Ours, m = 0.01", "sens_p95": "Ours, alarm at the 95th percentile", "sens_alpha0.98": "Ours, alpha = 0.98",
         "sens_beta_other": "Ours, the other beta pair", "bnprior16": "BN-prior N=16 (Schneider et al.)"}
MAIN = ["noadapt", "ema", "prior", "bnprior16", "ours", "ours_no_levels", "ours_no_revert"]
SENS = ["sens_layers34", "sens_m0.01", "sens_p95", "sens_alpha0.98", "sens_beta_other"]


def alarm_stats(u, pct="99"):
    lv, out = u.alarm(f"level{pct}"), {}
    L = np.concatenate([lv[v][WARM:] for v in u.vids])
    starts = sum(int(((lv[v][WARM + 1:] > 0) & (lv[v][WARM:-1] == 0)).sum() + (lv[v][WARM] > 0)) for v in u.vids if len(lv[v]) > WARM)
    out["share_none_mild_strong_pct"] = [100 * float((L == k).mean()) for k in range(3)]
    out["on_pct"] = 100 * float((L > 0).mean())
    out["starts_per_hour"] = starts / (sum(u.T) * 0.25 / 3600)
    first = [int(np.nonzero(lv[v][WARM:] > 0)[0][0]) if (lv[v][WARM:] > 0).any() else None for v in u.vids]
    got = [f for f in first if f is not None]
    out["first_on_after_warmup_steps"] = {"n": len(got), "median": float(np.median(got)) if got else None,
                                          "never_on_videos": sum(f is None for f in first)}
    return out


def analyse_group(gname, units, dev):
    """units: {condition: unit directory}. Returns the group analysis (saved by the driver)."""
    stream, conds = GROUPS[gname]
    res = {"group": gname, "stream": stream, "rows": {}, "alarm": {}, "counters": {}}
    U = {c: Unit(d) for c, d in units.items()}
    names = ["noadapt"] + [n for n in U[conds[0]].meta["rows"]]
    for c, u in U.items():
        res["rows"][c] = {}
        for n in names:
            P = u.probs(n)
            r = {"all": score(P, u.vids)}
            if stream != "persistent":
                r["parts"] = {}
                for name in [x[0] for x in stream_parts(9, stream)]:
                    mk = {v: _part_mask(u.T[i], stream, name) for i, v in enumerate(u.vids)}
                    r["parts"][name] = score(P, u.vids, mk)
            res["rows"][c][n] = r
        res["alarm"][c] = {p: alarm_stats(u, p) for p in ("99", "95")}
        res["counters"][c] = u.meta["counters"]
    # alarm AUROC per corrupted condition vs clean (same group, persistent streams)
    if "clean" in U:
        from sklearn.metrics import roc_auc_score
        C = np.concatenate([d[WARM:] for d in U["clean"].alarm("d").values()])
        for c in conds:
            if c != "clean":
                D = np.concatenate([d[WARM:] for d in U[c].alarm("d").values()])
                res["alarm"][c]["auroc_vs_clean"] = float(roc_auc_score(np.r_[np.ones(len(D)), np.zeros(len(C))], np.r_[D, C]))
    # paired video bootstrap (1,000 resamples, seed 0): mean over the corrupted conditions, and clean alone
    cor = [c for c in conds if c != "clean"]
    vids = U[conds[0]].vids
    lab = [labels(v) for v in vids]
    Y = np.concatenate([y[m] for y, m in lab])[:, 1:]
    vi = np.concatenate([np.full(int(m.sum()), i) for i, (_, m) in enumerate(lab)])
    W = np.concatenate([np.ones((1, len(vids)), int),
                        np.random.RandomState(0).multinomial(len(vids), np.full(len(vids), 1 / len(vids)), size=1000)])
    cache = {}

    def bm(n, cs):
        k = (n, tuple(cs))
        if k not in cache:
            cache[k] = np.mean([boot_map(np.concatenate([U[c].probs(n)[v][m] for v, (_, m) in zip(vids, lab)])[:, 1:], Y, vi, W, dev)
                                for c in cs], 0)
        return cache[k]
    res["bootstrap"] = []
    for part, cs in (("mean of the corrupted conditions", cor), ("clean", ["clean"] if "clean" in U else [])):
        if not cs:
            continue
        for a, b in (("ours", "noadapt"), ("ours", "ema"), ("ours", "prior"), ("ours", "bnprior16"), ("ours", "ours_no_levels"),
                     ("ours", "ours_no_revert")):
            if b not in U[conds[0]].meta["rows"] and b != "noadapt":
                continue
            dd = bm(a, cs) - bm(b, cs)
            lo, hi = np.percentile(dd[1:], [2.5, 97.5])
            res["bootstrap"].append({"part": part, "a": a, "b": b, "diff": float(dd[0]), "ci95": [float(lo), float(hi)],
                                     "verdict": "a better" if lo > 0 else "a worse" if hi < 0 else "no clear difference"})
    return res


def _part_mask(T, stream, name):
    m = np.zeros(T, bool)
    for nm, s, e, _ in stream_parts(T, stream):
        if nm == name:
            m[s:e] = True
    return m


def fmt(x, d=1):
    return "-" if x is None else f"{x:.{d}f}"


def build(st):
    """st: status, reason, cfg (frozen), checks, latency, clean_check, groups {name: analysis or None}, hours, disk, ..."""
    cfg, cc, lat, G = st.get("cfg"), st.get("clean_check"), st.get("latency"), st["groups"]
    done = {k: v for k, v in G.items() if v}
    L = ["# " + ("" if st["status"] == "DONE" else "PARTIAL: ") + "Ours and the BN baselines on the source model (episodic)", "",
         f"Written {time.strftime('%F %T')} (container clock). Status **{st['status']}**" + (f": {st['reason']}" if st.get("reason") else "") + ".",
         "", "## 1. Summary", ""]
    chk = st.get("checks") or {}
    bad = [k for k, v in chk.items() if isinstance(v, dict) and v.get("pass") is False]
    L.append("**What ran:** Stage 0 checks, latency, the clean check on the 4 fold models, freeze, and test "
             + (", ".join(done) or "no test group") + ". " + ("**All checks passed.**" if not bad and chk else f"Failed checks: {bad}." if bad else ""))
    L.append("**Not in this job (planned for later jobs, each approved separately):** level 3, switch and transient streams, "
             "TENT/EATA. They reuse this job's frozen settings, thresholds and delays (`results/frozen_config.json`, hash-checked).")
    if cc:
        L += ["", "### Clean check on the fold models (each on its 50 unseen clean validation videos)", "",
              f"**Shift-alarm false positives on clean unseen video (Ours, beta {cc['frozen_beta']}): "
              f"{cc['ours_alarm_on_pct_mean']:.2f}% of steps, {cc['ours_alarm_starts_per_hour_mean']:.1f} alarm starts per hour** "
              "(mean of 4 folds; thresholds from each fold model's own 150 training videos, 99th percentile).", "",
              "| Model | Row | mAP | Accuracy | Class-balanced accuracy | Predicted / true background % | Alarm on % | Alarm starts / h |",
              "|---|---|---|---|---|---|---|---|"]
        for f, rs in cc["per_fold"].items():
            for n, r in rs.items():
                L.append(f"| {f} | {NAMES.get(n, n)} | {r['mAP']:.2f} | {r['accuracy']:.1f} | {r['class_balanced_accuracy']:.1f} | "
                         f"{r['pred_bg_pct']:.1f} / {r['true_bg_pct']:.1f} | {fmt(r.get('alarm_on_pct'), 2)} | {fmt(r.get('alarm_starts_per_hour'))} |")
        L += ["", "Mean over the 4 folds: " + "; ".join(f"{NAMES.get(n, n)} {v:.2f}" for n, v in cc["mean_mAP"].items()) + " mAP.",
              f"Rule (fixed in advance): Ours may lose at most 0.5 mAP against NoAdapt on this mean. Result: {cc['decision']}."]
        pv = st.get("clean_check_previous")
        if pv:
            L += ["", "**Next to the stopped run's clean check** (same rule, same models and videos; the stopped run had no "
                  "BN-prior row; its numbers are shown only for comparison and are not used):", "",
                  "| Row | Previous mean mAP | New mean mAP | Difference |", "|---|---|---|---|"]
            for n, v in cc["mean_mAP"].items():
                p_ = pv["mean_mAP"].get(n)
                L.append(f"| {NAMES.get(n, n)} | {fmt(p_, 2)} | {v:.2f} | " + (f"{v - p_:+.3f}" if p_ is not None else "new row") + " |")
            L.append(f"| Ours: alarm on % of steps | {pv['ours_alarm_on_pct_mean']:.2f} | {cc['ours_alarm_on_pct_mean']:.2f} | "
                     f"{cc['ours_alarm_on_pct_mean'] - pv['ours_alarm_on_pct_mean']:+.3f} |")
            L.append(f"| Ours: alarm starts per hour | {pv['ours_alarm_starts_per_hour_mean']:.1f} | {cc['ours_alarm_starts_per_hour_mean']:.1f} | "
                     f"{cc['ours_alarm_starts_per_hour_mean'] - pv['ours_alarm_starts_per_hour_mean']:+.2f} |")
            L.append(f"\nPrevious decision: {pv['decision']}.")
    g1 = done.get("g1_persistent_s5")
    if g1:
        cs = GROUPS["g1_persistent_s5"][1]
        cor = [c for c in cs if c != "clean"]
        rn = ["noadapt"] + [n for n in g1["rows"]["clean"] if n != "noadapt"]
        L += ["", "### Main result: persistent streams, level 5, source model, test (212 videos)", "",
              "| Row | Clean | Mean of 12 corruptions (level 5) | Noise | Blur | Weather / digital | Compression |", "|---|---|---|---|---|---|---|"]
        fam = {"Noise": TYPES[:5], "Blur": TYPES[5:8], "Weather / digital": TYPES[8:10], "Compression": TYPES[10:]}
        for n in [x for x in rn if x in MAIN]:
            m = {c: g1["rows"][c][n]["all"]["mAP"] for c in cs}
            L.append(f"| {NAMES[n]} | {m['clean']:.2f} | **{np.mean([m[c] for c in cor]):.2f}** | "
                     + " | ".join(f"{np.mean([m[t + '_s5'] for t in ts]):.2f}" for ts in fam.values()) + " |")
        L += ["", "AlwaysOn-EMA is the same as \"Ours without an alarm\" (m = 0.05, beta = 1, all layers, no revert). "
              "BN-prior N=16 follows the single-sample setting of Schneider et al. (2020): after the 8-step warm-up every step "
              "normalises with D = (16 S + F_t) / 17 from mixed moments, F_t = the current frame's own moments; it is not an "
              "exact reproduction of their setup.", "",
              "### Does Ours win? (paired video bootstrap, 1,000 resamples, seed 0; test-video variation only)", "",
              "| Part | Comparison | Difference (mAP) | 95% interval | Result |", "|---|---|---|---|---|"]
        for b in g1["bootstrap"]:
            L.append(f"| {b['part']} | {NAMES[b['a']]} - {NAMES[b['b']]} | {b['diff']:+.2f} | [{b['ci95'][0]:+.2f}, {b['ci95'][1]:+.2f}] | {b['verdict']} |")
        L += ["", "Every loss is shown in the per-condition table below. \"Ours - Ours-no-levels\" and \"Ours - Ours-no-revert\" are "
              "the ablations for levels and revert; on persistent streams the alarm effect is \"Ours - AlwaysOn-EMA\". "
              "Where the interval includes 0 the benefit is **not shown**."]
    if cfg:
        L += ["", "### Frozen settings", "", "```", json.dumps(cfg["settings"], indent=1), "```",
              f"Source-model alarm thresholds (clean, all 200 training videos): mild {cfg['thresholds']['source']}. Delays: "
              f"{cfg['delays']}. Precision: {cfg['precision']}. Frozen config SHA-256: `{st.get('frozen_sha')}`."]
    L += ["", "---", "", "## 2. Full tables", ""]
    for gname, g in done.items():
        cs = GROUPS[gname][1]
        rn = ["noadapt"] + [n for n in g["rows"][cs[0]] if n != "noadapt"]
        for title, sel in (("Main rows", MAIN), ("Sensitivity rows (analysis only; never used to change Ours)", ["noadapt", "ours"] + SENS)):
            L += [f"### {gname}: {title}, mAP per condition", "", "| Condition | " + " | ".join(NAMES[n] for n in rn if n in sel) + " |",
                  "|---|" + "---|" * len([n for n in rn if n in sel])]
            for c in cs:
                L.append(f"| {c} | " + " | ".join(f"{g['rows'][c][n]['all']['mAP']:.2f}" for n in rn if n in sel) + " |")
            cor = [c for c in cs if c != "clean"]
            L.append("| **mean (no clean)** | " + " | ".join(f"**{np.mean([g['rows'][c][n]['all']['mAP'] for c in cor]):.2f}**" for n in rn if n in sel) + " |")
            L.append("")
        L += [f"### {gname}: accuracy / class-balanced accuracy / predicted background % (mean over the corrupted conditions; clean separately)", "",
              "| Row | Corrupted: accuracy | class-balanced | predicted bg % | Clean: accuracy | class-balanced | predicted bg % |", "|---|---|---|---|---|---|---|"]
        cor = [c for c in cs if c != "clean"]
        for n in rn:
            a = [g["rows"][c][n]["all"] for c in cor]
            cl = g["rows"].get("clean", {}).get(n, {}).get("all")
            L.append(f"| {NAMES[n]} | {np.mean([x['accuracy'] for x in a]):.1f} | {np.mean([x['class_balanced_accuracy'] for x in a]):.1f} | "
                     f"{np.mean([x['pred_bg_pct'] for x in a]):.1f} | " + (f"{cl['accuracy']:.1f} | {cl['class_balanced_accuracy']:.1f} | {cl['pred_bg_pct']:.1f} |" if cl else "- | - | - |"))
        L += ["", f"True background share: {g['rows'][cs[0]]['noadapt']['all']['true_bg_pct']:.1f}%.", "",
              f"### {gname}: shift alarm (99th-percentile thresholds; 95th for the sensitivity row)", "",
              "| Condition | AUROC vs clean | Steps none / mild / strong % | Alarm on % (p95) | Starts per hour | First alarm after the warm-up, median steps (videos never on) |",
              "|---|---|---|---|---|---|"]
        for c in cs:
            a = g["alarm"][c]
            f = a["99"]["first_on_after_warmup_steps"]
            L.append(f"| {c} | {fmt(a.get('auroc_vs_clean'), 3)} | " + " / ".join(f"{x:.1f}" for x in a["99"]["share_none_mild_strong_pct"])
                     + f" | {a['95']['on_pct']:.1f} | {a['99']['starts_per_hour']:.1f} | {fmt(f['median'], 0)} ({f['never_on_videos']}) |")
        L += ["", "On clean persistent video, \"Alarm on\" and \"Starts per hour\" are the shift-alarm false positives on test.", "",
              f"### {gname}: update counts (sum over conditions)", "", "| Row | Counts |", "|---|---|"]
        tot = {}
        for c in cs:
            for n, x in g["counters"][c].items():
                for k, v in x.items():
                    tot.setdefault(n, {}).setdefault(k, 0)
                    tot[n][k] += v
        L += [f"| {NAMES.get(n, n)} | " + ", ".join(f"{k} {v:,}" for k, v in x.items()) + " |" for n, x in tot.items()]
        L.append("")
    L += ["## 3. Latency (batch 1)", ""]
    if lat:
        L += [f"GPU load before / after: {lat['gpu_before']} / {lat['gpu_after']}. {lat['includes']}.", "",
              "| Measured | p50 ms | p95 ms | p99 ms | worst ms | steps over 250 ms | delay |", "|---|---|---|---|---|---|---|"]
        L += [f"| {k} | {v['p50']:.1f} | {v['p95']:.1f} | {v['p99']:.1f} | {v['max']:.1f} | {v['missed']} of {v['n']} | {v.get('delay', '-')} |"
              for k, v in lat["rows"].items()]
        L += ["", f"Frozen delays: {lat['delays']}. {lat['late_updates_in_accuracy_runs']}.", ""]
    L += ["## 4. Checks", "", "| Check | Result | Detail |", "|---|---|---|"]
    for k, v in chk.items():
        if isinstance(v, dict):
            L.append(f"| {k} | {'passed' if v.get('pass') else '**FAILED**'} | {json.dumps({a: b for a, b in v.items() if a not in ('pass', 'per_case', 'per_condition', 'per_row_video', 'tests')})[:300].replace('|', '/')} |")
    L += ["", "## 5. Design, hashes, time, disk, rerun", "",
          "- Design choices: `experiments/ours_tta2/results/DESIGN.md`.",
          f"- Wall time {st.get('hours', 0):.2f} h; disk used by `out/` {st.get('disk_gb', 0):.1f} GB; code hash `{st.get('code')}`.",
          "- GPUs used (unit -> GPU): " + "; ".join(f"{u}: GPU {g}" for u, g in sorted((st.get("gpus") or {}).items())) + ".",
          "- Model SHA-256 (checked at the start and before each test group):"]
    L += [f"  - {m}: " + ", ".join(f"{f} `{h[:16]}…`" for f, h in st.get("model_hashes", {}).get(m, {}).items()) for m in MODELS]
    L += ["- Rerun / later groups: `experiments/ours_tta2/code/launch.sh <groups>` (for example `g2_persistent_s3`); finished "
          "units are skipped and the frozen config is reused unchanged.", "",
          "**Safe to commit:** `experiments/ours_tta2/code/` and the small files in `experiments/ours_tta2/results/`. "
          "Never commit `experiments/ours_tta2/out/`."]
    open(os.path.join(RES, "FINAL_REPORT.md"), "w").write("\n".join(L) + "\n")
    jdump(os.path.join(RES, "final_results.json"), st)


_ = (TTA, sha256, jload)
