"""Analysis of finished test groups and the final report (phase_c.md section 7)."""
import json
import multiprocessing as mp
import os
import time

import numpy as np

from common import (POLICIES, RES, TTA, WARM, AlarmScore, FILES, corrupted_mask, labels, saved, score, sha256,
                    stream_parts, write_json, write_text)
from runner import Unit

ADAPT = ["ema", "prior", "core", "no_alarm", "no_levels", "no_revert"]
ADDS = ["core_gru", "core_head_guard_on", "core_head_guard_off", "final"]
NAMES = {"noadapt": "NoAdapt", "ema": "AlwaysOn-EMA", "prior": "AlwaysOn-prior", "core": "Ours-core",
         "no_alarm": "Ours-no-alarm", "no_levels": "Ours-no-levels", "no_revert": "Ours-no-revert",
         "core_gru": "Core + GRU option", "core_head_guard_on": "Core + head update (guard on)",
         "core_head_guard_off": "Core + head update (guard off)", "final": "Ours-final"}
BINS = [(0, 20), (20, 40), (40, 80), (80, 10 ** 9)]
NBOOT = 1000


# ----------------------------------------------------------------- bootstrap
def boot_map(P, Y, vi, W, dev, chunk=50):
    """mAP (x100) under per-video integer weights. P, Y [N, C], vi [N] video index, W [B, V] -> [B]. Ties are
    grouped as in scikit-learn; a class without positives in a resample is left out of that resample's mean."""
    import torch
    vi = torch.as_tensor(vi, device=dev)
    W = torch.as_tensor(W, device=dev, dtype=torch.float32)
    tot, n = (torch.zeros(len(W), device=dev, dtype=torch.float64) for _ in range(2))
    for c in range(P.shape[1]):
        p = torch.as_tensor(P[:, c], device=dev)
        s, o = p.sort(descending=True)
        y = torch.as_tensor(Y[:, c], device=dev)[o].float()
        if float(y.sum()) == 0:
            continue
        last = torch.ones_like(s, dtype=torch.bool)
        last[:-1] = s[1:] != s[:-1]
        last = last.nonzero()[:, 0]
        v = vi[o]
        for b in range(0, len(W), chunk):
            w = W[b:b + chunk][:, v]
            tp = (w * y).cumsum(1)[:, last]
            al = w.cumsum(1)[:, last]
            pos = tp[:, -1]
            d = torch.diff(tp, dim=1, prepend=torch.zeros_like(tp[:, :1]))
            ap = (d * tp / al.clamp_min(1)).double().sum(1) / pos.clamp_min(1)
            tot[b:b + chunk] += torch.where(pos > 0, ap, torch.zeros_like(ap))
            n[b:b + chunk] += (pos > 0).double()
    return (100 * tot / n.clamp_min(1)).cpu().numpy()


# ------------------------------------------------------------ per-series work
def analyse_series(job):
    root, uid, row, pol, cell, head = job
    u = Unit(root, uid)
    P, vids, stream = u.probs(row, pol, tuple(cell), head), u.vids, cell[1]
    out = {"row": row, "policy": pol, "cond": cell[0], "stream": stream, "head": head, "all": score(P, vids)}
    if stream == "persistent" or head != "joint":
        return out
    T = dict(zip(vids, u.T))
    parts = {}
    for name in [x[0] for x in stream_parts(9, stream)]:
        mk = {}
        for v in vids:
            m = np.zeros(T[v], bool)
            for nm, s, e, _ in stream_parts(T[v], stream):
                if nm == name:
                    m[s:e] = True
            mk[v] = m
        parts[name] = score(P, vids, mk)
    bins = {}
    names = [x[0] for x in stream_parts(9, stream)][1:]
    for name in names:
        for a, b in BINS:
            mk = {}
            for v in vids:
                m = np.zeros(T[v], bool)
                for nm, s, e, _ in stream_parts(T[v], stream):
                    if nm == name:
                        m[min(e, s + a):min(e, s + b)] = True
                mk[v] = m
            bins[f"after_change_to_{name}|{a}-{b - 1 if b < 10 ** 9 else 'end'}"] = score(P, vids, mk)
    for d in list(parts.values()) + list(bins.values()):
        d["missing_classes"] = [c for c in range(1, 21) if c not in (d.get("class_ap") or {})]
    bt = []
    for k in range(20):                                     # background share over relative video time
        h = [P[v][(T[v] * k) // 20:(T[v] * (k + 1)) // 20].argmax(1) == 0 for v in vids]
        bt.append(100 * float(np.concatenate(h).mean()))
    return dict(out, parts=parts, bins=bins, bg_over_time_20bins=bt)


def alarm_analysis(u, cfg, ref, clean_d):
    """Shift-alarm results for Ours-core's alarm settings, per policy and cell."""
    from sklearn.metrics import roc_auc_score
    out = []
    for pol in POLICIES:
        s = cfg["settings"][pol]["core"]
        for cell in map(tuple, u.meta["cells"]):
            d, lv = u.alarm(pol, s["rho"], cell), u.alarm(pol, s["rho"], cell, s["pct"])
            x = {"policy": pol, "cond": cell[0], "stream": cell[1]}
            L = np.concatenate([lv[v][WARM:] for v in u.vids])
            x["share_none_mild_strong_pct"] = [100 * float((L == k).mean()) for k in range(3)]
            if cell[1] == "persistent":
                D = np.concatenate([d[v][WARM:] for v in u.vids])
                if cell[0] != "clean":
                    C = clean_d[pol]
                    x["auroc_vs_clean"] = float(roc_auc_score(np.r_[np.ones(len(D)), np.zeros(len(C))], np.r_[D, C]))
                else:
                    starts = sum(int(((lv[v][1:] > 0) & (lv[v][:-1] == 0)).sum()) for v in u.vids)
                    x["shift_alarm_false_positive_step_pct"] = 100 * float((L > 0).mean())
                    x["shift_alarm_false_positive_starts_per_hour"] = starts / (sum(u.T) * 0.25 / 3600)
            else:
                det, off = [], []
                c = {k: 0 for k in ("onset_already_on", "onset_missed", "end_not_on", "end_never_off")}
                rec = {"mean": [], "var": []}
                rc = {k: {"no_adaptation": 0, "never": 0} for k in rec}
                dist = u.dist("core", pol, cell)
                for v in u.vids:
                    (_, c0, c1, _), = [q for q in stream_parts(len(lv[v]), cell[1]) if q[3]]
                    on = lv[v] > 0
                    if c0 > 0 and on[c0 - 1]:
                        c["onset_already_on"] += 1
                    else:
                        h = np.nonzero(on[c0:c1])[0]
                        det.append(int(h[0])) if len(h) else c.__setitem__("onset_missed", c["onset_missed"] + 1)
                    if c1 >= len(on):
                        continue
                    if not on[c1 - 1]:
                        c["end_not_on"] += 1
                    else:
                        h = np.nonzero(~on[c1:])[0]
                        off.append(int(h[0])) if len(h) else c.__setitem__("end_never_off", c["end_never_off"] + 1)
                    for k, q in enumerate(("mean", "var")):
                        z = dist[v][k]
                        if z[c1] == 0:
                            rc[q]["no_adaptation"] += 1
                        else:
                            h = np.nonzero(z[c1:] < 0.05 * z[c1])[0]
                            rec[q].append(int(h[0])) if len(h) else rc[q].__setitem__("never", rc[q]["never"] + 1)
                st = lambda a: {"n": len(a), "mean": float(np.mean(a)), "median": float(np.median(a)),   # noqa: E731
                                "p90": float(np.percentile(a, 90))} if a else {"n": 0}
                x.update(detection_delay_steps=st(det), off_delay_steps=st(off), counts=c, videos=len(u.vids),
                         recovery_steps={q: dict(st(rec[q]), **rc[q]) for q in rec})
            out.append(x)
    return out


PAIRS = [("core", "noadapt"), ("final", "noadapt"), ("core", "ema"), ("core", "prior"), ("final", "ema"),
         ("final", "prior")]
ABL = {"alarm": ("core", "no_alarm"), "levels": ("core", "no_levels"), "revert": ("core", "no_revert"),
       "GRU option": ("core_gru", "core"), "head update, guard on": ("core_head_guard_on", "core"),
       "head update, guard off": ("core_head_guard_off", "core"),
       "guard (on minus off; each with its own tuned lr and Fisher weight)": ("core_head_guard_on", "core_head_guard_off"),
       "all kept additions (final minus core)": ("final", "core")}


def bootstrap(u, dev):
    """95% intervals of the mean over the unit's corrupted cells, paired over videos (seed 0)."""
    vids = u.vids
    lab = [labels(v) for v in vids]
    Y = np.concatenate([y[m] for y, m in lab])[:, 1:]
    vi = np.concatenate([np.full(int(m.sum()), i) for i, (_, m) in enumerate(lab)])
    W = np.random.RandomState(0).multinomial(len(vids), np.full(len(vids), 1 / len(vids)), size=NBOOT)
    W = np.concatenate([np.ones((1, len(vids)), int), W])          # row 0 = the real videos
    cells = [tuple(c) for c in u.meta["cells"] if c[0] != "clean"]
    M = {}

    def get(row, pol):
        k = (row, "none" if row == "noadapt" else pol)
        if k not in M:
            M[k] = np.mean([boot_map(np.concatenate([p[v][m] for v, (_, m) in zip(vids, lab)])[:, 1:], Y, vi, W, dev)
                            for p in (u.probs(k[0], k[1], c) for c in cells)], 0)
        return M[k]
    out = []
    for pol in POLICIES:
        for kind, prs in (("baseline", [(f"{a} - {b}", (a, b)) for a, b in PAIRS]), ("ablation", list(ABL.items()))):
            for name, (a, b) in prs:
                d = get(a, pol) - get(b, pol)
                lo, hi = np.percentile(d[1:], [2.5, 97.5])
                out.append({"policy": pol, "kind": kind, "name": name, "a": a, "b": b, "diff": float(d[0]),
                            "ci95": [float(lo), float(hi)],
                            "verdict": "helped" if lo > 0 else "hurt" if hi < 0 else "not shown"})
    return out


def analyse_group(root, uid, cfg, ref, clean_d, dev, workers=8):
    """Full analysis of one complete group -> dict (saved by the driver)."""
    u = Unit(root, uid)
    cells = [tuple(c) for c in u.meta["cells"]]
    jobs = []
    for c in cells:
        jobs.append((root, uid, "noadapt", "none", c, "joint"))
        jobs += [(root, uid, r, p, c, "joint") for r in ADAPT + ADDS for p in POLICIES]
        for k in range(3):
            jobs.append((root, uid, "noadapt", "none", c, f"fresh{k}"))
            jobs += [(root, uid, r, p, c, f"fresh{k}") for r in ("ema", "prior", "core") for p in POLICIES]
    with mp.get_context("spawn").Pool(workers) as pool:
        rows = pool.map(analyse_series, jobs, chunksize=4)
    return {"uid": uid, "cells": cells, "videos": len(u.vids), "rows": rows, "alarm": alarm_analysis(u, cfg, ref, clean_d),
            "bootstrap": bootstrap(u, dev), "lane_counters": u.meta["lane_counters"],
            "head_counters": u.meta["head_counters"]}


def clean_alarm_scores(vids, cfg, ref):
    mu, var = ref
    out = {}
    for pol in POLICIES:
        a = AlarmScore(mu, var, cfg["settings"][pol]["core"]["rho"])
        out[pol] = np.concatenate([a.video(saved("stats_last", "clean", v)[:, :512], pol == "episodic")[WARM:] for v in vids])
    return out


# --------------------------------------------------------------------- report
def k400_table():
    p = os.path.join(TTA, "experiments", "source_model", "results", "noadapt_b.json")
    t = json.load(open(p))["test"]
    return {c: float(np.mean([r["mAP"] for r in x["k400"]])) for c, x in t.items()}


def get(g, row, pol, cond, head="joint"):
    for r in g["rows"]:
        if (r["row"], r["policy"], r["cond"], r["head"]) == (row, "none" if row == "noadapt" else pol, cond, head):
            return r
    return None


def corr_conds(g):
    return [c[0] for c in g["cells"] if c[0] != "clean"]


def mean_of(g, row, pol, f=lambda r: r["all"]["mAP"], head="joint"):
    v = [f(get(g, row, pol, c, head)) for c in corr_conds(g)]
    v = [x for x in v if x is not None]
    return float(np.mean(v)) if v else None


def fmt(x, d=1):
    return "-" if x is None else f"{x:.{d}f}"


def build(state):
    """state: dict with keys status, reason, groups {name: {info, analysis|None}}, cfg, checks, latency, hours, ..."""
    cfg, G, L = state.get("cfg"), state["groups"], []
    done = {k: v["analysis"] for k, v in G.items() if v.get("analysis")}
    partial = state["status"] != "DONE"
    L += ["# " + ("PARTIAL REPORT: " if partial else "") + "Alarm-controlled BN adaptation on source (b)", "",
          f"Generated {time.strftime('%F %T')} (container clock). Status: **{state['status']}**"
          + (f". Reason: {state['reason']}" if state.get("reason") else "") + ".", "", "## 1. Summary", ""]
    chk = state.get("checks") or {}
    failed = [k for k, v in chk.items() if isinstance(v, dict) and v.get("pass") is False]
    L.append("**Finished test groups:** " + (", ".join(done) or "none") + ".")
    sk = [f"{k} ({v['why']})" for k, v in G.items() if not v.get("analysis")]
    L.append("**Not finished or skipped:** " + (", ".join(sk) or "none") + ".")
    L.append("**Checks:** " + ("no checks were recorded" if not chk else "FAILED: " + ", ".join(failed) if failed else
                               "all recorded Stage 0 checks passed") + ". Live NoAdapt is compared with `features_b` "
             "(limit 0.1 mAP) before any unit is accepted.")
    L.append(f"**Phase A:** {state.get('phase_a', 'unknown')}. **Job time used:** {state.get('hours', 0):.2f} h of 36 h.")
    L.append("")
    k4 = k400_table()
    pg = [(lv, done.get(f"persistent_s{lv}")) for lv in (5, 3)]
    clean_g = done.get("persistent_s5")
    main = ["noadapt", "ema", "prior", "core", "final"]
    if any(g for _, g in pg):
        L += ["### Main result: persistent streams, test mAP, joint head (one seed)", "",
              "| Method | Policy | Clean | Level 3 mean of 12 | Level 5 mean of 12 |", "|---|---|---|---|---|"]
        for row in main:
            for pol in (["none"] if row == "noadapt" else POLICIES):
                c = get(clean_g, row, pol, "clean") if clean_g else None
                L.append(f"| {NAMES[row]} | {pol} | {fmt(c and c['all']['mAP'])} | "
                         + " | ".join(fmt(mean_of(g, row, pol)) if g else "-" for g in (dict(pg)[3], dict(pg)[5])) + " |")
        m = {lv: np.mean([v for c, v in k4.items() if c.endswith(f"_s{lv}")]) for lv in (3, 5)}
        L.append(f"| K400 NoAdapt (existing, mean of 3 seeds) | none | {k4['clean']:.1f} | {m[3]:.1f} | {m[5]:.1f} |")
        L += ["", "K400 is compared on persistent streams only. Its mean is over 3 head seeds; the joint head is one seed.", ""]
    for stream in ("transient", "switch"):
        gs = [(lv, done.get(f"{stream}_s{lv}")) for lv in (5, 3)]
        if not any(g for _, g in gs):
            continue
        ps = [x[0] for x in stream_parts(9, stream)]
        for lv, g in gs:
            if not g:
                continue
            L += [f"### {stream.capitalize()} streams, level {lv} (mean of 12): mAP over all steps and in each part", "",
                  "| Method | Policy | All | " + " | ".join(ps) + " |", "|---|---|---|" + "---|" * len(ps)]
            for row in main:
                for pol in (["none"] if row == "noadapt" else POLICIES):
                    L.append(f"| {NAMES[row]} | {pol} | {fmt(mean_of(g, row, pol))} | " + " | ".join(
                        fmt(mean_of(g, row, pol, lambda r, q=q: r['parts'][q].get('mAP'))) for q in ps) + " |")
            L.append("")
            if stream == "transient":
                L += ["`clean2` is the clean part after the corruption ends (source accuracy after adaptation). "
                      "Compare it with NoAdapt in the same column: both use the same steps.", ""]
    if done:
        L += ["### Does our method win? (paired difference in mean mAP over the corrupted conditions)", "",
              "`a - b` above 0 means a is better. The 95% interval comes from 1,000 paired video resamples. "
              "**It covers test-video variation only.** It doesn't cover training seeds, and continual streams "
              "aren't rerun in a new order.", "",
              "| Group | Policy | a - b | Difference | 95% interval | a vs b |", "|---|---|---|---|---|---|"]
        word = {"helped": "WIN", "hurt": "**LOSS**", "not shown": "no clear difference"}
        for n, g in done.items():
            for b in g["bootstrap"]:
                if b["kind"] == "baseline":
                    L.append(f"| {n} | {b['policy']} | {NAMES[b['a']]} - {NAMES[b['b']]} | {b['diff']:+.2f} | "
                             f"[{b['ci95'][0]:+.2f}, {b['ci95'][1]:+.2f}] | {word[b['verdict']]} |")
        L += ["", "**Against K400 NoAdapt** (persistent only; no interval, because K400's per-step outputs aren't used here):", ""]
        for lv, g in pg:
            if g:
                kk = float(np.mean([k4[c] for c in corr_conds(g)]))
                for row in ("core", "final"):
                    for pol in POLICIES:
                        x = mean_of(g, row, pol)
                        L.append(f"- Level {lv}, {NAMES[row]}, {pol}: {x:.1f} vs K400 {kk:.1f}, **{'ahead' if x > kk else 'behind or equal'}** ({x - kk:+.1f}).")
        L += ["", "### Did each part help?", "",
              "\"helped\" or \"hurt\" means the 95% interval of the paired difference excludes 0; otherwise \"not shown\". "
              "Where an addition wasn't kept, its row shows its best held-out setting and **isn't part of the final method**.", "",
              "| Group | Policy | Part | Difference | 95% interval | Result |", "|---|---|---|---|---|---|"]
        for n, g in done.items():
            for b in g["bootstrap"]:
                if b["kind"] == "ablation":
                    L.append(f"| {n} | {b['policy']} | {b['name']} | {b['diff']:+.2f} | [{b['ci95'][0]:+.2f}, {b['ci95'][1]:+.2f}] | {b['verdict']} |")
        L.append("")
    if cfg:
        L += ["### Chosen settings (held-out 20 videos, frozen before any adapted test result)", "",
              "| Policy | Item | Setting |", "|---|---|---|"]
        for pol in POLICIES:
            for k, v in cfg["settings"][pol].items():
                L.append(f"| {pol} | {k} | `{json.dumps(v)}` |")
            h = cfg["heldout"]
            for r, e in list(h["T1"][pol].items()) + [("ours after T2", h["T2"][pol])]:
                L.append(f"| {pol} | clean guard, {r} | {'passed' if e['clean_guard_ok'] else '**clean guard failed**'} "
                         f"(clean {e['clean']:.2f} vs NoAdapt {h['clean_reference']:.2f}; score {e['score']:.2f}) |")
        L += ["", "Additions kept: " + "; ".join(
            f"{pol}: GRU option `{cfg['settings'][pol]['gru_kept']}`, head update "
            + ("kept" if cfg["settings"][pol]["head_kept"] else "**not kept**") for pol in POLICIES) + ".",
            f"Cuts made before scoring: {cfg['cuts'] or 'none'}. Precision: `{cfg['precision']}`.", ""]
    L += ["**Not in this run:** backbone TENT/EATA, SAR, RDumb, the labelled upper bound, EPIC-Kitchens and 6 frames "
          "per step. **This is not the full baseline list.** The two AlwaysOn rows are our own controls, not exact "
          "copies of published methods. The numbers in our grids are design choices for this run, not published settings.", ""]

    # ------------------------------------------------------------ full tables
    L += ["---", "", "## 2. Full tables", ""]
    allrows = ["noadapt"] + ADAPT + ADDS
    for n, g in done.items():
        cs = [c[0] for c in g["cells"]]
        L += [f"### {n}: mAP per condition", "", "| Method | Policy | " + " | ".join(cs) + " | mean (no clean) |",
              "|---|---|" + "---|" * (len(cs) + 1)]
        for row in allrows:
            for pol in (["none"] if row == "noadapt" else POLICIES):
                note = ""
                if cfg and row == "core_gru" and cfg["settings"][pol]["gru_kept"] == "none":
                    note = " (not in final method)"
                if cfg and row.startswith("core_head") and (cfg["settings"][pol]["head_kept"] or {}).get("guard") != (row.endswith("_on")):
                    note = " (not in final method)"
                L.append(f"| {NAMES[row]}{note} | {pol} | " + " | ".join(fmt(get(g, row, pol, c)["all"]["mAP"]) for c in cs)
                         + f" | {fmt(mean_of(g, row, pol))} |")
        if n.startswith("persistent"):
            L.append("| K400 NoAdapt | none | " + " | ".join(fmt(k4[c]) for c in cs) + f" | {np.mean([k4[c] for c in corr_conds(g)]):.1f} |")
        L += ["", f"### {n}: decision metrics and calibration (mean over the corrupted conditions)", "",
              "| Method | Policy | Predicted background % | True background % | Missed actions % | False alarms % | ECE (15 bins) |",
              "|---|---|---|---|---|---|---|"]
        for row in allrows:
            for pol in (["none"] if row == "noadapt" else POLICIES):
                L.append(f"| {NAMES[row]} | {pol} | " + " | ".join(
                    fmt(mean_of(g, row, pol, lambda r, q=q: r["all"][q])) for q in
                    ("pred_bg_pct", "gt_bg_pct", "missed_action_pct", "false_alarm_pct", "ece_top1")) + " |")
        L += ["", f"### {n}: fresh GRU heads (mean ± std over 3 heads)", "",
              "This measures head variation only: the backbone and the frozen settings are the same. The joint head "
              "isn't included, and its difference from the fresh heads isn't a training gain.", "",
              "| Method | Policy | Mean of the corrupted conditions |", "|---|---|---|"]
        for row in ("noadapt", "ema", "prior", "core"):
            for pol in (["none"] if row == "noadapt" else POLICIES):
                v = [mean_of(g, row, pol, head=f"fresh{k}") for k in range(3)]
                L.append(f"| {NAMES[row]} | {pol} | {np.mean(v):.1f} ± {np.std(v):.1f} |")
        if not n.startswith("persistent"):
            bk = list(get(g, "noadapt", "none", cs[0])["bins"])
            L += ["", f"### {n}: after each change, mAP / predicted background % (mean of conditions)", "",
                  "Steps since the change. Classes missing from a part or bin are listed in `final_results.json`; "
                  "every method uses the same classes.", "", "| Method | Policy | " + " | ".join(bk) + " |", "|---|---|" + "---|" * len(bk)]
            for row in allrows:
                for pol in (["none"] if row == "noadapt" else POLICIES):
                    L.append(f"| {NAMES[row]} | {pol} | " + " | ".join(
                        fmt(mean_of(g, row, pol, lambda r, q=q: r["bins"][q].get("mAP"))) + " / "
                        + fmt(mean_of(g, row, pol, lambda r, q=q: r["bins"][q].get("pred_bg_pct"))) for q in bk) + " |")
        L += ["", f"### {n}: shift alarm (Ours-core's settings)", ""]
        if n.startswith("persistent"):
            L += ["| Policy | Condition | AUROC vs clean | Steps none / mild / strong % | Shift-alarm false positives (clean only) |", "|---|---|---|---|---|"]
            for x in g["alarm"]:
                fp = "-" if "shift_alarm_false_positive_step_pct" not in x else \
                    f"{x['shift_alarm_false_positive_step_pct']:.1f}% of steps, {x['shift_alarm_false_positive_starts_per_hour']:.1f} starts per hour"
                L.append(f"| {x['policy']} | {x['cond']} | {fmt(x.get('auroc_vs_clean'), 3)} | "
                         + " / ".join(f"{q:.1f}" for q in x["share_none_mild_strong_pct"]) + f" | {fp} |")
        else:
            L += ["Delays are in steps (0.25 s) over the videos where the event happened. The other videos are "
                  "counted in their own columns, not left out silently.", "",
                  "| Policy | Condition | Detection delay, median (n) | Already on before | Missed | Off delay, median (n) | Not on at the end | Never turned off | "
                  "Recovery of BN means, median (n) / never / no adaptation | Recovery of BN variances |", "|---|---|---|---|---|---|---|---|---|---|"]
            for x in g["alarm"]:
                d, o, c, rc = x["detection_delay_steps"], x["off_delay_steps"], x["counts"], x["recovery_steps"]
                q = lambda z: f"{fmt(z.get('median'))} ({z['n']})"                                       # noqa: E731
                w = lambda z: f"{q(z)} / {z['never']} / {z['no_adaptation']}"                             # noqa: E731
                L.append(f"| {x['policy']} | {x['cond']} | {q(d)} | {c['onset_already_on']} | {c['onset_missed']} | {q(o)} | "
                         f"{c['end_not_on']} | {c['end_never_off']} | {w(rc['mean'])} | {w(rc['var'])} |")
        tot = {}
        for l in g["lane_counters"] + g["head_counters"]:
            for k, v in l["counters"].items():
                tot.setdefault((l["row"], l["policy"]), {}).setdefault(k, 0)
                tot[(l["row"], l["policy"])][k] += v
        L += ["", f"### {n}: update counts (sum over conditions)", "", "| Method | Policy | Counts |", "|---|---|---|"]
        L += [f"| {NAMES.get(r, r)} | {p} | " + ", ".join(f"{k} {v:,}" for k, v in c.items()) + " |" for (r, p), c in tot.items()]
        L.append("")
    inc = {k: v for k, v in G.items() if not v.get("analysis")}
    L += ["## 3. Incomplete or skipped groups (no averages)", ""]
    L += [f"- **{k}:** {v['why']}" for k, v in inc.items()] or ["None."]
    L += ["", "## 4. Latency and deadline", "",
          "Batch size 1 on the job's GPU. Includes moving one preprocessed frame to the GPU; **video decoding and "
          "preprocessing are not included**. Batched evaluation speed is never reported as latency.", ""]
    lat = state.get("latency")
    if lat:
        L += [f"GPU load before / after: {lat['gpu_before']} / {lat['gpu_after']}. 100 warm-up and 1,000 measured steps.", "",
              "| Measured | p50 ms | p95 ms | p99 ms | Worst ms | Steps over 250 ms | Update delay (steps) |", "|---|---|---|---|---|---|---|"]
        for k, v in lat["rows"].items():
            L.append(f"| {k} | " + " | ".join(f"{v[q]:.1f}" for q in ("p50", "p95", "p99", "max")) + f" | {v['missed']} of {v['n']} | {v.get('delay', '-')} |")
        L += ["", f"Frozen delays used in all accuracy runs: `{json.dumps(lat['delays'])}`. With a delay of 1, no update is "
              "late in the accuracy runs. `steps_with_pending_update` and the `blocked` counts in section 2 show the "
              "steps that used older parameters when the delay is longer.", ""]
    else:
        L += ["Not measured.", ""]
    L += ["## 5. Checks", "", "| Check | Result | Detail |", "|---|---|---|"]
    for k, v in chk.items():
        if isinstance(v, dict) and "pass" in v:
            L.append(f"| {k} | {'passed' if v['pass'] else '**FAILED**'} | {str(v.get('detail', ''))[:300].replace('|', '/')} |")
    L += ["", "## 6. Design choices, plan differences, files and rerun", "",
          "- Design choices and differences from the plan: `experiments/ours_tta/DESIGN.md`.",
          "- The final numbers are in `results/final_results.json` (per condition, with per-class AP); tuning tables are "
          "in `results/tuning_T{1,2,3}.json`.",
          f"- Frozen config SHA-256: `{state.get('frozen_sha')}`. Code hash: `{state.get('code')}`.",
          f"- Disk used by this experiment: {state.get('disk_gb', 0):.1f} GB. Time per stage (h): `{json.dumps(state.get('stage_hours', {}))}`."]
    L += [f"- `{k}`: `{os.path.relpath(p, TTA)}` (`{sha256(p)}`)" for k, p in FILES.items()]
    L += ["- To rerun: `experiments/ours_tta/launch.sh`. It resumes finished work, and refuses to continue if the code "
          "or the frozen config changed.", "",
          "**Files that are safe to commit:** `phase_c.md`, `experiments/ours_tta/*.py`, `*.sh`, `DESIGN.md`, and the "
          "small JSON/Markdown files in `results/`. Never commit `experiments/ours_tta/out/`.", ""]
    write_text(os.path.join(state["res_dir"], "FINAL_REPORT.md"), "\n".join(L))
    write_json(os.path.join(state["res_dir"], "final_results.json"),
               {k: v for k, v in state.items() if k != "res_dir"})


__all__ = ["corrupted_mask", "RES"]
