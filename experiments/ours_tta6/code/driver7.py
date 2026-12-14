"""ours_tta6: held-out corruption development on validation videos (choose between Boost and Boost-ML / Smooth /
Smooth-ML). Stages: checks -> smoke test (2 videos per corruption, time estimate; stop if > 12 h) -> 16 units (4 fold
models x 4 development corruptions, each fold model on its 50 unseen validation videos) -> analysis (scores, selection
rule with the paired bootstrap, alarm coverage) -> latency -> results/REPORT.md. Then stop. No test video, no test
corruption. Settings: results/frozen_config.json (written by --freeze before any run; the driver refuses to run if the
code, a model, the alarm references or the rows changed). Exit: 0 done, 3 controlled stop, 1 crash.
"""
import argparse
import itertools
import json
import os
import shutil
import sys
import time
import traceback

import numpy as np

import c6
from c6 import (SHARD, SHARD_FOLDS, BASE, BOOT_B, BOOT_SEED, CANDIDATES, DEV, DEV_CONDS, FLAG_DROP, FOLDS, LEVEL, NAMES, O5_CLEAN, O5_FROZEN,
                O5_UNITS, ORDER, OUT6, REF_ML_JSON, RES6, ROWS, SMOKE_LIMIT_H, code_hash6, sha256)
from c5 import (ALARM_REF, MODELS, REF_ML, RHO, WARM, AlarmLevel, AlarmScore, CheckFailed, check_models, jdump, jload,
                model_hashes, n_steps, require, score, videos)
import devcorr

FROZEN = os.path.join(RES6, "frozen_config.json")
U, CHK, SMK = (os.path.join(OUT6, x) for x in ("units", "checks", "smoke"))
GPU = os.environ.get("O6_GPU", "?")
os.makedirs(OUT6, exist_ok=True)
EX = os.path.join(RES6, "examples")


def log(s):
    print(f"{time.strftime('%F %T')} [gpu {GPU} shard {SHARD}] {s}", flush=True)


# --------------------------------------------------------------------------------------------- frozen settings
def make_frozen():
    import corruptions as C
    o5 = jload(O5_FROZEN)
    clash = [n for n in DEV if n in C.TEST_TYPES]
    require(not clash, f"development corruptions in the test set: {clash}")
    ref = jload(REF_ML_JSON)
    require(sha256(REF_ML) == ref["sha256"], "ours_tta5 multi-layer reference changed")
    cfg = {"kind": "real", "job": "ours_tta6 held-out corruption development (validation videos only)",
           "written": time.strftime("%F %T"), "code": code_hash6(), "models": {m: model_hashes()[m] for m in FOLDS},
           "precision": "strict float32 (TF32 off, no autocast)", "policy": "episodic (every video its own stream), persistent "
           "corruption (every step corrupted)",
           "rows": ROWS, "rows_from": {"ours_tta5_frozen_sha256": sha256(O5_FROZEN), "ours_tta5_code": o5["code"],
                                       "identical": json.loads(json.dumps(ROWS)) == o5["rows"]},
           "alarm": {"layer1_reference_sha256": sha256(ALARM_REF), "ml_reference_sha256": sha256(REF_ML),
                     "thresholds": "ours_tta5's (clean training videos); not recomputed or adjusted",
                     "layer1_mild": o5["alarm_l1"]["mild"], "ml_mild": {f: ref["folds"][f]["mild"] for f in FOLDS}},
           "data": {"models": FOLDS, "videos": "each fold model's 50 unseen validation videos (fold_membership.json)",
                    "corruptions": DEV_CONDS, "level": LEVEL, "params": devcorr.PARAMS, "sources": devcorr.SOURCES,
                    "implementation": "ImageNet-C reference functions (hendrycks/robustness make_imagenet_c.py, sha256 "
                                      f"{sha256(os.path.join(c6.REFSRC, 'hendrycks_make_imagenet_c.py'))}), global np.random "
                                      "replaced by a per-frame RandomState", "test_corruptions_excluded": C.TEST_TYPES,
                    "pipeline": "as the 12 test corruptions: ffmpeg fps=24 decode, Resize(256) + CenterCrop(224), corrupt the "
                                "last frame of each 6-frame step, seed corruptions.frame_seed(video, name, level, frame), "
                                "uint8 by truncation; prepared on the fly (8 workers), deleted after each video"},
           "score": "per row: each fold's mAP on its 50 videos for each development corruption, mean over the 4 folds, then mean "
                    "over the 4 corruptions",
           "selection_rule": {"base": BASE, "candidates": CANDIDATES,
                              "gain": "score(candidate) - score(Boost)",
                              "bootstrap": f"paired over videos: resample the 200 (fold, video) pairs with replacement "
                                           f"(multinomial, numpy RandomState({BOOT_SEED})), {BOOT_B} draws, the same draws for "
                                           "every row and corruption; per draw each fold's mAP is recomputed on its resampled "
                                           "videos (repeats weighted), then the mean score as above",
                              "ci": "95% percentile interval of the gain over the draws",
                              "rule": "a candidate replaces Boost only if its 95% CI lower bound of the gain over Boost is > 0; "
                                      "if more than one qualifies, the one with the largest mean gain (gain on the actual "
                                      "videos) wins; otherwise Boost stays. No other criteria."},
           "checks": ["development corruptions not among the 12 test corruptions",
                      "corrupted frames valid uint8, same shape as clean, differ from clean; one example PNG per corruption",
                      "corrupted frames identical when made twice",
                      "the same video run twice (all rows) gives identical outputs",
                      "NoAdapt on clean equals ours_tta5 NoAdapt bitwise (2 videos per fold model)",
                      "bootstrap mAP with unit weights equals the scikit-learn mAP"],
           "smoke": f"fold0, 2 shortest unseen videos per corruption; total time estimated; stop if the estimate > {SMOKE_LIMIT_H} h",
           "flag": f"a corruption where NoAdapt drops less than {FLAG_DROP} mAP below clean (mean of 4 folds) is flagged, not dropped",
           "noadapt_guard": "the saved-feature guard of earlier runs needs saved features, which exist only for clean video; "
                            "replaced here by the clean NoAdapt equality check",
           "after": "report and stop; no test-video runs",
           "amendment_1": {"written": "2026-12-14, after the checks and smoke test of the first launch and before any development "
                                      "unit finished (no development result existed)",
                           "change": "two GPUs (6 and 7, the user's decision): shard a = fold0/fold1 units (+ checks and smoke "
                                     "test), shard b = fold2/fold3 units; each shard its own frame folder; the shard that finishes "
                                     "last does the analysis, latency and report", "settings_changed": "none",
                           "first_freeze_sha256": "e7e3548f122397be83ab2849310b0271ef72855a5f6fec82a7c67efcd61d39a6"}}
    require(cfg["rows_from"]["identical"], "rows differ from ours_tta5's frozen rows")
    jdump(FROZEN, cfg)
    open(FROZEN + ".sha256", "w").write(sha256(FROZEN) + "\n")
    print("frozen:", sha256(FROZEN), "code", cfg["code"][:12])


def load_frozen():
    require(os.path.exists(FROZEN) and sha256(FROZEN) == open(FROZEN + ".sha256").read().strip(), "frozen config missing or changed")
    cfg = json.load(open(FROZEN))
    require(cfg["code"] == code_hash6(), "the code changed after the settings were frozen")
    require(cfg["models"] == {m: model_hashes()[m] for m in FOLDS}, "a model file changed after freezing")
    require(cfg["alarm"]["layer1_reference_sha256"] == sha256(ALARM_REF), "the layer1 alarm reference changed")
    require(cfg["alarm"]["ml_reference_sha256"] == sha256(REF_ML), "the multi-layer alarm reference changed")
    require(cfg["rows"] == json.loads(json.dumps(ROWS)), "rows differ from the frozen config")
    return cfg


# --------------------------------------------------------------------------------------------- units
def unseen():
    return {f: sorted(videos()["folds"][f]["unseen"]) for f in FOLDS}


def run(ctx, root, uid, vids, cond, check_noadapt):
    from runner6 import run_unit
    d = os.path.join(root, uid)
    if os.path.exists(os.path.join(d, "DONE.json")):
        return d
    load_frozen()
    check_models()
    ctx.root, ctx.check_noadapt, ctx.enforce_noadapt = root, check_noadapt, False
    log(f"start unit {uid} ({ctx.model}, {cond}, {len(vids)} videos)")
    t0 = time.time()
    run_unit(ctx, uid, vids, (cond, "persistent"), ROWS, extra={"gpu": GPU})
    log(f"done unit {uid} in {(time.time() - t0) / 60:.1f} min")
    return d


def probs_all(d):
    from runner2 import Unit
    u = Unit(d)
    return u, {n: u.probs(n) for n in ORDER}


# --------------------------------------------------------------------------------------------- checks
def checks(ctxs):
    p = os.path.join(RES6, "checks.json")
    C0 = jload(p, {})
    if C0.get("code") == code_hash6() and C0.get("pass"):
        return C0
    import corruptions as C
    import frames as Fr
    import frames6 as F6
    from PIL import Image
    R = {}
    R["dev_not_in_test"] = {"pass": not [n for n in DEV if n in C.TEST_TYPES], "detail": f"dev {DEV}; test {C.TEST_TYPES}"}
    # frames: valid, same shape as clean, differ from clean, identical twice; example PNGs
    us = unseen()
    v = sorted(us["fold0"], key=n_steps)[0]
    clean = np.stack(list(Fr.last_frames(v, "clean")))
    os.makedirs(EX, exist_ok=True)
    k = len(clean) // 2
    Image.fromarray(clean[k]).save(os.path.join(EX, "clean.png"))
    for c in DEV_CONDS:
        a = np.stack(list(F6.last_frames(v, c)))
        b = np.stack(list(F6.last_frames(v, c)))
        ok = a.dtype == np.uint8 and a.shape == clean.shape and len(a) == n_steps(v)
        changed = float((a != clean).any(-1).mean())
        R[f"frames_valid_{c}"] = {"pass": bool(ok and changed > 0), "detail": f"{v}: dtype {a.dtype}, shape {a.shape} (clean "
                                  f"{clean.shape}), pixels changed {100 * changed:.1f}%, mean abs diff {np.abs(a.astype(int) - clean).mean():.1f}"}
        R[f"frames_identical_twice_{c}"] = {"pass": bool(np.array_equal(a, b)), "detail": f"{v}, {len(a)} frames"}
        Image.fromarray(a[k]).save(os.path.join(EX, f"{c}.png"))
    # the same video run twice gives identical results (all rows, random corruption, frames made again in between)
    ctx = ctxs["fold0"]
    da = run(ctx, CHK, "twice_a", [v], "spatter_s5", False)
    db = run(ctx, CHK, "twice_b", [v], "spatter_s5", False)
    same = all(np.array_equal(np.load(os.path.join(da, "probs", n + ".npy")), np.load(os.path.join(db, "probs", n + ".npy"))) for n in ORDER)
    za, zb = np.load(os.path.join(da, "alarm.npz")), np.load(os.path.join(db, "alarm.npz"))
    same_a = all(np.array_equal(za[x], zb[x]) for x in za.files)
    R["same_video_twice_identical"] = {"pass": bool(same and same_a), "detail": f"{v} spatter_s5: probabilities of all 6 rows "
                                                                                f"{'identical' if same else 'DIFFER'}; alarm {'identical' if same_a else 'DIFFERS'}"}
    # NoAdapt on clean equals ours_tta5 (2 shortest unseen videos per fold model)
    det, ok_all = [], True
    for f in FOLDS:
        vs = sorted(us[f], key=n_steps)[:2]
        d = run(ctxs[f], CHK, f"clean_{f}", vs, "clean", True)
        _, P = probs_all(d)
        _, Q = probs_all(os.path.join(O5_UNITS, f"clean5_{f}"))
        eq = all(np.array_equal(P["noadapt"][x], Q["noadapt"][x]) for x in vs)
        md = max(float(np.abs(P[n][x] - Q[n][x]).max()) for n in ORDER[1:] for x in vs)
        ok_all &= eq
        det.append(f"{f}: NoAdapt {'bitwise equal' if eq else 'DIFFERS'}; other rows max diff {md:.1e}")
    R["noadapt_clean_equals_ours_tta5"] = {"pass": bool(ok_all), "detail": "; ".join(det)}
    # bootstrap mAP with unit weights == scikit-learn mAP
    from c2 import boot_map
    from c5 import labels
    import torch
    u, P = probs_all(da)
    lab = [labels(x) for x in u.vids]
    Y = np.concatenate([y[m] for y, m in lab])
    vi = np.concatenate([np.full(int(m.sum()), i) for i, (_, m) in enumerate(lab)])
    bm = boot_map(np.concatenate([P["bnprior_boost"][x][m] for x, (_, m) in zip(u.vids, lab)])[:, 1:], Y[:, 1:], vi,
                  np.ones((1, len(u.vids)), int), "cuda" if torch.cuda.is_available() else "cpu")[0]
    sk = score(P["bnprior_boost"], u.vids)["mAP"]
    R["bootstrap_map_equals_sklearn"] = {"pass": abs(bm - sk) < 1e-4, "detail": f"{bm:.6f} vs {sk:.6f}"}
    bad = [x for x, r in R.items() if not r["pass"]]
    jdump(p, {"code": code_hash6(), "pass": not bad, "failed": bad, "tests": R, "gpu": GPU, "time": time.strftime("%F %T")})
    require(not bad, f"checks failed: {bad}")
    log(f"checks: {len(R)}/{len(R)} passed")


# --------------------------------------------------------------------------------------------- smoke test and estimate
def smoke(ctxs, prep):
    p = os.path.join(RES6, "smoke.json")
    S = jload(p, {})
    if S.get("code") == code_hash6():
        return S
    import torch
    from engine3 import MixGroup
    from runner6 import LANE_CAP, plan_slots
    from alarm5 import source_ml
    us = unseen()
    ctx = ctxs["fold0"]
    vs = sorted(us["fold0"], key=n_steps)[:2]
    prep.unit_s = []
    per = {}
    for c in DEV_CONDS:
        t0 = time.time()
        run(ctx, SMK, f"smoke_{c}", vs, c, False)
        per[c] = {"wall_s": time.time() - t0, "steps": sum(n_steps(v) for v in vs)}
    prep_s = {c: sum(s for c_, _, s in prep.unit_s if c_ == c) for c in DEV_CONDS}
    for c in DEV_CONDS:
        per[c]["prep_s_per_step"] = prep_s[c] / per[c]["steps"]
    # GPU time per step at the full lane count, and per frame of the source pass (synthetic frames; timing only)
    bb, R = ctx.bb, len(ROWS)
    S_ = LANE_CAP // R

    def clock():
        torch.cuda.synchronize()
        return time.perf_counter()
    G = MixGroup(bb, [{"cond": s, "average": False} for s in range(S_) for _ in range(R)])
    u8 = torch.randint(0, 256, (S_, 224, 224, 3), dtype=torch.uint8)
    N = torch.full((S_ * R,), 16.0, device=ctx.dev, dtype=torch.float64)
    up = torch.ones(S_ * R, dtype=torch.bool, device=ctx.dev)
    h = torch.zeros((1, S_ * R, ctx.head.gru.hidden_size), device=ctx.dev)
    ts = []
    with torch.no_grad():
        for k in range(45):
            t0 = clock()
            G.set_step(N, up)
            f = G.predict(bb.norm(u8.to(ctx.dev)))
            lg, h = ctx.head(((f - ctx.mu) / ctx.sd)[:, None], h)
            lg.float().softmax(-1).cpu()
            ts.append(clock() - t0)
        t_step = float(np.median(ts[5:]))
        x = torch.randint(0, 256, (512, 224, 224, 3), dtype=torch.uint8)
        source_ml(bb, x[:128])
        t0 = clock()
        source_ml(bb, x)
        t_src = (clock() - t0) / 512
    est = {}
    tot_gpu = tot_prep = tot = 0.0
    for f in FOLDS:
        Sx = max(1, min(len(us[f]), LANE_CAP // R))
        _, Tend = plan_slots(us[f], n_steps, Sx)
        sT = sum(n_steps(v) for v in us[f])
        for c in DEV_CONDS:
            g = Tend * t_step + sT * t_src
            q = sT * per[c]["prep_s_per_step"] / 8
            est[f"{f}|{c}"] = {"gpu_h": g / 3600, "prep_h": q / 3600, "Tend": int(Tend), "steps": int(sT)}
            tot_gpu, tot_prep, tot = tot_gpu + g, tot_prep + q, tot + max(g, q)
    total_h = 1.2 * tot / 3600 + 0.5
    S = {"code": code_hash6(), "videos": vs, "per_corruption": per, "t_step_full_lanes_s": t_step, "t_source_per_frame_s": t_src,
         "units": est, "gpu_h": tot_gpu / 3600, "prep_h_8_workers": tot_prep / 3600,
         "estimate_h": total_h, "formula": "sum over the 16 units of max(GPU, frame preparation) x 1.2 + 0.5 h (analysis, latency)",
         "pessimistic_h": 1.2 * (tot_gpu + tot_prep) / 3600 + 0.5, "limit_h": SMOKE_LIMIT_H}
    jdump(p, S)
    log(f"smoke: estimate {total_h:.1f} h (GPU {tot_gpu / 3600:.1f} h, frames {tot_prep / 3600:.1f} h with 8 workers; pessimistic "
        f"{S['pessimistic_h']:.1f} h)")
    shutil.rmtree(SMK, ignore_errors=True)
    return S


# --------------------------------------------------------------------------------------------- analysis
def analysis(ctxs):
    import torch
    import alarm5
    from c2 import boot_map
    from c5 import labels
    from driver6 import shares_levels, shares_smooth
    us = unseen()
    o5 = jload(O5_CLEAN)
    per, alarm = {}, {}
    probs = {}
    for c in DEV_CONDS:
        per[c], alarm[c] = {}, {}
        for f in FOLDS:
            u, P = probs_all(os.path.join(U, f"dev_{c}_{f}"))
            require(u.vids == us[f], f"unit dev_{c}_{f}: video list differs")
            probs[(c, f)] = P
            per[c][f] = {}
            for n in ORDER:
                s = score(P[n], u.vids)
                s.pop("class_ap", None)
                per[c][f][n] = s
            T = sum(u.T)
            lv1, lvm, d, r = u.alarm("level99"), u.alarm("level_ml"), u.alarm("d"), u.alarm("r")
            cx = ctxs[f]
            alarm[c][f] = {"bnprior_boost": shares_levels([lv1[v] for v in u.vids], T),
                           "boost_ml": shares_levels([lvm[v] for v in u.vids], T),
                           "smooth": shares_smooth([alarm5.smooth_schedule(ROWS["smooth"], d[v].astype(np.float64), cx.th["99"],
                                                                           2 * cx.th["99"]) for v in u.vids], T),
                           "smooth_ml": shares_smooth([alarm5.smooth_schedule(ROWS["smooth_ml"], r[v].astype(np.float64), cx.ml["mild"],
                                                                              cx.ml["strong"]) for v in u.vids], T)}
    K = ("mAP", "accuracy", "class_balanced_accuracy", "pred_bg_pct")
    mean = {c: {n: {k: float(np.mean([per[c][f][n][k] for f in FOLDS])) for k in K} for n in ORDER} for c in DEV_CONDS}
    mean["mean"] = {n: {k: float(np.mean([mean[c][n][k] for c in DEV_CONDS])) for k in K} for n in ORDER}
    clean = {f: o5["per_fold"][f]["noadapt"]["mAP"] for f in FOLDS}
    clean_mean = float(np.mean(list(clean.values())))
    flags = {c: {"noadapt_clean": clean_mean, "noadapt": mean[c]["noadapt"]["mAP"], "drop": clean_mean - mean[c]["noadapt"]["mAP"]}
             for c in DEV_CONDS}
    for x in flags.values():
        x["flag"] = x["drop"] < FLAG_DROP
    recovery = {c: {n: mean[c][n]["mAP"] - mean[c]["noadapt"]["mAP"] for n in ORDER[1:]} for c in DEV_CONDS + ["mean"]}
    amean = {c: {n: {k: float(np.mean([alarm[c][f][n][k] for f in FOLDS])) for k in alarm[c][FOLDS[0]][n]} for n in alarm[c][FOLDS[0]]}
             for c in DEV_CONDS}
    # selection rule: paired bootstrap over the 200 (fold, video) pairs
    pairs = [(f, v) for f in FOLDS for v in us[f]]
    W = np.concatenate([np.ones((1, len(pairs)), np.int64),
                        np.random.RandomState(BOOT_SEED).multinomial(len(pairs), np.full(len(pairs), 1 / len(pairs)), size=BOOT_B)])
    empty = int(sum(((W[1:, [i for i, (g, _) in enumerate(pairs) if g == f]].sum(1)) == 0).sum() for f in FOLDS))
    dev = "cuda"
    sc = {n: np.zeros(BOOT_B + 1) for n in [BASE] + CANDIDATES}
    for f in FOLDS:
        idx = [i for i, (g, _) in enumerate(pairs) if g == f]
        lab = [labels(v) for v in us[f]]
        Y = np.concatenate([y[m] for y, m in lab])[:, 1:]
        vi = np.concatenate([np.full(int(m.sum()), i) for i, (_, m) in enumerate(lab)])
        for c in DEV_CONDS:
            P = probs[(c, f)]
            for n in sc:
                Pn = np.concatenate([P[n][v][m] for v, (_, m) in zip(us[f], lab)])[:, 1:]
                sc[n] += boot_map(Pn, Y, vi, W[:, idx], dev, chunk=250) / (len(FOLDS) * len(DEV_CONDS))
        torch.cuda.empty_cache()
    boot = {}
    for n in CANDIDATES:
        g = sc[n] - sc[BASE]
        lo, hi = np.percentile(g[1:], [2.5, 97.5])
        boot[n] = {"gain": float(g[0]), "ci95": [float(lo), float(hi)], "qualifies": bool(lo > 0),
                   "score": float(sc[n][0]), "score_check": mean["mean"][n]["mAP"]}
    for n in [BASE] + CANDIDATES:
        require(abs(sc[n][0] - mean["mean"][n]["mAP"]) < 1e-3, f"bootstrap point estimate differs from the table for {n}")
    q = [n for n in CANDIDATES if boot[n]["qualifies"]]
    winner = max(q, key=lambda n: boot[n]["gain"]) if q else BASE
    outcome = (f"{NAMES[winner]} replaces Boost (95% CI lower bound of the gain > 0" +
               (f"; qualified: {', '.join(NAMES[n] for n in q)}; largest mean gain wins)" if len(q) > 1 else ")")
               if q else "Boost stays (no candidate has a 95% CI lower bound of the gain over Boost above 0)")
    res = {"code": code_hash6(), "per_fold": per, "mean": mean, "recovery": recovery, "flags": flags, "noadapt_clean_per_fold": clean,
           "alarm": alarm, "alarm_mean": amean, "bootstrap": boot, "boot_draws": BOOT_B, "boot_seed": BOOT_SEED,
           "boot_draws_with_an_empty_fold": empty, "qualified": q, "winner": winner, "outcome": outcome}
    jdump(os.path.join(RES6, "results.json"), res)
    log(f"### rule: {outcome}")
    return res


# --------------------------------------------------------------------------------------------- latency
def latency(ctx):
    p = os.path.join(RES6, "latency.json")
    lat = jload(p)
    if lat and lat.get("code") == code_hash6():
        return lat
    import torch
    import frames6 as F6
    import stage02
    from engine3 import MixGroup
    from alarm5 import frac
    v = sorted(unseen()["fold0"], key=n_steps)[-1]
    frames = np.stack(list(itertools.islice(F6.last_frames(v, "spatter_s5"), 1100)))
    bb, ml, before = ctx.bb, ctx.ml, stage02.gpu_load()
    th1 = (ctx.th["99"], 2 * ctx.th["99"])
    thm = (ml["mild"], ml["strong"])

    def clock():
        torch.cuda.synchronize()
        return time.perf_counter()

    def stats(a):
        a = np.array(a) * 1000
        return {"p50": float(np.percentile(a, 50)), "p95": float(np.percentile(a, 95)), "p99": float(np.percentile(a, 99)),
                "max": float(a.max()), "n": len(a)}
    rows, n_warm, n = {}, 100, 1000
    for name in ORDER:
        row = ROWS.get(name)
        alarm = None if row is None or name == "bnprior16" else row["alarm"]
        G = MixGroup(bb, [{"cond": 0, "average": False}]) if row else None
        s1, l1 = AlarmScore(ctx.mu_s, ctx.var_s, RHO), AlarmLevel(*th1)
        sm = {l: AlarmScore(ml[l]["mu"], ml[l]["var"], RHO) for l in ("layer1", "layer2", "layer3")}
        lm = AlarmLevel(*thm)
        up = torch.zeros(1, dtype=torch.bool, device=ctx.dev)
        ts, h, level, s_prev = [], None, 0, 0.0
        with torch.no_grad():
            for k in range(n_warm + n):
                t = k % len(frames)
                if t == 0:
                    s1.reset(); l1.begin_video(True); lm.begin_video(True)
                    for a in sm.values():
                        a.reset()
                    level, s_prev, h = 0, 0.0, None
                t0 = clock()
                u8 = torch.from_numpy(frames[t][None])
                if row is None:
                    f, _ = bb.source(u8)
                else:
                    x = bb.norm(u8)
                    if alarm == "l1":
                        g = {"layer1": bb.g_of(bb.low(x, 1)[0])}
                    elif alarm == "ml":
                        x1, x2 = bb.low(x, 2)
                        with bb.ctx():
                            x3 = bb.net.layer3(x2)
                        g = {"layer1": bb.g_of(x1), "layer2": bb.g_of(x2), "layer3": bb.g_of(x3)}
                    if t < WARM:
                        Nv = 0.0
                    elif row["kind"] == "levels":
                        Nv = float(row["N"][level])
                    else:
                        th = th1 if alarm == "l1" else thm
                        Nv = row["N_hi"] if t == WARM else row["N_hi"] - (row["N_hi"] - row["N_lo"]) * float(frac([s_prev], *th)[0])
                    G.set_step(torch.tensor([Nv], device=ctx.dev, dtype=torch.float64), up)
                    f = G.predict(x)
                lg, h = ctx.head(((f - ctx.mu) / ctx.sd)[:, None], h)
                lg.softmax(-1).cpu()
                if alarm == "l1":
                    s_prev = s1.step(g["layer1"][0].double().cpu().numpy())
                    level = l1.step(s_prev)
                elif alarm == "ml":
                    s_prev = max(sm[l].step(g[l][0].double().cpu().numpy()) / ml[l]["p99"] for l in sm)
                    level = lm.step(s_prev)
                ts.append(clock() - t0)
        rows[name] = stats(ts[n_warm:])
    lat = {"rows": rows, "code": code_hash6(), "gpu": GPU, "gpu_before": before, "gpu_after": stage02.gpu_load(), "video": v,
           "condition": "spatter_s5", "model": "fold0",
           "includes": "batch 1: one preprocessed frame to the GPU, the alarm input (source stem+layer1, or stem+layers 1-3 for the "
                       "ML rows) and the alarm update on the CPU, the backbone with mixed statistics (NoAdapt: the source network), "
                       "the GRU head; video decoding, preprocessing and corruption NOT included. The GPU is shared with other users."}
    jdump(p, lat)
    log("latency p50/p95 ms: " + ", ".join(f"{NAMES[k]} {v['p50']:.1f}/{v['p95']:.1f}" for k, v in rows.items()))
    return lat


# --------------------------------------------------------------------------------------------- report
def report(status, reason=""):
    import report7
    report7.write(status, reason, FROZEN, GPU)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--freeze", action="store_true")
    if ap.parse_args().freeze:
        make_frozen()
        return 0
    prep = None
    try:
        import torch
        import alarm5
        import frames6 as F6
        from runner2 import Ctx, load_model
        from driver6 import g1_refs
        require(torch.cuda.is_available(), "the GPU is not usable")
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        load_frozen()
        log(f"### start: {torch.cuda.get_device_name(0)}; code {code_hash6()[:12]}; frozen {sha256(FROZEN)[:12]}")
        check_models()
        prep = F6.Prep(workers=8, max_gb=30)
        refs, ref_ml = g1_refs(), jload(REF_ML_JSON)
        require(sha256(REF_ML) == ref_ml["sha256"], "multi-layer reference changed")
        ctxs = {}
        for m in FOLDS:
            c = Ctx(m, MODELS[m], root=U, progress=lambda *x: None, loaded=load_model(MODELS[m], "cuda", "fp32_strict"))
            c.prep, c.force_level, c.force_scores, c.l1_th = prep, None, None, None
            c.mu_s, c.var_s, c.th = refs[m]["mu"], refs[m]["var"], refs[m]["th"]
            c.ml, c.ml_sha = alarm5.load_reference(m), ref_ml["sha256"]
            ctxs[m] = c
        if SHARD in ("all", "a"):
            log("### checks")
            checks(ctxs)
            log("### smoke test")
            S = smoke(ctxs, prep)
        else:
            log("### waiting for shard a's checks and smoke test")
            t0 = time.time()
            while True:
                ch, S = jload(os.path.join(RES6, "checks.json"), {}), jload(os.path.join(RES6, "smoke.json"), {})
                require(not (ch.get("code") == code_hash6() and not ch.get("pass")), "shard a's checks failed")
                if ch.get("code") == code_hash6() and ch.get("pass") and S.get("code") == code_hash6():
                    break
                require(time.time() - t0 < 2 * 3600, "shard a's checks / smoke test not done after 2 h")
                time.sleep(30)
        require(S["estimate_h"] <= SMOKE_LIMIT_H, f"time estimate {S['estimate_h']:.1f} h is above {SMOKE_LIMIT_H} h; not launched")
        mine = SHARD_FOLDS[SHARD]
        log(f"### development runs (shard {SHARD}: {', '.join(mine)}; {len(DEV_CONDS) * len(mine)} units)")
        us = unseen()
        order = [(c, f) for c in DEV_CONDS for f in mine]
        for c, f in order:
            run(ctxs[f], U, f"dev_{c}_{f}", us[f], c, False)
        left = [f"dev_{c}_{f}" for c in DEV_CONDS for f in FOLDS if not os.path.exists(os.path.join(U, f"dev_{c}_{f}", "DONE.json"))]
        if left:
            log(f"### shard {SHARD} done; {len(left)} units of the other shard still running; it will do the analysis")
            return 0
        lock = os.path.join(OUT6, "analysis.lock")
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, SHARD.encode())
            os.close(fd)
        except FileExistsError:
            if open(lock).read().strip() != SHARD:
                log("### the other shard is doing the analysis")
                return 0
        log("### analysis")
        analysis(ctxs)
        log("### latency")
        latency(ctxs["fold0"])
        report("DONE")
        log("### DONE: results/REPORT.md written; stopping (no test-video runs)")
        return 0
    except CheckFailed as e:
        log(f"### CONTROLLED STOP: {e}")
        try:
            report("STOPPED", str(e))
        except Exception:
            log("report after the stop failed:\n" + traceback.format_exc())
        return 3
    except BaseException:
        log("### CRASH\n" + traceback.format_exc())
        return 1
    finally:
        if prep is not None:
            prep.close()
            import frames as Fr
            Fr.clear()


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    os._exit(rc)
