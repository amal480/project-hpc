"""ours_tta7: test run of Smooth-ML (confirmation, not a choice).
  --reference  stage 1: the source model's multi-layer alarm reference (clean validation videos only) + checks
  --freeze     stage 2: results/frozen_config.json (+ .sha256)
  (default)    stages 3-6 for one shard (O7_SHARD = a | b | all): shard a runs the unit tests, the smoke test and the time
               estimate; each shard runs its test conditions (Smooth-ML only; NoAdapt, BN-prior and Boost reused from
               ours_tta3 behind a bitwise guard); the shard that finishes last runs the analysis and writes REPORT.md.
Exit: 0 done, 3 controlled stop, 1 crash.
"""
import argparse
import json
import os
import sys
import time
import traceback

import numpy as np

import c7
from c7 import (ROWS_RUN, CONDS, GROUP, LIMIT_H, NAMES, O3_FILES, O6_LAT, OLD, ORDER, OUT7, PAIRS, REF_SRC, REF_SRC_JSON, RES7, ROW, SHARD,
                SHARD_CONDS, SLOTS, BOOT_B, BOOT_SEED, code_hash7, o3unit, sha256)
from c5 import (ALARM_REF, MODELS, REF_ML, RHO, WARM, CheckFailed, check_models, jdump, jload, model_hashes, n_steps, require,
                score, videos)

FROZEN = os.path.join(RES7, "frozen_config.json")
U, SMK = os.path.join(OUT7, "units"), os.path.join(OUT7, "smoke")
GPU = os.environ.get("O7_GPU", "?")
os.makedirs(OUT7, exist_ok=True)


def log(s):
    print(f"{time.strftime('%F %T')} [gpu {GPU} shard {SHARD}] {s}", flush=True)


def g1_source():
    z = np.load(ALARM_REF, allow_pickle=False)
    return {"mu": z["source_mu"], "var": z["source_var"], "th": {"95": float(z["source_th95"]), "99": float(z["source_th99"])}}


def make_ctx(m, prep, root=U):
    from runner2 import Ctx, load_model
    c = Ctx(m, MODELS[m], root=root, progress=lambda *x: None, loaded=load_model(MODELS[m], "cuda", "fp32_strict"))
    c.prep, c.force_level, c.force_scores, c.l1_th = prep, None, None, None
    return c


def gpu_setup():
    import torch
    require(torch.cuda.is_available(), "the GPU is not usable")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    return torch


# --------------------------------------------------------------------------------------------- stage 1
def reference():
    import frames as Fr
    import ref7
    torch = gpu_setup()
    log(f"### stage 1: source multi-layer alarm reference ({torch.cuda.get_device_name(0)})")
    check_models()
    prep = Fr.Prep(workers=8, max_gb=30)
    try:
        info = ref7.compute(make_ctx("source", prep), make_ctx("fold0", prep), prep, REF_SRC, log)
    finally:
        prep.close()
        Fr.clear()
    th = g1_source()["th"]["99"]
    p = info["source"]["p99"]["layer1"]
    info["group1_layer1_threshold_source"] = th
    info["layer1_rel_diff"] = abs(p - th) / th
    info["check_layer1"] = info["layer1_rel_diff"] <= 1e-6
    info["code"] = code_hash7()
    info["time"] = time.strftime("%F %T")
    jdump(REF_SRC_JSON, info)
    log(f"layer1 p99 {p:.9f} vs group-1 source threshold {th:.9f}: relative difference {info['layer1_rel_diff']:.2e} "
        f"({'pass' if info['check_layer1'] else 'FAIL'}); fold0 reproduces ours_tta5: {info['fold0_reproduces_ours_tta5']}")
    require(info["fold0_reproduces_ours_tta5"], "the reference code does not reproduce ours_tta5's fold0 reference")
    require(info["check_layer1"], f"source layer1 p99 differs from group 1's threshold (relative {info['layer1_rel_diff']:.2e} > 1e-6)")


# --------------------------------------------------------------------------------------------- stage 2
def make_frozen():
    r = jload(REF_SRC_JSON)
    require(r and r["check_layer1"] and r["fold0_reproduces_ours_tta5"] and sha256(REF_SRC) == r["sha256"],
            "stage 1 reference missing, failed or changed")
    o5 = jload(os.path.join(c7.EXP, "ours_tta5", "results", "frozen_config.json"))
    o3f = {c: {f: sha256(os.path.join(o3unit(c), f)) for f in O3_FILES} for c in CONDS}
    cfg = {"kind": "real", "job": "ours_tta7: test run of Smooth-ML (confirmation run; Smooth-ML is the method whatever the result)",
           "written": time.strftime("%F %T"), "code": code_hash7(), "model": {"source": model_hashes()["source"]},
           "precision": "strict float32 (TF32 off, no autocast)", "policy": "episodic (every video its own stream); persistent "
           "corruption", "row": ROW, "row_identical_to_ours_tta5": json.loads(json.dumps(ROW["smooth_ml"])) == o5["rows"]["smooth_ml"],
           "row_definition": "N_t = 16 - 8 clip((r - mild)/(strong - mild), 0, 1), r = max over layers 1-3 of d_l / p99_l (score after "
                             "step t-1, used once t-1 >= 8; N = 16 at step 8; source statistics before step 8); BN-prior mixing of the "
                             "current frame's moments in all BN layers (ours_tta3 engine3)",
           "alarm": {"layer1_group1": {"sha256": sha256(ALARM_REF), "source_mild": g1_source()["th"]["99"]},
                     "ml_source": {"sha256": r["sha256"], "p99": r["source"]["p99"], "mild": r["source"]["mild"],
                                   "strong": r["source"]["strong"], "videos": r["source"]["videos"], "steps": r["source"]["steps"]}},
           "run_configuration": {"rows_run": ROWS_RUN, "slots": "runner default (min(212, 240 // 5) = 48), as ours_tta5's driver6.run",
                                 "why": "Smooth-ML alone (1 row, 48 lanes) differs from ours_tta5's 5-row runner by ~1e-6 (unit test); "
                                        "the 5-row call is ours_tta5's exactly", "reported": list(ROW),
                                 "not_analysed": [n for n in ROWS_RUN if n not in ROW and n not in ("bnprior16", "bnprior_boost")]},
           "test": {"conditions": CONDS, "videos": "all 212 test videos", "slots": SLOTS, "shards": {k: SHARD_CONDS[k] for k in ("a", "b")}},
           "reused": {"from": "ours_tta3 test units " + GROUP + "__<condition>", "rows": OLD, "files_sha256": o3f,
                      "guard": "per unit, this job's live NoAdapt probabilities and layer-1 alarm (d, level99) must be bitwise equal "
                               "to ours_tta3's saved ones; otherwise stop"},
           "bootstrap": {"kind": "paired over the 212 test videos (ours_tta3 report3 procedure)", "resamples": BOOT_B, "seed": BOOT_SEED,
                         "pairs": PAIRS, "parts": "mean of the 12 corruptions, each corruption, clean", "ci": "2.5 / 97.5 percentiles"},
           "time_limit_h": LIMIT_H, "latency": "quoted from ours_tta6 (not re-measured)",
           "after": "report, history, commit of code/results/HISTORY.md only; no other job"}
    require(cfg["row_identical_to_ours_tta5"], "Smooth-ML differs from ours_tta5's frozen row")
    jdump(FROZEN, cfg)
    open(FROZEN + ".sha256", "w").write(sha256(FROZEN) + "\n")
    print("frozen:", sha256(FROZEN), "code", cfg["code"][:12])


def load_frozen():
    require(os.path.exists(FROZEN) and sha256(FROZEN) == open(FROZEN + ".sha256").read().strip(), "frozen config missing or changed")
    cfg = json.load(open(FROZEN))
    require(cfg["code"] == code_hash7(), "the code changed after the settings were frozen")
    require(cfg["model"]["source"] == model_hashes()["source"], "the source model changed")
    require(cfg["alarm"]["layer1_group1"]["sha256"] == sha256(ALARM_REF), "the layer1 alarm reference changed")
    require(cfg["alarm"]["ml_source"]["sha256"] == sha256(REF_SRC), "the source multi-layer reference changed")
    require(cfg["row"] == json.loads(json.dumps(ROW)), "the row differs from the frozen config")
    require(cfg["run_configuration"]["rows_run"] == json.loads(json.dumps(ROWS_RUN)), "the run configuration differs")
    return cfg


def check_o3(cfg, c):
    require({f: sha256(os.path.join(o3unit(c), f)) for f in O3_FILES} == cfg["reused"]["files_sha256"][c],
            f"ours_tta3 unit files changed ({c})")


def source_ctx(prep):
    import ref7
    c = make_ctx("source", prep)
    g = g1_source()
    c.mu_s, c.var_s, c.th = g["mu"], g["var"], g["th"]
    c.ml, c.ml_sha = ref7.load(REF_SRC), sha256(REF_SRC)
    return c


# --------------------------------------------------------------------------------------------- stage 3-4
def unit_tests():
    p = os.path.join(RES7, "checks.json")
    C = jload(p, {})
    if C.get("code") == code_hash7() and C.get("pass"):
        return C
    import tests7
    torch = gpu_setup()
    r = tests7.run_tests("cuda")
    gpu_setup()
    notes = r.pop("_notes", {})
    bad = [k for k, v in r.items() if not v["pass"]]
    jdump(p, {"code": code_hash7(), "pass": not bad, "failed": bad, "tests": r, "notes": notes, "gpu": GPU, "time": time.strftime("%F %T")})
    require(not bad, f"unit tests failed: {bad}")
    log(f"unit tests: {len(r)}/{len(r)} passed")


def smoke(ctx):
    """Whole path on the 2 shortest validation videos, clean: unit -> analysis -> report (outputs in out/smoke, deleted).
    The reused rows do not exist for validation videos; in the smoke analysis they are stand-ins (copies of this unit's
    NoAdapt), only to run the code. Nothing is chosen from it. Then the time estimate."""
    import shutil
    import torch
    from engine3 import MixGroup
    from runner6 import plan_slots
    from alarm5 import source_ml
    import report8
    p = os.path.join(RES7, "smoke.json")
    S = jload(p, {})
    if S.get("code") == code_hash7():
        return S
    vs = sorted(videos()["validation"], key=n_steps)[:2]
    t0 = time.time()
    d = run_unit7(ctx, SMK, "smoke_clean", vs, "clean", guard=False, check_noadapt=True)
    t_unit = time.time() - t0
    res = analyse({"clean": smoke_probs(d)}, {"clean": d}, ["clean"], vs)
    report8.write("SMOKE", "", FROZEN, GPU, res=res, path=os.path.join(SMK, "REPORT_smoke.md"))
    ok = os.path.getsize(os.path.join(SMK, "REPORT_smoke.md")) > 0
    dn = jload(os.path.join(d, "DONE.json"))
    # time estimate: GPU per step with 240 lanes (48 slots x 5 rows) and per frame of the source pass, measured here; frame preparation
    # bounded by ours_tta3's measured unit times (same frames, same preparation code, 5x the GPU work)
    bb = ctx.bb

    def clock():
        torch.cuda.synchronize()
        return time.perf_counter()
    R = len(ROWS_RUN)
    G = MixGroup(bb, [{"cond": s, "average": False} for s in range(SLOTS) for _ in range(R)])
    u8 = torch.randint(0, 256, (SLOTS, 224, 224, 3), dtype=torch.uint8)
    N = torch.full((SLOTS * R,), 12.0, device=ctx.dev, dtype=torch.float64)
    up = torch.ones(SLOTS * R, dtype=torch.bool, device=ctx.dev)
    h = torch.zeros((1, SLOTS * R, ctx.head.gru.hidden_size), device=ctx.dev)
    ts = []
    with torch.no_grad():
        for k in range(45):
            t1 = clock()
            G.set_step(N, up)
            f = G.predict(bb.norm(u8.to(ctx.dev)))
            lg, h = ctx.head(((f - ctx.mu) / ctx.sd)[:, None], h)
            lg.float().softmax(-1).cpu()
            ts.append(clock() - t1)
        t_step = float(np.median(ts[5:]))
        x = torch.randint(0, 256, (512, 224, 224, 3), dtype=torch.uint8)
        source_ml(bb, x[:128])
        t1 = clock()
        source_ml(bb, x)
        t_src = (clock() - t1) / 512
    tv = videos()["test"]
    _, Tend = plan_slots(tv, n_steps, SLOTS)
    sT = sum(n_steps(v) for v in tv)
    gpu_c = Tend * t_step + sT * t_src
    o3 = {c: jload(os.path.join(o3unit(c), "DONE.json"))["seconds"] for c in CONDS}
    est = {k: sum(max(gpu_c, o3[c]) for c in SHARD_CONDS[k]) / 3600 for k in ("a", "b")}
    S = {"code": code_hash7(), "videos": vs, "unit_s": t_unit, "noadapt_live": dn["noadapt_live"], "noadapt_saved": dn["noadapt_saved"],
         "report_written": ok, "t_step_240_lanes_s": t_step, "t_source_per_frame_s": t_src, "test_Tend_48_slots": int(Tend),
         "test_steps": int(sT), "gpu_h_per_condition": gpu_c / 3600, "ours_tta3_unit_h": {c: o3[c] / 3600 for c in CONDS},
         "estimate_h_per_shard": est, "estimate_h": max(est.values()) + 0.3, "estimate_h_one_gpu": sum(est.values()) + 0.3,
         "formula": "per condition max(GPU estimate, ours_tta3's measured unit time, which bounds frame preparation); per shard the "
                    "sum; total = slower shard + 0.3 h (analysis)", "limit_h": LIMIT_H}
    jdump(p, S)
    shutil.rmtree(SMK, ignore_errors=True)
    log(f"smoke: unit {t_unit:.0f} s, report {'written' if ok else 'MISSING'}; estimate {S['estimate_h']:.1f} h with 2 GPUs "
        f"({S['estimate_h_one_gpu']:.1f} h on one; GPU alone {13 * gpu_c / 3600:.1f} h)")
    require(ok, "smoke report not written")
    return S


def smoke_probs(d):
    from runner2 import Unit
    u = Unit(d)
    P = {"smooth_ml": u.probs("smooth_ml")}
    na = u.probs("noadapt")
    for n in OLD:
        P[n] = na
    return P


# --------------------------------------------------------------------------------------------- stage 5
def run_unit7(ctx, root, uid, vids, cond, guard=True, check_noadapt=True):
    from runner6 import run_unit
    d = os.path.join(root, uid)
    if not os.path.exists(os.path.join(d, "DONE.json")):
        load_frozen()
        check_models()
        ctx.root, ctx.check_noadapt, ctx.enforce_noadapt = root, check_noadapt, guard
        log(f"start unit {uid} ({cond}, {len(vids)} videos)")
        t0 = time.time()
        run_unit(ctx, uid, vids, (cond, "persistent"), ROWS_RUN, extra={"gpu": GPU})      # = ours_tta5 driver6.run
        dn = jload(os.path.join(d, "DONE.json"))
        log(f"done unit {uid} in {(time.time() - t0) / 60:.1f} min (NoAdapt live {dn['noadapt_live']:.3f} / saved {dn['noadapt_saved']:.3f})")
    if guard:
        g = guard_check(cond, d)
        require(g["pass"], f"reuse guard failed for {cond}: {g}")
    return d


def guard_check(cond, d):
    p = os.path.join(d, "guard.json")
    g = jload(p, {})
    if g:
        return g
    o = o3unit(cond)
    na = np.array_equal(np.load(os.path.join(d, "probs", "noadapt.npy")), np.load(os.path.join(o, "probs", "noadapt.npy")))
    a, b = np.load(os.path.join(d, "alarm.npz")), np.load(os.path.join(o, "alarm.npz"))
    lv = np.array_equal(a["level99"], b["level99"])
    dd = np.array_equal(a["d"], b["d"])
    same_v = jload(os.path.join(d, "meta.json"))["T"] == jload(os.path.join(o, "meta.json"))["T"]
    g = {"noadapt_bitwise": bool(na), "level99_bitwise": bool(lv), "d_bitwise": bool(dd), "same_videos_and_T": bool(same_v)}
    g["pass"] = all(g.values())
    for n in ("bnprior16", "bnprior_boost"):      # informative: the reused rows recomputed live here vs ours_tta3's saved ones
        x, y = np.load(os.path.join(d, "probs", n + ".npy")), np.load(os.path.join(o, "probs", n + ".npy"))
        g[f"{n}_live_vs_ours_tta3_bitwise"] = bool(np.array_equal(x, y))
        g[f"{n}_live_vs_ours_tta3_max_diff"] = float(np.abs(x.astype(np.float32) - y.astype(np.float32)).max())
    jdump(p, g)
    log(f"guard {cond}: {g}")
    return g


# --------------------------------------------------------------------------------------------- stage 6
def test_probs(c):
    from runner2 import Unit
    o, n = Unit(o3unit(c)), Unit(os.path.join(U, f"ours7__{c}"))
    require(o.vids == n.vids and o.T == n.T, f"{c}: video lists differ from ours_tta3")
    P = {k: o.probs(k) for k in OLD}
    P["smooth_ml"] = n.probs("smooth_ml")
    return P


def analyse(probs, udirs, conds, vids):
    """report3.analyse's procedure on the merged rows: score, recovered %, paired video bootstrap (1,000 resamples, seed 0,
    first row of W = the actual videos)."""
    from c2 import boot_map
    from c5 import labels
    from runner2 import Unit
    import alarm5
    from driver6 import shares_smooth
    from report3 import alarm_share
    import ref7
    ml = ref7.load(REF_SRC)
    res = {"rows": {}, "alarm": {}, "boost_alarm": {}}
    for c in conds:
        res["rows"][c] = {}
        for n in ORDER:
            s = score(probs[c][n], vids)
            s.pop("class_ap", None)
            res["rows"][c][n] = s
        u = Unit(udirs[c])
        r = u.alarm("r")
        res["alarm"][c] = shares_smooth([alarm5.smooth_schedule(ROW["smooth_ml"], r[v].astype(np.float64), ml["mild"], ml["strong"])
                                         for v in u.vids], sum(u.T))
        if os.path.exists(os.path.join(o3unit(c), "alarm.npz")) and u.vids == Unit(o3unit(c)).vids:
            res["boost_alarm"][c] = alarm_share(Unit(o3unit(c)))
    cor = [c for c in conds if c != "clean"]
    na_clean = res["rows"]["clean"]["noadapt"]["mAP"]
    for c in cor:
        na = res["rows"][c]["noadapt"]["mAP"]
        for n in ORDER:
            res["rows"][c][n]["recovered_pct"] = (res["rows"][c][n]["mAP"] - na) / (na_clean - na) * 100
    K = ("mAP", "accuracy", "class_balanced_accuracy", "pred_bg_pct", "recovered_pct")
    if cor:
        res["mean12"] = {n: {k: float(np.mean([res["rows"][c][n][k] for c in cor])) for k in K} for n in ORDER}
    lab = [labels(v) for v in vids]
    Y = np.concatenate([y[m] for y, m in lab])[:, 1:]
    vi = np.concatenate([np.full(int(m.sum()), i) for i, (_, m) in enumerate(lab)])
    W = np.concatenate([np.ones((1, len(vids)), int),
                        np.random.RandomState(BOOT_SEED).multinomial(len(vids), np.full(len(vids), 1 / len(vids)), size=BOOT_B)])
    cache = {}

    def bm(n, cs):
        k = (n, tuple(cs))
        if k not in cache:
            cache[k] = np.mean([boot_map(np.concatenate([probs[c][n][v][m] for v, (_, m) in zip(vids, lab)])[:, 1:], Y, vi, W, "cuda")
                                for c in cs], 0)
        return cache[k]
    res["bootstrap"] = []
    parts = ([("mean of the 12 corruptions", cor)] if cor else []) + [(c, [c]) for c in cor] + [("clean", ["clean"])]
    for part, cs in parts:
        for a, b in PAIRS + [("smooth_ml", "noadapt")]:
            dd = bm(a, cs) - bm(b, cs)
            lo, hi = np.percentile(dd[1:], [2.5, 97.5])
            res["bootstrap"].append({"part": part, "a": a, "b": b, "diff": float(dd[0]), "ci95": [float(lo), float(hi)],
                                     "verdict": "a better" if lo > 0 else "a worse" if hi < 0 else "no clear difference"})
    return res


def final_analysis(cfg):
    p = os.path.join(RES7, "test_results.json")
    vids = sorted(videos()["test"])
    probs = {c: test_probs(c) for c in CONDS}
    res = analyse(probs, {c: os.path.join(U, f"ours7__{c}") for c in CONDS}, CONDS, vids)
    # consistency: the reused rows' mAPs equal ours_tta3's own analysis
    o3 = jload(os.path.join(c7.EXP, "ours_tta3", "results", f"test_{GROUP}.json"), {})
    res["ours_tta3_consistency"] = {c: {n: [res["rows"][c][n]["mAP"], o3["rows"][c][n]["mAP"]] for n in OLD} for c in CONDS} if o3 else {}
    res["guard"] = {c: jload(os.path.join(U, f"ours7__{c}", "guard.json")) for c in CONDS}
    res["unit_minutes"] = {c: jload(os.path.join(U, f"ours7__{c}", "DONE.json"))["seconds"] / 60 for c in CONDS}
    res["unit_gpu"] = {c: jload(os.path.join(U, f"ours7__{c}", "DONE.json")).get("gpu") for c in CONDS}
    res["latency_ours_tta6"] = jload(O6_LAT, {})
    res["code"] = code_hash7()
    jdump(p, res)
    return res


# --------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--freeze", action="store_true")
    ap.add_argument("--reference", action="store_true")
    a = ap.parse_args()
    if a.freeze:
        make_frozen()
        return 0
    prep = None
    try:
        if a.reference:
            reference()
            return 0
        import frames as Fr
        torch = gpu_setup()
        cfg = load_frozen()
        log(f"### start: {torch.cuda.get_device_name(0)}; code {code_hash7()[:12]}; frozen {sha256(FROZEN)[:12]}")
        if not os.path.exists(os.path.join(OUT7, "started.json")):
            jdump(os.path.join(OUT7, "started.json"), {"t": time.time(), "time": time.strftime("%F %T")})
        check_models()
        prep = Fr.Prep(workers=8, max_gb=30)
        ctx = source_ctx(prep)
        if SHARD in ("a", "all"):
            log("### unit tests")
            unit_tests()
            log("### smoke test")
            S = smoke(ctx)
        else:
            log("### waiting for shard a's unit tests and smoke test")
            t0 = time.time()
            while True:
                ch, S = jload(os.path.join(RES7, "checks.json"), {}), jload(os.path.join(RES7, "smoke.json"), {})
                require(not (ch.get("code") == code_hash7() and not ch.get("pass")), "shard a's unit tests failed")
                if ch.get("code") == code_hash7() and ch.get("pass") and S.get("code") == code_hash7():
                    break
                require(time.time() - t0 < 2 * 3600, "shard a's tests / smoke test not done after 2 h")
                time.sleep(30)
        require(S["estimate_h"] <= LIMIT_H, f"time estimate {S['estimate_h']:.1f} h is above {LIMIT_H} h; not started")
        mine = SHARD_CONDS[SHARD]
        log(f"### test units (shard {SHARD}: {', '.join(mine)})")
        tv = sorted(videos()["test"])
        require(len(tv) == 212, "test video count")
        for c in mine:
            check_o3(cfg, c)
            run_unit7(ctx, U, f"ours7__{c}", tv, c, guard=True, check_noadapt=True)
        left = [c for c in CONDS if not os.path.exists(os.path.join(U, f"ours7__{c}", "guard.json"))
                or not jload(os.path.join(U, f"ours7__{c}", "guard.json"))["pass"]]
        if left:
            log(f"### shard {SHARD} done; waiting for the other shard ({len(left)} conditions); it will do the analysis")
            return 0
        lock = os.path.join(OUT7, "analysis.lock")
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, SHARD.encode())
            os.close(fd)
        except FileExistsError:
            if open(lock).read().strip() != SHARD:
                log("### the other shard is doing the analysis")
                return 0
        for c in CONDS:
            check_o3(cfg, c)
        log("### analysis")
        res = final_analysis(cfg)
        b = [x for x in res["bootstrap"] if x["part"] == "mean of the 12 corruptions"]
        log("### " + "; ".join(f"{NAMES[x['a']]} - {NAMES[x['b']]} {x['diff']:+.2f} [{x['ci95'][0]:+.2f}, {x['ci95'][1]:+.2f}]" for x in b))
        import report8
        report8.write("DONE", "", FROZEN, GPU, res=res)
        log("### DONE: results/REPORT.md written; stopping")
        return 0
    except CheckFailed as e:
        log(f"### CONTROLLED STOP: {e}")
        try:
            import report8
            report8.write("STOPPED", str(e), FROZEN, GPU)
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
