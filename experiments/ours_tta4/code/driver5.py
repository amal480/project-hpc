"""Redesign #2 (ours_tta4), stages (job text):
  0 ViTTA source statistics (clean training videos) -> 1 unit tests on the GPU -> comparison-row check -> smoke test
  (2 validation videos) -> latency -> 2 clean checks (fold models; a failing row is dropped, the others continue) ->
  3 test A/B (212 test videos, clean + 12 corruptions at level 5) -> REPORT_AB.md -> C timing run + estimate ->
  C test units (claimed unit by unit, so extra workers on other free GPUs can share them) -> FINAL_REPORT.md.
Settings, rows and rules are in results/frozen_config.json (written by --freeze before any run); the driver refuses to
run if the code, a model file, the alarm reference or a row changed afterwards.
Modes: (default) main; --worker NAME: only C test units (needs the main stages done); --freeze.
Exit: 0 done (or nothing left for this worker), 3 controlled stop (report written), 1 crash.
"""
import argparse
import json
import os
import sys
import time
import traceback

import numpy as np

from c4 import (ALARM_REF, BOOT_PAIRS, C_LANES, CLEAN_LIMIT, CONDS, FORCED_LIMIT, G3, G3_FROZEN_CODE, GROUP_AB, GROUP_C,
                LAT_LIMIT_MS, MODELS, O3U, OUT, RES, RHO, ROW_C, ROWS_AB, ROWS_CMP, ROWS_FORCED, VSTATS, VITTA, WARM,
                AlarmLevel, AlarmScore, CheckFailed, check_models, code_hash, jdump, jload, model_hashes, n_steps, require,
                score, sha256, videos)

U = os.path.join(OUT, "units")
CLAIMS = os.path.join(OUT, "claims")
FROZEN = os.path.join(RES, "frozen_config.json")
GPU = os.environ.get("O4_GPU", "?")
WORKER = os.environ.get("O4_WORKER", "main")
DISK_GB = 150.0


def log(s):
    print(f"{time.strftime('%F %T')} [gpu {GPU} {WORKER}] {s}", flush=True)


def disk_gb():
    t = 0
    for d, _, fs in os.walk(OUT):
        for f in fs:
            try:
                t += os.lstat(os.path.join(d, f)).st_size
            except OSError:
                pass
    return t / 1e9


def alarm_refs():
    z = np.load(ALARM_REF, allow_pickle=False)
    return {m: {"mu": z[f"{m}_mu"], "var": z[f"{m}_var"], "th": {"95": float(z[f"{m}_th95"]), "99": float(z[f"{m}_th99"])}}
            for m in MODELS}


# ------------------------------------------------------------------ frozen config
def make_frozen():
    refs = alarm_refs()
    g3 = jload(os.path.join(os.path.dirname(OUT), "..", "ours_tta3", "results", "frozen_config.json"))
    require(g3["code"] == G3_FROZEN_CODE, "version-2 frozen code hash differs")
    for m in MODELS:
        require(refs[m]["th"]["99"] == g3["alarm"]["thresholds_mild"][m], f"{m}: alarm threshold differs from version 2")
    cfg = {"kind": "real", "job": "redesign #2 (ours_tta4)", "written": time.strftime("%F %T"),
           "code": code_hash(), "models": model_hashes(),
           "precision": "strict float32 (cudnn.allow_tf32 = False, matmul.allow_tf32 = False, no autocast); row C with "
                        "cudnn.deterministic = True",
           "policy": "episodic (every video its own stream: BN statistics, ViTTA weights/momentum/running estimates, alarm, GRU)",
           "alarm": {"same_as": "version 2 (ours_tta3) / group 1, unchanged", "reference_sha256": sha256(ALARM_REF),
                     "thresholds_mild": {m: refs[m]["th"]["99"] for m in MODELS}, "strong": "2 x mild", "rho": RHO,
                     "up_steps": 4, "down_steps": 8, "down_factor": 0.8, "warmup_steps": WARM, "delay_steps": 1},
           "comparison_rows": {"rows": ROWS_CMP, "source": f"experiments/ours_tta3/out/units/{G3}__<condition> (reused, read only)",
                               "check": "version-2 units finished with code " + G3_FROZEN_CODE[:12] + "; this job's live NoAdapt "
                                        "and alarm levels bitwise equal to theirs in every test unit"},
           "rows_ab": ROWS_AB, "rows_forced_clean_check": ROWS_FORCED, "row_c": ROW_C,
           "vitta": dict(VITTA, source_statistics="per frame mean and biased variance over H x W of each hooked BN output, averaged "
                         "over all frames of the model's clean training videos (source: 200 validation videos; fold k: its 150)",
                         running_estimate="first adapted step = frame statistics; then 0.1 frame + 0.9 previous (detached)",
                         warmup="steps 0-7: source model, no statistics, no update", c_lanes=C_LANES),
           "clean_check": {"normal": f"A, B, C each lose <= {CLEAN_LIMIT} mAP vs NoAdapt (mean of 4 folds)",
                           "forced": f"B strong setting forced on from step 8 loses <= {FORCED_LIMIT} mAP",
                           "latency": f"C p99 per step <= {LAT_LIMIT_MS} ms",
                           "on_failure": "drop that row only (forced B failure drops B), report it, continue; no setting changed"},
           "test": {"conditions": CONDS, "stream": "persistent", "videos": 212, "order": "A and B first (report), then C"},
           "bootstrap": {"resamples": 1000, "seed": 0, "unit": "test video (paired)", "pairs": BOOT_PAIRS},
           "noadapt_guard": "live vs saved-feature NoAdapt mAP within 0.1 in every unit"}
    jdump(FROZEN, cfg)
    open(FROZEN + ".sha256", "w").write(sha256(FROZEN) + "\n")
    print("frozen:", sha256(FROZEN), "code", cfg["code"][:12])


def load_frozen():
    require(os.path.exists(FROZEN) and os.path.exists(FROZEN + ".sha256"), "frozen_config.json or its SHA-256 file is missing")
    require(sha256(FROZEN) == open(FROZEN + ".sha256").read().strip(), "frozen_config.json does not match its SHA-256")
    cfg = json.load(open(FROZEN))
    require(cfg.get("kind") == "real", "not a real frozen config")
    require(cfg["code"] == code_hash(), "the code changed after the settings were frozen")
    require(cfg["models"] == model_hashes(), "a model file changed after freezing")
    require(cfg["alarm"]["reference_sha256"] == sha256(ALARM_REF), "the alarm reference file changed")
    require(cfg["rows_ab"] == ROWS_AB and cfg["rows_forced_clean_check"] == ROWS_FORCED and cfg["row_c"] == json.loads(json.dumps(ROW_C)),
            "rows differ from the frozen config")
    return cfg


# ------------------------------------------------------------------ setup
def make_ctxs(names, prep):
    from runner2 import Ctx, load_model
    import stats4
    refs, cfg = alarm_refs(), load_frozen()
    out = {}
    for m in names:
        c = Ctx(m, MODELS[m], root=U, progress=lambda *x: None, loaded=load_model(MODELS[m], "cuda", "fp32_strict"))
        c.prep, c.force_level, c.c_lanes = prep, None, C_LANES
        c.mu_s, c.var_s, c.th = refs[m]["mu"], refs[m]["var"], refs[m]["th"]
        require(c.th["99"] == cfg["alarm"]["thresholds_mild"][m], f"{m}: threshold differs from the frozen config")
        if os.path.exists(VSTATS):
            c.vitta_src = stats4.load(m, "cuda")
            c.vitta_src_hash = sha256(VSTATS)
        out[m] = c
    return out


def vitta_stats(ctxs, prep):
    import stats4
    p = os.path.join(RES, "vitta_source_stats.json")
    r = jload(p)
    if r and os.path.exists(VSTATS) and sha256(VSTATS) == r["sha256"]:
        return r
    log("### stage 0: ViTTA source statistics (clean training videos of each model)")
    r = stats4.compute(ctxs, prep, log, p)
    for m, c in ctxs.items():
        c.vitta_src = stats4.load(m, "cuda")
        c.vitta_src_hash = r["sha256"]
    log(f"ViTTA source statistics: {json.dumps({m: x['frames'] for m, x in r['models'].items()})} frames; sha {r['sha256'][:12]}")
    return r


def unit_tests():
    p = os.path.join(RES, "checks.json")
    C = jload(p, {})
    if C.get("code") == code_hash() and C.get("pass"):
        return C
    import tests4
    import torch
    r = tests4.run_tests("cuda")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    bad = [k for k, v in r.items() if not v["pass"]]
    C = {"code": code_hash(), "pass": not bad, "failed": bad, "tests": r, "device": f"GPU {GPU}", "time": time.strftime("%F %T")}
    jdump(p, C)
    require(not bad, f"unit tests failed on the GPU: {bad}")
    log(f"unit tests on the GPU: {len(r)}/{len(r)} passed")
    return C


def comparison_rows():
    """The reused version-2 units: finished with version 2's frozen code; file hashes recorded."""
    p = os.path.join(RES, "comparison_rows.json")
    out = {"code_required": G3_FROZEN_CODE, "units": {}}
    for c in CONDS:
        d = os.path.join(O3U, f"{G3}__{c}")
        dn = jload(os.path.join(d, "DONE.json"))
        require(dn is not None and dn["code"] == G3_FROZEN_CODE, f"version-2 unit {c} missing or made with other code")
        out["units"][c] = {"dir": os.path.relpath(d, os.path.dirname(os.path.dirname(OUT))), "files": {
            n: sha256(os.path.join(d, "probs", n + ".npy")) for n in ROWS_CMP}, "alarm": sha256(os.path.join(d, "alarm.npz"))}
    prev = jload(p)
    if prev:
        require(prev["units"] == out["units"], "the reused version-2 files changed since the first check")
    jdump(p, out)
    return out


def smoke(ctx):
    """Code path on the 2 shortest validation videos (clean, source model): A/B unit, C unit, analysis, report.
    Nothing is chosen from these numbers; outputs in out/smoke, deleted."""
    import shutil
    import report4
    from runner5 import run_unit
    sm = os.path.join(OUT, "smoke")
    r0, e0 = ctx.root, ctx.enforce_noadapt
    ctx.root, ctx.enforce_noadapt = sm, False
    try:
        vv = sorted(videos()["validation"], key=n_steps)[:2]
        run_unit(ctx, f"{GROUP_AB}__clean", vv, ("clean", "persistent"), ROWS_AB)
        run_unit(ctx, f"{GROUP_C}__clean", vv, ("clean", "persistent"), ROW_C)
        T = report4.analyse(["clean"], udir=sm, cmp_dir=sm, with_cmp=False)
        require(set(T["rows"]["clean"]) == {"noadapt", *ROWS_AB, *ROW_C}, "smoke analysis incomplete")
        report4.build("SMOKE", T_override=T, path=os.path.join(sm, "report_smoke.md"))
    finally:
        ctx.root, ctx.enforce_noadapt = r0, e0
        shutil.rmtree(sm, ignore_errors=True)
    log("smoke test passed (2 validation videos, clean, A/B and C units, analysis, report)")


def latency(ctx, prep):
    p = os.path.join(RES, "latency.json")
    lat = jload(p)
    if lat and lat.get("code") == code_hash():
        return lat
    import torch
    from engine4 import MixGroupL4, VittaLanes
    import stage02
    v = sorted(videos()["validation"], key=n_steps)[-1]                      # longest validation (training) video, clean
    frames = np.array(prep.get(["clean"], v)["clean"][:1100])
    prep.done(["clean"], v)
    bb, before = ctx.bb, stage02.gpu_load()

    def clock():
        torch.cuda.synchronize()
        return time.perf_counter()

    def stats(a):
        a = np.array(a) * 1000
        return {"p50": float(np.percentile(a, 50)), "p95": float(np.percentile(a, 95)), "p99": float(np.percentile(a, 99)),
                "max": float(a.max()), "n": len(a)}
    rows = {}
    spec = (("A: BN-prior-L4src (N=16, layer4 source)", "mix", 16.0, True, False),
            ("B: Boost-L4src (alarm + N=8 on every step: worst case)", "mix", 8.0, True, True),
            ("C: ViTTA-causal (forward + backward + SGD + forward, every step)", "vitta", None, False, False),
            ("BN-prior N=16 (reference)", "mix", 16.0, False, False), ("NoAdapt (source network)", "src", None, False, False))
    for name, kind, N, l4, alarm in spec:
        n_warm, n = (20, 300) if kind == "vitta" else (100, 1000)
        G = None
        if kind == "mix":
            G = MixGroupL4(bb, [{"cond": 0, "average": False, "l4src": l4}])
        elif kind == "vitta":
            G = VittaLanes(bb, [{"cond": 0}], ROW_C["c_vitta"], ctx.vitta_src)
        sc, lv = AlarmScore(ctx.mu_s, ctx.var_s, RHO), AlarmLevel(ctx.th["99"], 2 * ctx.th["99"])
        Nt = torch.tensor([N or 0.0], device=ctx.dev, dtype=torch.float64)
        up = torch.tensor([kind == "vitta"], device=ctx.dev)
        ts, h = [], None
        for k in range(n_warm + n):
            t0 = clock()
            u8 = torch.from_numpy(frames[k % len(frames)][None])
            if kind == "src":
                f, _ = bb.source(u8)
            else:
                x = bb.norm(u8)
                if alarm:
                    g = bb.g_of(bb.low(x, 1)[0])
                G.set_step(Nt, up)
                f = G.predict(x)
            with torch.no_grad():
                lg, h = ctx.head(((f - ctx.mu) / ctx.sd)[:, None], h)
            lg.softmax(-1).cpu()
            if alarm:
                lv.step(sc.step(g[0].double().cpu().numpy()))
            ts.append(clock() - t0)
        rows[name] = stats(ts[n_warm:])
        G = None
        torch.cuda.empty_cache()
    cname = spec[2][0]
    lat = {"rows": rows, "code": code_hash(), "gpu": GPU, "gpu_before": before, "gpu_after": stage02.gpu_load(),
           "video": v, "includes": "batch 1 (one lane): one preprocessed frame to the GPU, (B: source stem+layer1 pass and alarm), "
           "backbone (C: adaptation step then prediction), head; decoding and preprocessing NOT included",
           "c_pass": rows[cname]["p99"] <= LAT_LIMIT_MS, "c_limit_ms": LAT_LIMIT_MS}
    jdump(p, lat)
    log(f"latency: {json.dumps({k: (round(v['p50'], 1), round(v['p99'], 1)) for k, v in rows.items()})}")
    return lat


def run(ctx, uid, vids, cond, rows):
    import torch
    from runner5 import run_unit
    if os.path.exists(os.path.join(U, uid, "DONE.json")):
        return os.path.join(U, uid)
    load_frozen()
    check_models()
    require(disk_gb() < DISK_GB, f"disk limit {DISK_GB} GB reached")
    vit = any(r.get("kind") == "vitta" for r in rows.values())
    while True:
        log(f"start unit {uid} ({ctx.model}, {len(vids)} videos, rows {list(rows)}{f', {ctx.c_lanes} lanes' if vit else ''})")
        t0 = time.time()
        torch.cuda.reset_peak_memory_stats()
        try:
            d = run_unit(ctx, uid, vids, (cond, "persistent"), rows, extra={"gpu": GPU, "worker": WORKER,
                                                                          **({"c_lanes": ctx.c_lanes} if vit else {})})
            break
        except torch.cuda.OutOfMemoryError:
            require(vit and ctx.c_lanes > 4, f"out of GPU memory in unit {uid}")
            torch.cuda.empty_cache()
            ctx.c_lanes //= 2
            log(f"out of GPU memory: ViTTA lanes halved to {ctx.c_lanes} (engineering only; results are lane-count independent "
                "within float tolerance, unit test)")
    dn = jload(os.path.join(d, "DONE.json"))
    log(f"done unit {uid} in {(time.time() - t0) / 3600:.2f} h (NoAdapt live {dn['noadapt_live']:.3f} / saved "
        f"{dn['noadapt_saved']:.3f}; peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB)")
    return d


# ------------------------------------------------------------------ clean checks
def clean_checks(ctxs, lat):
    from report3 import alarm_share
    from runner2 import Unit
    p = os.path.join(RES, "clean_check.json")
    fm = videos()["folds"]
    ab = dict(ROWS_AB, **ROWS_FORCED)
    per = {}
    for k in range(4):
        m = f"fold{k}"
        ua = Unit(run(ctxs[m], f"cleanAB_{m}", fm[m]["unseen"], "clean", ab))
        uc = Unit(run(ctxs[m], f"cleanC_{m}", fm[m]["unseen"], "clean", ROW_C))
        per[m] = {n: score(ua.probs(n), ua.vids) for n in ["noadapt"] + list(ab)}
        per[m]["c_vitta"] = score(uc.probs("c_vitta"), uc.vids)
        per[m]["noadapt_c_unit"] = score(uc.probs("noadapt"), uc.vids)
        for n in per[m]:
            per[m][n].pop("class_ap", None)
        per[m]["alarm"] = alarm_share(ua)
    names = ["noadapt"] + list(ab) + ["c_vitta"]
    mean = {n: {q: float(np.mean([per[f][n][q] for f in per])) for q in ("mAP", "accuracy", "class_balanced_accuracy", "pred_bg_pct")}
            for n in names}
    loss = {n: mean["noadapt"]["mAP"] - mean[n]["mAP"] for n in names if n != "noadapt"}
    checks = {n: {"kind": "normal", "loss": loss[n], "limit": CLEAN_LIMIT, "pass": loss[n] <= CLEAN_LIMIT}
              for n in ("a_bnprior_l4src", "b_boost_l4src", "c_vitta")}
    checks["forced_b_strong"] = {"kind": "forced", "loss": loss["forced_b_strong"], "limit": FORCED_LIMIT,
                                 "pass": loss["forced_b_strong"] <= FORCED_LIMIT}
    cl = [r for r in lat["rows"] if r.startswith("C:")][0]
    checks["c_latency"] = {"kind": "latency", "p99_ms": lat["rows"][cl]["p99"], "limit": LAT_LIMIT_MS, "pass": bool(lat["c_pass"])}
    drop = {}
    if not checks["a_bnprior_l4src"]["pass"]:
        drop["a_bnprior_l4src"] = "normal clean check"
    if not checks["b_boost_l4src"]["pass"]:
        drop["b_boost_l4src"] = "normal clean check"
    if not checks["forced_b_strong"]["pass"]:
        drop["b_boost_l4src"] = (drop.get("b_boost_l4src", "") + "; " if "b_boost_l4src" in drop else "") + "forced-on check of its strong setting"
    if not checks["c_vitta"]["pass"]:
        drop["c_vitta"] = "normal clean check"
    if not checks["c_latency"]["pass"]:
        drop["c_vitta"] = (drop.get("c_vitta", "") + "; " if "c_vitta" in drop else "") + "latency"
    al = {q: float(np.mean([per[f]["alarm"][q] for f in per])) for q in ("on_pct", "none_pct", "mild_pct", "strong_pct", "starts_per_hour")}
    res = {"code": code_hash(), "mean": mean, "checks": checks, "dropped": drop, "alarm_mean": al, "per_fold": per}
    jdump(p, res)
    log("### clean checks: " + ", ".join(f"{n} {'pass' if x['pass'] else 'FAIL'}" for n, x in checks.items()) +
        (f"; dropped: {drop}" if drop else "; no row dropped"))
    return res


# ------------------------------------------------------------------ test
def g3_consistency(cond, d):
    """This job's live NoAdapt and alarm levels must equal version 2's (bitwise): same frames, model and code path."""
    g = os.path.join(O3U, f"{G3}__{cond}")
    a, b = np.load(os.path.join(d, "alarm.npz"))["level99"], np.load(os.path.join(g, "alarm.npz"))["level99"]
    x, y = np.load(os.path.join(d, "probs", "noadapt.npy")), np.load(os.path.join(g, "probs", "noadapt.npy"))
    return {"alarm_levels_identical": bool(a.shape == b.shape and np.array_equal(a, b)),
            "noadapt_bitwise_equal": bool(x.shape == y.shape and np.array_equal(x, y))}


def test_ab(ctx, rows):
    p = os.path.join(RES, "comparison_consistency.json")
    cons = jload(p, {})
    vids = videos()["test"]
    for c in CONDS:
        d = run(ctx, f"{GROUP_AB}__{c}", vids, c, rows)
        if c not in cons:
            cons[c] = g3_consistency(c, d)
            jdump(p, cons)
            log(f"version-2 consistency {c}: {cons[c]}")
        require(cons[c]["alarm_levels_identical"] and cons[c]["noadapt_bitwise_equal"],
                f"{c}: live NoAdapt / alarm differ from version 2, so its rows cannot be reused")


def c_timing(ctx, prep):
    """Short timing run of row C at the unit's lane count (validation frames), then an estimate of the test GPU time."""
    import torch
    from engine4 import VittaLanes
    p = os.path.join(RES, "c_estimate.json")
    r = jload(p)
    if r:
        return r
    import stage02
    v = sorted(videos()["validation"], key=n_steps)[-1]
    frames = np.array(prep.get(["clean"], v)["clean"][:400])
    prep.done(["clean"], v)
    while True:
        L = ctx.c_lanes
        try:
            G = VittaLanes(ctx.bb, [{"cond": s} for s in range(L)], ROW_C["c_vitta"], ctx.vitta_src)
            up = torch.ones(L, dtype=torch.bool, device=ctx.dev)
            ts = []
            for k in range(60):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                x = ctx.bb.norm(torch.from_numpy(np.stack([frames[(k + 7 * s) % len(frames)] for s in range(L)])))
                G.set_step(None, up)
                G.predict(x)
                torch.cuda.synchronize()
                ts.append(time.perf_counter() - t0)
            del G
            torch.cuda.empty_cache()
            break
        except torch.cuda.OutOfMemoryError:
            G = None
            torch.cuda.empty_cache()
            require(ctx.c_lanes > 4, "out of GPU memory in the C timing run")
            ctx.c_lanes //= 2
            log(f"out of GPU memory in the timing run: ViTTA lanes halved to {ctx.c_lanes}")
    step = float(np.median(ts[10:]))
    tot = sum(n_steps(v) for v in videos()["test"])
    done = [c for c in CONDS if os.path.exists(os.path.join(U, f"{GROUP_C}__{c}", "DONE.json"))]
    r = {"lanes": L, "ms_per_step_all_lanes": 1000 * step, "ms_per_lane_step": 1000 * step / L, "test_steps_per_condition": tot,
         "conditions": len(CONDS), "estimate_gpu_hours_total": tot * len(CONDS) * step / L / 3600 / 0.97,
         "assumes": "slot fill 97% (packing), this GPU's load at the time", "gpu": GPU, "gpu_load": stage02.gpu_load(),
         "time": time.strftime("%F %T"), "units_done_before": done}
    jdump(p, r)
    log(f"### C estimate: {r['ms_per_lane_step']:.1f} ms per lane-step at {L} lanes -> about {r['estimate_gpu_hours_total']:.1f} "
        f"GPU-hours for 13 test units (on this GPU at its current load)")
    return r


def claim(uid):
    os.makedirs(CLAIMS, exist_ok=True)
    p = os.path.join(CLAIMS, uid + ".json")
    try:
        fd = os.open(p, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, json.dumps({"worker": WORKER, "gpu": GPU, "time": time.strftime("%F %T")}).encode())
        os.close(fd)
        return True
    except FileExistsError:
        return jload(p, {}).get("worker") == WORKER          # a restarted worker resumes its own unit


def test_c(ctx):
    vids = videos()["test"]
    for c in CONDS:
        uid = f"{GROUP_C}__{c}"
        if os.path.exists(os.path.join(U, uid, "DONE.json")) or not claim(uid):
            continue
        run(ctx, uid, vids, c, ROW_C)


def all_c_done():
    return all(os.path.exists(os.path.join(U, f"{GROUP_C}__{c}", "DONE.json")) for c in CONDS)


def final_report():
    import report4
    lock = os.path.join(OUT, "final.lock")
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.close(fd)
    except FileExistsError:
        return
    report4.build("DONE")
    log("### DONE: FINAL_REPORT.md written")


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--freeze", action="store_true")
    ap.add_argument("--worker", action="store_true")
    a = ap.parse_args()
    if a.freeze:
        make_frozen()
        return 0
    os.makedirs(U, exist_ok=True)
    if not os.path.exists(os.path.join(OUT, "started.json")):
        jdump(os.path.join(OUT, "started.json"), {"t": time.time(), "time": time.strftime("%F %T")})
    prep = None
    try:
        import torch
        import frames as Fr
        require(torch.cuda.is_available(), "the GPU is not usable")
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        load_frozen()
        log(f"### start ({'worker' if a.worker else 'main'}): {torch.cuda.get_device_name(0)}; frames in {Fr.ROOT}; "
            f"code {code_hash()[:12]}; frozen {sha256(FROZEN)[:12]}")
        check_models()
        prep = Fr.Prep(workers=8, max_gb=30)
        if a.worker:
            cc = jload(os.path.join(RES, "clean_check.json"))
            require(cc is not None and "c_vitta" not in cc["dropped"] and os.path.exists(os.path.join(RES, "c_estimate.json")),
                    "worker: the main stages are not done (or C was dropped)")
            ctx = make_ctxs(["source"], prep)["source"]
            test_c(ctx)
            if all_c_done():
                final_report()
            return 0
        ctxs = make_ctxs(list(MODELS), prep)
        vitta_stats(ctxs, prep)
        log("### stage 1: unit tests on the GPU")
        unit_tests()
        comparison_rows()
        log("### smoke test")
        smoke(ctxs["source"])
        log("### latency")
        lat = latency(ctxs["source"], prep)
        log("### stage 2: clean checks")
        cc = clean_checks(ctxs, lat)
        import report4
        rows_ab = {n: r for n, r in ROWS_AB.items() if n not in cc["dropped"]}
        if rows_ab:
            log(f"### stage 3: test A/B ({list(rows_ab)})")
            test_ab(ctxs["source"], rows_ab)
        report4.build("A/B DONE, C RUNNING" if "c_vitta" not in cc["dropped"] else "DONE (C dropped)",
                      path=os.path.join(RES, "REPORT_AB.md"))
        log("### A/B report written: results/REPORT_AB.md")
        if "c_vitta" in cc["dropped"]:
            report4.build("DONE (C dropped at the clean check)")
            return 0
        for m in list(ctxs):
            if m != "source":
                del ctxs[m]
        torch.cuda.empty_cache()
        c_timing(ctxs["source"], prep)
        log("### stage 3: test C")
        test_c(ctxs["source"])
        if all_c_done():
            final_report()
        else:
            log("### this worker has no C unit left; others are still running on other workers")
        return 0
    except CheckFailed as e:
        log(f"### CONTROLLED STOP: {e}")
        try:
            import report4
            report4.build("STOPPED", reason=str(e))
        except Exception:
            log("report after the stop failed:\n" + traceback.format_exc())
        return 3
    except BaseException:
        log("### CRASH\n" + traceback.format_exc())
        return 1
    finally:
        if prep is not None:
            prep.close()


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    os._exit(rc)
