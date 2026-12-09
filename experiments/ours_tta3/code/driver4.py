"""Version 2 (ours_tta3), one GPU, sequential:
  unit tests on the GPU -> latency -> clean checks (a) and (b) on the 4 fold models -> gate -> test (212 videos, clean + 12
  corruptions at level 5, persistent) -> FINAL_REPORT.md.
Nothing is chosen from any result: rows, settings and pass rules are in results/frozen_config.json, written before any run
(`driver4.py --freeze`); the driver refuses to run if the code or a model file changed after freezing.
Exit: 0 done, 3 controlled stop (failed test/check/guard; report written), 1 crash.
"""
import argparse
import json
import math
import os
import sys
import time
import traceback

import numpy as np

from c3 import (ALARM_REF, CLEAN_LIMIT, CONDS, FORCED_LIMIT, GROUP, MODELS, M_AVG, OUT, RES, ROWS_FORCED, ROWS_TEST,
                RHO, WARM, CheckFailed, AlarmLevel, AlarmScore, check_models, code_hash, jdump, jload, model_hashes,
                n_steps, require, score, sha256, videos)

U = os.path.join(OUT, "units")
FROZEN = os.path.join(RES, "frozen_config.json")
GPU = os.environ.get("O3_GPU", "?")
DISK_GB = 150.0


def log(s):
    print(f"{time.strftime('%F %T')} [gpu {GPU}] {s}", flush=True)


def disk_gb():
    t = 0
    for d, _, fs in os.walk(OUT):
        for f in fs:
            try:
                t += os.lstat(os.path.join(d, f)).st_size
            except OSError:
                pass
    return t / 1e9


# ------------------------------------------------------------------ frozen config
def alarm_refs():
    z = np.load(ALARM_REF, allow_pickle=False)
    return {m: {"mu": z[f"{m}_mu"], "var": z[f"{m}_var"], "th": {"95": float(z[f"{m}_th95"]), "99": float(z[f"{m}_th99"])}}
            for m in MODELS}


def make_frozen():
    refs = alarm_refs()
    g1 = jload(os.path.join(os.path.dirname(OUT), "..", "ours_tta2", "results", "frozen_config.json"))
    require(refs["source"]["th"] == g1["thresholds"]["source"], "group-1 alarm reference file differs from group 1's frozen thresholds")
    for m in MODELS:
        require(refs[m]["th"] == g1["thresholds"][m], f"{m}: alarm thresholds differ from group 1's frozen config")
    cfg = {"kind": "real", "job": "version 2 (ours_tta3)", "written": time.strftime("%F %T"),
           "code": code_hash(), "models": model_hashes(),
           "precision": "strict float32 (cudnn.allow_tf32 = False, matmul.allow_tf32 = False, no autocast)",
           "policy": "episodic (every video its own stream)",
           "alarm": {"reference_file": "experiments/ours_tta2/out/v3/alarm_reference_live.npz (group 1, reused unchanged)",
                     "reference_sha256": sha256(ALARM_REF), "thresholds_mild": {m: refs[m]["th"]["99"] for m in MODELS},
                     "percentile": 99, "strong": "2 x mild", "rho": RHO, "up_steps": 4, "down_steps": 8, "down_factor": 0.8,
                     "warmup_steps": WARM, "delay_steps": 1, "input": "layer1 mean/std of the unadapted model"},
           "mixing": {"source_weight": "N/(N+1)", "target_weight": "1/(N+1)", "moments": "per channel mean and second moment",
                      "variance": "mixed second moment - mixed mean^2, floor 1e-5", "layers": "all BN layers",
                      "running_average_rate": M_AVG},
           "rows_test": ROWS_TEST, "rows_forced_clean_check": ROWS_FORCED, "main_method": "v2",
           "clean_check": {"a": f"every adapted row loses <= {CLEAN_LIMIT} mAP vs NoAdapt (mean of 4 folds)",
                           "b": f"every forced-on setting loses <= {FORCED_LIMIT} mAP vs NoAdapt (mean of 4 folds)",
                           "on_failure": "stop, report, no test stage, no setting changed"},
           "test": {"group": GROUP, "stream": "persistent", "conditions": CONDS, "videos": 212},
           "bootstrap": {"resamples": 1000, "seed": 0, "unit": "test video (paired)"},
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
    require(cfg["rows_test"] == ROWS_TEST and cfg["rows_forced_clean_check"] == ROWS_FORCED, "rows differ from the frozen config")
    return cfg


# ------------------------------------------------------------------ stages
def unit_tests():
    p = os.path.join(RES, "checks.json")
    C = jload(p, {})
    if C.get("code") == code_hash() and C.get("pass"):
        return C
    import tests3
    import torch
    r = tests3.run_tests("cuda")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    bad = [k for k, v in r.items() if not v["pass"]]
    C = {"code": code_hash(), "pass": not bad, "failed": bad, "tests": r, "device": f"GPU {GPU}", "time": time.strftime("%F %T")}
    jdump(p, C)
    require(not bad, f"unit tests failed on the GPU: {bad}")
    log(f"unit tests on the GPU: {len(r)}/{len(r)} passed")
    return C


def latency(ctx, prep):
    p = os.path.join(RES, "latency.json")
    lat = jload(p)
    if lat and lat.get("code") == code_hash():
        return lat
    import torch
    from engine3 import MixGroup
    import stage02
    v = sorted(videos()["test"], key=n_steps)[-1]
    frames = np.array(prep.get(["gaussian_noise_s5"], v)["gaussian_noise_s5"][:1100])
    prep.done(["gaussian_noise_s5"], v)
    bb, before = ctx.bb, stage02.gpu_load()

    def clock():
        torch.cuda.synchronize()
        return time.perf_counter()

    def stats(a):
        a = np.array(a) * 1000
        return {"p50": float(np.percentile(a, 50)), "p95": float(np.percentile(a, 95)), "p99": float(np.percentile(a, 99)),
                "max": float(a.max()), "n": len(a)}
    rows, n_warm, n = {}, 100, 1000
    for name, N, alarm in (("V2 (alarm + mixing at N=8 on every step: worst case)", 8.0, True),
                           ("BN-prior N=16 (no alarm)", 16.0, False), ("NoAdapt (source network)", None, False)):
        G = MixGroup(bb, [{"cond": 0, "average": False}])
        sc, lv = AlarmScore(ctx.mu_s, ctx.var_s, RHO), AlarmLevel(ctx.th["99"], 2 * ctx.th["99"])
        Nt, up = torch.tensor([N or 0.0], device=ctx.dev, dtype=torch.float64), torch.zeros(1, dtype=torch.bool, device=ctx.dev)
        ts, h = [], None
        for k in range(n_warm + n):
            t0 = clock()
            u8 = torch.from_numpy(frames[k % len(frames)][None])
            if N is None:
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
    lat = {"rows": rows, "code": code_hash(), "gpu": GPU, "gpu_before": before, "gpu_after": stage02.gpu_load(),
           "includes": "batch 1: one preprocessed frame to the GPU, (V2: source stem+layer1 pass and alarm), backbone with "
                       "mixed statistics, head; video decoding and preprocessing NOT included",
           "delay_steps": max(1, math.ceil(rows["V2 (alarm + mixing at N=8 on every step: worst case)"]["p99"] / 250.0))}
    jdump(p, lat)
    log(f"latency: {json.dumps({k: (round(v['p50'], 1), round(v['p99'], 1)) for k, v in rows.items()})}")
    return lat


def smoke(ctx):
    """Test-path code on the 2 shortest test videos (clean, gaussian_noise_s5): units, analysis, bootstrap, report.
    Nothing is chosen from these numbers; the outputs go to out/smoke and are deleted."""
    import shutil
    import report3
    from c3 import GROUP
    from runner4 import run_unit
    sm = os.path.join(OUT, "smoke")
    r0, e0 = ctx.root, ctx.enforce_noadapt
    ctx.root, ctx.enforce_noadapt = sm, False
    try:
        tv = sorted(videos()["test"], key=n_steps)[:2]
        conds = ["clean", "gaussian_noise_s5"]
        for c in conds:
            run_unit(ctx, f"{GROUP}__{c}", tv, (c, "persistent"), ROWS_TEST)
        T = report3.analyse("cuda", sm, conds)
        report3.build("SMOKE", "", T_smoke=T, path=os.path.join(sm, "report_smoke.md"))
        require(len(T["bootstrap"]) == 10 and set(T["rows"]["clean"]) == {"noadapt", *ROWS_TEST}, "smoke analysis incomplete")
    finally:
        ctx.root, ctx.enforce_noadapt = r0, e0
        shutil.rmtree(sm, ignore_errors=True)
    log("smoke test passed (2 test videos, 2 conditions, analysis + report)")


def run(ctx, uid, vids, cond, rows):
    import torch
    from runner4 import run_unit
    if os.path.exists(os.path.join(U, uid, "DONE.json")):
        return os.path.join(U, uid)
    load_frozen()
    check_models()
    require(disk_gb() < DISK_GB, f"disk limit {DISK_GB} GB reached")
    log(f"start unit {uid} ({ctx.model}, {len(vids)} videos, {len(rows)} adapted rows)")
    t0 = time.time()
    torch.cuda.reset_peak_memory_stats()
    d = run_unit(ctx, uid, vids, (cond, "persistent"), rows, extra={"gpu": GPU})
    dn = jload(os.path.join(d, "DONE.json"))
    log(f"done unit {uid} in {(time.time() - t0) / 3600:.2f} h (NoAdapt live {dn['noadapt_live']:.3f} / saved "
        f"{dn['noadapt_saved']:.3f}; peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB)")
    return d


def clean_checks(ctxs):
    from report3 import alarm_share
    from runner2 import Unit
    fm = videos()["folds"]
    rows = dict(ROWS_TEST, **ROWS_FORCED)
    per = {}
    for k in range(4):
        m = f"fold{k}"
        u = Unit(run(ctxs[m], f"clean_{m}", fm[m]["unseen"], "clean", rows))
        per[m] = {n: score(u.probs(n), u.vids) for n in ["noadapt"] + list(rows)}
        for n in per[m]:
            per[m][n].pop("class_ap", None)
        per[m]["alarm"] = alarm_share(u)
    names = ["noadapt"] + list(rows)
    mean = {n: float(np.mean([per[f][n]["mAP"] for f in per])) for n in names}
    loss = {n: mean["noadapt"] - mean[n] for n in rows}
    a = {n: {"loss": loss[n], "limit": CLEAN_LIMIT, "pass": loss[n] <= CLEAN_LIMIT} for n in ROWS_TEST}
    b = {n: {"loss": loss[n], "limit": FORCED_LIMIT, "pass": loss[n] <= FORCED_LIMIT} for n in ROWS_FORCED}
    ok = all(x["pass"] for x in a.values()) and all(x["pass"] for x in b.values())
    al = {k: float(np.mean([per[f]["alarm"][k] for f in per])) for k in ("on_pct", "none_pct", "mild_pct", "strong_pct", "starts_per_hour")}
    res = {"code": code_hash(), "pass": ok, "mean_mAP": mean, "check_a": a, "check_b": b, "alarm_mean": al, "per_fold": per}
    jdump(os.path.join(RES, "clean_check.json"), res)
    log(f"### clean checks {'PASSED' if ok else 'FAILED'}: losses vs NoAdapt " + ", ".join(f"{n} {loss[n]:+.2f}" for n in rows))
    require(ok, "clean check failed: " + "; ".join(f"{n} lost {x['loss']:.2f} > {x['limit']}" for n, x in {**a, **b}.items() if not x["pass"]))
    return res


def g1_consistency(cond, d):
    """Diagnostic only (never a choice): this run's alarm levels, NoAdapt and BN-prior N=16 vs group 1's saved outputs."""
    from c3 import G1_UNITS
    g = os.path.join(G1_UNITS, f"g1_persistent_s5__{cond}")
    if not os.path.exists(os.path.join(g, "DONE.json")):
        return None
    out = {}
    a, b = np.load(os.path.join(d, "alarm.npz"))["level99"], np.load(os.path.join(g, "alarm.npz"))["level99"]
    out["alarm_levels_identical_pct"] = 100 * float((a == b).mean()) if a.shape == b.shape else None
    for n in ("noadapt", "bnprior16"):
        x = np.load(os.path.join(d, "probs", n + ".npy")).astype(np.float32)
        y = np.load(os.path.join(g, "probs", n + ".npy")).astype(np.float32)
        out[f"{n}_max_prob_diff"] = float(np.abs(x - y).max()) if x.shape == y.shape else None
    return out


def test_stage(ctx):
    cons = jload(os.path.join(RES, "group1_consistency.json"), {})
    vids = videos()["test"]
    for c in CONDS:
        d = run(ctx, f"{GROUP}__{c}", vids, c, ROWS_TEST)
        if c not in cons:
            cons[c] = g1_consistency(c, d)
            jdump(os.path.join(RES, "group1_consistency.json"), cons)
            log(f"group-1 consistency {c}: {cons[c]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--freeze", action="store_true")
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
        from runner2 import Ctx, load_model
        require(torch.cuda.is_available(), "the GPU is not usable")
        torch.backends.cudnn.benchmark = False
        cfg = load_frozen()
        log(f"### start: {torch.cuda.get_device_name(0)}; frames in {Fr.ROOT}; code {code_hash()[:12]}; frozen {sha256(FROZEN)[:12]}")
        check_models()
        prep = Fr.Prep(workers=8, max_gb=30)
        refs = alarm_refs()
        ctxs = {}
        for m in MODELS:
            c = Ctx(m, MODELS[m], root=U, progress=lambda *x: None, loaded=load_model(MODELS[m], "cuda", "fp32_strict"))
            c.prep, c.force_level = prep, None
            c.mu_s, c.var_s, c.th = refs[m]["mu"], refs[m]["var"], refs[m]["th"]
            require(c.th["99"] == cfg["alarm"]["thresholds_mild"][m], f"{m}: threshold differs from the frozen config")
            ctxs[m] = c
        log("### stage: unit tests on the GPU")
        unit_tests()
        log("### stage: smoke test of the test path")
        smoke(ctxs["source"])
        log("### stage: latency")
        latency(ctxs["source"], prep)
        log("### stage: clean checks (a) normal, (b) forced on")
        clean_checks(ctxs)
        log("### stage: test")
        test_stage(ctxs["source"])
        log("### stage: report")
        import report3
        report3.build("DONE", "")
        log("### DONE: report written")
        return 0
    except CheckFailed as e:
        log(f"### CONTROLLED STOP: {e}")
        try:
            import report3
            report3.build("STOPPED", str(e))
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
