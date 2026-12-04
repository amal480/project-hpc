"""Unattended driver: Stage 0 -> latency -> tuning -> freeze -> test -> report (phase_c.md).

Exit codes: 0 done; 3 controlled stop (never retried; partial report written); 42 out of memory (smaller batch
on the retry); anything else = ordinary crash. run.sh retries codes 42 and "anything else" at most twice.
"""
import fcntl
import json
import os
import shutil
import sys
import threading
import time
import traceback

from common import (OUT, POLICIES, RES, TEST_TYPES, TTA, VAL_CONDS, CheckFailed, code_hash, n_steps, require, sha256,
                    videos, write_json, write_text)

LIMIT_H, REPORT_H, TUNE_H, DISK_GB, FREE_GB = 36.0, 1.0, 10.0, 250.0, 500.0
HARD_H = LIMIT_H - 0.5                                  # running work stops here so a partial report fits in 36 h
P = lambda *a: os.path.join(OUT, *a)                    # noqa: E731
FROZEN = os.path.join(RES, "frozen_config.json")
GROUPS = [("persistent_s5", ["clean"] + [f"{t}_s5" for t in TEST_TYPES], "persistent"),
          ("persistent_s3", [f"{t}_s3" for t in TEST_TYPES], "persistent"),
          ("transient_s5", [f"{t}_s5" for t in TEST_TYPES], "transient"),
          ("switch_s5", [f"{t}_s5" for t in TEST_TYPES], "switch"),
          ("transient_s3", [f"{t}_s3" for t in TEST_TYPES], "transient"),
          ("switch_s3", [f"{t}_s3" for t in TEST_TYPES], "switch")]


def log(s):
    print(f"{time.strftime('%F %T')} {s}", flush=True)


def jload(path, default=None):
    return json.load(open(path)) if os.path.exists(path) else default


def phase_a():
    d = os.path.join(TTA, "experiments", "head_tta", "results", "b")
    if any(os.path.exists(os.path.join(d, x)) for x in ("val", "test", "chosen.json")):
        return "has started: tuning or test files exist in experiments/head_tta/results/b (not touched by this job)"
    return "not started: only its 2-video smoke test and probe results exist (not touched by this job)"


def disk_gb():
    t = 0
    for base in (OUT, RES):
        for d, _, fs in os.walk(base):
            for f in fs:
                try:
                    t += os.lstat(os.path.join(d, f)).st_size
                except OSError:
                    pass
    return t / 1e9


class Monitor(threading.Thread):
    """Keeps job time (kept across retries), limits, and results/STATUS.md."""

    def __init__(self):
        super().__init__(daemon=True)
        self.s = jload(P("job_state.json"), {"seconds": 0.0, "stage_seconds": {}})
        self.stage, self.done, self.total, self.unit, self.eta, self.err = "starting", 0, 0, "", None, self.s.get("last_error", "")
        self.stop, self.state, self.last, self.lock = None, "RUNNING", time.monotonic(), threading.Lock()
        self.disk = 0.0

    def hours(self):
        return self.s["seconds"] / 3600

    def tick(self):
        with self.lock:
            now = time.monotonic()
            self.s["seconds"] += now - self.last
            self.s["stage_seconds"][self.stage] = self.s["stage_seconds"].get(self.stage, 0.0) + now - self.last
            self.last = now
            self.s["last_error"] = self.err
            write_json(P("job_state.json"), self.s)
            self.disk = disk_gb()
            free = shutil.disk_usage(TTA).free / 1e9
            if self.hours() >= HARD_H:
                self.stop = self.stop or f"time limit: {self.hours():.2f} h used (work stops at {HARD_H} h of {LIMIT_H} h)"
            if self.disk > DISK_GB:
                self.stop = self.stop or f"disk limit: {self.disk:.0f} GB used by this job (limit {DISK_GB:.0f} GB)"
            if free < FREE_GB:
                self.stop = self.stop or f"/raid has only {free:.0f} GB free (limit {FREE_GB:.0f} GB)"
            if self.stage == "tuning" and self.s["stage_seconds"]["tuning"] > TUNE_H * 3600:
                self.stop = self.stop or f"tuning used more than {TUNE_H} h"
            write_text(os.path.join(RES, "STATUS.md"), "\n".join([
                f"# Status: {self.state}", "", f"- Updated: {time.strftime('%F %T')} (container clock, 5.5 h behind the server)",
                f"- Stage: {self.stage}", f"- Units finished in this stage: {self.done} / {self.total}", f"- Now: {self.unit}",
                f"- Job time used: {self.hours():.2f} h of {LIMIT_H:.0f} h",
                f"- Estimated time left in this stage: {'not measured yet' if self.eta is None else f'{self.eta:.2f} h'}",
                f"- Disk used by this job: {self.disk:.1f} GB (limit {DISK_GB:.0f}); /raid free: {free:.0f} GB",
                f"- Last error: {self.err or 'none'}", "- Log: `experiments/ours_tta/out/run.log`", ""]))

    def run(self):
        while True:
            try:
                self.tick()
            except Exception as e:                                            # keep the monitor alive
                print("monitor:", e, flush=True)
            time.sleep(60)

    def set(self, stage, total=0, eta=None):
        self.tick()
        self.stage, self.done, self.total, self.unit, self.eta = stage, 0, total, "", eta
        log(f"### stage: {stage} (job time {self.hours():.2f} h)")
        self.tick()

    def unit_done(self):
        self.done += 1
        if self.eta is None or self.stage == "tuning":
            used = self.s["stage_seconds"].get(self.stage, 0) / 3600
            self.eta = used / max(self.done, 1) * max(self.total - self.done, 0)
        log(f"{self.stage}: {self.done}/{self.total} units (job time {self.hours():.2f} h)")
        self.tick()

    def progress(self, uid, frac, seconds):
        self.unit = f"{uid}: {100 * frac:.1f}% of its steps, {seconds / 3600:.2f} h"
        if self.stage == "test":
            self.eta = seconds / max(frac, 1e-6) * (1 - frac) / 3600
        if self.stop:
            raise CheckFailed(self.stop)


def collect(mon, status, reason):
    checks, cfg = jload(os.path.join(RES, "checks.json"), {}), jload(FROZEN)
    ginfo = jload(P("groups.json"), {})
    G = {}
    for name, _, _ in GROUPS:
        a = jload(os.path.join(RES, f"test_{name}.json"))
        why = ginfo.get(name)
        if a is None and why is None:
            n = len([x for x in os.listdir(P("units", f"test_{name}", "parts")) if not x.endswith(".tmp.npz")]) \
                if os.path.isdir(P("units", f"test_{name}", "parts")) else 0
            why = f"incomplete: {n} of 212 videos processed, no condition finished" if n else "not started"
        G[name] = {"analysis": a, "why": why}
    return {"status": status, "reason": reason, "groups": G, "cfg": cfg, "checks": checks.get("checks"),
            "stage0": {k: v for k, v in checks.items() if k != "checks"}, "latency": jload(os.path.join(RES, "latency.json")),
            "hours": mon.hours(), "stage_hours": {k: v / 3600 for k, v in mon.s["stage_seconds"].items()},
            "disk_gb": disk_gb(), "code": code_hash(), "frozen_sha": sha256(FROZEN) if cfg else None,
            "phase_a": phase_a(), "res_dir": RES}


def finalize(mon, status, reason):
    from report import build
    build(collect(mon, status, reason))
    mon.state = status
    mon.stage = "finished" if status == "DONE" else f"stopped ({mon.stage})"
    mon.err = reason or mon.err
    mon.tick()


# --------------------------------------------------------------------- stages
def stage0(ctx, mon, set_precision):
    import tests
    from stage0 import check_batched, check_files, check_live, check_saved_scores, prepare
    path = os.path.join(RES, "checks.json")
    C = jload(path, {})
    if C.get("code") != code_hash():
        C = {"code": code_hash(), "checks": {}}
    ch = C["checks"]

    def run(name, fn):
        if ch.get(name, {}).get("pass"):
            mon.unit_done()
            return ch[name].get("detail")
        log(f"check: {name}")
        mon.unit = name
        try:
            d = fn()
            ok = d.get("pass", True) if isinstance(d, dict) else True
        except CheckFailed as e:
            ch[name] = {"pass": False, "detail": str(e)}
            write_json(path, C)
            raise
        ch[name] = {"pass": bool(ok), "detail": d}
        write_json(path, C)
        log(f"check {name}: {'passed' if ok else 'FAILED'}")
        if ok:
            mon.unit_done()
        return d

    run("1 files, splits, step counts, labels", check_files)
    run("2 NoAdapt scores from features_b", lambda: check_saved_scores(ctx))
    prep = prepare(ctx)
    write_json(os.path.join(RES, "alarm_reference.json"), dict(prep, mu_s=ctx.mu_s.tolist(), var_s=ctx.var_s.tolist()))
    # precision: AMP first; float32 (PyTorch default), then strict float32, only if the previous one fails check 5
    tried = C.setdefault("precision_attempts", [])
    for prec in ("amp", "fp32", "fp32_strict"):
        if any(t["precision"] == prec and not t["pass"] for t in tried):
            continue
        ctx = set_precision(prec)
        k5 = f"5 batched vs batch-1 and live vs saved ({prec})"
        if ch.get(k5, {}).get("pass"):
            break
        log(f"check: {k5}")
        mon.unit = k5
        d = check_batched(ctx, prec)
        tried.append({"precision": prec, "pass": d["pass"], "max_prob_diff": d["max_prob_diff"], "where": d["where"]})
        if d["pass"]:
            ch[k5] = {"pass": True, "detail": d}
            write_json(path, C)
            break
        write_json(path, C)
        log(f"precision {prec}: max probability difference {d['max_prob_diff']:.2e} > 1e-3 ({d['where']})")
    else:
        ch["5 batched vs batch-1 and live vs saved"] = {"pass": False, "detail": tried}
        write_json(path, C)
        raise CheckFailed(f"batched vs batch-1 check failed at every precision: {tried}")
    C["precision"] = ctx.bb.precision
    mon.unit_done()
    run(f"3 live frames vs saved features ({ctx.bb.precision})", lambda: check_live(ctx))

    def unit_tests():
        try:
            r = tests.run_tests(ctx.dev, "fp32_strict")       # logic tests; numerics at run precision are in check 5
        finally:
            ctx.bb.apply_flags()
        bad = [k for k, v in r.items() if not v["pass"]]
        require(not bad, "unit tests failed: " + "; ".join(f"{b} ({r[b]['detail']})" for b in bad))
        return {"pass": True, "n": len(r), "tests": r}
    run("4 unit tests", unit_tests)
    smoke = run("6 smoke test of tuning, freeze, test and report", lambda: smoke_test(ctx, mon))
    C["complete"] = True
    write_json(path, C)
    return ctx, smoke


def smoke_test(ctx, mon):
    """All tuning, freeze, test, analysis and report code on 2 held-out videos, in out/smoke, with a config that
    the real test code refuses. Times are kept; scores are not used for any decision."""
    import torch
    import tuning as Tu
    from common import alarm_reference
    from report import analyse_group, build, clean_alarm_scores
    from runner import run_unit
    sm, res = P("smoke"), P("smoke", "results")
    shutil.rmtree(sm, ignore_errors=True)
    os.makedirs(res)
    vids = videos()["heldout"][:2]
    root, ctx.root, ctx.enforce_noadapt = ctx.root, os.path.join(sm, "units"), False
    ctx.keep_frames = True
    delays = {"core": {la: 1 for la in Tu.LAYERS}, "head": {la: 1 for la in Tu.LAYERS}}
    try:
        torch.cuda.reset_peak_memory_stats()
        marks = [time.time()]
        n = [0]

        def on_unit():
            n[0] += 1
            marks.append(time.time())
            mon.unit = f"smoke tuning, step {n[0]}"
            if mon.stop:
                raise CheckFailed(mon.stop)
        ch = Tu.run_tuning(ctx, vids, Tu.GRID, delays, res, name="smoke", on_unit=on_unit)
        t1, t2 = marks[15] - marks[0], marks[21] - marks[15]
        t3 = time.time() - marks[21]
        fp = os.path.join(res, "frozen_config.json")
        Tu.freeze(ctx, ch, Tu.GRID, [], delays, fp, kind="smoke")
        cfg = Tu.load_frozen(fp, kind="smoke")
        try:
            Tu.load_frozen(fp)
            raise RuntimeError("the smoke config unlocked the test run")
        except CheckFailed:
            pass
        ref, groups = alarm_reference(videos()["train"]), {}
        cd = clean_alarm_scores(vids, cfg, ref)
        for name, conds, stream in (("persistent_s5", ["clean", "gaussian_noise_s5", "jpeg_s5"], "persistent"),
                                    ("transient_s5", ["gaussian_noise_s5", "jpeg_s5"], "transient"),
                                    ("switch_s5", ["defocus_blur_s5"], "switch")):
            cells = [(c, stream) for c in conds]
            ls, ad = Tu.test_lanes(cfg, len(cells))
            run_unit(ctx, f"smoke_{name}", vids, cells, ls, additions=ad, fresh_rows=("ema", "prior", "core"), track_rows=("core",))
            groups[name] = {"analysis": analyse_group(ctx.root, f"smoke_{name}", cfg, ref, cd, ctx.dev), "why": None}
        groups["persistent_s3"] = {"analysis": None, "why": "smoke test: left out on purpose"}
        build({"status": "SMOKE", "reason": "smoke test on 2 held-out videos; not a result", "groups": groups, "cfg": cfg,
               "checks": {}, "latency": None, "hours": mon.hours(), "res_dir": res})
        steps = sum(n_steps(v) for v in vids)
        out = {"pass": True, "steps": steps, "T1_s": t1, "T2_s": t2, "T3_s": t3,
               "peak_gpu_gb": torch.cuda.max_memory_allocated() / 1e9, "smoke_disk_gb": disk_gb()}
        shutil.rmtree(os.path.join(sm, "units"))
        return out
    finally:
        ctx.root, ctx.enforce_noadapt = root, True


def tuning_stage(ctx, mon, smoke, delays):
    import tuning as Tu
    if os.path.exists(FROZEN):
        return
    vids = videos()["heldout"]
    scale = sum(n_steps(v) for v in vids) / smoke["steps"]
    write_json(os.path.join(RES, "tuning_grid.json"), {"full_grid": Tu.GRID, "possible_cuts_in_order": Tu.CUTS})
    plan = jload(P("tuning_plan.json"))
    if plan is None:                                   # decided once, before any real adapted run is scored
        est = []
        for k in range(len(Tu.CUTS) + 1):
            t1, t2, t3 = smoke["T1_s"], smoke["T2_s"], smoke["T3_s"]
            t2 *= 0.5 if k >= 1 else 1
            t1 *= 1 - 0.237 if k >= 2 else 1           # layers 3-4 = 0.56 of 2.36 frame equivalents
            t1 *= 5 / 7 if k >= 3 else 1
            est.append((t1 + t2 + t3) * scale * 1.1 / 3600)
            if est[-1] <= TUNE_H:
                break
        plan = {"cuts": Tu.CUTS[:len(est) - 1], "n_cuts": len(est) - 1, "estimates_h": est}
        write_json(P("tuning_plan.json"), plan)
    require(plan["estimates_h"][-1] <= TUNE_H, f"tuning does not fit in {TUNE_H} h after all allowed cuts: {plan['estimates_h']}")
    g = Tu.apply_cuts(plan["n_cuts"])
    write_json(os.path.join(RES, "tuning_grid.json"), {"full_grid": Tu.GRID, "possible_cuts_in_order": Tu.CUTS,
                                                       "cuts_made_before_scoring": plan["cuts"], "grid_used": g,
                                                       "estimated_hours": plan["estimates_h"]})
    mon.set("tuning", total=15 + 6 + 4 + 12, eta=plan["estimates_h"][-1])
    ctx.keep_frames = True
    ch = Tu.run_tuning(ctx, vids, g, delays, RES, on_unit=mon.unit_done)
    Tu.freeze(ctx, ch, g, plan["cuts"], delays, FROZEN)
    log("settings frozen: " + sha256(FROZEN))


def bench(ctx, cfg, ncell):
    """Seconds per time step for `ncell` test cells (backbone lanes, head additions, source pass)."""
    import numpy as np
    import torch
    import tuning as Tu
    from engine import LaneGroup
    from headlanes import HeadLanes
    ls, ad = Tu.test_lanes(cfg, ncell)
    groups = [LaneGroup(ctx.bb, ls[s:s + ctx.max_sub]) for s in range(0, len(ls), ctx.max_sub)]
    u8 = torch.randint(0, 255, (ncell, 224, 224, 3), dtype=torch.uint8)
    for g in groups:
        g.begin_video()

    def go(n):
        for _ in range(n):
            x = ctx.bb.norm(u8)
            s1, s2 = ctx.bb.low(x, 2)
            for g in groups:
                g.predict(x, s1, s2)
                g.distance()
                g.update(torch.ones(g.n, dtype=torch.bool, device=ctx.dev), torch.full((g.n,), 0.5, device=ctx.dev, dtype=torch.float64), False)
        torch.cuda.synchronize()
    go(10)
    t0 = time.time(); go(40); a = (time.time() - t0) / 40
    core = {(l["policy"], l["cond"]): i for i, l in enumerate([l for l in ls if l["row"] == "core"])}
    hl = HeadLanes(ctx.heads["joint"], [dict(q, src=core[(q["policy"], q["cond"])]) for q in ad], ctx.dev, ctx.fisher, ctx.floor)
    hl.begin_video()
    f = torch.rand(len(core), 2048, device=ctx.dev)
    lv = np.full(len(core), 2)
    for _ in range(70):
        hl.step(f, lv)
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(80):
        hl.step(f, lv)
    torch.cuda.synchronize()
    b = (time.time() - t0) / 80
    z = torch.randint(0, 255, (1024, 224, 224, 3), dtype=torch.uint8)
    t0 = time.time(); ctx.bb.source(z); torch.cuda.synchronize()
    return a + b + (time.time() - t0) / 1024 * ncell


def test_stage(ctx, mon):
    import numpy as np
    import tuning as Tu
    from common import alarm_reference
    from report import analyse_group, clean_alarm_scores
    from runner import run_unit
    cfg = Tu.load_frozen(FROZEN)
    require(cfg["precision"] == ctx.bb.precision and cfg["thresholds"] == jload_like(ctx.th) and abs(cfg["floor"] - ctx.floor) < 1e-12,
            "precision, alarm thresholds or collapse floor differ from the frozen config")
    vids = videos()["test"]
    tot = sum(n_steps(v) for v in vids)
    ref = alarm_reference(videos()["train"])
    cd = clean_alarm_scores(vids, cfg, ref)
    mon.set("test", total=len(GROUPS))
    ctx.keep_frames = False
    info, speed = jload(P("groups.json"), {}), None
    for name, conds, stream in GROUPS:
        cfg = Tu.load_frozen(FROZEN)                                  # hash checked again before every group
        out, uid = os.path.join(RES, f"test_{name}.json"), f"test_{name}"
        if os.path.exists(out):
            mon.unit_done()
            continue
        cells, dn = [(c, stream) for c in conds], P("units", uid, "DONE.json")
        nb = len(set(conds) | ({"clean"} if stream != "persistent" else set()))
        if not os.path.exists(dn):
            if speed:
                est = speed * nb * tot * 1.05
            else:
                gpu = bench(ctx, cfg, len(cells)) * tot
                cpu = (np.mean(ctx.prep.unit_s) if ctx.prep.unit_s else 25.0) * nb * len(vids) / 8
                est = max(gpu, cpu) * 1.15
            pd = P("units", uid, "parts")
            left = 1 - (len(os.listdir(pd)) / len(vids) if os.path.isdir(pd) and os.path.exists(P("units", uid, "state.pt")) else 0)
            est = est * left / 3600 + 0.4                             # + analysis
            log(f"group {name}: estimated {est:.2f} h; job time used {mon.hours():.2f} h")
            if mon.hours() + est > LIMIT_H - REPORT_H:
                info[name] = f"skipped: estimated {est:.1f} h would not leave 1 h for the report ({mon.hours():.1f} h already used)"
                write_json(P("groups.json"), info)
                mon.unit_done()
                continue
        info.pop(name, None)
        ls, ad = Tu.test_lanes(cfg, len(cells))
        run_unit(ctx, uid, vids, cells, ls, additions=ad, fresh_rows=("ema", "prior", "core"), track_rows=("core",))
        speed = json.load(open(dn))["seconds"] / (nb * tot)
        mon.unit = f"analysing {name}"
        write_json(out, analyse_group(ctx.root, uid, cfg, ref, cd, ctx.dev))
        mon.unit_done()


def jload_like(o):
    return json.loads(json.dumps(o, default=float))


def main():
    os.makedirs(P("units"), exist_ok=True)
    os.makedirs(RES, exist_ok=True)
    lk = open(P("job.lock"), "w")
    try:
        fcntl.flock(lk, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        log("another job holds the lock; exiting")
        return 3
    mon = Monitor()
    if len(sys.argv) > 2 and sys.argv[1] == "--finalize":
        finalize(mon, "STOPPED", f"{sys.argv[2]}; last error: {mon.err}")
        return 3
    if len(sys.argv) > 2 and sys.argv[1] == "--note":
        mon.stage = "waiting to retry"
        mon.unit = sys.argv[2]
        mon.tick()
        return 0
    st = jload(P("final_state.json"))
    if st:
        log(f"this job already ended ({st['status']}); nothing to do")
        return 0 if st["status"] == "DONE" else 3
    mon.start()
    prep = None
    try:
        import torch

        import frames as Fr
        from runner import Ctx
        from stage0 import latency, prepare
        require(torch.cuda.is_available(), "the GPU is not usable")
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        sub = jload(P("max_sub.json"), 400)
        prep = Fr.Prep()
        log(f"start: code {code_hash()[:12]}, GPU {torch.cuda.get_device_name(0)}, sub-batch {sub}, job time {mon.hours():.2f} h")
        holder = {}

        def set_precision(p):
            old = holder.get("ctx")
            c = Ctx("cuda", p, progress=mon.progress, max_sub=sub)
            c.prep = prep
            if old is not None:
                for k in ("mu_s", "var_s", "th", "fisher", "floor"):
                    setattr(c, k, getattr(old, k))
            holder["ctx"] = c
            return c
        C = jload(os.path.join(RES, "checks.json"), {})
        if C.get("complete") and C.get("code") == code_hash():
            ctx = set_precision(C["precision"])
            prepare(ctx)
            smoke = C["checks"]["6 smoke test of tuning, freeze, test and report"]["detail"]
        else:
            mon.set("Stage 0 checks", total=6)
            ctx, smoke = stage0(set_precision("amp"), mon, set_precision)
        lp = os.path.join(RES, "latency.json")
        lat = jload(lp)
        if lat is None:
            mon.set("latency", total=1)
            lat = latency(ctx)
            write_json(lp, lat)
            mon.unit_done()
        tuning_stage(ctx, mon, smoke, lat["delays"])
        shutil.rmtree(P("stage0_units"), ignore_errors=True)
        if not any(os.path.exists(os.path.join(RES, f"test_{g[0]}.json")) for g in GROUPS):
            Fr.clear()                                                # held-out frames are no longer needed
        test_stage(ctx, mon)
        mon.set("report")
        finalize(mon, "DONE", "")
        write_json(P("final_state.json"), {"status": "DONE"})
        Fr.clear()
        log("DONE")
        return 0
    except CheckFailed as e:
        log(f"CONTROLLED STOP: {e}")
        finalize(mon, "STOPPED", str(e))
        write_json(P("final_state.json"), {"status": "STOPPED", "reason": str(e)})
        return 3
    except BaseException as e:
        log("CRASH\n" + traceback.format_exc())
        mon.err = f"{type(e).__name__}: {e}"[:500]
        mon.tick()
        if "OutOfMemory" in type(e).__name__:
            write_json(P("max_sub.json"), max(8, jload(P("max_sub.json"), 400) // 2))
            return 42
        return 1
    finally:
        if prep is not None:
            prep.close()


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    os._exit(rc)                                                      # don't wait for loader processes

_ = (POLICIES, VAL_CONDS)
