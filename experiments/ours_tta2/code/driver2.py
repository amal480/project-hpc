"""Driver (tta.md, scope of 2026-12-04): Stage 0 -> latency -> clean check -> freeze -> test groups -> report.

  driver2.py --groups g1_persistent_s5           (this job)
Later jobs pass other groups (see c2.GROUPS); Stage 0, latency, the clean check and the frozen config are reused
unchanged when they exist (all hash-checked). Exit codes: 0 done, 3 controlled stop, 42 out of GPU memory, 1 crash.
"""
import argparse
import fcntl
import os
import shutil
import sys
import threading
import time
import traceback

import numpy as np

from c2 import (GROUPS, MODELS, OUT, RES, CheckFailed, check_models, code_hash,
                jdump, jload, model_hashes, n_steps, require, sha256, videos)

LIMIT_H, REPORT_H, DISK_GB = 24.0, 1.0, 200.0
HARD_H = LIMIT_H - 0.5
FROZEN = os.path.join(RES, "frozen_config.json")
P = lambda *a: os.path.join(OUT, *a)                                    # noqa: E731


def log(s):
    print(f"{time.strftime('%F %T')} {s}", flush=True)


def disk_gb():
    t = 0
    for d, _, fs in os.walk(OUT):
        for f in fs:
            try:
                t += os.lstat(os.path.join(d, f)).st_size
            except OSError:
                pass
    return t / 1e9


class Monitor(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.s = jload(P("job_state.json"), {"seconds": 0.0, "stage_seconds": {}})
        self.stage, self.done, self.total, self.unit, self.eta, self.err = "starting", 0, 0, "", None, ""
        self.stop, self.state, self.last, self.lock = None, "RUNNING", time.monotonic(), threading.Lock()

    def hours(self):
        return self.s["seconds"] / 3600

    def tick(self):
        with self.lock:
            now = time.monotonic()
            dt, self.last = now - self.last, now
            self.s["seconds"] += dt
            self.s["stage_seconds"][self.stage] = self.s["stage_seconds"].get(self.stage, 0) + dt
            jdump(P("job_state.json"), self.s)
            dg = disk_gb()
            if self.hours() > HARD_H:
                self.stop = self.stop or f"time limit ({self.hours():.2f} h of {LIMIT_H} h used)"
            if dg > DISK_GB:
                self.stop = self.stop or f"disk limit ({dg:.0f} GB of {DISK_GB:.0f} GB)"
            txt = (f"# Status: {self.state}\n\n- Updated: {time.strftime('%F %T')} (container clock, 5.5 h behind the server)\n"
                   f"- Stage: {self.stage}\n- Finished / total units in this stage: {self.done} / {self.total}\n- Now: {self.unit}\n"
                   f"- Job time used: {self.hours():.2f} h of {LIMIT_H:.0f} h\n"
                   f"- Estimated time left in this stage: {'not measured yet' if self.eta is None else f'{self.eta:.2f} h'}\n"
                   f"- Disk used by out/: {dg:.1f} GB (limit {DISK_GB:.0f})\n- Last error: {self.err or 'none'}\n"
                   "- Log: `experiments/ours_tta2/out/run.log`\n")
            open(os.path.join(RES, "STATUS.md.tmp"), "w").write(txt)
            os.replace(os.path.join(RES, "STATUS.md.tmp"), os.path.join(RES, "STATUS.md"))

    def run(self):
        while True:
            try:
                self.tick()
            except Exception as e:
                print("monitor:", e, flush=True)
            time.sleep(60)

    def set(self, stage, total=0, eta=None):
        self.tick()
        self.stage, self.done, self.total, self.unit, self.eta = stage, 0, total, "", eta
        log(f"### stage: {stage}")
        self.tick()

    def unit_done(self, what=""):
        self.done += 1
        log(f"{self.stage}: {self.done}/{self.total} {what}")
        self.tick()

    def progress(self, uid, frac, sec):
        self.unit = f"{uid}: {100 * frac:.0f}% ({sec / 60:.1f} min)"
        if self.stop:
            raise CheckFailed(self.stop)


def workers():
    load = os.getloadavg()[0]
    return (16 if load < 220 else 12 if load < 240 else 8), load


def live_references(mon, prep, ctxs):
    """Alarm reference and thresholds computed LIVE in TF32 from each model's clean training videos (tta.md answer of
    2026-12-04); saved fp16 stats_last are never used for the alarm. Stored in out/alarm_reference_live.npz."""
    import stage02 as S
    p = P("alarm_reference_live.npz")
    V = videos()
    train = {m: (V["validation"] if m == "source" else V["folds"][m]["trained_on"]) for m in MODELS}
    if os.path.exists(p):
        z = np.load(p, allow_pickle=False)
        if str(z["code"]) == code_hash():
            for m in MODELS:
                ctxs[m].mu_s, ctxs[m].var_s = z[f"{m}_mu"], z[f"{m}_var"]
                ctxs[m].th = {"95": float(z[f"{m}_th95"]), "99": float(z[f"{m}_th99"])}
            return
    mon.set("alarm reference (live TF32, clean training videos)", total=len(MODELS))
    prep.plan([("clean", v) for v in V["validation"]])
    cache = {}

    def frames_of(v):
        if v not in cache:
            cache.clear()
            cache[v] = prep.get(["clean"], v)["clean"]
        return cache[v]
    arr, info = {"code": np.array(code_hash())}, {}
    order = sorted(V["validation"])
    for m in MODELS:
        tr = [v for v in order if v in set(train[m])]
        mu, var, th, n = S.live_alarm_reference(ctxs[m], frames_of, tr)
        ctxs[m].mu_s, ctxs[m].var_s, ctxs[m].th = mu, var, th
        arr.update({f"{m}_mu": mu, f"{m}_var": var, f"{m}_th95": th["95"], f"{m}_th99": th["99"]})
        info[m] = {"videos": len(tr), "steps": n, "mild_thresholds": th}
        mon.unit_done(f"{m}: thresholds {th}")
    np.savez(p + ".tmp.npz", **arr)
    os.replace(p + ".tmp.npz", p)
    jdump(os.path.join(RES, "alarm_reference_live.json"), info)
    for v in V["validation"]:
        prep.done(["clean"], v, delete=False)                 # kept on disk for the clean check, which deletes them


def make_ctx(name, mon, prep, root, loaded=None):
    from runner2 import Ctx
    c = Ctx(name, MODELS[name], root=root, progress=mon.progress, loaded=loaded)
    c.prep = prep
    c.lane_cap = jload(P("lane_cap.json"), c.lane_cap)
    return c


def stage0(mon, prep, ctxs):
    import stage02 as S
    import tests2
    path = os.path.join(RES, "checks.json")
    C = jload(path, {})
    if C.get("complete") and C.get("code") == code_hash():
        return C
    C = {"code": code_hash(), "checks": {}}
    ch = C["checks"]
    mon.set("Stage 0 checks", total=6)

    def run(name, fn):
        mon.unit = name
        log(f"check: {name}")
        try:
            d = fn()
        except CheckFailed as e:
            ch[name] = {"pass": False, "detail": str(e)}
            jdump(path, C)
            raise
        ok = d.get("pass", True) if isinstance(d, dict) else True
        ch[name] = dict(d if isinstance(d, dict) else {"detail": d}, **{"pass": bool(ok)})
        jdump(path, C)
        require(ok, f"check '{name}' failed: {str(d)[:300]}")
        mon.unit_done(f"passed: {name}")
    src = ctxs["source"]
    run("1 hashes, fold membership, step counts", S.check_files)
    run("2 NoAdapt from saved features reproduces noadapt_source.json", lambda: S.check_saved_noadapt(src))
    run("3 live frames vs saved features (fp16 and TF32)", lambda: S.check_live(ctxs, prep))
    live_references(mon, prep, ctxs)

    def unit_tests():
        r = tests2.run_tests("cuda")
        src.bb.apply_flags()
        bad = [k for k, v in r.items() if not v["pass"]]
        return {"pass": not bad, "failed": bad, "n": len(r), "tests": r}
    run("4 unit tests (on the GPU)", unit_tests)
    run("5 batched vs batch-1 (TF32, all row types)", lambda: S.check_batched(src, P("stage0_units")))
    run("6 smoke test", lambda: smoke(mon, ctxs))
    pj = ch["6 smoke test"]["projection"]
    left = pj["total_h"] + mon.hours()
    if left > LIMIT_H - REPORT_H:
        mon.eta = left
        raise CheckFailed(f"projected total {pj['total_h']:.1f} h (+ {mon.hours():.1f} h used) does not fit in "
                          f"{LIMIT_H - REPORT_H:.0f} h; group 1 would not finish, stopped before the test")
    shutil.rmtree(P("stage0_units"), ignore_errors=True)
    C["complete"] = True
    jdump(path, C)
    return C


def smoke(mon, ctxs):
    """Clean check and one test unit on 2 videos each, in out/smoke, with a dummy frozen config that the test code
    refuses. Only times and memory are kept; nothing is chosen from the smoke scores."""
    import torch
    from runner2 import Unit, row_defs, run_unit
    from report2 import analyse_group
    sm = P("smoke")
    shutil.rmtree(sm, ignore_errors=True)
    V = videos()
    torch.cuda.reset_peak_memory_stats()
    f0 = ctxs["fold0"]
    f0.root, f0.enforce_noadapt = sm, False
    t0 = time.time()
    vv = V["folds"]["fold0"]["unseen"][:2]
    run_unit(f0, "smoke_clean_fold0", vv, ("clean", "persistent"), row_defs([0.5, 1.0], {"all": 1, "l34": 1}, False))
    tc = time.time() - t0
    lane_steps_c = sum(n_steps(v) for v in vv) * 4
    src = ctxs["source"]
    src.root, src.enforce_noadapt = sm, False
    tv = sorted(V["test"], key=n_steps)[:2]
    t0 = time.time()
    rows = row_defs([0.5, 1.0], {"all": 1, "l34": 1}, True)
    d1 = run_unit(src, "smoke_test", tv, ("gaussian_noise_s5", "persistent"), rows)
    d2 = run_unit(src, "smoke_test_clean", tv, ("clean", "persistent"), rows)
    tt = time.time() - t0
    lane_steps_t = 2 * sum(n_steps(v) for v in tv) * (len(rows) + 1)
    fake = os.path.join(sm, "frozen_config.json")
    jdump(fake, {"kind": "smoke"})
    open(fake + ".sha256", "w").write(sha256(fake) + "\n")
    try:
        load_frozen(fake)
        raise RuntimeError("the smoke config unlocked the test")
    except CheckFailed:
        pass
    GROUPS["_smoke"] = ("persistent", ["clean", "gaussian_noise_s5"])
    an = analyse_group("_smoke", {"clean": d2, "gaussian_noise_s5": d1}, "cuda")
    del GROUPS["_smoke"]
    _ = Unit(d1)
    rate = (lane_steps_c + lane_steps_t) / (tc + tt)
    for c in (f0, src):
        c.root, c.enforce_noadapt = P("units"), True
    clean_steps = sum(n_steps(v) for v in V["validation"])
    test_lane_steps = 13 * 183643 * (len(rows) + 1)
    proj = {"lane_steps_per_s": rate, "clean_check_h": clean_steps * 4 / rate / 3600,
            "group1_h": test_lane_steps / rate / 3600, "overhead_h": 1.0}
    proj["total_h"] = sum(v for k, v in proj.items() if k.endswith("_h")) * 1.1
    return {"pass": True, "seconds": tc + tt, "peak_gpu_gib": torch.cuda.max_memory_allocated() / 2**30,
            "disk_gb": disk_gb(), "projection": proj, "smoke_report_rows": len(an["rows"]["clean"])}


def clean_check(mon, ctxs, delays):
    from runner2 import Unit, row_defs, run_unit
    from c2 import score
    from report2 import alarm_stats
    path = os.path.join(RES, "clean_check.json")
    cc = jload(path)
    if cc and cc.get("code") == code_hash():
        return cc
    fm = videos()["folds"]
    mon.set("clean check (4 fold models, 50 unseen clean videos each)", total=4)
    res = {"code": code_hash(), "per_fold": {}, "units": {}}

    def run_beta(beta, tag):
        out = {}
        for k in range(4):
            c = ctxs[f"fold{k}"]
            rows = row_defs(beta, delays, False)
            rows = {n: rows[n] for n in ("ema", "prior", "ours")}
            d = run_unit(c, f"clean_fold{k}{tag}", fm[f"fold{k}"]["unseen"], ("clean", "persistent"), rows)
            u = Unit(d)
            out[f"fold{k}"] = {n: score(u.probs(n), u.vids) for n in ["noadapt", "ema", "prior", "ours"]}
            for n in out[f"fold{k}"]:
                out[f"fold{k}"][n].pop("class_ap", None)
            a = alarm_stats(u, "99")
            out[f"fold{k}"]["ours"].update(alarm_on_pct=a["on_pct"], alarm_starts_per_hour=a["starts_per_hour"])
            res["units"][f"fold{k}{tag}"] = d
            mon.unit_done(f"fold{k} beta {beta}: NoAdapt {out[f'fold{k}']['noadapt']['mAP']:.2f}, Ours {out[f'fold{k}']['ours']['mAP']:.2f}")
        return out
    first = run_beta([0.5, 1.0], "")
    loss = np.mean([first[f]["noadapt"]["mAP"] - first[f]["ours"]["mAP"] for f in first])
    res["first"] = {"beta": [0.5, 1.0], "mean_loss_vs_noadapt": float(loss), "per_fold": first}
    if loss > 0.5:
        mon.total += 4
        second = run_beta([0.25, 0.5], "_beta0.25")
        loss2 = np.mean([second[f]["noadapt"]["mAP"] - second[f]["ours"]["mAP"] for f in second])
        res["second"] = {"beta": [0.25, 0.5], "mean_loss_vs_noadapt": float(loss2), "per_fold": second}
        res["frozen_beta"], res["per_fold"] = [0.25, 0.5], second
        res["decision"] = (f"(0.5, 1.0) lost {loss:.2f} mAP > 0.5, switched to (0.25, 0.5): lost {loss2:.2f}"
                           + (" -> clean guard failed, (0.25, 0.5) kept" if loss2 > 0.5 else " -> kept"))
    else:
        res["frozen_beta"], res["per_fold"] = [0.5, 1.0], first
        res["decision"] = f"(0.5, 1.0) kept: mean loss against NoAdapt {loss:.2f} mAP (limit 0.5)"
    pf = res["per_fold"]
    res["mean_mAP"] = {n: float(np.mean([pf[f][n]["mAP"] for f in pf])) for n in ["noadapt", "ema", "prior", "ours"]}
    res["ours_alarm_on_pct_mean"] = float(np.mean([pf[f]["ours"]["alarm_on_pct"] for f in pf]))
    res["ours_alarm_starts_per_hour_mean"] = float(np.mean([pf[f]["ours"]["alarm_starts_per_hour"] for f in pf]))
    jdump(path, res)
    return res


def freeze(cc, delays, ctxs):
    from runner2 import row_defs
    cfg = {"kind": "real", "precision": "strict float32 (cudnn.allow_tf32 = False, matmul.allow_tf32 = False, no autocast)", "code": code_hash(),
           "models": model_hashes(), "delays": delays,
           "thresholds": {m: ctxs[m].th for m in MODELS},
           "source_alarm_reference": {"mu_s": ctxs["source"].mu_s.tolist(), "var_s": ctxs["source"].var_s.tolist()},
           "settings": {"policy": "episodic (every video its own stream)", "frozen_beta": cc["frozen_beta"],
                        "rows": row_defs(cc["frozen_beta"], delays, True)},
           "clean_check": {k: cc[k] for k in ("decision", "mean_mAP", "ours_alarm_on_pct_mean", "ours_alarm_starts_per_hour_mean")}}
    jdump(FROZEN, cfg)
    open(FROZEN + ".sha256", "w").write(sha256(FROZEN) + "\n")
    return cfg


def load_frozen(path=FROZEN):
    import json
    require(os.path.exists(path) and os.path.exists(path + ".sha256"), "frozen_config.json or its SHA-256 file is missing")
    require(sha256(path) == open(path + ".sha256").read().strip(), "frozen_config.json does not match its SHA-256")
    cfg = json.load(open(path))
    require(cfg.get("kind") == "real", "not a real frozen config")
    require(cfg["code"] == code_hash(), "the code changed after the settings were frozen")
    require(cfg["models"] == model_hashes(), "a model file changed after freezing")
    return cfg


def test_groups(mon, ctxs, groups, smoke_proj):
    from report2 import analyse_group
    out = {}
    for g in groups:
        stream, conds = GROUPS[g]
        path = os.path.join(RES, f"test_{g}.json")
        if os.path.exists(path):
            out[g] = jload(path)
            continue
        cfg = load_frozen()
        check_models()
        src = ctxs["source"]
        require(src.th == cfg["thresholds"]["source"], "source thresholds differ from the frozen config")
        from runner2 import row_defs
        rows = row_defs(cfg["settings"]["frozen_beta"], cfg["delays"], True)
        require(rows == cfg["settings"]["rows"], "rows differ from the frozen config")
        done_units = [c for c in conds if os.path.exists(P("units", f"{g}__{c}", "DONE.json"))]
        est = smoke_proj["group1_h"] * len(conds) / 13 * (1 - len(done_units) / len(conds)) * (2 if stream != "persistent" else 1) * 1.1
        log(f"group {g}: estimated {est:.1f} h (job time used {mon.hours():.2f} h)")
        if mon.hours() + est > LIMIT_H - REPORT_H:
            # tta.md answer of 2026-12-04: stop before the test rather than skip conditions
            raise CheckFailed(f"group {g} would not fit: estimated {est:.1f} h + {mon.hours():.1f} h used > "
                              f"{LIMIT_H - REPORT_H:.0f} h (24 h minus 1 h for the report); stopped before the test")
        mon.set(f"test {g}", total=len(conds), eta=est)
        units = {}
        for c in conds:
            check_models()
            units[c] = __import__("runner2").run_unit(src, f"{g}__{c}", videos()["test"], (c, stream), rows)
            mon.unit_done(f"{g} {c}")
        mon.unit = f"analysing {g}"
        out[g] = analyse_group(g, units, "cuda")
        jdump(path, out[g])
    return out


def report(mon, status, reason, groups):
    from report2 import build
    G = {g: jload(os.path.join(RES, f"test_{g}.json")) for g in groups}
    ck = jload(os.path.join(RES, "checks.json"), {})
    build({"status": status, "reason": reason, "cfg": jload(FROZEN), "checks": ck.get("checks"),
           "latency": jload(os.path.join(RES, "latency.json")), "clean_check": jload(os.path.join(RES, "clean_check.json")),
           "groups": G, "hours": mon.hours(), "disk_gb": disk_gb(), "code": code_hash(),
           "frozen_sha": sha256(FROZEN) if os.path.exists(FROZEN) else None, "model_hashes": model_hashes()})
    mon.state, mon.stage = status, ("finished" if status == "DONE" else f"stopped ({mon.stage})")
    mon.err = reason or mon.err
    mon.tick()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", default="g1_persistent_s5")
    a = ap.parse_args()
    groups = [g for g in a.groups.split(",") if g]
    require(all(g in GROUPS for g in groups), f"unknown group in {groups}")
    os.makedirs(P("units"), exist_ok=True)
    os.makedirs(RES, exist_ok=True)
    lk = open(P("job.lock"), "w")
    try:
        fcntl.flock(lk, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        log("another job holds the lock")
        return 3
    mon = Monitor()
    mon.start()
    prep = None
    try:
        import torch

        import frames as Fr
        from runner2 import load_model
        require(torch.cuda.is_available(), "the GPU is not usable")
        torch.backends.cudnn.benchmark = False
        w, load = workers()
        prep = Fr.Prep(workers=w, max_gb=60)
        log(f"### start: GPU {torch.cuda.get_device_name(0)} (device {os.environ.get('O2_GPU')}: {os.environ.get('O2_GPU_REASON')}); "
            f"{w} workers (load {load:.0f}); groups {groups}; code {code_hash()[:12]}")
        check_models()
        ctxs = {}
        V = videos()
        for m in MODELS:
            ctxs[m] = make_ctx(m, mon, prep, P("units"), load_model(MODELS[m], "cuda", "fp32_strict"))
        C = stage0(mon, prep, ctxs)
        live_references(mon, prep, ctxs)                      # no-op when stored by Stage 0 with the same code
        proj = C["checks"]["6 smoke test"]["projection"]
        lat = jload(os.path.join(RES, "latency.json"))
        if lat is None:
            mon.set("latency", total=1)
            import stage02 as S
            v = sorted(V["test"], key=n_steps)[-1]
            fr = np.array(prep.get(["gaussian_noise_s5"], v)["gaussian_noise_s5"][:1100])
            prep.done(["gaussian_noise_s5"], v)
            lat = S.latency(ctxs["source"], fr)
            jdump(os.path.join(RES, "latency.json"), lat)
            mon.unit_done(f"delays {lat['delays']}")
        cc = clean_check(mon, ctxs, lat["delays"])
        if not os.path.exists(FROZEN):
            freeze(cc, lat["delays"], ctxs)
            log("### frozen: " + sha256(FROZEN))
        test_groups(mon, ctxs, groups, proj)
        mon.set("report")
        report(mon, "DONE", "", groups)
        log("### DONE")
        return 0
    except CheckFailed as e:
        log(f"### CONTROLLED STOP: {e}")
        report(mon, "STOPPED", str(e), groups)
        return 3
    except BaseException as e:
        log("### CRASH\n" + traceback.format_exc())
        mon.err = f"{type(e).__name__}: {e}"[:400]
        mon.tick()
        if "OutOfMemory" in type(e).__name__ or "out of memory" in str(e).lower():
            from c2 import LANE_CAP
            jdump(P("lane_cap.json"), max(10, jload(P("lane_cap.json"), LANE_CAP) // 2))
            return 42
        return 1
    finally:
        if prep is not None:
            prep.close()


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    os._exit(rc)
