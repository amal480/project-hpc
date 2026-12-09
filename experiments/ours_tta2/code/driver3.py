"""Driver for the relaunch of 2026-12-04: Stage 0 (incl. check 7) -> latency -> clean check -> freeze -> group 1 -> report,
on several GPUs. Same settings, thresholds, precision (strict float32) and rules as driver2, except:
  - packed runner (runner3): a lane is refilled as soon as its video ends;
  - interleaved condition order (c2.G1_ORDER);
  - new row "BN-prior N=16 (Schneider et al.)" in the clean check and group 1;
  - no time limit (the 24 h stop is removed); every other stop rule stays (failed check, per-condition NoAdapt guard,
    disk limit, model hash, frozen-config hash);
  - several workers, one per idle GPU (host supervisor3.py). Units are claimed with exclusive lock files, so each
    condition runs exactly once; every worker checks the same frozen config and code hash before each unit.

  driver3.py --role leader|worker --groups g1_persistent_s5
Leader: Stage 0 + latency on the reference GPU, then works like any worker. Worker: waits for Stage 0, runs the
per-GPU check (7d) against the leader's reference outputs, then claims units. Exit: 0 finished / moved off this GPU,
3 controlled stop (the STOP file is written, every worker stops), 42 out of GPU memory, 1 crash.
"""
import argparse
import fcntl
import json
import os
import shutil
import socket
import sys
import time
import traceback

import numpy as np

from c2 import (GROUPS, MODELS, OUT, RES, CheckFailed, check_models, code_hash, jdump, jload, model_hashes, n_steps,
                require, sha256, videos)

V3 = os.path.join(OUT, "v3")
P = lambda *a: os.path.join(V3, *a)                                     # noqa: E731
FROZEN = os.path.join(RES, "frozen_config.json")
DISK_GB, MIN_FREE_GB = 200.0, 6.0
GPU = os.environ.get("O2_GPU", "?")
NAME = os.environ.get("O2_NAME", f"local_{os.getpid()}")
PREV = os.path.join(RES, "stopped_run_2026-12-04")


def log(s):
    print(f"{time.strftime('%F %T')} [{NAME} gpu {GPU}] {s}", flush=True)


def disk_gb():
    t = 0
    for d, _, fs in os.walk(OUT):
        for f in fs:
            try:
                t += os.lstat(os.path.join(d, f)).st_size
            except OSError:
                pass
    return t / 1e9


def stop_reason():
    p = P("STOP")
    return open(p).read().strip() if os.path.exists(p) else None


def write_stop(reason):
    with open(P("STOP"), "a") as fh:
        fh.write(f"{time.strftime('%F %T')} {NAME} (GPU {GPU}): {reason}\n")


class Mon:
    """Status for the supervisor (out/v3/status/<name>.json); stops the unit when the STOP file appears or the disk
    limit is reached."""

    def __init__(self):
        self.stage, self.done, self.total, self.unit, self.eta, self.err = "starting", 0, 0, "", None, ""
        self.last, self.last_disk, self.dg = 0.0, 0.0, 0.0

    def tick(self, force=False):
        now = time.time()
        if not force and now - self.last < 30:
            return
        self.last = now
        if now - self.last_disk > 300:
            self.dg, self.last_disk = disk_gb(), now
        jdump(P("status", NAME + ".json"), {"gpu": GPU, "stage": self.stage, "unit": self.unit, "done": self.done,
                                            "total": self.total, "updated": time.strftime("%F %T"), "err": self.err,
                                            "disk_gb": self.dg})

    def set(self, stage, total=0, eta=None):
        self.stage, self.done, self.total, self.unit, self.eta = stage, 0, total, "", eta
        log(f"### stage: {stage}")
        self.tick(True)

    def unit_done(self, what=""):
        self.done += 1
        log(f"{self.stage}: {self.done}/{self.total} {what}")
        self.tick(True)

    def progress(self, uid, frac, sec):
        self.unit = f"{uid}: {100 * frac:.0f}% ({sec / 60:.1f} min)"
        self.tick()
        r = stop_reason()
        if r:
            raise CheckFailed("stopped by another worker: " + r.splitlines()[0])
        if self.dg > DISK_GB:
            raise CheckFailed(f"disk limit ({self.dg:.0f} GB of {DISK_GB:.0f} GB)")


class Lock:
    def __init__(self, name):
        self.p = P(name)

    def __enter__(self):
        self.fh = open(self.p, "w")
        fcntl.flock(self.fh, fcntl.LOCK_EX)
        return self

    def __exit__(self, *a):
        fcntl.flock(self.fh, fcntl.LOCK_UN)
        self.fh.close()


# ------------------------------------------------------------------ shared stages (leader)
def live_references(mon, prep, ctxs, compute):
    """Alarm reference and thresholds, LIVE in strict float32 from each model's clean training videos (unchanged
    rule); stored in out/v3/alarm_reference_live.npz with the code hash. Workers only load them."""
    import stage02 as S
    p = P("alarm_reference_live.npz")
    if os.path.exists(p):
        z = np.load(p, allow_pickle=False)
        if str(z["code"]) == code_hash():
            for m in MODELS:
                ctxs[m].mu_s, ctxs[m].var_s = z[f"{m}_mu"], z[f"{m}_var"]
                ctxs[m].th = {"95": float(z[f"{m}_th95"]), "99": float(z[f"{m}_th99"])}
            return True
    if not compute:
        return False
    V = videos()
    train = {m: (V["validation"] if m == "source" else V["folds"][m]["trained_on"]) for m in MODELS}
    mon.set("alarm reference (live strict float32, clean training videos)", total=len(MODELS))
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
    jdump(os.path.join(RES, "alarm_reference_live.json"), dict(info, code=code_hash()))
    for v in V["validation"]:
        prep.done(["clean"], v, delete=True)
    return True


def stage0(mon, prep, ctxs):
    import stage02 as S
    import tests2
    path = os.path.join(RES, "checks.json")
    C = jload(path, {})
    if C.get("complete") and C.get("code") == code_hash():
        return C
    C = {"code": code_hash(), "checks": {}, "gpu": {"index": GPU, "container": NAME}}
    ch = C["checks"]
    mon.set("Stage 0 checks", total=7)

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
        require(ok, f"check '{name}' failed: {str(d)[:400]}")
        mon.unit_done(f"passed: {name}")
    src = ctxs["source"]
    run("1 hashes, fold membership, step counts", S.check_files)
    run("2 NoAdapt from saved features reproduces noadapt_source.json", lambda: S.check_saved_noadapt(src))
    run("3 live frames vs saved features (fp16 rule 1, strict float32 rule 2)", lambda: S.check_live(ctxs, prep))
    live_references(mon, prep, ctxs, True)

    def unit_tests():
        r = tests2.run_tests("cuda")
        src.bb.apply_flags()
        bad = [k for k, v in r.items() if not v["pass"]]
        return {"pass": not bad, "failed": bad, "n": len(r), "tests": r}
    run("4 unit tests (on the GPU)", unit_tests)
    run("5 batched vs batch-1 (strict float32, all row types, packed runner)", lambda: S.check_batched(src, P("stage0_units")))
    run("6 smoke test (test-path code; no time projection, there is no time limit)", lambda: smoke(ctxs))
    run("7 changes do not change results (packed vs unpacked, order / lane assignment, new row)",
        lambda: S.check_equivalence(src, P("stage0_units", "check7"), P("check7_reference.npz")))
    shutil.rmtree(P("stage0_units"), ignore_errors=True)
    C["complete"] = True
    jdump(path, C)
    gpu_check_record({"role": "reference GPU: check 7 (a-c) ran here and saved the reference outputs", "pass": True,
                      "max_prob_diff": 0.0, "gpu": {"index": GPU}})
    return C


def smoke(ctxs):
    """Test-path code on 2 videos: two units, the group analysis, and the refusal of a non-real frozen config.
    Nothing is chosen from these numbers."""
    from report2 import analyse_group
    from runner2 import row_defs
    from runner3 import run_unit
    sm = P("stage0_units", "smoke")
    src = ctxs["source"]
    r0, src.root, src.enforce_noadapt = src.root, sm, False
    try:
        tv = sorted(videos()["test"], key=n_steps)[:2]
        rows = row_defs([0.5, 1.0], {"all": 1, "l34": 1}, True)
        d1 = run_unit(src, "smoke_test", tv, ("gaussian_noise_s5", "persistent"), rows)
        d2 = run_unit(src, "smoke_test_clean", tv, ("clean", "persistent"), rows)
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
        import torch
        return {"pass": True, "peak_gpu_gib": torch.cuda.max_memory_allocated() / 2**30, "report_rows": len(an["rows"]["clean"])}
    finally:
        src.root, src.enforce_noadapt = r0, True


def gpu_check_record(d):
    with Lock("gpu_checks.lock"):
        p = os.path.join(RES, "gpu_checks.json")
        G = jload(p, {})
        if G.get("code") != code_hash():
            G = {"code": code_hash(), "gpus": {}}
        G["gpus"][f"GPU {GPU} ({NAME})"] = dict(d, time=time.strftime("%F %T"))
        jdump(p, G)


def latency(mon, prep, ctxs):
    p = os.path.join(RES, "latency.json")
    lat = jload(p)
    if lat and lat.get("code") == code_hash():
        return lat
    import stage02 as S
    mon.set("latency", total=1)
    v = sorted(videos()["test"], key=n_steps)[-1]
    fr = np.array(prep.get(["gaussian_noise_s5"], v)["gaussian_noise_s5"][:1100])
    prep.done(["gaussian_noise_s5"], v)
    lat = dict(S.latency(ctxs["source"], fr), code=code_hash(), gpu=GPU)
    jdump(p, lat)
    mon.unit_done(f"delays {lat['delays']}")
    return lat


# ------------------------------------------------------------------ units
def clean_rows(beta, delays):
    from runner2 import row_defs
    rows = row_defs(beta, delays, False)
    return {n: rows[n] for n in ("ema", "prior", "bnprior16", "ours")}


def clean_spec(beta, tag, delays):
    fm = videos()["folds"]
    return [(f"clean_fold{k}{tag}", f"fold{k}", fm[f"fold{k}"]["unseen"], ("clean", "persistent"), clean_rows(beta, delays))
            for k in range(4)]


def is_done(uid):
    return os.path.exists(P("units", uid, "DONE.json"))


def claim(uid):
    try:
        fd = os.open(P("claims", uid + ".json"), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    with os.fdopen(fd, "w") as fh:
        json.dump({"uid": uid, "container": NAME, "gpu": GPU, "host": socket.gethostname(), "started": time.strftime("%F %T")}, fh)
    return True


def clean_scores(spec):
    from c2 import score
    from report2 import alarm_stats
    from runner2 import Unit
    out = {}
    for uid, m, _, _, _ in spec:
        u = Unit(P("units", uid))
        out[m] = {n: score(u.probs(n), u.vids) for n in ["noadapt", "ema", "prior", "bnprior16", "ours"]}
        for n in out[m]:
            out[m][n].pop("class_ap", None)
        a = alarm_stats(u, "99")
        out[m]["ours"].update(alarm_on_pct=a["on_pct"], alarm_starts_per_hour=a["starts_per_hour"])
    return out


def loss_of(sc):
    return float(np.mean([sc[f]["noadapt"]["mAP"] - sc[f]["ours"]["mAP"] for f in sc]))


def finalize_clean(delays):
    """Same rule as the stopped run: Ours may lose at most 0.5 mAP against NoAdapt (mean of 4 folds) with (0.5, 1.0);
    otherwise (0.25, 0.5) is run and kept."""
    path = os.path.join(RES, "clean_check.json")
    first_spec = clean_spec([0.5, 1.0], "", delays)
    first = clean_scores(first_spec)
    loss = loss_of(first)
    res = {"code": code_hash(), "units": {s[0]: P("units", s[0]) for s in first_spec},
           "first": {"beta": [0.5, 1.0], "mean_loss_vs_noadapt": loss, "per_fold": first}}
    if loss > 0.5:
        sec_spec = clean_spec([0.25, 0.5], "_beta0.25", delays)
        second = clean_scores(sec_spec)
        loss2 = loss_of(second)
        res["units"].update({s[0]: P("units", s[0]) for s in sec_spec})
        res["second"] = {"beta": [0.25, 0.5], "mean_loss_vs_noadapt": loss2, "per_fold": second}
        res["frozen_beta"], res["per_fold"] = [0.25, 0.5], second
        res["decision"] = (f"(0.5, 1.0) lost {loss:.2f} mAP > 0.5, switched to (0.25, 0.5): lost {loss2:.2f}"
                           + (" -> clean guard failed, (0.25, 0.5) kept" if loss2 > 0.5 else " -> kept"))
    else:
        res["frozen_beta"], res["per_fold"] = [0.5, 1.0], first
        res["decision"] = f"(0.5, 1.0) kept: mean loss against NoAdapt {loss:.2f} mAP (limit 0.5)"
    pf = res["per_fold"]
    res["mean_mAP"] = {n: float(np.mean([pf[f][n]["mAP"] for f in pf])) for n in ["noadapt", "ema", "prior", "bnprior16", "ours"]}
    res["ours_alarm_on_pct_mean"] = float(np.mean([pf[f]["ours"]["alarm_on_pct"] for f in pf]))
    res["ours_alarm_starts_per_hour_mean"] = float(np.mean([pf[f]["ours"]["alarm_starts_per_hour"] for f in pf]))
    prev = jload(os.path.join(PREV, "clean_check.json"))
    if prev:
        res["previous_run_for_comparison_only"] = {k: prev.get(k) for k in ("decision", "mean_mAP", "ours_alarm_on_pct_mean",
                                                                             "ours_alarm_starts_per_hour_mean", "frozen_beta")}
    jdump(path, res)
    log(f"### clean check: {res['decision']}; mean mAP {res['mean_mAP']}; alarm on {res['ours_alarm_on_pct_mean']:.2f}% "
        f"{res['ours_alarm_starts_per_hour_mean']:.1f}/h")
    return res


def freeze(cc, delays, ctxs):
    from runner2 import row_defs
    cfg = {"kind": "real", "precision": "strict float32 (cudnn.allow_tf32 = False, matmul.allow_tf32 = False, no autocast)",
           "code": code_hash(), "models": model_hashes(), "delays": delays, "runner": "packed (runner3: lanes refilled at video end)",
           "thresholds": {m: ctxs[m].th for m in MODELS},
           "source_alarm_reference": {"mu_s": ctxs["source"].mu_s.tolist(), "var_s": ctxs["source"].var_s.tolist()},
           "settings": {"policy": "episodic (every video its own stream)", "frozen_beta": cc["frozen_beta"],
                        "rows": row_defs(cc["frozen_beta"], delays, True)},
           "group_order": {g: GROUPS[g][1] for g in GROUPS},
           "clean_check": {k: cc[k] for k in ("decision", "mean_mAP", "ours_alarm_on_pct_mean", "ours_alarm_starts_per_hour_mean")}}
    jdump(FROZEN, cfg)
    open(FROZEN + ".sha256", "w").write(sha256(FROZEN) + "\n")
    log("### frozen: " + sha256(FROZEN))
    return cfg


def load_frozen(path=FROZEN):
    require(os.path.exists(path) and os.path.exists(path + ".sha256"), "frozen_config.json or its SHA-256 file is missing")
    require(sha256(path) == open(path + ".sha256").read().strip(), "frozen_config.json does not match its SHA-256")
    cfg = json.load(open(path))
    require(cfg.get("kind") == "real", "not a real frozen config")
    require(cfg["code"] == code_hash(), "the code changed after the settings were frozen")
    require(cfg["models"] == model_hashes(), "a model file changed after freezing")
    return cfg


def test_spec(groups, cfg):
    from runner2 import row_defs
    rows = row_defs(cfg["settings"]["frozen_beta"], cfg["delays"], True)
    require(rows == cfg["settings"]["rows"], "rows differ from the frozen config")
    return [(f"{g}__{c}", "source", videos()["test"], (c, GROUPS[g][0]), rows) for g in groups for c in GROUPS[g][1]]


def report(groups, status, reason):
    from report2 import analyse_group, build
    G = {}
    for g in groups:
        p = os.path.join(RES, f"test_{g}.json")
        if not os.path.exists(p) and all(is_done(f"{g}__{c}") for c in GROUPS[g][1]):
            jdump(p, analyse_group(g, {c: P("units", f"{g}__{c}") for c in GROUPS[g][1]}, "cuda"))
        G[g] = jload(p)
    gpus = {}
    for u in sorted(os.listdir(P("units"))):
        d = jload(P("units", u, "DONE.json"))
        if d:
            gpus[u] = d.get("gpu")
    t0 = jload(P("started.json"), {}).get("t", time.time())
    cc = jload(os.path.join(RES, "clean_check.json"))
    build({"status": status, "reason": reason, "cfg": jload(FROZEN), "checks": jload(os.path.join(RES, "checks.json"), {}).get("checks"),
           "gpu_checks": jload(os.path.join(RES, "gpu_checks.json")), "latency": jload(os.path.join(RES, "latency.json")),
           "clean_check": cc, "clean_check_previous": (cc or {}).get("previous_run_for_comparison_only"),
           "groups": G, "hours": (time.time() - t0) / 3600, "disk_gb": disk_gb(), "code": code_hash(), "gpus": gpus,
           "frozen_sha": sha256(FROZEN) if os.path.exists(FROZEN) else None, "model_hashes": model_hashes()})


# ------------------------------------------------------------------ worker loop
def healthy():
    """False when the supervisor flagged this GPU (another user's process on it, or memory tight) or free memory is
    below MIN_FREE_GB. Checked before every claim; a running unit is always finished."""
    import torch
    f = jload(P("flags", f"gpu{GPU}.json"), {"ok": True})
    if not f.get("ok", True):
        return False, f.get("reason", "flagged by the supervisor")
    free = torch.cuda.mem_get_info()[0] / 2**30
    if free < MIN_FREE_GB:
        return False, f"free GPU memory {free:.1f} GiB < {MIN_FREE_GB}"
    return True, ""


def work(mon, ctxs, groups, delays):
    from runner3 import run_unit
    import torch
    while True:
        r = stop_reason()
        if r:
            raise CheckFailed("stopped by another worker: " + r.splitlines()[0])
        spec, wait = None, False
        first = clean_spec([0.5, 1.0], "", delays)
        cc = jload(os.path.join(RES, "clean_check.json"))
        if not (cc and cc.get("code") == code_hash()):
            todo = [s for s in first if not is_done(s[0])]
            if not todo:
                todo = [] if loss_of(clean_scores(first)) <= 0.5 else [s for s in clean_spec([0.25, 0.5], "_beta0.25", delays) if not is_done(s[0])]
            if todo:
                spec, stage = todo, "clean check (4 fold models, 50 unseen clean videos each)"
            else:
                with Lock("finalize.lock"):
                    cc = jload(os.path.join(RES, "clean_check.json"))
                    if not (cc and cc.get("code") == code_hash()):
                        cc = finalize_clean(delays)
                continue
        if spec is None:
            with Lock("finalize.lock"):
                if not os.path.exists(FROZEN):
                    freeze(cc, delays, ctxs)
            cfg = load_frozen()
            spec, stage = test_spec(groups, cfg), "test " + ",".join(groups)
            if not os.path.exists(P("test_plan.json")):
                jdump(P("test_plan.json"), [s[0] for s in spec])      # for the supervisor: how many units remain
            src = ctxs["source"]
            require(src.th == cfg["thresholds"]["source"], "source thresholds differ from the frozen config")
        todo = [s for s in spec if not is_done(s[0])]
        if not todo:
            with Lock("finalize.lock"):
                if not os.path.exists(P("FINISHED")):
                    mon.set("report")
                    report(groups, "DONE", "")
                    open(P("FINISHED"), "w").write(time.strftime("%F %T") + "\n")
                    log("### DONE: report written")
            return 0
        ok, why = healthy()
        if not ok:
            log(f"### leaving GPU {GPU}: {why}; remaining units go to the other workers")
            jdump(P("status", NAME + ".json"), {"gpu": GPU, "stage": "left this GPU", "unit": why, "updated": time.strftime("%F %T")})
            return 0
        took = None
        for s in todo:
            if claim(s[0]):
                took = s
                break
        if took is None:
            if stage.startswith("test"):
                # nothing left to claim: the remaining units are running on other GPUs; free this GPU. The worker
                # that finishes the last unit writes the report (DONE files are written before this check).
                log("no unclaimed test units left; leaving this GPU")
                jdump(P("status", NAME + ".json"), {"gpu": GPU, "stage": "finished its share", "unit": "", "updated": time.strftime("%F %T")})
                return 0
            wait = True
        if wait:
            mon.stage, mon.unit = stage, "waiting for units running on other GPUs"
            mon.tick()
            time.sleep(30)
            continue
        uid, m, vids, cell, rows = took
        mon.stage, mon.total = stage, len(spec)
        mon.done = len(spec) - len(todo)
        log(f"start unit {uid} ({m}, {len(vids)} videos, {len(rows)} rows)")
        check_models()
        if uid.startswith("g"):
            load_frozen()
        c = ctxs[m]
        t0 = time.time()
        torch.cuda.reset_peak_memory_stats()
        run_unit(c, uid, vids, cell, rows, extra={"gpu": GPU, "worker": NAME})
        d = jload(P("units", uid, "DONE.json"))
        mon.unit_done(f"{uid} on GPU {GPU} in {(time.time() - t0) / 3600:.2f} h (NoAdapt live {d.get('noadapt_live')} / saved "
                      f"{d.get('noadapt_saved')}; peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", default="g1_persistent_s5")
    ap.add_argument("--role", default="worker", choices=["leader", "worker"])
    a = ap.parse_args()
    groups = [g for g in a.groups.split(",") if g]
    require(all(g in GROUPS for g in groups), f"unknown group in {groups}")
    for d in ("units", "claims", "status", "flags"):
        os.makedirs(P(d), exist_ok=True)
    os.makedirs(RES, exist_ok=True)
    if not os.path.exists(P("started.json")):
        jdump(P("started.json"), {"t": time.time(), "time": time.strftime("%F %T")})
    lk = open(P(f"worker_{NAME}.lock"), "w")
    try:
        fcntl.flock(lk, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        log("another process of this worker holds the lock")
        return 3
    for f in os.listdir(P("claims")):                       # this container's own claims from a crashed attempt
        c = jload(P("claims", f), {})
        if c.get("container") == NAME and not is_done(c.get("uid", "")):
            os.remove(P("claims", f))
            log(f"released own unfinished claim {f} (unit restarts from the beginning)")
    mon = Mon()
    prep = None
    try:
        import torch

        import frames as Fr
        from runner2 import Ctx, load_model
        require(torch.cuda.is_available(), "the GPU is not usable")
        torch.backends.cudnn.benchmark = False
        prep = Fr.Prep(workers=8, max_gb=30)
        log(f"### start ({a.role}): {torch.cuda.get_device_name(0)}; frames in {Fr.ROOT}; groups {groups}; code {code_hash()[:12]}")
        check_models()
        ctxs = {}
        for m in MODELS:
            c = Ctx(m, MODELS[m], root=P("units"), progress=mon.progress, loaded=load_model(MODELS[m], "cuda", "fp32_strict"))
            c.prep = prep
            c.lane_cap = jload(P(f"lane_cap_gpu{GPU}.json"), c.lane_cap)
            ctxs[m] = c
        if a.role == "leader":
            stage0(mon, prep, ctxs)
            lat = latency(mon, prep, ctxs)
        else:
            mon.set("waiting for the leader's Stage 0 and latency")
            while True:
                r = stop_reason()
                if r:
                    raise CheckFailed("stopped by another worker: " + r.splitlines()[0])
                C = jload(os.path.join(RES, "checks.json"), {})
                lat = jload(os.path.join(RES, "latency.json"))
                if C.get("complete") and C.get("code") == code_hash() and lat and lat.get("code") == code_hash() \
                        and live_references(mon, prep, ctxs, False):
                    break
                time.sleep(30)
            import stage02 as S
            mon.set("check 7d: this GPU vs the reference GPU")
            d = S.check_gpu(ctxs["source"], P("gpu_units", NAME), P("check7_reference.npz"))
            shutil.rmtree(P("gpu_units", NAME), ignore_errors=True)
            gpu_check_record(d)
            require(d["pass"], f"check 7d failed on GPU {GPU}: max probability difference {d['max_prob_diff']:.2e} > 1e-3")
            log(f"check 7d passed: max probability difference vs the reference GPU {d['max_prob_diff']:.2e}")
        require(live_references(mon, prep, ctxs, False), "alarm references missing")
        return work(mon, ctxs, groups, lat["delays"])
    except CheckFailed as e:
        log(f"### CONTROLLED STOP: {e}")
        if not str(e).startswith("stopped by another worker"):
            write_stop(str(e))
            try:
                with Lock("finalize.lock"):
                    report([g for g in groups], "STOPPED", str(e))
            except Exception:
                log("report after the stop failed:\n" + traceback.format_exc())
        mon.err = str(e)[:400]
        mon.tick(True)
        return 3
    except BaseException as e:
        log("### CRASH\n" + traceback.format_exc())
        mon.err = f"{type(e).__name__}: {e}"[:400]
        mon.tick(True)
        if "OutOfMemory" in type(e).__name__ or "out of memory" in str(e).lower():
            from c2 import LANE_CAP
            jdump(P(f"lane_cap_gpu{GPU}.json"), max(10, jload(P(f"lane_cap_gpu{GPU}.json"), LANE_CAP) // 2))
            return 42
        return 1
    finally:
        if prep is not None:
            prep.close()


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    os._exit(rc)
