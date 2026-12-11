"""ours_tta5: clean check of Boost-ML, Smooth, Smooth-ML (validation videos only; no test video, no corrupted data).
Stages: 0 multi-layer alarm reference (fold models, clean training videos) -> unit tests on the GPU -> clean check
(4 fold models, each on its 50 unseen clean validation videos) -> results/REPORT.md. Then stop.
Settings are in results/frozen_config.json (written by --freeze before any run); the driver refuses to run if the code,
a model file or the group-1 alarm reference changed afterwards. Exit: 0 done, 3 controlled stop, 1 crash.
"""
import argparse
import json
import os
import sys
import time
import traceback

import numpy as np

from c5 import (ALARM_REF, CLEAN_LIMIT, FOLDS, G3_FROZEN_CODE, LAPTOP_FOLD0, LAYERS, MODELS, NAMES, O3U, OUT, REF_ML, RES,
                RHO, ROWS, WARM, CheckFailed, check_models, code_hash, jdump, jload, model_hashes, require, score, sha256,
                videos)

U = os.path.join(OUT, "units")
FROZEN = os.path.join(RES, "frozen_config.json")
GPU = os.environ.get("O5_GPU", "?")
ORDER = ["noadapt", "bnprior16", "bnprior_boost", "boost_ml", "smooth", "smooth_ml"]


def log(s):
    print(f"{time.strftime('%F %T')} [gpu {GPU}] {s}", flush=True)


def g1_refs():
    z = np.load(ALARM_REF, allow_pickle=False)
    return {m: {"mu": z[f"{m}_mu"], "var": z[f"{m}_var"], "th": {"95": float(z[f"{m}_th95"]), "99": float(z[f"{m}_th99"])}}
            for m in FOLDS}


def make_frozen():
    g3 = jload(os.path.join(os.path.dirname(OUT), "..", "ours_tta3", "results", "frozen_config.json"))
    require(g3["code"] == G3_FROZEN_CODE, "ours_tta3 frozen code differs")
    refs = g1_refs()
    for m in FOLDS:
        require(refs[m]["th"]["99"] == g3["alarm"]["thresholds_mild"][m], f"{m}: layer1 threshold differs from ours_tta3")
    cfg = {"kind": "real", "job": "ours_tta5 clean check (Boost-ML, Smooth, Smooth-ML)", "written": time.strftime("%F %T"),
           "code": code_hash(), "models": {m: model_hashes()[m] for m in FOLDS},
           "precision": "strict float32 (TF32 off, no autocast)", "policy": "episodic (every video its own stream)",
           "rows": ROWS, "mixing": "ours_tta3 BN-prior (current-frame moments of the BN input, all BN layers, N/(N+1) source "
                                   "weight, variance floor 1e-5), from step 8; N decided by the alarm state after step t-1",
           "alarm_l1": {"reference": "group 1 / ours_tta3 (alarm_reference_live.npz), unchanged", "sha256": sha256(ALARM_REF),
                        "mild": {m: refs[m]["th"]["99"] for m in FOLDS}, "strong": "2 x mild", "rho": RHO},
           "alarm_ml": {"layers": LAYERS, "input": "per-channel mean and unbiased spatial std of each layer OUTPUT of the unadapted "
                        "network (NoAdapt pass)", "reference": "live strict-float32 source pass over the fold model's 150 clean "
                        "training videos; mu_s, var_s over all steps, var_s floored at 1% of its median", "score": "AlarmScore "
                        "(rho 0.05, bias-corrected, episodic)", "p99_l": "99th percentile of d_l over training steps t >= 8",
                        "combined": "r = max_l d_l / p99_l", "mild": "99th percentile of r over the same steps", "strong": "2 x mild",
                        "levels": "ours_tta3 AlarmLevel (up after 4, down after 8 below 0.8x, counting from step 8)"},
           "smooth": "N = 16 - 8 clip((s - mild)/(strong - mild), 0, 1), s = score after step t-1, used for t >= 9 (t-1 >= 8); N = 16 at "
                     "step 8; source before",
           "clean_check": {"models": FOLDS, "videos": "each fold's 50 unseen clean validation videos", "pass": f"loss <= {CLEAN_LIMIT} "
                           "mAP vs NoAdapt (mean of 4 folds)", "after": "report and stop; no test-video runs"},
           "noadapt_guard": "live vs saved-feature NoAdapt mAP within 0.1 in every unit",
           "laptop_cross_check_fold0": LAPTOP_FOLD0}
    jdump(FROZEN, cfg)
    open(FROZEN + ".sha256", "w").write(sha256(FROZEN) + "\n")
    print("frozen:", sha256(FROZEN), "code", cfg["code"][:12])


def load_frozen():
    require(os.path.exists(FROZEN) and sha256(FROZEN) == open(FROZEN + ".sha256").read().strip(), "frozen config missing or changed")
    cfg = json.load(open(FROZEN))
    require(cfg["code"] == code_hash(), "the code changed after the settings were frozen")
    require(cfg["models"] == {m: model_hashes()[m] for m in FOLDS}, "a model file changed after freezing")
    require(cfg["alarm_l1"]["sha256"] == sha256(ALARM_REF), "the layer1 alarm reference changed")
    require(cfg["rows"] == json.loads(json.dumps(ROWS)), "rows differ from the frozen config")
    return cfg


def unit_tests():
    p = os.path.join(RES, "checks.json")
    C = jload(p, {})
    if C.get("code") == code_hash() and C.get("pass"):
        return C
    import tests5
    import torch
    r = tests5.run_tests("cuda")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    bad = [k for k, v in r.items() if not v["pass"]]
    jdump(p, {"code": code_hash(), "pass": not bad, "failed": bad, "tests": r, "device": f"GPU {GPU}", "time": time.strftime("%F %T")})
    require(not bad, f"unit tests failed on the GPU: {bad}")
    log(f"unit tests on the GPU: {len(r)}/{len(r)} passed")


def reference(ctxs, prep):
    import alarm5
    p = os.path.join(RES, "alarm_reference_ml.json")
    r = jload(p)
    if not (r and os.path.exists(REF_ML) and sha256(REF_ML) == r["sha256"]):
        log("### stage 0: multi-layer alarm reference (fold models, clean training videos)")
        out, sha = alarm5.compute_reference(ctxs, prep, log)
        g1 = g1_refs()
        r = {"sha256": sha, "folds": {f: {"p99": {l: out[f][l]["p99"] for l in LAYERS}, "mild": out[f]["mild"],
                                          "strong": out[f]["strong"], "steps": out[f]["steps"], "videos": out[f]["videos"],
                                          "layer1_p99_vs_group1_threshold": out[f]["layer1"]["p99"] - g1[f]["th"]["99"]}
                                      for f in FOLDS}, "laptop_fold0": LAPTOP_FOLD0}
        jdump(p, r)
    for f in FOLDS:
        ctxs[f].ml, ctxs[f].ml_sha = alarm5.load_reference(f), r["sha256"]
    return r


def run(ctx, uid, vids):
    import torch
    from runner6 import run_unit
    if os.path.exists(os.path.join(U, uid, "DONE.json")):
        return os.path.join(U, uid)
    load_frozen()
    check_models()
    log(f"start unit {uid} ({ctx.model}, {len(vids)} videos, rows {list(ROWS)})")
    t0 = time.time()
    torch.cuda.reset_peak_memory_stats()
    d = run_unit(ctx, uid, vids, ("clean", "persistent"), ROWS, extra={"gpu": GPU})
    dn = jload(os.path.join(d, "DONE.json"))
    log(f"done unit {uid} in {(time.time() - t0) / 3600:.2f} h (NoAdapt live {dn['noadapt_live']:.3f} / saved {dn['noadapt_saved']:.3f})")
    return d


def shares_levels(lv, T):
    L = np.concatenate([x[WARM:] for x in lv])
    starts = sum(int(((x[WARM + 1:] > 0) & (x[WARM:-1] == 0)).sum() + (x[WARM] > 0)) for x in lv if len(x) > WARM)
    return {"none_pct": 100 * float((L == 0).mean()), "mild_pct": 100 * float((L == 1).mean()), "strong_pct": 100 * float((L == 2).mean()),
            "starts_per_hour": starts / (T * 0.25 / 3600)}


def shares_smooth(Ns, T):
    """Smooth rows: 'mild' = 8 < N < 16, 'strong' = N = 8 (steps t >= 8); start = N goes from 16 to below 16."""
    L = np.concatenate([n[WARM:] for n in Ns])
    starts = sum(int(((n[WARM + 1:] < 16) & (n[WARM:-1] == 16)).sum()) for n in Ns if len(n) > WARM)
    return {"none_pct": 100 * float((L == 16).mean()), "mild_pct": 100 * float(((L > 8) & (L < 16)).mean()),
            "strong_pct": 100 * float((L == 8).mean()), "starts_per_hour": starts / (T * 0.25 / 3600), "mean_N": float(L.mean())}


def clean_check(ctxs):
    import alarm5
    from runner2 import Unit
    fm = videos()["folds"]
    per, alarm, cons = {}, {}, {}
    for f in FOLDS:
        u = Unit(run(ctxs[f], f"clean5_{f}", fm[f]["unseen"]))
        per[f] = {}
        for n in ORDER:
            s = score(u.probs(n), u.vids)
            s.pop("class_ap", None)
            per[f][n] = s
        T = sum(u.T)
        lv1, lvm, d, r = u.alarm("level99"), u.alarm("level_ml"), u.alarm("d"), u.alarm("r")
        c = ctxs[f]
        l1 = (c.th["99"], 2 * c.th["99"])
        alarm[f] = {"bnprior_boost": shares_levels([lv1[v] for v in u.vids], T),
                    "boost_ml": shares_levels([lvm[v] for v in u.vids], T),
                    "smooth": shares_smooth([alarm5.smooth_schedule(ROWS["smooth"], d[v].astype(np.float64), *l1) for v in u.vids], T),
                    "smooth_ml": shares_smooth([alarm5.smooth_schedule(ROWS["smooth_ml"], r[v].astype(np.float64), c.ml["mild"], c.ml["strong"])
                                                for v in u.vids], T)}
        g = Unit(os.path.join(O3U, f"clean_{f}"))
        require(jload(os.path.join(g.d, "DONE.json"))["code"] == G3_FROZEN_CODE, f"ours_tta3 clean_{f} made with other code")
        cons[f] = {"noadapt_bitwise_equal": all(np.array_equal(np.load(os.path.join(u.d, "probs", "noadapt.npy")),
                                                               np.load(os.path.join(g.d, "probs", "noadapt.npy"))) for _ in [0]),
                   "alarm_level99_identical": bool(np.array_equal(np.load(os.path.join(u.d, "alarm.npz"))["level99"],
                                                                  np.load(os.path.join(g.d, "alarm.npz"))["level99"]))}
        for n in ("bnprior16", "bnprior_boost"):
            x, y = np.load(os.path.join(u.d, "probs", n + ".npy")), np.load(os.path.join(g.d, "probs", n + ".npy"))
            cons[f][f"{n}_max_prob_diff"] = float(np.abs(x.astype(np.float32) - y.astype(np.float32)).max())
            cons[f][f"{n}_mAP_ours_tta3"] = score(g.probs(n), g.vids)["mAP"]
        require(cons[f]["noadapt_bitwise_equal"], f"{f}: NoAdapt differs from ours_tta3")
    mean = {n: {k: float(np.mean([per[f][n][k] for f in FOLDS])) for k in ("mAP", "accuracy", "class_balanced_accuracy", "pred_bg_pct")}
            for n in ORDER}
    checks = {n: {"loss": mean["noadapt"]["mAP"] - mean[n]["mAP"], "limit": CLEAN_LIMIT} for n in ORDER[1:]}
    for x in checks.values():
        x["pass"] = x["loss"] <= CLEAN_LIMIT
    amean = {n: {k: float(np.mean([alarm[f][n][k] for f in FOLDS])) for k in alarm[FOLDS[0]][n]} for n in alarm[FOLDS[0]]}
    res = {"code": code_hash(), "per_fold": per, "mean": mean, "checks": checks, "alarm": alarm, "alarm_mean": amean, "ours_tta3": cons}
    jdump(os.path.join(RES, "clean_check.json"), res)
    log("### clean check: " + ", ".join(f"{n} {x['loss']:+.2f} {'pass' if x['pass'] else 'FAIL'}" for n, x in checks.items()))
    return res


def report(status, reason=""):
    cfg = jload(FROZEN, {})
    ch, ref, cc = jload(os.path.join(RES, "checks.json"), {}), jload(os.path.join(RES, "alarm_reference_ml.json")), jload(os.path.join(RES, "clean_check.json"))
    L = ["# ours_tta5: clean check of Boost-ML, Smooth, Smooth-ML", "",
         f"Written {time.strftime('%F %T')} (container clock, UTC). Status **{status}**" + (f": {reason}" if reason else "") + ".", "",
         f"Design: `experiments/ours_tta5/results/DESIGN.md`. Frozen config SHA-256 `{sha256(FROZEN) if cfg else '-'}`; code "
         f"`{code_hash()[:12]}`. Validation videos only; no test video, no corrupted data.", "", "## 1. Unit tests (GPU)", ""]
    if ch.get("tests"):
        L += ["| Test | Result | Detail |", "|---|---|---|"] + [f"| {k} | {'pass' if v['pass'] else '**FAIL**'} | {v['detail']} |" for k, v in ch["tests"].items()]
    else:
        L.append("Not run.")
    L += ["", "## 2. Multi-layer alarm reference (live, fold models, 150 clean training videos each)", ""]
    if ref:
        L += ["| Fold | Steps | p99 layer1 | p99 layer2 | p99 layer3 | Combined mild | Strong | layer1 p99 - group-1 threshold |", "|---|---|---|---|---|---|---|---|"]
        for f, x in ref["folds"].items():
            L.append(f"| {f} | {x['steps']} | {x['p99']['layer1']:.3f} | {x['p99']['layer2']:.3f} | {x['p99']['layer3']:.3f} | {x['mild']:.3f} | "
                     f"{x['strong']:.3f} | {x['layer1_p99_vs_group1_threshold']:+.1e} |")
        lp = ref["laptop_fold0"]
        L.append(f"| laptop fold0 | {lp['steps']} | {lp['p99_layer1']:.3f} | {lp['p99_layer2']:.3f} | {lp['p99_layer3']:.3f} | {lp['mild']:.3f} | - | - |")
    else:
        L.append("Not computed.")
    L += ["", "## 3. Clean check (each fold model on its 50 unseen clean validation videos; pass: loss <= 0.5 mAP vs NoAdapt, mean of 4)", ""]
    if cc:
        F = FOLDS
        L += ["| Row | Mean mAP | Loss | Pass | Acc % | Class-bal acc % | Pred bg % | " + " | ".join(f"{f} mAP" for f in F) + " |",
              "|---|---|---|---|---|---|---|" + "---|" * len(F)]
        for n in ORDER:
            m, x = cc["mean"][n], cc["checks"].get(n)
            L.append(f"| {NAMES[n]} | {m['mAP']:.2f} | {('%+.2f' % x['loss']) if x else '-'} | {('yes' if x['pass'] else '**NO**') if x else '-'} | "
                     f"{m['accuracy']:.2f} | {m['class_balanced_accuracy']:.2f} | {m['pred_bg_pct']:.2f} | " +
                     " | ".join(f"{cc['per_fold'][f][n]['mAP']:.2f}" for f in F) + " |")
        for key, title in (("accuracy", "Accuracy %"), ("class_balanced_accuracy", "Class-balanced accuracy %"), ("pred_bg_pct", "Predicted background %")):
            L += ["", f"### {title} per fold", "", "| Row | " + " | ".join(F) + " | mean |", "|---|" + "---|" * (len(F) + 1)]
            for n in ORDER:
                L.append(f"| {NAMES[n]} | " + " | ".join(f"{cc['per_fold'][f][n][key]:.2f}" for f in F) + f" | {cc['mean'][n][key]:.2f} |")
        L += ["", "### Alarm (steps after the warm-up)", "",
              "Levels rows: share of steps at level mild / strong; starts = level goes from none to mild or strong. Smooth rows: "
              "'mild' = 8 < N < 16, 'strong' = N = 8; starts = N goes below 16.", "",
              "| Row | Fold | None % | Mild % | Strong % | Starts per hour | Mean N |", "|---|---|---|---|---|---|---|"]
        for n in ("bnprior_boost", "boost_ml", "smooth", "smooth_ml"):
            for f in F + ["mean"]:
                a = cc["alarm_mean"][n] if f == "mean" else cc["alarm"][f][n]
                L.append(f"| {NAMES[n]} | {f} | {a['none_pct']:.2f} | {a['mild_pct']:.2f} | {a['strong_pct']:.2f} | {a['starts_per_hour']:.1f} | "
                         f"{a.get('mean_N', float('nan')):.2f} |".replace("nan", "-"))
        L += ["", "### Comparison with ours_tta3's clean-check units (same fold models and videos)", "",
              "| Fold | NoAdapt bitwise equal | Layer1 alarm levels identical | BN-prior max prob. diff | BN-prior mAP here / ours_tta3 | "
              "Boost max prob. diff | Boost mAP here / ours_tta3 |", "|---|---|---|---|---|---|---|"]
        for f in F:
            x = cc["ours_tta3"][f]
            L.append(f"| {f} | {x['noadapt_bitwise_equal']} | {x['alarm_level99_identical']} | {x['bnprior16_max_prob_diff']:.1e} | "
                     f"{cc['per_fold'][f]['bnprior16']['mAP']:.2f} / {x['bnprior16_mAP_ours_tta3']:.2f} | {x['bnprior_boost_max_prob_diff']:.1e} | "
                     f"{cc['per_fold'][f]['bnprior_boost']['mAP']:.2f} / {x['bnprior_boost_mAP_ours_tta3']:.2f} |")
    else:
        L.append("Not run.")
    L += ["", "Report and stop: no test-video runs. Safe to commit: `experiments/ours_tta5/code/` and `results/`; never `out/`."]
    open(os.path.join(RES, "REPORT.md"), "w").write("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--freeze", action="store_true")
    if ap.parse_args().freeze:
        make_frozen()
        return 0
    os.makedirs(U, exist_ok=True)
    prep = None
    try:
        import torch
        import frames as Fr
        from runner2 import Ctx, load_model
        require(torch.cuda.is_available(), "the GPU is not usable")
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        load_frozen()
        log(f"### start: {torch.cuda.get_device_name(0)}; code {code_hash()[:12]}; frozen {sha256(FROZEN)[:12]}")
        check_models()
        prep = Fr.Prep(workers=8, max_gb=30)
        refs = g1_refs()
        ctxs = {}
        for m in FOLDS:
            c = Ctx(m, MODELS[m], root=U, progress=lambda *x: None, loaded=load_model(MODELS[m], "cuda", "fp32_strict"))
            c.prep, c.force_level, c.force_scores, c.l1_th = prep, None, None, None
            c.mu_s, c.var_s, c.th = refs[m]["mu"], refs[m]["var"], refs[m]["th"]
            ctxs[m] = c
        reference(ctxs, prep)
        log("### unit tests on the GPU")
        unit_tests()
        log("### clean check")
        clean_check(ctxs)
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


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    os._exit(rc)
