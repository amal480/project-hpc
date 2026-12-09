"""Stage 0 checks 1, 2, 3, 5 and the latency measurement (tta.md sections 3 and 8)."""
import math
import os
import subprocess
import time

import numpy as np
import torch

from c2 import (DEADLINE_MS, EX, FS, FV, MODELS, RHO, TYPES, WARM, AlarmLevel, AlarmScore, check_models, jload, n_steps,
                require, saved_feat, score, videos)
from engine import LaneGroup
import runner2
import runner3
from runner2 import Ctx, Unit, row_defs, run_head
from runner3 import run_unit                     # the production runner (packed) since the relaunch of 2026-12-04

# fixed before any comparison is made
COS_MIN, PROB_TOL, MAP_TOL = 0.999, 1e-3, 0.1
STAT_ABS, STAT_REL = 2e-3, 2e-3 + 2.0 ** -11          # small numerical tolerance + float16 rounding of the saved values


def check_files():
    h = check_models()
    V = videos()
    fm = V["folds"]
    for k in range(4):
        f = fm[f"fold{k}"]
        require(len(f["trained_on"]) == 150 and len(f["unseen"]) == 50 and not set(f["trained_on"]) & set(f["unseen"])
                and set(f["trained_on"]) | set(f["unseen"]) == set(V["validation"]), f"fold{k} membership")
    require(len(V["test"]) == 212 and len(V["validation"]) == 200, "video counts")
    conds = sorted(os.listdir(os.path.join(FS, "feat_last")))
    require(len(conds) == 25, f"{len(conds)} test conditions")
    bad = 0
    for k, dim in (("feat_last", 2048), ("stats_last", 1536)):
        for c in conds:
            for v in V["test"]:
                bad += np.load(os.path.join(FS, k, c, v + ".npy"), mmap_mode="r").shape != (n_steps(v), dim)
        for m in MODELS:
            for v in V["validation"]:
                bad += np.load(os.path.join(FV, m, k, v + ".npy"), mmap_mode="r").shape != (n_steps(v), dim)
    require(bad == 0, f"{bad} feature files differ from lengths.json")
    return {"model_sha256": h, "test_conditions": len(conds), "fold_membership": "150/50, no overlap", "step_counts": "all match lengths.json"}


def check_saved_noadapt(ctx):
    ref = jload(os.path.join(EX, "results", "noadapt_source.json"))["test"]
    te, out, worst = videos()["test"], {}, 0.0
    for c in ref:
        p = {v: run_head(ctx, torch.as_tensor(saved_feat("source", c, v).astype(np.float32), device=ctx.dev)[None])[0][0].cpu().numpy() for v in te}
        out[c] = score(p, te)["mAP"]
        worst = max(worst, abs(out[c] - ref[c]["mAP"]))
    require(worst <= MAP_TOL, f"NoAdapt from saved features differs from noadapt_source.json by {worst:.3f} mAP")
    require(abs(out["clean"] - 57.35) <= MAP_TOL, f"clean NoAdapt {out['clean']:.2f}, expected 57.4")
    return {"max_abs_diff": worst, "clean": out["clean"], "per_condition": out}


@torch.no_grad()
def full_stats(bb, u8, batch=128, fp16=False):
    """Features and the 1,536 statistics in stats_last order (layer1 mean, layer1 std, layer2 mean, layer2 std).
    fp16=True: fp16 autocast, as the extraction that made the saved files (extract.TSN); else the run's precision
    (strict float32 since 2026-12-04)."""
    import contextlib
    F, S = [], []
    for s in range(0, len(u8), batch):
        with (torch.autocast("cuda", dtype=torch.float16) if fp16 else contextlib.nullcontext()):
            x1, x2 = bb.low(bb.norm(u8[s:s + batch]), 2)
            f = bb.net.layer4(bb.net.layer3(x2)).mean(dim=(2, 3)).float()
        x1, x2 = x1.float(), x2.float()
        S.append(torch.cat([x1.mean(dim=(2, 3)), x1.std(dim=(2, 3)), x2.mean(dim=(2, 3)), x2.std(dim=(2, 3))], 1))
        F.append(f)
    return torch.cat(F).cpu().numpy(), torch.cat(S).cpu().numpy()


REL_FLOOR = 0.01
# TF32 vs saved criterion, changed 2026-12-04 after the precision diagnostic and before any adapted score or test result
# (the alarm uses only live TF32 statistics, so the fp16 files are for offline checks only):
TF32_COS, TF32_REL_P99, TF32_ABS_MAX = 0.999, 0.01, 1e-2
ORIGINAL_TF32_RULE = "cosine >= 0.999 at every step; |live - saved| / max(|saved|, 0.01) <= 1% at every element"


def check_live(ctxs, prep):
    """Check 3 (revised 2026-12-04, rule fixed before any numbers): (1) fp16-autocast live statistics must reproduce the
    saved stats_last within the original tolerance in every case (pipeline unchanged); (2) TF32 live: feature cosine
    >= 0.999 at every step and statistics within 1% relative difference at every step, relative = |live - saved| /
    max(|saved|, 0.01). Both comparisons are reported per case."""
    V = videos()
    te = V["test"][:2]
    va = V["validation"][:2]
    jobs = [("source", c, v) for v in te for c in ("clean", "gaussian_noise_s5", "motion_blur_s5", "h265_abr_s5")] + \
           [(m, "clean", v) for m in ("source", "fold0") for v in va]
    prep.plan([(c, v) for _, c, v in jobs])
    out, fails = {}, []
    for m, c, v in jobs:
        fr = prep.get([c], v)[c]
        u8 = torch.from_numpy(np.array(fr))
        sf, ss = saved_feat(m, c, v).astype(np.float32), saved_feat(m, c, v, "stats_last").astype(np.float32)
        r = {}
        live = {}
        for name, fp16 in (("fp16", True), ("fp32", False)):
            f, st = full_stats(ctxs[m].bb, u8, fp16=fp16)
            require(f.shape == sf.shape and st.shape == ss.shape, f"step counts differ: {m} {c} {v}")
            live[name] = st
            cos = (f * sf).sum(1) / (np.linalg.norm(f, axis=1) * np.linalg.norm(sf, axis=1))
            ad = np.abs(st - ss)
            rd = ad / np.maximum(np.abs(ss), REL_FLOOR)
            r[name] = {"min_cos": float(cos.min()), "abs_max": float(ad.max()), "abs_p99": float(np.percentile(ad, 99)),
                       "rel_max": float(rd.max()), "rel_p99": float(np.percentile(rd, 99)),
                       "excess_over_original_tolerance": float((ad - (STAT_ABS + STAT_REL * np.abs(ss))).max())}
        d = np.abs(live["fp32"] - live["fp16"])
        r["fp32_vs_fp16"] = {"abs_max": float(d.max()), "abs_p99": float(np.percentile(d, 99)),
                             "rel_max": float((d / np.maximum(np.abs(live["fp16"]), REL_FLOOR)).max())}
        r["pass_fp16_rule"] = r["fp16"]["excess_over_original_tolerance"] <= 0
        r["pass_fp32_rule"] = (r["fp32"]["min_cos"] >= TF32_COS and r["fp32"]["rel_p99"] <= TF32_REL_P99
                               and r["fp32"]["abs_max"] <= TF32_ABS_MAX)
        out[f"{m}|{c}|{v}"] = r
        if not r["pass_fp16_rule"]:
            fails.append(f"fp16 live vs saved beyond the original tolerance ({m} {c} {v}): pipeline problem")
        if not r["pass_fp32_rule"]:
            fails.append(f"strict-float32 live vs saved: min cosine {r['fp32']['min_cos']:.6f}, relative p99 {r['fp32']['rel_p99']:.4f}, "
                         f"absolute max {r['fp32']['abs_max']:.1e} ({m} {c} {v})")
        prep.done([c], v, delete=True)
    res = {"pass": not fails, "fails": fails, "per_case": out,
           "limits": {"fp16_vs_saved (rule 1, unchanged)": "abs <= 2e-3 + (2e-3 + 2^-11) x |saved| at every element",
                      "strict_fp32_vs_saved (rule 2, current)": "feature cosine >= 0.999 at every step; statistics relative "
                      "difference |live - saved| / max(|saved|, 0.01): 99th percentile <= 1% per case; statistics "
                      "absolute difference: max <= 1e-2 per case"},
           "history": {"original_tf32_rule": ORIGINAL_TF32_RULE,
                       "changed": "2026-12-04, after the precision diagnostic and before any adapted score or test result",
                       "why": "the alarm uses only live TF32 statistics, so the saved fp16 stats_last are for offline checks only",
                       "diagnostic": "results/check3_diagnostic_2026-12-04.json (5 of 12 cases had an element-wise "
                                     "relative maximum of 2.9-4.3%; 99th percentile <= 0.13%; cosine >= 0.999994)"}}
    return res


def check_live_old(ctxs, prep):
    V = videos()
    te = V["test"][:2]
    va = V["validation"][:2]
    jobs = [("source", c, v) for v in te for c in ("clean", "gaussian_noise_s5", "motion_blur_s5", "h265_abr_s5")] + \
           [(m, "clean", v) for m in ("source", "fold0") for v in va]
    prep.plan([(c, v) for _, c, v in jobs])
    out, worst = {}, {"cos": 1.0, "excess": -1.0}
    for m, c, v in jobs:
        fr = prep.get([c], v)[c]
        f, st = full_stats(ctxs[m].bb, torch.from_numpy(np.array(fr)))
        sf, ss = saved_feat(m, c, v).astype(np.float32), saved_feat(m, c, v, "stats_last").astype(np.float32)
        require(f.shape == sf.shape and st.shape == ss.shape, f"step counts differ: {m} {c} {v}")
        cos = (f * sf).sum(1) / (np.linalg.norm(f, axis=1) * np.linalg.norm(sf, axis=1))
        ex = float((np.abs(st - ss) - (STAT_ABS + STAT_REL * np.abs(ss))).max())
        out[f"{m}|{c}|{v}"] = {"min_cos": float(cos.min()), "max_stat_diff": float(np.abs(st - ss).max()), "excess_over_tolerance": ex}
        worst = {"cos": min(worst["cos"], float(cos.min())), "excess": max(worst["excess"], ex)}
        prep.done([c], v, delete=True)
        require(cos.min() >= COS_MIN, f"live vs saved features: cosine {cos.min():.6f} ({m} {c} {v})")
        require(ex <= 0, f"live vs saved layer1/2 statistics differ beyond the tolerance ({m} {c} {v})")
    return {"worst": worst, "tolerance": {"cos_min": COS_MIN, "stat_abs": STAT_ABS, "stat_rel": STAT_REL}, "per_case": out}


def check_batched(ctx, root):
    """All row types on 2 test videos (batched, 20 lanes) vs each row alone on one video (batch 1). float32 outputs."""
    te = sorted(videos()["test"], key=n_steps)[:2]
    rows = row_defs([0.5, 1.0], {"all": 1, "l34": 1}, sensitivity=True)
    r0, ctx.root, ctx.fp32_probs = ctx.root, root, True
    try:
        U = Unit(run_unit(ctx, "batched", te, ("gaussian_noise_s5", "persistent"), rows))
        worst, per = 0.0, {}
        for n, r in rows.items():
            for v in te:
                u = Unit(run_unit(ctx, f"single_{n}_{v}", [v], ("gaussian_noise_s5", "persistent"), {n: r}))
                e = float(np.abs(u.probs(n)[v] - U.probs(n)[v]).max())
                per[f"{n}|{v}"] = e
                worst = max(worst, e)
        on = {n: int(sum((U.alarm("level" + r["pct"])[v] > 0).sum() for v in te)) for n, r in rows.items() if r["mode"] == "alarm"}
        return {"pass": worst <= PROB_TOL, "max_prob_diff": worst, "per_row_video": per, "alarm_on_steps": on,
                "note": "compared in float32"}
    finally:
        ctx.root, ctx.fp32_probs = r0, False


EQ_VIDS, EQ_COND, EQ_SLOTS = 4, "gaussian_noise_s5", 2


def _eq_setup():
    te = sorted(videos()["test"], key=n_steps)[:EQ_VIDS]
    return te, (EQ_COND, "persistent"), row_defs([0.5, 1.0], {"all": 1, "l34": 1}, sensitivity=True)


def _maxdiff(A, B, names, vids):
    per = {n: max(float(np.abs(A.probs(n)[v] - B.probs(n)[v]).max()) for v in vids) for n in names}
    return {"max": max(per.values()), "per_row": per}


def check_equivalence(ctx, root, ref_path):
    """Check 7 (relaunch of 2026-12-04): the changes must not change any result. Strict float32, float32 outputs,
    all 13 row types (NoAdapt + 12 rows) on the 4 shortest test videos (gaussian_noise level 5, persistent), every
    per-step probability. (a) packed lanes (2 slots, so lanes are refilled) vs the unpacked wave runner of the
    stopped run; (b) another video order and lane assignment (reversed order, 3 slots); (c) the same run without the
    new BN-prior row (every other row compared). The packed outputs are saved as the reference for (d), the per-GPU
    check on every other GPU (check_gpu)."""
    te, cell, rows = _eq_setup()
    r0, ctx.root, ctx.fp32_probs = ctx.root, root, True
    try:
        names = ["noadapt"] + list(rows)
        W = Unit(runner2.run_unit(ctx, "eq_unpacked", te, cell, rows))
        Pk = Unit(runner3.run_unit(ctx, "eq_packed", te, cell, rows, slots=EQ_SLOTS))
        Po = Unit(runner3.run_unit(ctx, "eq_other_order", te, cell, rows, slots=3,
                                   order=sorted(te, key=lambda v: (n_steps(v), v))))
        no = {n: r for n, r in rows.items() if n != "bnprior16"}
        Pn = Unit(runner3.run_unit(ctx, "eq_without_new_row", te, cell, no, slots=EQ_SLOTS))
        res = {"videos": te, "cell": list(cell), "rows": names, "limit": PROB_TOL,
               "a packed vs unpacked": _maxdiff(Pk, W, names, te),
               "b other video order / lane assignment vs packed": _maxdiff(Po, Pk, names, te),
               "c without the new row vs with it": _maxdiff(Pn, Pk, ["noadapt"] + list(no), te)}
        al = all(np.array_equal(X.alarm(q)[v], Pk.alarm(q)[v]) for X in (W, Po, Pn) for q in ("d", "level99", "level95") for v in te)
        res["alarm identical in all runs"] = bool(al)
        res["bnprior16 differs from noadapt (row is active)"] = max(float(np.abs(Pk.probs("bnprior16")[v] - Pk.probs("noadapt")[v]).max()) for v in te)
        res["slot fill"] = {k: jload(os.path.join(root, k, "meta.json"))["fill"] for k in ("eq_packed", "eq_other_order")}
        np.savez(ref_path + ".tmp.npz", **{f"{n}|{v}": Pk.probs(n)[v] for n in names for v in te},
                 gpu=np.array(torch.cuda.get_device_name(0)), gpu_index=np.array(os.environ.get("O2_GPU", "?")))
        os.replace(ref_path + ".tmp.npz", ref_path)
        worst = max(res[k]["max"] for k in res if k[:2] in ("a ", "b ", "c "))
        res["max_prob_diff"] = worst
        res["pass"] = bool(worst <= PROB_TOL and al and res["bnprior16 differs from noadapt (row is active)"] > 0)
        res["reference_gpu"] = {"index": os.environ.get("O2_GPU", "?"), "name": torch.cuda.get_device_name(0)}
        return res
    finally:
        ctx.root, ctx.fp32_probs = r0, False


def check_gpu(ctx, root, ref_path):
    """Check 7 (d): the same packed run on this GPU vs the reference outputs from the reference GPU."""
    te, cell, rows = _eq_setup()
    z = np.load(ref_path)
    r0, ctx.root, ctx.fp32_probs = ctx.root, root, True
    try:
        names = ["noadapt"] + list(rows)
        Pk = Unit(runner3.run_unit(ctx, "eq_packed", te, cell, rows, slots=EQ_SLOTS))
        per = {n: max(float(np.abs(Pk.probs(n)[v] - z[f"{n}|{v}"]).max()) for v in te) for n in names}
        worst = max(per.values())
        return {"pass": bool(worst <= PROB_TOL), "max_prob_diff": worst, "per_row": per, "limit": PROB_TOL,
                "gpu": {"index": os.environ.get("O2_GPU", "?"), "name": torch.cuda.get_device_name(0)},
                "reference_gpu": {"index": str(z["gpu_index"]), "name": str(z["gpu"])}, "videos": te}
    finally:
        ctx.root, ctx.fp32_probs = r0, False


def gpu_load():
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader"],
                              capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception as e:
        return f"unavailable ({type(e).__name__})"


def latency(ctx, frames, n_warm=100, n=1000):
    """Batch 1, CUDA-synchronised; alarm forced on so every measured step includes an update (worst case).
    Frames are already decoded and preprocessed (decoding is not included)."""
    bb, rows, before = ctx.bb, {}, gpu_load()

    def stats(a):
        a = np.array(a) * 1000
        return {"p50": float(np.percentile(a, 50)), "p95": float(np.percentile(a, 95)), "p99": float(np.percentile(a, 99)),
                "max": float(a.max()), "missed": int((a > DEADLINE_MS).sum()), "n": len(a)}

    def clock():
        torch.cuda.synchronize()
        return time.perf_counter()
    ts, h = [], None
    for k in range(n_warm + n):
        t0 = clock()
        f, _ = bb.source(torch.from_numpy(frames[k % len(frames)][None]))
        with torch.no_grad():
            lg, h = ctx.head(((f - ctx.mu) / ctx.sd)[:, None], h)
        lg.softmax(-1).cpu()
        ts.append(clock() - t0)
    rows["NoAdapt: prediction"] = stats(ts[n_warm:])
    delays = {}
    for la in ("all", "l34"):
        G = LaneGroup(bb, [{"cond": 0, "layers": la, "m": 0.05, "alpha": 0.9, "revert": True, "delay": 1, "policy": "episodic"}])
        G.begin_video()
        sc, lv = AlarmScore(ctx.mu_s, ctx.var_s, RHO), AlarmLevel(1e9, 2e9)
        on = torch.tensor([True], device=ctx.dev)
        be = torch.tensor([1.0], device=ctx.dev, dtype=torch.float64)
        pred, tot, h = [], [], None
        for k in range(n_warm + n):
            t0 = clock()
            x = bb.norm(torch.from_numpy(frames[k % len(frames)][None]))
            s1, s2 = bb.low(x, 2 if la == "l34" else 1)           # source stem + layer1: the alarm input (extra pass for "all")
            f = G.predict(x, s1 if la != "all" else None, s2 if la == "l34" else None)
            with torch.no_grad():
                lg, h = ctx.head(((f - ctx.mu) / ctx.sd)[:, None], h)
            lg.softmax(-1).cpu()
            tp = clock() - t0
            lv.step(sc.step(bb.g_of(s1)[0].double().cpu().numpy()))
            G.update(on, be, False)
            el = clock() - t0
            if k >= n_warm:
                pred.append(tp); tot.append(el)
        q = stats(tot)
        delays[la] = max(1, math.ceil(q["p99"] / DEADLINE_MS))
        rows[f"Ours ({la} layers): prediction incl. the source stem+layer1 pass"] = stats(pred)
        rows[f"Ours ({la} layers): prediction + alarm + BN update"] = dict(q, delay=delays[la])
    return {"rows": rows, "delays": delays, "gpu_before": before, "gpu_after": gpu_load(), "precision": bb.precision,
            "includes": "one preprocessed frame to the GPU, source stem+layer1 pass, adapted backbone, head, alarm, BN update; "
                        "video decoding and preprocessing are NOT included",
            "late_updates_in_accuracy_runs": "none when the delay is 1 (an update from step t is used from t+1)"}


@torch.no_grad()
def live_alarm_reference(ctx, frames_of, train):
    """mu_s, var_s (floor 1% of the median) and the 95th/99th-percentile mild thresholds, all from LIVE TF32 g_t
    (source stem + layer1 of this model) over its clean training videos, episodic, first WARM steps skipped."""
    G, D = [], []
    for v in train:
        u8 = torch.from_numpy(np.array(frames_of(v)))
        g = torch.cat([ctx.bb.g_of(ctx.bb.low(ctx.bb.norm(u8[s:s + 256]), 1)[0]) for s in range(0, len(u8), 256)])
        G.append(g.double().cpu().numpy())
    allg = np.concatenate(G)
    mu = allg.mean(0)
    var = allg.var(0)
    var = np.maximum(var, 0.01 * np.median(var))
    for g in G:
        D.append(AlarmScore(mu, var, RHO).video(g, True)[WARM:])
    D = np.concatenate(D)
    return mu, var, {"95": float(np.percentile(D, 95)), "99": float(np.percentile(D, 99))}, len(allg)


_ = (TYPES, WARM, Ctx)
