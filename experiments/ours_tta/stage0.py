"""Stage 0 checks (phase_c.md section 8) and the latency measurement (section 3.3)."""
import json
import math
import os
import subprocess
import time

import numpy as np
import torch

import frames as Fr
from common import (DEADLINE_MS, FEATB, FILES, OUT, POLICIES, TEST_TYPES, TTA, VAL_CONDS, VAL_CORR, WARM, AlarmLevel,
                    AlarmScore, alarm_reference, alarm_thresholds, corrupted_mask, labels, mean_map, n_steps,
                    require, saved, sha256, videos)
from engine import LaneGroup
from headlanes import HeadLanes, buffer_entropies, load_heads, run_head
from runner import Ctx, additions_on_saved, lane, noadapt_from_saved, run_unit
from tuning import GRID, LAYERS

# Tolerances fixed before any comparison was made
COS_MIN, PROB_TOL, MAP_TOL = 0.999, 1e-3, 0.1
STAT_ABS, STAT_REL = 2e-3, 2e-3 + 2.0 ** -11          # numerical tolerance + float16 rounding of the saved values
EXPECT = {"heldout_clean": 56.7, "test_clean": 53.8, "test_s3": 27.3, "test_s5": 14.9}


def check_files():
    V = videos()
    sets = {k: set(v) for k, v in V.items()}
    require({k: len(v) for k, v in V.items()} == {"train": 180, "heldout": 20, "test": 212}, f"split sizes {[len(v) for v in V.values()]}")
    require(not (sets["train"] & sets["heldout"]) and not (sets["test"] & (sets["train"] | sets["heldout"])), "splits overlap")
    conds = sorted(os.listdir(os.path.join(FEATB, "feat_last")))
    want_t = ["clean"] + [f"{t}_s{l}" for t in TEST_TYPES for l in (3, 5)]
    require(sorted(want_t) == conds, f"unexpected condition list {conds}")
    bad = 0
    for k, dim in (("feat_last", 2048), ("stats_last", 1536)):
        for c in want_t:
            for v in V["test"] + (V["train"] + V["heldout"] if c in VAL_CONDS else []):
                bad += np.load(os.path.join(FEATB, k, c, v + ".npy"), mmap_mode="r").shape != (n_steps(v), dim)
    require(bad == 0, f"{bad} feature files have a different step count or size")
    acts = {k: 0 for k in ("heldout", "test")}
    for k in acts:
        for v in V[k]:
            y, m = labels(v)
            require(len(y) == len(m) == n_steps(v), f"labels and steps differ for {v}")
            acts[k] += int((y[m][:, 1:].sum(1) > 0).sum())
    require(all(acts.values()), "no action steps found")
    meta = json.load(open(os.path.join(FEATB, "meta.json")))
    require(meta["backbone"]["backbone_ckpt_sha256"] == sha256(FILES["backbone"]), "features_b was made with another backbone")
    return {"videos": {k: len(v) for k, v in V.items()}, "validation_conditions": len(VAL_CONDS),
            "clean_in_validation_conditions": "clean" in VAL_CONDS, "test_conditions": len(want_t),
            "action_steps": acts, "hashes": {k: sha256(p) for k, p in FILES.items()}}


def check_saved_scores(ctx):
    V, r = videos(), {}
    for k, vids, conds in (("heldout_clean", V["heldout"], ["clean"]), ("test_clean", V["test"], ["clean"]),
                           ("test_s3", V["test"], [f"{t}_s3" for t in TEST_TYPES]), ("test_s5", V["test"], [f"{t}_s5" for t in TEST_TYPES])):
        r[k] = float(np.mean([mean_map(noadapt_from_saved(ctx, (c, "persistent"), vids), vids) for c in conds]))
    for k, e in EXPECT.items():
        require(abs(r[k] - e) <= MAP_TOL, f"NoAdapt from features_b: {k} = {r[k]:.3f}, expected {e} +- {MAP_TOL}")
    return r


def prepare(ctx):
    """Alarm reference/thresholds (clean train-180), Fisher (clean train-180) and the collapse floor."""
    from htta_methods import compute_fisher
    V = videos()
    ctx.mu_s, ctx.var_s = alarm_reference(V["train"])
    ctx.th = alarm_thresholds(V["train"], ctx.mu_s, ctx.var_s, GRID["T2"]["rho"], GRID["T2"]["pct"])
    h, mu, sd = ctx.heads["joint"]
    xs = [(torch.as_tensor(saved("feat_last", "clean", v), device=ctx.dev).float() - mu) / sd for v in V["train"]]
    f, info = compute_fisher(h, xs, 64, 2000)
    ctx.fisher = [x.detach() for x in f]
    e = np.concatenate([buffer_entropies(ctx.heads["joint"], torch.as_tensor(saved("feat_last", "clean", v), device=ctx.dev).float())
                        for v in V["heldout"]])
    ctx.floor = float(np.percentile(e, 1))
    ctx.heads = load_heads(ctx.dev)                  # untouched copies
    return {"thresholds_mild": ctx.th, "fisher": info, "fisher_mean": float(torch.cat(ctx.fisher).mean()),
            "collapse_floor": ctx.floor, "floor_buffers": len(e)}


def check_live(ctx):
    V, out, worst = videos(), {}, {"cos": 1.0, "stat": 0.0}
    v = V["heldout"][1]
    import extract as E
    for c in ("gaussian_noise_s5", "h265_abr_s5"):
        a = np.concatenate([ch["last"] for ch in E.unit_steps(v, c, os.path.join(E.DATA, "videos", "validation", v + ".mp4"),
                                                              os.path.join(OUT, "frames", "_tmp"), E.ffmpeg_exe(), 128)])
        require(np.array_equal(a, np.stack(list(Fr.last_frames(v, c)))), f"frame producer differs from the extraction for {c}")
    jobs = [(x, c) for x in V["heldout"][:2] for c in ("clean", "gaussian_noise_s3", "gaussian_noise_s5", "motion_blur_s3",
                                                       "motion_blur_s5", "h265_abr_s3", "h265_abr_s5", "jpeg_s5")] + \
           [(x, c) for x in V["test"][:2] for c in ("clean", "gaussian_noise_s5", "motion_blur_s5", "h265_abr_s5")]
    ctx.prep.plan([(c, x) for x, c in jobs])
    for x, c in jobs:
        fr = ctx.prep.get([c], x)[c]
        f, g = ctx.bb.source(torch.from_numpy(np.array(fr)))
        f, g = f.cpu().numpy(), g.cpu().numpy()
        sf, sg = saved("feat_last", c, x).astype(np.float32), saved("stats_last", c, x)[:, :512].astype(np.float32)
        require(f.shape == sf.shape, f"step counts differ: {x} {c}")
        cos = (f * sf).sum(1) / (np.linalg.norm(f, axis=1) * np.linalg.norm(sf, axis=1))
        ex = float((np.abs(g - sg) - (STAT_ABS + STAT_REL * np.abs(sg))).max())
        out[f"{x}|{c}"] = {"min_cos": float(cos.min()), "max_stat_diff": float(np.abs(g - sg).max()), "excess_over_tolerance": ex}
        worst = {"cos": min(worst["cos"], float(cos.min())), "stat": max(worst["stat"], float(np.abs(g - sg).max()))}
        ctx.prep.done([c], x, delete=x in V["test"])
        require(cos.min() >= COS_MIN, f"live vs saved features: cosine {cos.min():.5f} for {x} {c}")
        require(ex <= 0, f"live vs saved layer1 statistics differ by more than the tolerance for {x} {c}")
    return {"worst": worst, "per_video": out}


def live_run(ctx, vids, cell, l, adds):
    """Fully online batch-1 run: frame -> source stem/layer1 -> alarm -> adapted backbone -> head additions."""
    bb = ctx.bb
    G = LaneGroup(bb, [dict(l, cond=0)])
    hl = HeadLanes(ctx.heads["joint"], [dict(a, src=0) for a in adds], ctx.dev, ctx.fisher, ctx.floor)
    mild = ctx.th[f"{l['policy']}|{l['rho']}|{l['pct']}"]
    sc, lv = AlarmScore(ctx.mu_s, ctx.var_s, l["rho"]), AlarmLevel(mild, 2 * mild)
    epi, out = l["policy"] == "episodic", [{} for _ in adds]
    for v in vids:
        fr = ctx.frames(sorted({cell[0], "clean"}), v)
        T = len(fr[cell[0]])
        mask = corrupted_mask(T, cell[1])
        if epi:
            sc.reset()
        lv.begin_video(epi)
        G.begin_video(); hl.begin_video()
        P = []
        for t in range(T):
            x = bb.norm(torch.from_numpy(np.array(fr[cell[0] if mask[t] else "clean"][t:t + 1])))
            s1, s2 = bb.low(x, 2)
            f = G.predict(x, s1, s2)
            level = lv.step(sc.step(bb.g_of(s1)[0].double().cpu().numpy()))
            P.append(hl.step(f, np.array([level])).cpu().numpy())
            b = 0.0 if level == 0 else l["beta"][level - 1]
            G.update(torch.tensor([level > 0], device=ctx.dev), torch.tensor([b], device=ctx.dev, dtype=torch.float64), t < WARM)
        for j in range(len(adds)):
            out[j][v] = np.stack([p[j] for p in P])
    return out


def check_batched(ctx, tag):
    """Batched lanes vs the same lane alone (batch 1), and live vs saved-feature additions, on 2 held-out videos."""
    vids = videos()["heldout"][:2]
    cells = [("gaussian_noise_s5", "transient"), ("defocus_blur_s3", "persistent")]
    rows = []
    for c in range(2):
        for pol in POLICIES:
            rows += [lane("ema", pol, c, "all", 0.05, (1., 1.), mode="always"), lane("prior", pol, c, "l24", 0.05, (.5, .5), mode="always"),
                     lane("core", pol, c, "all", 0.05, (0.5, 1.0)),
                     dict(lane("ours", pol, c, "l24", 0.05, (0.5, 1.0)), id="#a"), dict(lane("ours", pol, c, "l34", 0.05, (0.5, 1.0)), id="#b"),
                     lane("no_alarm", pol, c, "all", 0.05, (0.5, 1.0), mode="always"),
                     lane("no_levels", pol, c, "l34", 0.05, (0.5, 1.0), levels=False),
                     lane("no_revert", pol, c, "all", 0.05, (0.5, 1.0), revert=False)]
    root, keep = ctx.root, ctx.keep_frames
    ctx.root, ctx.keep_frames = os.path.join(OUT, "stage0_units"), True
    worst, per = 0.0, {}
    # adaptation off, in the precision of the run: every layer option must match the source predictions
    fr = torch.from_numpy(np.array(ctx.frames(["clean"], vids[1])["clean"][:64]))
    G = LaneGroup(ctx.bb, [dict(lane("core", "continual", 0, la, 0.05, (0.5, 1.0)), cond=0) for la in LAYERS])
    G.begin_video()
    off, be, fs = torch.zeros(3, dtype=torch.bool, device=ctx.dev), torch.zeros(3, device=ctx.dev, dtype=torch.float64), []
    for t in range(len(fr)):
        x = ctx.bb.norm(fr[t:t + 1])
        fs.append(G.predict(x, *ctx.bb.low(x, 2)))
        G.update(off, be, t < WARM)
    a, _ = run_head(ctx.heads["joint"], torch.stack(fs, 1))
    b, _ = run_head(ctx.heads["joint"], ctx.bb.source(fr)[0][None])
    per["adaptation off vs source (all layer options)"] = e0 = float((a - b).abs().max())
    if e0 > PROB_TOL:
        return {"pass": False, "max_prob_diff": e0, "per_lane": per, "where": "adaptation off vs source"}
    worst = e0
    try:
        U = run_unit(ctx, f"batched_{tag}", vids, cells, rows, save_core=True, check_saved=False)
        fired = {f"{c[0]}|{c[1]}|{p}": int(sum((U.alarm(p, 0.05, c, 99)[v] > 0).sum() for v in vids)) for c in cells for p in POLICIES}
        for l in rows:
            cell, name = cells[l["cond"]], l["row"] + l.get("id", "")
            u = run_unit(ctx, f"single_{tag}_{name.replace('#', '')}_{l['policy']}_{l['cond']}", vids, [cell], [dict(l, cond=0)], check_saved=False)
            a, b = U.probs(name, l["policy"], cell), u.probs(name, l["policy"], cell)
            e = max(float(np.abs(a[v] - b[v]).max()) for v in vids)
            per[f"{name}|{l['policy']}|{'/'.join(cell)}"] = e
            worst = max(worst, e)
            if worst > PROB_TOL:
                return {"pass": False, "max_prob_diff": worst, "per_lane": per, "where": "batched vs batch-1"}
        hd = {"lr": 4e-3, "lam": 500.0}
        mk = lambda p: [dict(row=f"a{i}", policy=p, cond=0, gru=g, head=h, alpha=0.9, delay=1) for i, (g, h) in enumerate(      # noqa: E731
            [("reset", None), ("replay", None), ("none", dict(hd, guard=False)), ("replay", dict(hd, guard=True))])]
        wa = 0.0
        for _, adds, rs, _ in additions_on_saved(ctx, [U], vids, lambda cl, co: [a for p in POLICIES for a in mk(p)]):
            for p in POLICIES:
                l = [q for q in rows if q["row"] == "core" and q["policy"] == p and q["cond"] == 0][0]
                lr = live_run(ctx, vids, cells[0], l, mk(p))
                for j, a in enumerate(adds):
                    if a["policy"] == p:
                        wa = max(wa, max(float(np.abs(rs[j][v] - lr[int(a["row"][1:])][v]).max()) for v in vids))
        per["additions: live vs saved features"] = wa
        return {"pass": wa <= PROB_TOL, "max_prob_diff": max(worst, wa), "per_lane": per, "alarm_on_steps": fired,
                "where": "" if wa <= PROB_TOL else "live vs saved-feature additions"}
    finally:
        ctx.root, ctx.keep_frames = root, keep


def gpu_load():
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader"],
                              capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception as e:                                                    # informational only
        return f"unavailable ({type(e).__name__})"


def latency(ctx, n_warm=100, n=1000):
    """Batch-1 times, alarm always on (worst case: one update on every step). Head rows: update steps only."""
    v = videos()["heldout"][0]
    fr = np.array(ctx.frames(["gaussian_noise_s5"], v)["gaussian_noise_s5"])
    bb, rows, before = ctx.bb, {}, gpu_load()
    net, mu, sd = ctx.heads["joint"]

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
        f, _ = bb.source(torch.from_numpy(fr[k % len(fr)][None]))
        with torch.no_grad():
            lg, h = net(((f - mu) / sd)[:, None], h)
        lg.softmax(-1).cpu()
        ts.append(clock() - t0)
    rows["NoAdapt prediction"] = stats(ts[n_warm:])
    delays = {"core": {}, "head": {}}
    for la in LAYERS:
        for head in (False, True):
            G = LaneGroup(bb, [dict(lane("core", "continual", 0, la, 0.05, (0.5, 1.0)), cond=0)])
            G.begin_video()
            hl = HeadLanes(ctx.heads["joint"], [dict(src=0, policy="continual", gru="none", alpha=0.9, delay=1,
                                                     head={"lr": 1e-3, "lam": 500.0, "guard": False} if head else None)],
                           ctx.dev, ctx.fisher, 0.0)
            hl.begin_video()
            sc, lv = AlarmScore(ctx.mu_s, ctx.var_s, 0.05), AlarmLevel(1e9, 2e9)
            on = torch.tensor([True], device=ctx.dev)
            be = torch.tensor([1.0], device=ctx.dev, dtype=torch.float64)
            pred, tot, k = [], [], 0
            while len(tot) < n:
                t0 = clock()
                x = bb.norm(torch.from_numpy(fr[k % len(fr)][None]))
                s1 = s2 = None
                if la != "all":
                    s1, s2 = bb.low(x, 2 if la == "l34" else 1)
                f = G.predict(x, s1, s2)
                with torch.no_grad():
                    if not head:
                        u = torch.nn.functional.layer_norm(net.proj[0]((f - mu) / sd), (512,), eps=hl.eps)
                        z, hl.h = net.gru(hl._ln(u, hl.th)[:, None], hl.h)
                        net.cls(z).softmax(-1).cpu()
                tp = clock() - t0
                if la == "all":                                   # the alarm needs its own source stem + layer1 pass
                    s1, _ = bb.low(x, 1)
                lv.step(sc.step(bb.g_of(s1)[0].double().cpu().numpy()))
                G.update(on, be, False)
                if head:                                          # prediction and LayerNorm update in one call
                    hl.step(f, np.array([2])).cpu()
                el = clock() - t0
                k += 1
                if head and (hl.t < 64 or hl.t % 4):              # count steps that contain a head update only
                    continue
                if k > n_warm + (64 if head else 0):
                    pred.append(tp); tot.append(el)
            q = stats(tot)
            d = max(1, math.ceil(q["p99"] / DEADLINE_MS))
            if not head:
                rows[f"prediction only ({la})"] = stats(pred)
                rows[f"prediction + alarm + BN update ({la})"] = dict(q, delay=d)
                delays["core"][la] = d
            else:
                rows[f"prediction + alarm + BN update + head update ({la})"] = dict(q, delay=d)
                delays["head"][la] = d
    return {"rows": rows, "delays": delays, "gpu_before": before, "gpu_after": gpu_load(), "precision": bb.precision,
            "includes": "one preprocessed frame to GPU, backbone, head, probabilities to CPU; not decoding/preprocessing"}


__all__ = ["Ctx", "VAL_CORR", "TTA"]
