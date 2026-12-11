"""(Copied from ours_tta3/code/runner4.py; changes: imports from c5; the source pass also returns the layer2/3 alarm
inputs (alarm5.source_ml, NoAdapt features bitwise as before); per-row N from alarm5.schedule (levels or smooth, layer1
or multi-layer alarm); alarm.npz also stores r and level_ml. engine3.MixGroup unchanged.)
Also: the per-video step counters are copied before G.cnt is zeroed (on CPU .cpu() returned a view).
Packed episodic runner for version 2 (same slot plan as group 1's runner3: videos longest first, each to the slot
that frees first; a slot is refilled at the step after its video ends).

One unit = (model, condition, videos, rows). Per video (before its lanes step): the source pass gives the NoAdapt
features/probabilities and the alarm input g_t (layer1 mean/std of the UNADAPTED model), then group 1's AlarmScore /
AlarmLevel (99th percentile) give the level after every step, and c3.n_schedule turns it into N per step and row.
When a video enters a slot: its lanes' T is reset to the source, its GRU state is set to zero, its warm-up starts.
Lanes never share statistics, so packing does not change any result (unit tests: batched lanes == single lane).
"""
import heapq
import os
import time

import numpy as np
import torch

from c5 import (WARM, RHO, AlarmLevel, AlarmScore, CheckFailed, code_hash, corrupted_mask, jdump, jload, n_schedule,
                obj_hash, require, score)
from engine3 import CNT, MixGroup
from alarm5 import levels, ml_scores, schedule, source_ml
from c5 import LAYERS

SEG = 64
LANE_CAP = 240


def plan_slots(vids, nsteps, S, order=None):
    order = order or sorted(vids, key=lambda v: (-nsteps(v), v))
    free = [(0, s) for s in range(S)]
    heapq.heapify(free)
    plan = []
    for v in order:
        t0, s = heapq.heappop(free)
        plan.append((v, s, t0))
        heapq.heappush(free, (t0 + nsteps(v), s))
    return plan, max(t for t, _ in free)


@torch.no_grad()
def run_head(ctx, f, state=None):
    lg, h = ctx.head((f - ctx.mu) / ctx.sd, state)
    return lg.float().softmax(-1), h


def _prepare(ctx, v, cond, stream, bases, rows, names):
    bb, dev = ctx.bb, ctx.dev
    Tv = ctx.nsteps(v)
    fr = ctx.frames(bases, v)
    for b in bases:
        require(len(fr[b]) == Tv, f"{v} {b}: {len(fr[b])} frames, expected {Tv}")
    k = corrupted_mask(Tv, stream)
    require(bases == [cond], "ours_tta5 runs persistent streams only")
    fs, gm = {}, {l: [] for l in LAYERS}
    f_ = []
    for s in range(0, Tv, 256):
        a, g = source_ml(bb, torch.from_numpy(np.array(fr[cond][s:s + 256])))
        f_.append(a)
        for l in LAYERS:
            gm[l].append(g[l])
    fs[cond] = torch.cat(f_)
    gml = {l: torch.cat(gm[l]).double().cpu().numpy() for l in LAYERS}
    gs = {cond: gml["layer1"]}
    kt = torch.as_tensor(k, device=dev)[:, None]
    nof = torch.where(kt, fs[cond], fs.get("clean", fs[cond]))
    require(bool(torch.isfinite(nof).all()), f"NaN/Inf in source features ({v})")
    g = np.where(k[:, None], gs[cond], gs.get("clean", gs[cond]))
    p, _ = run_head(ctx, nof[None])
    out = {f"{v}|noadapt": p[0].cpu().numpy().astype(np.float32 if ctx.fp32_probs else np.float16)}
    dd = AlarmScore(ctx.mu_s, ctx.var_s, RHO).video(g, True)
    _, rr = ml_scores(gml, ctx.ml)
    if getattr(ctx, "force_scores", None) is not None:  # unit tests only
        fsd = ctx.force_scores(v, Tv)
        dd, rr = np.asarray(fsd.get("d", dd), np.float64), np.asarray(fsd.get("r", rr), np.float64)
    l1_th = (ctx.th["99"], 2 * ctx.th["99"]) if getattr(ctx, "l1_th", None) is None else ctx.l1_th
    ml_th = (ctx.ml["mild"], ctx.ml["strong"])
    lv = levels(dd, *l1_th)
    lvm = levels(rr, *ml_th)
    out[f"{v}|d"] = dd.astype(np.float32)
    out[f"{v}|level99"] = lv
    out[f"{v}|r"] = rr.astype(np.float32)
    out[f"{v}|level_ml"] = lvm
    info = {"level99": lv, "d": dd, "l1_th": l1_th, "level_ml": lvm, "r": rr, "ml_th": ml_th}
    N = np.stack([schedule(rows[n], info) for n in names], 1)          # [T, rows]
    require(np.isfinite(N).all(), f"non-finite N in the schedule ({v})")
    return {"T": Tv, "fr": fr, "k": k, "N": N, "out": out}


@torch.no_grad()
def run_unit(ctx, uid, vids, cell, rows, order=None, slots=None, extra=None):
    cond, stream = cell
    names = list(rows)
    R = len(names)
    cfg = {"uid": uid, "model": ctx.model, "videos": list(vids), "cell": list(cell), "rows": rows,
           "mu_s": obj_hash(np.round(ctx.mu_s, 12).tolist()), "var_s": obj_hash(np.round(ctx.var_s, 12).tolist()),
           "th": ctx.th, "precision": ctx.bb.precision, "l1_th": getattr(ctx, "l1_th", None),
           "ml": {"sha": getattr(ctx, "ml_sha", None), "mild": ctx.ml["mild"], "p99": {l: ctx.ml[l]["p99"] for l in LAYERS}}}
    tag = {"config": obj_hash(cfg), "code": code_hash()}
    d = os.path.join(ctx.root, uid)
    done = os.path.join(d, "DONE.json")
    if os.path.exists(done):
        old = jload(done)
        require(old["config"] == tag["config"] and old["code"] == tag["code"], f"unit {uid}: config or code hash differs from the finished unit")
        return d
    os.makedirs(d, exist_ok=True)
    dev, bb = ctx.dev, ctx.bb
    S = slots or max(1, min(len(vids), ctx.lane_cap // max(1, R)))
    plan, Tend = plan_slots(vids, ctx.nsteps, S, order)
    bases = sorted({cond} | ({"clean"} if stream != "persistent" else set()))
    if ctx.prep is not None and ctx.frame_fn is None:
        ctx.prep.plan([(b, v) for v, _, _ in sorted(plan, key=lambda x: (x[2], x[1])) for b in bases])
    lanes = [{"cond": s, "average": rows[n]["target"] == "average"} for s in range(S) for n in names]  # all "frame"
    L = S * R
    G = MixGroup(bb, lanes)
    pdt = np.float32 if ctx.fp32_probs else np.float16
    T = {v: ctx.nsteps(v) for v in vids}
    by_slot = [sorted((t0, v) for v, s_, t0 in plan if s_ == s) for s in range(S)]
    z, act = {}, {}
    h = torch.zeros((1, L, ctx.head.gru.hidden_size), device=dev)
    t0 = time.time()
    tot = sum(T.values())
    seen, shape = 0, None
    for s0 in range(0, Tend, SEG):
        e0 = min(Tend, s0 + SEG)
        n_ = e0 - s0
        segv = [[] for _ in range(S)]
        for s in range(S):
            for st, v in by_slot[s]:
                if st < e0 and st + T[v] > s0:
                    segv[s].append((st, v))
                    if v not in act:
                        act[v] = {"slot": s, "start": st, "info": _prepare(ctx, v, cond, stream, bases, rows, names),
                                  "probs": np.empty((T[v], R, 21), pdt)}
        Nn = np.zeros((n_, L))
        upd = np.zeros((n_, L), bool)
        reset = np.zeros((n_, S), bool)
        last = [[] for _ in range(n_)]
        seg = None
        for s in range(S):
            for st, v in segv[s]:
                info = act[v]["info"]
                fr = info["fr"]
                for g in range(max(s0, st), min(e0, st + T[v])):
                    j, tl = g - s0, g - st
                    sl = slice(s * R, (s + 1) * R)
                    Nn[j, sl] = info["N"][tl]
                    upd[j, sl] = tl >= WARM
                    reset[j, s] = tl == 0
                    if tl == T[v] - 1:
                        last[j].append((s, v))
                    f = fr[cond][tl] if info["k"][tl] else fr["clean"][tl]
                    if seg is None:
                        shape = f.shape
                        seg = np.zeros((S, n_) + shape, np.uint8)
                    seg[s, j] = f
        u8 = torch.from_numpy(seg if seg is not None else np.zeros((S, n_) + shape, np.uint8)).to(dev)
        N_t = torch.as_tensor(Nn, device=dev, dtype=torch.float64)
        up_t = torch.as_tensor(upd, device=dev)
        rs_t = torch.as_tensor(np.repeat(reset, R, axis=1), device=dev)
        Pb = torch.empty((L, n_, 21), device=dev)
        for j in range(n_):
            if reset[j].any():
                G.reset_lanes(rs_t[j])
                h[:, rs_t[j]] = 0
            G.set_step(N_t[j], up_t[j])
            f = G.predict(bb.norm(u8[:, j]))
            lg, h = ctx.head(((f - ctx.mu) / ctx.sd)[:, None], h)
            Pb[:, j] = lg[:, 0].float().softmax(-1)
            for s, v in last[j]:
                act[v]["cnt"] = G.cnt[s * R:(s + 1) * R].cpu().numpy().copy()   # copy: on CPU .cpu() shares memory with G.cnt
                G.cnt[s * R:(s + 1) * R] = 0
        require(bool(torch.isfinite(Pb).all()), f"NaN/Inf in probabilities ({uid}, steps {s0}-{e0})")
        Pc = (Pb if ctx.fp32_probs else Pb.half()).cpu().numpy()
        for s in range(S):
            for st, v in segv[s]:
                a_, b_ = max(s0, st), min(e0, st + T[v])
                act[v]["probs"][a_ - st:b_ - st] = Pc[s * R:(s + 1) * R, a_ - s0:b_ - s0].transpose(1, 0, 2)
                if st + T[v] <= e0:
                    A = act.pop(v)
                    for jn, n in enumerate(names):
                        z[f"{v}|{n}"] = A["probs"][:, jn]
                        z[f"{v}|cnt|{n}"] = A["cnt"][jn]
                    z.update(A["info"]["out"])
                    if ctx.prep is not None and ctx.frame_fn is None:
                        ctx.prep.done(bases, v, delete=not ctx.keep_frames)
                    seen += T[v]
        ctx.progress(uid, seen / tot, time.time() - t0)
    require(not act, "videos left unfinished in the slot plan")
    used = sum(T.values())
    ex = {"packing": "slots refilled at video end", "slots": S, "lanes": L, "fill": used / (Tend * S)}
    ex.update(extra or {})
    finish_unit(ctx, d, z, vids, names, cell, cfg, tag, t0, ex)
    return d


def finish_unit(ctx, d, z, vids, names, cell, cfg, tag, t0, extra):
    """Consolidate (videos in sorted name order, same files as group 1) and check live NoAdapt against the saved
    features (limit 0.1 mAP, group-1 rule)."""
    cond, stream = cell
    uid = cfg["uid"]
    vs = sorted(vids)
    os.makedirs(os.path.join(d, "probs"), exist_ok=True)
    for n in ["noadapt"] + names:
        np.save(os.path.join(d, "probs", n + ".npy"), np.concatenate([z[f"{v}|{n}"] for v in vs]))
    np.savez(os.path.join(d, "alarm.npz"), **{k: np.concatenate([z[f"{v}|{k}"] for v in vs]) for k in ("d", "level99", "r", "level_ml")})
    counters = {n: dict(zip(CNT, map(int, sum(z[f"{v}|cnt|{n}"] for v in vs)))) for n in names}
    a = b = None
    if ctx.check_noadapt:
        live = {v: z[f"{v}|noadapt"].astype(np.float32) for v in vs}
        savedp = {}
        for v in vs:
            f = ctx.saved(ctx.model, cond, v).astype(np.float32)
            p, _ = run_head(ctx, torch.as_tensor(f, device=ctx.dev)[None])
            savedp[v] = p[0].cpu().numpy()
        a, b = score(live, vs)["mAP"], score(savedp, vs)["mAP"]
        if ctx.enforce_noadapt:
            require(abs(a - b) <= 0.1, f"unit {uid}: live NoAdapt {a:.3f} vs saved features {b:.3f} (limit 0.1)")
    jdump(os.path.join(d, "meta.json"), dict(cfg, T={v: ctx.nsteps(v) for v in vs}, counters=counters,
                                            noadapt_live=a, noadapt_saved=b, **extra))
    jdump(os.path.join(d, "DONE.json"), dict(tag, seconds=time.time() - t0, noadapt_live=a, noadapt_saved=b,
                                             finished=time.strftime("%F %T"), **{k: extra[k] for k in ("gpu",) if k in extra}))


_ = CheckFailed
