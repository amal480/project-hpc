"""Packed episodic runner (relaunch of 2026-12-04): same unit, rows and outputs as runner2.run_unit, without padding.

runner2 ran videos in waves; inside a wave every lane stepped until the longest video ended, so ~45% of the work was
padding. Here a fixed set of S slots (lane = slot x row, S = lane_cap // rows) steps through time, and a slot is
refilled with the next video at the step after its video ends. The slot plan is computed in advance from the known
step counts: videos longest first (ties by name), each to the slot that frees first (ties: lowest slot).

When a video enters a slot, at its first step t_local = 0: its lanes get an episodic BN reset (LaneGroup.reset_lanes:
T = S, beta = 0, pending update cancelled), its GRU state is set to zero, its alarm and level counters start fresh
(computed per video, as in runner2), and its warm-up (t_local < 8) is a per-lane mask. Lanes never share statistics,
so a lane's outputs depend only on its own video: packing changes which other lanes share a forward call, not the
result (Stage 0 check 7 shows this numerically, <= 1e-3). The head runs one step at a time (GRU state carried).

Per-video BN counters cover the video's own steps (read and zeroed when it ends). A crashed unit restarts from the
beginning (no mid-unit resume).
"""
import heapq
import os
import time

import numpy as np
import torch

from c2 import WARM, RHO, AlarmLevel, AlarmScore, code_hash, corrupted_mask, jload, obj_hash, require
from engine import CNT_NAMES, LaneGroup
from runner2 import finish_unit, schedule

SEG = 64


def plan_slots(vids, nsteps, S, order=None):
    """[(video, slot, start)], total steps. order: video order (default: longest first, ties by name)."""
    order = order or sorted(vids, key=lambda v: (-nsteps(v), v))
    free = [(0, s) for s in range(S)]
    heapq.heapify(free)
    plan = []
    for v in order:
        t0, s = heapq.heappop(free)
        plan.append((v, s, t0))
        heapq.heappush(free, (t0 + nsteps(v), s))
    return plan, max(t for t, _ in free)


def _prepare(ctx, v, cond, stream, bases, rows, names, pcts):
    """Frames, NoAdapt probabilities, alarm and per-row schedules of one video (as runner2's steps A and B)."""
    bb, dev = ctx.bb, ctx.dev
    Tv = ctx.nsteps(v)
    fr = ctx.frames(bases, v)
    for b in bases:
        require(len(fr[b]) == Tv, f"{v} {b}: {len(fr[b])} frames, expected {Tv}")
    k = corrupted_mask(Tv, stream)
    fs, gs = {}, {}
    for b in bases:
        f_, g_ = [], []
        for s in range(0, Tv, 256):
            a, g = bb.source(torch.from_numpy(np.array(fr[b][s:s + 256])))
            f_.append(a)
            g_.append(g)
        fs[b], gs[b] = torch.cat(f_), torch.cat(g_).double().cpu().numpy()
    kt = torch.as_tensor(k, device=dev)[:, None]
    nof = torch.where(kt, fs[cond], fs.get("clean", fs[cond]))
    require(bool(torch.isfinite(nof).all()), f"NaN/Inf in source features ({v})")
    g = np.where(k[:, None], gs[cond], gs.get("clean", gs[cond]))
    from runner2 import run_head
    p, _ = run_head(ctx, nof[None])
    out = {f"{v}|noadapt": p[0].cpu().numpy().astype(np.float32 if ctx.fp32_probs else np.float16)}
    dd = AlarmScore(ctx.mu_s, ctx.var_s, RHO).video(g, True)
    out[f"{v}|d"] = dd.astype(np.float32)
    for q in pcts:
        out[f"{v}|level{q}"] = AlarmLevel(ctx.th[q], 2 * ctx.th[q]).video(dd, True)
    on, be = [], []
    for n in names:
        r = rows[n]
        lv = out[f"{v}|level{r['pct']}"] if r["mode"] == "alarm" else np.zeros(Tv, np.int8)
        o, b = schedule(r, lv)
        on.append(o)
        be.append(b)
    return {"T": Tv, "fr": fr, "k": k, "on": np.stack(on, 1), "be": np.stack(be, 1), "out": out}


@torch.no_grad()
def run_unit(ctx, uid, vids, cell, rows, track_dist=True, order=None, slots=None, extra=None):
    """Same interface and outputs as runner2.run_unit. order / slots: only for Stage 0 check 7 (other video order,
    other lane assignment); the results must not depend on them."""
    cond, stream = cell
    names = list(rows)
    R = len(names)
    cfg = {"uid": uid, "model": ctx.model, "videos": list(vids), "cell": list(cell), "rows": rows,
           "mu_s": obj_hash(np.round(ctx.mu_s, 12).tolist()), "var_s": obj_hash(np.round(ctx.var_s, 12).tolist()),
           "th": ctx.th, "precision": ctx.bb.precision}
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
    starts = {}                                        # global step -> [(slot, video)]
    for v, s, t0 in plan:
        starts.setdefault(t0, []).append((s, v))
    bases = sorted({cond} | ({"clean"} if stream != "persistent" else set()))
    if ctx.prep is not None and ctx.frame_fn is None:
        ctx.prep.plan([(b, v) for v, _, _ in sorted(plan, key=lambda x: (x[2], x[1])) for b in bases])
    need_low = any(r["layers"] != "all" for r in rows.values())
    pcts = sorted({r["pct"] for r in rows.values() if r["mode"] == "alarm"} | {"99"})
    lanes = []
    for s in range(S):
        for n in names:
            r = rows[n]
            lanes.append({"cond": s, "layers": r["layers"], "m": r["m"], "alpha": r["alpha"], "revert": r["revert"],
                          "delay": r["delay"], "policy": "episodic", "prior_n": r.get("prior_n", 0)})
    L = S * R
    G = LaneGroup(bb, lanes)
    G.begin_video()
    ids = torch.as_tensor(G.ids, device=dev)
    pos = {li: k for k, li in enumerate(G.ids)}                          # lane -> position in the group
    gpos = [[pos[s * R + j] for j in range(R)] for s in range(S)]
    pdt = np.float32 if ctx.fp32_probs else np.float16
    T = {v: ctx.nsteps(v) for v in vids}
    by_slot = [sorted((t0, v) for v, s_, t0 in plan if s_ == s) for s in range(S)]
    z, act = {}, {}                                    # act: video -> {slot, start, info, probs, dist, cnt}
    h = torch.zeros((1, L, ctx.head.gru.hidden_size), device=dev)
    t0 = time.time()
    tot = sum(T.values())
    seen, shape = 0, None
    for s0 in range(0, Tend, SEG):
        e0 = min(Tend, s0 + SEG)
        n_ = e0 - s0
        # videos present in this segment (prepared when first needed)
        segv = [[] for _ in range(S)]
        for s in range(S):
            for st, v in by_slot[s]:
                if st < e0 and st + T[v] > s0:
                    segv[s].append((st, v))
                    if v not in act:
                        info = _prepare(ctx, v, cond, stream, bases, rows, names, pcts)
                        act[v] = {"slot": s, "start": st, "info": info, "probs": np.empty((T[v], R, 21), pdt),
                                  "dist": np.empty((2, R, T[v]), np.float16) if track_dist else None}
        on = np.zeros((n_, L), bool)
        be = np.zeros((n_, L))
        warm = np.ones((n_, L), bool)                  # idle lanes: no change
        prior = np.zeros((n_, L), bool)
        reset = np.zeros((n_, S), bool)
        tl_of = np.full((n_, S), -1, np.int64)
        v_of = [[None] * S for _ in range(n_)]
        last = [[] for _ in range(n_)]                 # (slot, video) whose last step is j
        seg = None
        for s in range(S):
            for st, v in segv[s]:
                info = act[v]["info"]
                fr = info["fr"]
                for g in range(max(s0, st), min(e0, st + T[v])):
                    j, tl = g - s0, g - st
                    tl_of[j, s], v_of[j][s] = tl, v
                    sl = slice(s * R, (s + 1) * R)
                    on[j, sl], be[j, sl] = info["on"][tl], info["be"][tl]
                    warm[j, sl] = tl < WARM
                    prior[j, sl] = tl >= WARM
                    reset[j, s] = tl == 0
                    if tl == T[v] - 1:
                        last[j].append((s, v))
                    f = fr[cond][tl] if info["k"][tl] else fr["clean"][tl]
                    if seg is None:
                        shape = f.shape
                        seg = np.zeros((S, n_) + shape, np.uint8)
                    seg[s, j] = f
        u8 = torch.from_numpy(seg if seg is not None else np.zeros((S, n_) + shape, np.uint8)).to(dev)
        g_ = lambda a, dt=torch.bool: torch.as_tensor(a, device=dev, dtype=dt)   # noqa: E731
        on_t, be_t = g_(on)[:, ids], g_(be, torch.float64)[:, ids]
        warm_t, prior_t = g_(warm)[:, ids], g_(prior)[:, ids]
        rs_t = g_(np.repeat(reset, R, axis=1))
        rs_g = rs_t[:, ids]
        Pb = torch.empty((L, n_, 21), device=dev)
        db = torch.empty((2, L, n_), device=dev) if track_dist else None
        for j in range(n_):
            if reset[j].any():
                G.reset_lanes(rs_g[j])
                h[:, rs_t[j]] = 0
            x = bb.norm(u8[:, j])
            s1 = s2 = None
            if need_low:
                s1, s2 = bb.low(x, 2)
            f = torch.empty((L, 2048), device=dev)
            f[ids] = G.predict(x, s1, s2, prior_t[j] if G.has_prior else None)
            if track_dist:
                db[:, ids, j] = G.distance().float()
            G.update(on_t[j], be_t[j], warm_t[j])
            lg, h = ctx.head(((f - ctx.mu) / ctx.sd)[:, None], h)
            Pb[:, j] = lg[:, 0].float().softmax(-1)
            for s, v in last[j]:                       # counters of the video's own steps
                act[v]["cnt"] = G.cnt[gpos[s]].cpu().numpy()
                G.cnt[gpos[s]] = 0
        require(bool(torch.isfinite(Pb).all()), f"NaN/Inf in probabilities ({uid}, steps {s0}-{e0})")
        Pc = (Pb if ctx.fp32_probs else Pb.half()).cpu().numpy()
        Dc = db.half().cpu().numpy() if track_dist else None
        for s in range(S):
            for st, v in segv[s]:
                a_, b_ = max(s0, st), min(e0, st + T[v])
                act[v]["probs"][a_ - st:b_ - st] = Pc[s * R:(s + 1) * R, a_ - s0:b_ - s0].transpose(1, 0, 2)
                if track_dist:
                    act[v]["dist"][:, :, a_ - st:b_ - st] = Dc[:, s * R:(s + 1) * R, a_ - s0:b_ - s0]
                if st + T[v] <= e0:                    # finished: write out, release its frames
                    A = act.pop(v)
                    for jn, n in enumerate(names):
                        z[f"{v}|{n}"] = A["probs"][:, jn]
                        z[f"{v}|cnt|{n}"] = A["cnt"][jn]
                        if track_dist:
                            z[f"{v}|dist|{n}"] = A["dist"][:, jn]
                    z.update(A["info"]["out"])
                    if ctx.prep is not None and ctx.frame_fn is None:
                        ctx.prep.done(bases, v, delete=not ctx.keep_frames)
                    seen += T[v]
        ctx.progress(uid, seen / tot, time.time() - t0)
    require(not act, "videos left unfinished in the slot plan")
    require(all(f"{v}|noadapt" in z for v in vids), "missing video outputs")
    used = sum(ctx.nsteps(v) for v in vids)
    ex = {"packing": "slots refilled at video end", "slots": S, "lanes": L, "slot_steps": Tend * S,
          "fill": used / (Tend * S)}
    ex.update(extra or {})
    finish_unit(ctx, d, z, vids, names, pcts, cell, cfg, tag, track_dist, t0, ex)
    return d


_ = CNT_NAMES
