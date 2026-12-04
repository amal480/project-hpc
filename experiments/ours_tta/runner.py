"""Runs one work unit: cells (condition, stream) x lanes over a fixed list of videos, one time step at a time.

Per video: (A) the source network runs on every needed frame -> NoAdapt features and the alarm input g_t;
(B) the causal alarm gives each step's level; (C) all lanes adapt in lockstep on the same frames; (D) the heads
(and optional head additions) run on the resulting features. (A) uses only the frame itself and (B) only g up to
t, so computing them per video before (C) is the same as doing it online (tested in tests.py).
Outputs: out/units/<uid>/series/<row>__<policy>__<cond>__<stream>__<head>.npy [steps of all videos, 21] float32,
alarm.npz, dist.npz, meta.json, and DONE.json with the config and code hashes (written last).
"""
import os
import shutil
import time

import numpy as np
import torch

import frames as Fr
from common import (OUT, POLICIES, AlarmLevel, AlarmScore, code_hash, corrupted_mask, mean_map, n_steps, obj_hash,
                    require, saved, write_json)
from engine import CNT_NAMES, Backbone, LaneGroup
from headlanes import HEAD_CNT, HeadLanes, load_heads, run_head

SEG = 64


class Ctx:
    """Everything a run needs. prep=None: frames come from `frame_fn(cond, video)` (tests)."""

    def __init__(self, dev="cuda", precision="amp", net=None, heads=None, root=None, progress=None, max_sub=400):
        if net is None:
            import extract as E
            from common import FILES
            net = E.load_tsn_resnet(os.path.join(E.DATA, "weights", "tsn_r50_k400.pth"))
            net.load_state_dict(torch.load(FILES["backbone"], map_location="cpu", weights_only=True), strict=True)
        self.dev, self.bb = dev, Backbone(net, dev, precision)
        self.heads = heads or load_heads(dev)
        self.root = root or os.path.join(OUT, "units")
        self.progress = progress or (lambda *a, **k: None)
        self.max_sub = max_sub
        self.prep, self.frame_fn = None, None
        self.mu_s = self.var_s = self.th = None       # alarm reference and thresholds
        self.fisher, self.floor = None, 0.0
        self.keep_frames = True
        self.enforce_noadapt = True                   # False only for 2-video smoke runs (recorded, not enforced)
        self.code = code_hash()

    def frames(self, conds, v):
        if self.frame_fn is not None:
            return {c: self.frame_fn(c, v) for c in conds}
        return self.prep.get(conds, v)


def lane(row, policy, cell, layers, m, beta, alpha=0.9, mode="alarm", levels=True, revert=True, rho=0.05, pct=99,
         delay=1):
    """beta = (mild, strong). mode 'always' uses beta[1] on every step after the warm-up and never reverts."""
    return {"row": row, "policy": policy, "cond": cell, "layers": layers, "m": m, "beta": list(beta), "alpha": alpha,
            "mode": mode, "levels": levels, "revert": revert and mode == "alarm", "rho": rho, "pct": pct,
            "delay": delay}


def schedule(l, level):
    """(on [T], beta [T]) for one lane from the alarm level after each step."""
    if l["mode"] == "always":
        return np.ones(len(level), bool), np.full(len(level), l["beta"][1])
    on = level > 0
    b = np.where(level == 1, l["beta"][0], l["beta"][1]) if l["levels"] else np.full(len(level), l["beta"][1])
    return on, b


def key(row, policy, cell, head="joint"):
    return f"{row}__{policy}__{cell[0]}__{cell[1]}__{head}"


class Unit:
    """Read access to a finished unit."""

    def __init__(self, root, uid):
        self.dir = os.path.join(root, uid)
        import json
        self.meta = json.load(open(os.path.join(self.dir, "meta.json")))
        self.vids = self.meta["videos"]
        self.T = [n_steps(v) for v in self.vids] if "T" not in self.meta else self.meta["T"]

    def split(self, a):
        e = np.cumsum(self.T)
        return {v: a[..., s:t, :] if a.ndim > 1 else a[s:t]
                for v, s, t in zip(self.vids, np.r_[0, e[:-1]], e)}

    def probs(self, row, policy, cell, head="joint"):
        return self.split(np.load(os.path.join(self.dir, "series", key(row, policy, cell, head) + ".npy")))

    def alarm(self, policy, rho, cell, pct=None):
        z = np.load(os.path.join(self.dir, "alarm.npz"))
        k = f"{policy}|{rho}|{cell[0]}|{cell[1]}" + ("" if pct is None else f"|{pct}")
        return self.split(z[k])

    def dist(self, row, policy, cell):
        a = np.load(os.path.join(self.dir, "dist.npz"))[key(row, policy, cell, "dist")]
        e = np.cumsum(self.T)
        return {v: a[:, s:t] for v, s, t in zip(self.vids, np.r_[0, e[:-1]], e)}


def noadapt_from_saved(ctx, cell, vids, head="joint"):
    out = {}
    for v in vids:
        c, s = cell
        f = saved("feat_last", c, v).astype(np.float32)
        if s != "persistent":
            k = corrupted_mask(len(f), s)
            f = np.where(k[:, None], f, saved("feat_last", "clean", v).astype(np.float32))
        p, _ = run_head(ctx.heads[head], torch.as_tensor(f, device=ctx.dev)[None])
        out[v] = p[0].cpu().numpy()
    return out


def run_unit(ctx, uid, vids, cells, lanes, additions=(), fresh_rows=(), track_rows=(), save_core=False,
             check_saved=True, stop_after=None, save_every=600.0):
    """additions: dicts {row, policy, cond (cell index), gru, head, alpha, delay}; they read the features of the
    lane with row 'core' of the same policy and cell. fresh_rows: rows also scored with the 3 fresh GRUs."""
    cfg = {"uid": uid, "videos": vids, "cells": cells, "lanes": lanes, "additions": list(additions),
           "fresh_rows": list(fresh_rows), "track": list(track_rows), "precision": ctx.bb.precision, "th": ctx.th,
           "floor": ctx.floor, "save_core": save_core}
    tag = {"config": obj_hash(cfg), "code": ctx.code}
    d = os.path.join(ctx.root, uid)
    done, parts, state_p = os.path.join(d, "DONE.json"), os.path.join(d, "parts"), os.path.join(d, "state.pt")
    import json
    if os.path.exists(done):
        old = json.load(open(done))
        require({k: old[k] for k in tag} == tag, f"unit {uid}: config/code hash differs from the finished unit")
        return Unit(ctx.root, uid)
    os.makedirs(parts, exist_ok=True)

    dev, bb = ctx.dev, ctx.bb
    groups = [LaneGroup(bb, lanes[s:s + ctx.max_sub]) for s in range(0, len(lanes), ctx.max_sub)]
    glanes = [[s + i for i in g.ids] for g, s in zip(groups, range(0, len(lanes), ctx.max_sub))]
    bases = sorted({c for c, _ in cells} | ({"clean"} if any(s != "persistent" for _, s in cells) else set()))
    bi = {c: i for i, c in enumerate(bases)}
    akeys = sorted({(l["policy"], l["rho"]) for l in lanes if l["mode"] == "alarm"})
    lkeys = sorted({(l["policy"], l["rho"], l["pct"]) for l in lanes if l["mode"] == "alarm"})
    scores = {(k, c): AlarmScore(ctx.mu_s, ctx.var_s, k[1]) for k in akeys for c in range(len(cells))}
    levels = {}
    for k in lkeys:
        mild = ctx.th[f"{k[0]}|{k[1]}|{k[2]}"]
        for c in range(len(cells)):
            levels[(k, c)] = AlarmLevel(mild, 2 * mild)
    core = [i for i, l in enumerate(lanes) if l["row"] == "core"]
    core_of = {(lanes[i]["policy"], lanes[i]["cond"]): j for j, i in enumerate(core)}
    fresh = [i for i, l in enumerate(lanes) if l["row"] in fresh_rows]
    hl = None
    if additions:
        al = [dict(a, src=core_of[(a["policy"], a["cond"])]) for a in additions]
        hl = HeadLanes(ctx.heads["joint"], al, dev, ctx.fisher, ctx.floor)
    need_l1 = any(l["layers"] != "all" for l in lanes)
    need_l2 = any(l["layers"] == "l34" for l in lanes)
    track = [i for i, l in enumerate(lanes) if l["row"] in track_rows]

    start, used = 0, 0.0
    if os.path.exists(state_p):
        st = torch.load(state_p, map_location="cpu", weights_only=False)
        require(st["tag"] == tag, f"unit {uid}: saved state has a different config/code hash")
        start, used = st["next"], st["seconds"]
        for g, s in zip(groups, st["groups"]):
            g.load_state_dict(s)
        if hl is not None:
            hl.load_state_dict(st["hl"])
        scores, levels = st["scores"], st["levels"]
    if ctx.prep is not None and ctx.frame_fn is None:
        ctx.prep.plan([(c, v) for v in vids[start:] for c in bases])
    t_run = last_save = time.time()
    tot = sum(n_steps_of(ctx, v) for v in vids)
    seen = sum(n_steps_of(ctx, v) for v in vids[:start])

    for vi in range(start, len(vids)):
        v = vids[vi]
        fr = ctx.frames(bases, v)
        T = len(fr[bases[0]])
        for c in bases:
            require(len(fr[c]) == T, f"step counts differ between conditions for {v}")
        # (A) source network on every frame
        sf, sg = [], []
        for c in bases:
            f_, g_ = [], []
            for s in range(0, T, 256):
                a, b = bb.source(torch.from_numpy(np.array(fr[c][s:s + 256])))
                f_.append(a); g_.append(b)
            sf.append(torch.cat(f_)); sg.append(torch.cat(g_).double().cpu().numpy())
        sf = torch.stack(sf)
        tt = np.arange(T)
        pick = np.stack([np.where(corrupted_mask(T, s), bi[c], bi.get("clean", 0)) for c, s in cells])     # [K, T]
        pick_t = torch.as_tensor(pick, device=dev)
        nf = sf[pick_t, torch.arange(T, device=dev)[None]]                                                 # [K, T, D]
        require(bool(torch.isfinite(nf).all()), f"NaN/Inf in source features ({v})")
        out = {}
        for hname in ("joint", "fresh0", "fresh1", "fresh2"):
            if hname == "joint" or fresh_rows:
                p, _ = run_head(ctx.heads[hname], nf)
                for k, cell in enumerate(cells):
                    out[key("noadapt", "none", cell, hname)] = p[k].cpu().numpy()
        # (B) alarm
        lev, alarm_out = {}, {}
        gall = np.stack(sg)
        for c, cell in enumerate(cells):
            g = gall[pick[c], tt]
            dd = {}
            for k in akeys:
                dd[k] = scores[(k, c)].video(g, k[0] == "episodic")
                alarm_out[f"{k[0]}|{k[1]}|{cell[0]}|{cell[1]}"] = dd[k]
            for k in lkeys:
                lev[(k, c)] = levels[(k, c)].video(dd[k[:2]], k[0] == "episodic")
                alarm_out[f"{k[0]}|{k[1]}|{cell[0]}|{cell[1]}|{k[2]}"] = lev[(k, c)]
        zero = np.zeros(T, np.int8)
        lane_lev = [lev[((l["policy"], l["rho"], l["pct"]), l["cond"])] if l["mode"] == "alarm" else zero for l in lanes]
        sch = [schedule(l, lane_lev[i]) for i, l in enumerate(lanes)]
        # (C) lanes
        if lanes:
            on = [torch.as_tensor(np.stack([sch[i][0] for i in ids], 1), device=dev) for ids in glanes]
            be = [torch.as_tensor(np.stack([sch[i][1] for i in ids], 1), device=dev, dtype=torch.float64) for ids in glanes]
            for g in groups:
                g.begin_video()
            n = len(lanes)
            P = np.empty((n, T, 21), np.float32)
            PF = np.empty((3, len(fresh), T, 21), np.float32)
            dist = np.empty((2, len(track), T), np.float32)
            cf = torch.empty((len(core), T, 2048), device=dev) if (additions or save_core) and core else None
            hs = {h: None for h in ("joint", "fresh0", "fresh1", "fresh2")}
            gidx = [torch.as_tensor(ids, device=dev) for ids in glanes]
            for s in range(0, T, SEG):
                e = min(T, s + SEG)
                u8 = torch.stack([torch.from_numpy(np.array(fr[c][s:e])) for c in bases]).to(dev)
                buf = torch.empty((n, e - s, 2048), device=dev)
                db = torch.empty((2, n, e - s), device=dev) if track else None
                for t in range(s, e):
                    x = bb.norm(u8[pick_t[:, t], t - s])
                    s1 = s2 = None
                    if need_l1:
                        s1, s2 = bb.low(x, 2 if need_l2 else 1)
                    for gi, g in enumerate(groups):
                        buf[gidx[gi], t - s] = g.predict(x, s1, s2)
                        if track:
                            db[:, gidx[gi], t - s] = g.distance().float()
                        g.update(on[gi][t], be[gi][t], t < 8)
                require(bool(torch.isfinite(buf).all()), f"NaN/Inf in adapted features ({uid}, {v}, steps {s}-{e})")
                p, hs["joint"] = run_head(ctx.heads["joint"], buf, hs["joint"])
                P[:, s:e] = p.cpu().numpy()
                for k in range(3 if fresh else 0):
                    p, hs[f"fresh{k}"] = run_head(ctx.heads[f"fresh{k}"], buf[fresh], hs[f"fresh{k}"])
                    PF[k, :, s:e] = p.cpu().numpy()
                if cf is not None:
                    cf[:, s:e] = buf[core]
                if track:
                    dist[:, :, s:e] = db[:, track].cpu().numpy()
            for i, l in enumerate(lanes):
                out[key(l["row"] + l.get("id", ""), l["policy"], cells[l["cond"]])] = P[i]
            for j, i in enumerate(fresh):
                l = lanes[i]
                for k in range(3):
                    out[key(l["row"] + l.get("id", ""), l["policy"], cells[l["cond"]], f"fresh{k}")] = PF[k, j]
            dout = {key(lanes[i]["row"], lanes[i]["policy"], cells[lanes[i]["cond"]], "dist"): dist[:, j]
                    for j, i in enumerate(track)}
            if save_core:
                os.makedirs(os.path.join(d, "core"), exist_ok=True)
                np.savez(os.path.join(d, "core", v + ".npz"), feats=cf.cpu().numpy(),
                         level=np.stack([lane_lev[i] for i in core]))
            # (D) additions on the core features, one step at a time
            if hl is not None:
                cl = np.stack([lane_lev[i] for i in core])
                PA = run_additions(hl, cf, cl)
                for j, a in enumerate(additions):
                    out[key(a["row"], a["policy"], cells[a["cond"]])] = PA[j]
        else:
            dout = {}
        tmp = os.path.join(parts, v + ".tmp.npz")
        np.savez(tmp, **{"P|" + k: x for k, x in out.items()}, **{"A|" + k: x for k, x in alarm_out.items()},
                 **{"D|" + k: x for k, x in dout.items()})
        os.replace(tmp, os.path.join(parts, v + ".npz"))
        del fr
        if ctx.prep is not None and ctx.frame_fn is None:
            ctx.prep.done(bases, v, delete=not ctx.keep_frames)
        seen += T
        ctx.progress(uid, seen / tot, used + time.time() - t_run)
        stop = stop_after is not None and vi + 1 == stop_after
        if stop or (time.time() - last_save > save_every and vi + 1 < len(vids)):
            torch.save({"tag": tag, "next": vi + 1, "seconds": used + time.time() - t_run,
                        "groups": [g.state_dict() for g in groups], "hl": None if hl is None else hl.state_dict(),
                        "scores": scores, "levels": levels}, state_p + ".tmp")
            os.replace(state_p + ".tmp", state_p)
            last_save = time.time()
            if stop:
                return None

    # consolidate: one file per series
    series = {}
    for v in vids:
        z = np.load(os.path.join(parts, v + ".npz"))
        for k in z.files:
            series.setdefault(k, []).append(z[k])
    sd = os.path.join(d, "series")
    os.makedirs(sd, exist_ok=True)
    for k in [k for k in series if k.startswith("P|")]:
        np.save(os.path.join(sd, k[2:] + ".npy"), np.concatenate(series.pop(k)))
    np.savez(os.path.join(d, "alarm.npz"), **{k[2:]: np.concatenate(x) for k, x in series.items() if k[0] == "A"})
    np.savez(os.path.join(d, "dist.npz"), **{k[2:]: np.concatenate(x, 1) for k, x in series.items() if k[0] == "D"})
    cnt = []
    for g, ids in zip(groups, glanes):
        c = g.cnt.cpu().numpy()
        cnt += [(i, dict(zip(CNT_NAMES, map(int, c[j])))) for j, i in enumerate(ids)]
    cnt = [dict(lanes[i], counters=x) for i, x in sorted(cnt, key=lambda q: q[0])]
    hcnt = [] if hl is None else [dict(a, counters=dict(zip(HEAD_CNT, map(int, c))))
                                  for a, c in zip(additions, hl.cnt.cpu().numpy())]
    write_json(os.path.join(d, "meta.json"), dict(cfg, T=[n_steps_of(ctx, v) for v in vids], lane_counters=cnt,
                                                  head_counters=hcnt))
    u, chk = Unit(ctx.root, uid), {}
    if check_saved:
        for cell in cells:
            a = mean_map(u.probs("noadapt", "none", cell), vids)
            b = mean_map(noadapt_from_saved(ctx, cell, vids), vids)
            chk["|".join(cell)] = {"live": a, "saved": b}
            require(abs(a - b) <= 0.1 or not ctx.enforce_noadapt, f"unit {uid}: live NoAdapt {a:.3f} vs features_b {b:.3f} for {cell}")
    write_json(done, dict(tag, seconds=used + time.time() - t_run, noadapt_check=chk,
                          finished=time.strftime("%F %T")))
    shutil.rmtree(parts)
    if os.path.exists(state_p):
        os.remove(state_p)
    return u


def n_steps_of(ctx, v):
    return ctx.nsteps(v) if hasattr(ctx, "nsteps") else n_steps(v)


def run_additions(hl, feats, levels):
    """feats [nsrc, T, 2048] (GPU), levels [nsrc, T] -> probabilities [R, T, 21] (numpy)."""
    hl.begin_video()
    T, out = feats.shape[1], []
    for s in range(0, T, 256):
        out.append(torch.stack([hl.step(feats[:, t], levels[:, t]) for t in range(s, min(T, s + 256))], 1).cpu())
    return torch.cat(out, 1).numpy()


def additions_on_saved(ctx, units, vids, additions_fn):
    """Offline additions on saved core features: units = finished units saved with save_core=True.
    additions_fn(cells, core lanes) -> additions. Yields (unit, additions, {row index: {video: probs}}, counters)."""
    for u in units:
        lanes, cells = u.meta["lanes"], [tuple(c) for c in u.meta["cells"]]
        core = [l for l in lanes if l["row"] == "core"]
        adds = additions_fn(cells, core)
        at = {(l["policy"], l["cond"]): j for j, l in enumerate(core)}
        hl = HeadLanes(ctx.heads["joint"], [dict(a, src=at[(a["policy"], a["cond"])]) for a in adds], ctx.dev,
                       ctx.fisher, ctx.floor)
        res = [{} for _ in adds]
        for v in vids:
            z = np.load(os.path.join(u.dir, "core", v + ".npz"))
            P = run_additions(hl, torch.as_tensor(z["feats"], device=ctx.dev), z["level"])
            for j in range(len(adds)):
                res[j][v] = P[j]
        yield u, adds, res, [dict(zip(HEAD_CNT, map(int, c))) for c in hl.cnt.cpu().numpy()]


__all__ = ["Ctx", "Unit", "run_unit", "lane", "key", "POLICIES", "Fr"]
