"""Episodic runner (tta.md): one unit = (model, one cell = (condition, stream), videos, rows).

Every video is its own stream: BN state, alarm and GRU memory start fresh at its first step. So videos run in
parallel "waves" (sorted by length); each lane = (video slot, row) with its own BN statistics (engine.LaneGroup,
statistics never shared). Per wave: (A) the source network on every frame -> NoAdapt features and the alarm input
g_t (layer1 mean/std of the source pass, never touched by adaptation); (B) the causal alarm per video; (C) all lanes
step through time in lockstep (predict with D, then update); (D) the fixed head (GRU state carried) on the features.
(A) depends only on each frame and (B) only on g up to t, so computing them per video before (C) equals running them
online (tests2.py). Waves are independent, so a crash resumes at the first unfinished wave.
"""
import os
import shutil
import time

import numpy as np
import torch

from c2 import (DEADLINE_MS, LANE_CAP, M, ALPHA, WARM, RHO, AlarmLevel, AlarmScore, CheckFailed, code_hash,
                corrupted_mask, jdump, jload, n_steps, obj_hash, require, saved_feat, score)
from engine import CNT_NAMES, Backbone, LaneGroup

SEG = 64
_ = (DEADLINE_MS, CheckFailed)


def load_model(path, dev, precision="fp32_strict"):
    """(backbone wrapper, head, mu, sd) of a joint-training model directory. precision 'fp32_strict' = float32 with
    TF32 off for convolutions and matmuls, no autocast (tta.md answer of 2026-12-04)."""
    import extract as E
    from train_eval import GRUHead
    net = E.load_tsn_resnet(os.path.join(E.DATA, "weights", "tsn_r50_k400.pth"))
    net.load_state_dict(torch.load(os.path.join(path, "backbone.pt"), map_location="cpu", weights_only=True), strict=True)
    head = GRUHead(2048, 21)
    head.load_state_dict(torch.load(os.path.join(path, "head.pt"), map_location="cpu", weights_only=True), strict=True)
    z = np.load(os.path.join(path, "norm.npz"))
    return (Backbone(net, dev, precision), head.eval().to(dev), torch.tensor(z["mu"], device=dev),
            torch.tensor(z["sd"], device=dev))


class Ctx:
    def __init__(self, model_name, model_path, dev="cuda", precision="fp32_strict", root=None, progress=None, loaded=None):
        self.model = model_name
        self.bb, self.head, self.mu, self.sd = loaded or load_model(model_path, dev, precision)
        self.dev = dev
        self.root = root
        self.progress = progress or (lambda *a, **k: None)
        self.lane_cap = LANE_CAP
        self.prep = self.frame_fn = None
        self.mu_s = self.var_s = None
        self.th = {}                       # {"99": mild, "95": mild}
        self.enforce_noadapt = True        # False only in smoke tests on 2 videos (computed, not enforced)
        self.check_noadapt = True          # False only in unit tests on synthetic, unlabelled videos
        self.keep_frames = False
        self.fp32_probs = False            # True only for the batched-vs-batch-1 check (no float16 rounding)
        self.nsteps = n_steps
        self.saved = saved_feat

    def frames(self, conds, v):
        if self.frame_fn is not None:
            return {c: self.frame_fn(c, v) for c in conds}
        return self.prep.get(conds, v)


def row_defs(beta, delays, sensitivity):
    """Rows of tta.md section 4. beta = frozen (mild, strong) pair for Ours."""
    other = [0.25, 0.5] if list(beta) == [0.5, 1.0] else [0.5, 1.0]
    ours = dict(layers="all", m=M, alpha=ALPHA, pct="99", beta=list(beta), mode="alarm", levels=True, revert=True)
    R = {"ema": dict(ours, mode="always", beta=[1.0, 1.0], revert=False),
         "prior": dict(ours, mode="always", beta=[0.5, 0.5], revert=False),
         "ours": ours,
         "ours_no_levels": dict(ours, levels=False, beta=[1.0, 1.0]),
         "ours_no_revert": dict(ours, revert=False),
         # BN-prior N=16 (Schneider et al. 2020), single-sample setting: after the warm-up every step normalises with
         # D = (16 S + F_t) / 17 from mixed moments, F_t = the current frame's own moments; no alarm, no revert
         "bnprior16": dict(ours, mode="bnprior", prior_n=16, beta=[0.0, 0.0], revert=False)}
    if sensitivity:
        R.update({"sens_layers34": dict(ours, layers="l34"), "sens_m0.01": dict(ours, m=0.01),
                  "sens_p95": dict(ours, pct="95"), "sens_alpha0.98": dict(ours, alpha=0.98),
                  "sens_beta_other": dict(ours, beta=other)})
    for r in R.values():
        r["delay"] = int(delays[r["layers"]])
    return R


def schedule(r, level):
    """(on [T], beta [T]) from the alarm level after each step. 'always': on after the warm-up, beta = beta[1]."""
    if r["mode"] == "bnprior":
        return np.zeros(len(level), bool), np.zeros(len(level))
    if r["mode"] == "always":
        return np.ones(len(level), bool), np.full(len(level), r["beta"][1])
    on = level > 0
    return on, (np.where(level == 1, r["beta"][0], r["beta"][1]) if r["levels"] else np.full(len(level), r["beta"][1]))


@torch.no_grad()
def run_head(ctx, f, state=None):
    lg, h = ctx.head((f - ctx.mu) / ctx.sd, state)
    return lg.float().softmax(-1), h


def run_unit(ctx, uid, vids, cell, rows, stop_after_wave=None, track_dist=True):
    cond, stream = cell
    names = list(rows)
    cfg = {"uid": uid, "model": ctx.model, "videos": list(vids), "cell": list(cell), "rows": rows,
           "mu_s": obj_hash(np.round(ctx.mu_s, 12).tolist()), "var_s": obj_hash(np.round(ctx.var_s, 12).tolist()),
           "th": ctx.th, "precision": ctx.bb.precision}
    tag = {"config": obj_hash(cfg), "code": code_hash()}
    d = os.path.join(ctx.root, uid)
    done, parts = os.path.join(d, "DONE.json"), os.path.join(d, "parts")
    if os.path.exists(done):
        old = jload(done)
        require(old["config"] == tag["config"] and old["code"] == tag["code"], f"unit {uid}: config or code hash differs from the finished unit")
        return d
    os.makedirs(parts, exist_ok=True)
    dev, bb = ctx.dev, ctx.bb
    order = sorted(vids, key=lambda v: (-ctx.nsteps(v), v))
    V = max(1, ctx.lane_cap // max(1, len(names)))
    waves = [order[i:i + V] for i in range(0, len(order), V)]
    bases = sorted({cond} | ({"clean"} if stream != "persistent" else set()))
    if ctx.prep is not None and ctx.frame_fn is None:
        ctx.prep.plan([(b, v) for w in waves for v in w for b in bases])
    need_low = any(r["layers"] != "all" for r in rows.values())
    pcts = sorted({r["pct"] for r in rows.values() if r["mode"] == "alarm"} | {"99"})
    t0 = time.time()
    tot = sum(ctx.nsteps(v) for v in vids)
    seen = 0
    for wi, wv in enumerate(waves):
        part = os.path.join(parts, f"wave{wi:03d}.npz")
        if os.path.exists(part):
            seen += sum(ctx.nsteps(v) for v in wv)
            continue
        T = [ctx.nsteps(v) for v in wv]
        Tm = max(T)
        fr, nof, out = {}, {}, {}
        for v, Tv in zip(wv, T):
            fr[v] = ctx.frames(bases, v)
            for b in bases:
                require(len(fr[v][b]) == Tv, f"{v} {b}: {len(fr[v][b])} frames, expected {Tv}")
            # (A) source pass on every needed frame; stream composition
            k = corrupted_mask(Tv, stream)
            fs, gs = {}, {}
            for b in bases:
                f_, g_ = [], []
                for s in range(0, Tv, 256):
                    a, g = bb.source(torch.from_numpy(np.array(fr[v][b][s:s + 256])))
                    f_.append(a); g_.append(g)
                fs[b], gs[b] = torch.cat(f_), torch.cat(g_).double().cpu().numpy()
            kt = torch.as_tensor(k, device=dev)[:, None]
            nof[v] = torch.where(kt, fs[cond], fs.get("clean", fs[cond]))
            g = np.where(k[:, None], gs[cond], gs.get("clean", gs[cond]))
            p, _ = run_head(ctx, nof[v][None])
            out[f"{v}|noadapt"] = p[0].cpu().numpy().astype(np.float32 if ctx.fp32_probs else np.float16)
            # (B) alarm, episodic
            dd = AlarmScore(ctx.mu_s, ctx.var_s, RHO).video(g, True)
            out[f"{v}|d"] = dd.astype(np.float32)
            for q in pcts:
                out[f"{v}|level{q}"] = AlarmLevel(ctx.th[q], 2 * ctx.th[q]).video(dd, True)
        require(all(bool(torch.isfinite(x).all()) for x in nof.values()), f"NaN/Inf in source features ({uid}, wave {wi})")
        # (C) lanes: (slot, row)
        lanes, on, be = [], [], []
        for s_, (v, Tv) in enumerate(zip(wv, T)):
            for n in names:
                r = rows[n]
                lv = out[f"{v}|level{r['pct']}"] if r["mode"] == "alarm" else np.zeros(Tv, np.int8)
                o, b = schedule(r, lv)
                on.append(np.r_[o, np.zeros(Tm - Tv, bool)]); be.append(np.r_[b, np.zeros(Tm - Tv)])
                lanes.append({"cond": s_, "layers": r["layers"], "m": r["m"], "alpha": r["alpha"], "revert": r["revert"],
                              "delay": r["delay"], "policy": "episodic", "prior_n": r.get("prior_n", 0)})
        G = LaneGroup(bb, lanes)
        G.begin_video()
        ids = torch.as_tensor(G.ids, device=dev)
        on_t = torch.as_tensor(np.stack(on, 1), device=dev)[:, ids]
        be_t = torch.as_tensor(np.stack(be, 1), device=dev, dtype=torch.float64)[:, ids]
        L = len(lanes)
        P = torch.empty((L, Tm, 21), dtype=torch.float32 if ctx.fp32_probs else torch.float16)
        DI = torch.empty((2, L, Tm), dtype=torch.float16) if track_dist else None
        h = None
        for s in range(0, Tm, SEG):
            e = min(Tm, s + SEG)
            seg = np.zeros((len(wv), e - s) + tuple(fr[wv[0]][cond].shape[1:]), np.uint8)
            for s_, (v, Tv) in enumerate(zip(wv, T)):
                kk = corrupted_mask(Tv, stream)
                for t in range(s, min(e, Tv)):
                    seg[s_, t - s] = fr[v][cond][t] if kk[t] else fr[v]["clean"][t]
            u8 = torch.from_numpy(seg).to(dev)
            buf = torch.empty((L, e - s, 2048), device=dev)
            db = torch.empty((2, L, e - s), device=dev) if track_dist else None
            for t in range(s, e):
                x = bb.norm(u8[:, t - s])
                s1 = s2 = None
                if need_low:
                    s1, s2 = bb.low(x, 2)
                pa = torch.full((L,), t >= WARM, dtype=torch.bool, device=dev) if G.has_prior else None
                buf[ids, t - s] = G.predict(x, s1, s2, pa)
                if track_dist:
                    db[:, ids, t - s] = G.distance().float()
                G.update(on_t[t], be_t[t], t < WARM)
            require(bool(torch.isfinite(buf).all()), f"NaN/Inf in adapted features ({uid}, wave {wi}, steps {s}-{e})")
            p, h = run_head(ctx, buf, h)
            P[:, s:e] = (p if ctx.fp32_probs else p.half()).cpu()
            if track_dist:
                DI[:, :, s:e] = db.half().cpu()
        cnt = np.zeros((L, len(CNT_NAMES)), np.int64)
        cnt[G.ids] = G.cnt.cpu().numpy()
        for s_, (v, Tv) in enumerate(zip(wv, T)):
            for j, n in enumerate(names):
                li = s_ * len(names) + j
                out[f"{v}|{n}"] = P[li, :Tv].numpy()
                out[f"{v}|cnt|{n}"] = cnt[li]
                if track_dist:
                    out[f"{v}|dist|{n}"] = DI[:, li, :Tv].numpy()
        np.savez(part + ".tmp.npz", **out)
        os.replace(part + ".tmp.npz", part)
        if ctx.prep is not None and ctx.frame_fn is None:
            for v in wv:
                ctx.prep.done(bases, v, delete=not ctx.keep_frames)
        seen += sum(T)
        ctx.progress(uid, seen / tot, time.time() - t0)
        if stop_after_wave is not None and wi == stop_after_wave:
            return None
    z = {}
    for f in sorted(os.listdir(parts)):
        with np.load(os.path.join(parts, f)) as q:
            z.update({k: q[k] for k in q.files})
    finish_unit(ctx, d, z, vids, names, pcts, cell, cfg, tag, track_dist, t0,
                {"waves": len(waves), "lanes_per_wave": V * len(names), "packing": "waves (unpacked)"})
    shutil.rmtree(parts)
    return d


def finish_unit(ctx, d, z, vids, names, pcts, cell, cfg, tag, track_dist, t0, extra):
    """Consolidate per-video outputs z (videos in sorted name order) and check live NoAdapt against the saved features."""
    cond, stream = cell
    dev, uid = ctx.dev, cfg["uid"]
    done = os.path.join(d, "DONE.json")
    vs = sorted(vids)
    os.makedirs(os.path.join(d, "probs"), exist_ok=True)
    for n in ["noadapt"] + names:
        np.save(os.path.join(d, "probs", n + ".npy"), np.concatenate([z[f"{v}|{n}"] for v in vs]))
    np.savez(os.path.join(d, "alarm.npz"), d=np.concatenate([z[f"{v}|d"] for v in vs]),
             **{f"level{q}": np.concatenate([z[f"{v}|level{q}"] for v in vs]) for q in pcts})
    if track_dist:
        np.savez(os.path.join(d, "dist.npz"), **{n: np.concatenate([z[f"{v}|dist|{n}"] for v in vs], 1) for n in names})
    counters = {n: dict(zip(CNT_NAMES, map(int, sum(z[f"{v}|cnt|{n}"] for v in vs)))) for n in names}
    live = {v: z[f"{v}|noadapt"].astype(np.float32) for v in vs}
    savedp = {}
    for v in (vs if ctx.check_noadapt else []):
        k = corrupted_mask(ctx.nsteps(v), stream)
        f = ctx.saved(ctx.model, cond, v).astype(np.float32)
        if stream != "persistent":
            f = np.where(k[:, None], f, ctx.saved(ctx.model, "clean", v).astype(np.float32))
        p, _ = run_head(ctx, torch.as_tensor(f, device=dev)[None])
        savedp[v] = p[0].cpu().numpy()
    a, b = (score(live, vs)["mAP"], score(savedp, vs)["mAP"]) if ctx.check_noadapt else (None, None)
    if a is not None and ctx.enforce_noadapt:
        require(abs(a - b) <= 0.1, f"unit {uid}: live NoAdapt {a:.3f} vs saved features {b:.3f} (limit 0.1)")
    jdump(os.path.join(d, "meta.json"), dict(cfg, T={v: ctx.nsteps(v) for v in vs}, counters=counters,
                                            noadapt_live=a, noadapt_saved=b, **extra))
    jdump(done, dict(tag, seconds=time.time() - t0, noadapt_live=a, noadapt_saved=b, finished=time.strftime("%F %T"),
                     **{k: extra[k] for k in ("gpu", "worker") if k in extra}))


class Unit:
    def __init__(self, d):
        self.d, self.meta = d, jload(os.path.join(d, "meta.json"))
        self.vids = sorted(self.meta["T"])
        self.T = [self.meta["T"][v] for v in self.vids]

    def split(self, a, axis=0):
        e = np.cumsum(self.T)
        return {v: np.take(a, range(s, t), axis=axis) for v, s, t in zip(self.vids, np.r_[0, e[:-1]], e)}

    def probs(self, row):
        return self.split(np.load(os.path.join(self.d, "probs", row + ".npy")).astype(np.float32))

    def alarm(self, key="d"):
        return self.split(np.load(os.path.join(self.d, "alarm.npz"))[key])

    def dist(self, row):
        return self.split(np.load(os.path.join(self.d, "dist.npz"))[row], axis=1)
