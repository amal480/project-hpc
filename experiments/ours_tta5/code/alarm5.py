"""Multi-layer alarm (Boost-ML, Smooth-ML) and the N schedules of the new rows.

Alarm input per layer l (layer1, layer2, layer3): per-channel mean and unbiased spatial std (Backbone.g_of, as the
layer1 alarm) of the layer OUTPUT of the unadapted network, taken from the NoAdapt (source) pass, which computes these
layers anyway (source_ml gives NoAdapt features bitwise equal to Backbone.source).
Reference per fold model (stage 0): live strict-float32 source pass over the model's clean training videos
(fold_membership "trained_on"): per layer mu_s, var_s over all training steps (var_s floored at 1% of its median);
d_l,t = group-1 AlarmScore (rho 0.05, bias-corrected, episodic per video); p99_l = 99th percentile of d_l,t over the
training steps with t >= 8; r_t = max_l d_l,t / p99_l; mild = 99th percentile of r_t over the same steps; strong = 2 mild.
"""
import time

import numpy as np
import torch

from c5 import FOLDS, LAYERS, REF_ML, RHO, WARM, AlarmLevel, AlarmScore, n_schedule, require, sha256, videos


@torch.no_grad()
def source_ml(bb, u8, batch=128):
    """Unadapted network: (features [B, 2048] float32, {layer: g [B, 2C]} float32). The features use exactly the
    operations of Backbone.source (bitwise equal); g = Backbone.g_of of each layer's output."""
    fe, G = [], {l: [] for l in LAYERS}
    for s in range(0, len(u8), batch):
        x1, x2 = bb.low(bb.norm(u8[s:s + batch]))
        with bb.ctx():
            x3 = bb.net.layer3(x2)
            f = bb.net.layer4(x3).mean(dim=(2, 3)).float()
        fe.append(f)
        for l, x in zip(LAYERS, (x1, x2, x3)):
            G[l].append(bb.g_of(x))
    return torch.cat(fe), {l: torch.cat(v) for l, v in G.items()}


def ml_scores(g, ref):
    """g {layer: [T, 2C]} (float64 numpy) of one video -> (d {layer: [T]}, r [T]) with the fold's reference."""
    d = {l: AlarmScore(ref[l]["mu"], ref[l]["var"], RHO).video(g[l], True) for l in LAYERS}
    r = np.max(np.stack([d[l] / ref[l]["p99"] for l in LAYERS]), 0)
    return d, r


def compute_reference(ctxs, prep, log=print):
    """Stage 0 for the 4 fold models. Returns {fold: {layer: {mu, var, p99}, "mild", "strong", "steps", ...}}."""
    fm = videos()["folds"]
    train = {f: sorted(fm[f]["trained_on"]) for f in FOLDS}
    require(all(len(v) == 150 for v in train.values()), "training lists differ from 150 videos")
    allv = sorted(set().union(*train.values()))
    G = {f: {} for f in FOLDS}
    prep.plan([("clean", v) for v in allv])
    t0 = time.time()
    for i, v in enumerate(allv):
        fr = prep.get(["clean"], v)["clean"]
        u8 = torch.from_numpy(np.array(fr))
        for f in FOLDS:
            if v in train[f]:
                _, g = source_ml(ctxs[f].bb, u8)
                G[f][v] = {l: g[l].cpu().numpy() for l in LAYERS}           # float32, as the runner's g
        prep.done(["clean"], v)
        if (i + 1) % 25 == 0:
            log(f"ML alarm reference: {i + 1}/{len(allv)} videos, {(time.time() - t0) / 60:.1f} min")
    out = {}
    for f in FOLDS:
        ref = {}
        for l in LAYERS:
            n, s1, s2 = 0, 0.0, 0.0
            for v in train[f]:
                g = G[f][v][l].astype(np.float64)
                n, s1, s2 = n + len(g), s1 + g.sum(0), s2 + (g ** 2).sum(0)
            mu = s1 / n
            var = np.maximum(s2 / n - mu ** 2, 0)
            ref[l] = {"mu": mu, "var": np.maximum(var, 0.01 * np.median(var))}
        D = {l: [] for l in LAYERS}
        for v in train[f]:
            for l in LAYERS:
                D[l].append(AlarmScore(ref[l]["mu"], ref[l]["var"], RHO).video(G[f][v][l].astype(np.float64), True))
        for l in LAYERS:
            ref[l]["p99"] = float(np.percentile(np.concatenate([d[WARM:] for d in D[l]]), 99))
        R = [np.max(np.stack([D[l][i] / ref[l]["p99"] for l in LAYERS]), 0) for i in range(len(train[f]))]
        mild = float(np.percentile(np.concatenate([r[WARM:] for r in R]), 99))
        out[f] = dict(ref, mild=mild, strong=2 * mild, steps=int(n), videos=len(train[f]),
                      scored_steps=int(sum(max(0, len(r) - WARM) for r in R)))
        log(f"ML alarm reference {f}: p99 " + ", ".join(f"{l} {ref[l]['p99']:.3f}" for l in LAYERS) +
            f"; combined mild {mild:.3f}; {n} steps")
    z = {}
    for f in FOLDS:
        for l in LAYERS:
            for k in ("mu", "var"):
                z[f"{f}__{l}__{k}"] = out[f][l][k]
            z[f"{f}__{l}__p99"] = np.float64(out[f][l]["p99"])
        z[f"{f}__mild"] = np.float64(out[f]["mild"])
    np.savez(REF_ML + ".tmp.npz", **z)
    import os
    os.replace(REF_ML + ".tmp.npz", REF_ML)
    return out, sha256(REF_ML)


def load_reference(fold):
    z = np.load(REF_ML)
    ref = {l: {"mu": z[f"{fold}__{l}__mu"], "var": z[f"{fold}__{l}__var"], "p99": float(z[f"{fold}__{l}__p99"])} for l in LAYERS}
    mild = float(z[f"{fold}__mild"])
    return dict(ref, mild=mild, strong=2 * mild)


def frac(s, mild, strong):
    """clip((s - mild) / (strong - mild), 0, 1), written so that infinite thresholds give 0 (never NaN)."""
    s = np.asarray(s, np.float64)
    out = np.zeros_like(s)
    hi = s >= strong
    mid = (s > mild) & ~hi
    out[hi] = 1.0
    if mid.any():
        out[mid] = (s[mid] - mild) / (strong - mild)
    return out


def smooth_schedule(row, s, mild, strong):
    """N per step: source for t < 8; for t >= 8, N = N_hi - (N_hi - N_lo) frac(s[t-1]) if t-1 >= 8, else N_hi."""
    T = len(s)
    N = np.zeros(T, np.float64)
    if T > WARM:
        N[WARM:] = row["N_hi"]
        prev = np.asarray(s, np.float64)[WARM:T - 1]                    # s[t-1] for t = 9 .. T-1
        N[WARM + 1:] = row["N_hi"] - (row["N_hi"] - row["N_lo"]) * frac(prev, mild, strong)
    return N


def schedule(row, info):
    """info: {"level99", "d" (layer1), "l1_th": (mild, strong), "level_ml", "r", "ml_th": (mild, strong)}."""
    if row["kind"] == "levels":
        return n_schedule(row, info["level99"] if row["alarm"] == "l1" else info["level_ml"])
    s, th = (info["d"], info["l1_th"]) if row["alarm"] == "l1" else (info["r"], info["ml_th"])
    return smooth_schedule(row, s, *th)


def levels(score, mild, strong):
    return AlarmLevel(mild, strong).video(score, True)
