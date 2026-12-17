"""Stage 1: the source model's multi-layer (layers 1-3) alarm reference, on clean frames of its own training videos (all
200 validation videos). No test video, no corrupted data.

The computation is ours_tta5's alarm5.compute_reference, unchanged in every formula; that function is written for the 4
fold models (150 training videos each, one output file), so the loop over models is repeated here with the source model
and its 200 videos. To show the copy is exact, the same function also recomputes fold0's reference from fold0's 150
training videos, which must equal ours_tta5's saved fold0 reference bitwise.
"""
import os
import time

import numpy as np
import torch

from c5 import LAYERS, REF_ML, RHO, WARM, AlarmScore, require, sha256, videos
from alarm5 import load_reference, source_ml


def reference_from_g(G, train):
    """alarm5.compute_reference's statistics for one model. G {video: {layer: g float32}}, train = its training videos."""
    ref = {}
    n = 0
    for l in LAYERS:
        n, s1, s2 = 0, 0.0, 0.0
        for v in train:
            g = G[v][l].astype(np.float64)
            n, s1, s2 = n + len(g), s1 + g.sum(0), s2 + (g ** 2).sum(0)
        mu = s1 / n
        var = np.maximum(s2 / n - mu ** 2, 0)
        ref[l] = {"mu": mu, "var": np.maximum(var, 0.01 * np.median(var))}
    D = {l: [] for l in LAYERS}
    for v in train:
        for l in LAYERS:
            D[l].append(AlarmScore(ref[l]["mu"], ref[l]["var"], RHO).video(G[v][l].astype(np.float64), True))
    for l in LAYERS:
        ref[l]["p99"] = float(np.percentile(np.concatenate([d[WARM:] for d in D[l]]), 99))
    R = [np.max(np.stack([D[l][i] / ref[l]["p99"] for l in LAYERS]), 0) for i in range(len(train))]
    mild = float(np.percentile(np.concatenate([r[WARM:] for r in R]), 99))
    return dict(ref, mild=mild, strong=2 * mild, steps=int(n), videos=len(train),
                scored_steps=int(sum(max(0, len(r) - WARM) for r in R)))


def compute(ctx_src, ctx_f0, prep, out_path, log=print):
    V = videos()
    train = {"source": sorted(V["validation"]), "fold0": sorted(V["folds"]["fold0"]["trained_on"])}
    require(len(train["source"]) == 200 and len(train["fold0"]) == 150, "training lists differ from 200 / 150 videos")
    G = {"source": {}, "fold0": {}}
    prep.plan([("clean", v) for v in train["source"]])
    t0 = time.time()
    for i, v in enumerate(train["source"]):
        u8 = torch.from_numpy(np.array(prep.get(["clean"], v)["clean"]))
        for m, c in (("source", ctx_src), ("fold0", ctx_f0)):
            if v in train[m]:
                _, g = source_ml(c.bb, u8)
                G[m][v] = {l: g[l].cpu().numpy() for l in LAYERS}           # float32, as alarm5 and the runner
        prep.done(["clean"], v)
        if (i + 1) % 25 == 0:
            log(f"source ML reference: {i + 1}/200 videos, {(time.time() - t0) / 60:.1f} min")
    out = {m: reference_from_g(G[m], train[m]) for m in G}
    # the copy must reproduce ours_tta5's fold0 reference exactly
    f0 = load_reference("fold0")
    same = all(np.array_equal(out["fold0"][l][k], f0[l][k]) for l in LAYERS for k in ("mu", "var")) and \
        all(out["fold0"][l]["p99"] == f0[l]["p99"] for l in LAYERS) and out["fold0"]["mild"] == f0["mild"]
    z = {}
    s = out["source"]
    for l in LAYERS:
        for k in ("mu", "var"):
            z[f"source__{l}__{k}"] = s[l][k]
        z[f"source__{l}__p99"] = np.float64(s[l]["p99"])
    z["source__mild"] = np.float64(s["mild"])
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    np.savez(out_path + ".tmp.npz", **z)
    os.replace(out_path + ".tmp.npz", out_path)
    info = {"sha256": sha256(out_path), "source": {"p99": {l: s[l]["p99"] for l in LAYERS}, "mild": s["mild"], "strong": s["strong"],
                                                   "steps": s["steps"], "videos": s["videos"], "scored_steps": s["scored_steps"]},
            "fold0_reproduces_ours_tta5": bool(same), "ours_tta5_reference_sha256": sha256(REF_ML),
            "fold0_p99": {l: out["fold0"][l]["p99"] for l in LAYERS}, "fold0_mild": out["fold0"]["mild"],
            "minutes": (time.time() - t0) / 60}
    log(f"source ML reference: p99 " + ", ".join(f"{l} {s[l]['p99']:.4f}" for l in LAYERS) + f"; mild {s['mild']:.4f}; "
        f"{s['steps']} steps; fold0 reproduces ours_tta5: {same}")
    return info


def load(path):
    z = np.load(path)
    ref = {l: {"mu": z[f"source__{l}__mu"], "var": z[f"source__{l}__var"], "p99": float(z[f"source__{l}__p99"])} for l in LAYERS}
    mild = float(z["source__mild"])
    return dict(ref, mild=mild, strong=2 * mild)
