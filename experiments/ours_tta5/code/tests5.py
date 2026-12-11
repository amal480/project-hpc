"""Unit tests for ours_tta5 (job "Unit tests"). Real fold-independent source model, small synthetic videos (group 1's
tests2.synth). CPU:  .venv/bin/python experiments/ours_tta5/code/tests5.py cpu   (the driver runs them on the GPU)."""
import os
import shutil
import sys
import tempfile

import numpy as np
import torch

import c5
from c5 import LAYERS, OUT, ROWS, RHO, WARM, AlarmScore
from alarm5 import frac, levels, schedule, smooth_schedule, source_ml
from runner6 import run_unit
import runner4                     # ours_tta3 runner (NoAdapt / BN-prior / boost reference)

import tests2
from runner2 import Unit

NEW = ["boost_ml", "smooth", "smooth_ml"]


def synth_ml_ref(bb):
    G = {l: [] for l in LAYERS}
    for v in tests2.TV:
        _, g = source_ml(bb, torch.from_numpy(tests2.synth("clean", v)))
        for l in LAYERS:
            G[l].append(g[l].double().cpu().numpy())
    ref = {}
    for l in LAYERS:
        a = np.concatenate(G[l])
        var = a.var(0)
        ref[l] = {"mu": a.mean(0), "var": np.maximum(var, 0.01 * np.median(var))}
        d = np.concatenate([AlarmScore(ref[l]["mu"], ref[l]["var"], RHO).video(x, True)[WARM:] for x in G[l]])
        ref[l]["p99"] = float(np.percentile(d, 99))
    return dict(ref, mild=3.0, strong=6.0)


def run_tests(dev="cpu"):
    res = {}

    def check(name, ok, detail=""):
        res[name] = {"pass": bool(ok), "detail": str(detail)}
        print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}", flush=True)
    os.makedirs(OUT, exist_ok=True)
    tmp = tempfile.mkdtemp(prefix="tests5_", dir=OUT)
    ctx = tests2.make_ctx(dev, tmp)
    ctx.fp32_probs, ctx.force_level, ctx.force_scores, ctx.l1_th = True, None, None, None
    bb = ctx.bb
    ctx.ml, ctx.ml_sha = synth_ml_ref(bb), "synthetic"
    tol = 1e-4 if dev == "cpu" else 1e-3
    before = {k: v.clone() for k, v in bb.net.state_dict().items()}
    k_ = [0]

    def run(rows, vids=("va", "vb", "vc"), cond="bad", slots=None, order=None, force=None, frame_fn=None, runner=run_unit):
        k_[0] += 1
        ctx.force_scores = force
        old = ctx.frame_fn
        if frame_fn is not None:
            ctx.frame_fn = frame_fn
        try:
            d = runner(ctx, f"t{k_[0]:03d}", list(vids), (cond, "persistent"), rows, order=order, slots=slots)
        finally:
            ctx.force_scores, ctx.frame_fn = None, old
        u = Unit(d)
        return u, {n: u.probs(n) for n in ["noadapt"] + list(rows)}

    def mx(a, b, vids=None, upto=None):
        vids = vids or list(a)
        return max(float(np.abs(a[v][:upto] - b[v][:upto]).max()) for v in vids)

    def eq(a, b):
        return all(np.array_equal(a[v], b[v]) for v in a)

    # ------------------------------------------------------------ source pass with the layer1-3 alarm inputs
    u8 = torch.from_numpy(tests2.synth("bad", "va"))
    f0, g0 = bb.source(u8)
    f1, g1 = source_ml(bb, u8)
    check("source pass with layer2/3 alarm inputs: NoAdapt features and layer1 alarm input bitwise equal to Backbone.source",
          torch.equal(f0, f1) and torch.equal(g0, g1["layer1"]) and g1["layer2"].shape[1] == 1024 and g1["layer3"].shape[1] == 2048,
          f"layer sizes {[int(g1[l].shape[1]) for l in LAYERS]}")

    # ------------------------------------------------------------ schedules (forced scores)
    T = 30
    hi = np.full(T, 1e9)
    lv = levels(hi, 1.0, 2.0)
    nb = schedule(ROWS["boost_ml"], {"level_ml": lv})
    ns = smooth_schedule(ROWS["smooth"], hi, 1.0, 2.0)
    first8_b, first8_s = int(np.argmax(nb == 8)), int(np.argmax(ns == 8))
    check("forced high score from step 0: Boost-ML switches to N=8 at step 12 (N=16 at steps 8-11, source before)",
          first8_b == 12 and (nb[:8] == 0).all() and (nb[8:12] == 16).all() and (nb[12:] == 8).all(), f"first N=8 at step {first8_b}")
    check("forced high score from step 0: Smooth switches to N=8 at step 9 (N=16 at step 8, source before)",
          first8_s == 9 and (ns[:8] == 0).all() and ns[8] == 16 and (ns[9:] == 8).all(), f"first N=8 at step {first8_s}")
    half = smooth_schedule(ROWS["smooth"], np.full(T, 1.5), 1.0, 2.0)
    check("forced score halfway between mild and strong: Smooth uses N=12", (half[9:] == 12).all() and half[8] == 16, f"N = {half[12]}")
    inf = float("inf")
    ok = np.array_equal(frac(np.array([0.0, 5.0, 1e300]), inf, inf), np.zeros(3)) and \
        np.array_equal(smooth_schedule(ROWS["smooth"], np.full(T, 1e300), inf, inf)[WARM:], np.full(T - WARM, 16.0))
    check("infinite thresholds: Smooth N = 16 after warm-up, no NaN", ok)

    # ------------------------------------------------------------ infinite thresholds == BN-prior (runner, bitwise)
    def solo(name, row, **kw):
        return run({name: row}, slots=1, **kw)[1][name]
    bp = solo("bnprior16", ROWS["bnprior16"])
    ctx.l1_th = (inf, inf)
    ml0 = ctx.ml
    ctx.ml = dict(ml0, mild=inf, strong=inf)
    outs, finite = {}, True
    for n in NEW + ["bnprior_boost"]:
        u, p = run({n: ROWS[n]}, slots=1)
        outs[n] = p[n]
        z = np.load(os.path.join(u.d, "alarm.npz"))
        finite &= all(np.isfinite(p[n][v]).all() for v in p[n]) and np.isfinite(z["d"]).all() and np.isfinite(z["r"]).all()
    ctx.l1_th, ctx.ml = None, ml0
    check("alarm thresholds infinite: Boost-ML, Smooth, Smooth-ML (and Boost) == BN-prior N=16 exactly, no NaN anywhere",
          all(eq(outs[n], bp) for n in outs) and finite, "max difference " + ", ".join(f"{n} {mx(outs[n], bp):.1e}" for n in outs))

    # ------------------------------------------------------------ forced scores through the runner (step counters)
    def counters(force):
        u, _ = run({n: ROWS[n] for n in NEW}, force=force, slots=1)
        return u.meta["counters"], sum(u.T)
    c, tot = counters(lambda v, T: {"d": np.full(T, 1e9), "r": np.full(T, 1e9)})
    nv = len(tests2.TV)
    ok = c["boost_ml"]["steps_N8"] == tot - 12 * nv and c["boost_ml"]["steps_N16"] == 4 * nv and \
        c["smooth"]["steps_N8"] == tot - 9 * nv and c["smooth"]["steps_N16"] == nv and c["smooth_ml"]["steps_N8"] == tot - 9 * nv
    check("runner, forced high scores: steps at N=8 / N=16 per video as expected (Boost-ML from step 12, Smooth from step 9)", ok,
          str({n: (c[n]["steps_N16"], c[n]["steps_N8"]) for n in NEW}))
    c, tot = counters(lambda v, T: {"d": np.full(T, 1.5 * ctx.th["99"]), "r": np.full(T, 1.5 * ctx.ml["mild"])})
    check("runner, forced halfway scores: Smooth and Smooth-ML at N=12 from step 9",
          c["smooth"]["steps_other_N"] == tot - 9 * nv and c["smooth_ml"]["steps_other_N"] == tot - 9 * nv,
          str({n: c[n]["steps_other_N"] for n in ("smooth", "smooth_ml")}))

    # ------------------------------------------------------------ NoAdapt / BN-prior / boost == ours_tta3
    same = {"bnprior16": ROWS["bnprior16"], "bnprior_boost": ROWS["bnprior_boost"]}
    r3rows = {n: {"N": r["N"], "target": r["target"]} for n, r in same.items()}
    _, a = run(same)
    _, b = run(r3rows, runner=runner4.run_unit)
    check("NoAdapt, BN-prior N=16 and Boost == ours_tta3's runner (same lanes) bitwise",
          eq(a["noadapt"], b["noadapt"]) and eq(a["bnprior16"], b["bnprior16"]) and eq(a["bnprior_boost"], b["bnprior_boost"]),
          f"{mx(a['noadapt'], b['noadapt']):.1e} / {mx(a['bnprior16'], b['bnprior16']):.1e} / {mx(a['bnprior_boost'], b['bnprior_boost']):.1e}")

    # ------------------------------------------------------------ causality, episodic reset, batched == single
    ALL = dict(ROWS)
    lowth = lambda: setattr(ctx, "l1_th", (0.5, 1.0))           # noqa: E731  (alarms fire on the synthetic videos)
    for name, setup in (("live alarm", lambda: None), ("live alarm, low thresholds", lowth)):
        setup()
        _, base = run(ALL)
        _, fut = run(ALL, frame_fn=lambda cond, v: tests2.synth(cond, v, future=("va", 20)))
        ctx.l1_th = None
        before_ = max(mx({"va": base[n]["va"]}, {"va": fut[n]["va"]}, upto=20) for n in base)
        after_ = max(float(np.abs(base[n]["va"][20:] - fut[n]["va"][20:]).max()) for n in base)
        others = max(mx({v: base[n][v]}, {v: fut[n][v]}) for n in base for v in ("vb", "vc"))
        check(f"causality ({name}): outputs at steps < 20 and of other videos unchanged when frames from step 20 on change",
              before_ == 0.0 and others == 0.0 and after_ > 0, f"before {before_:.1e}, other videos {others:.1e}, after {after_:.1e}")
    pat = {v: np.repeat(np.random.RandomState(3).uniform(0, 4, tests2.TV[v] // 3 + 1), 3)[:tests2.TV[v]] for v in tests2.TV}
    mixed = lambda v, T: {"d": pat[v] * ctx.th["99"], "r": pat[v] * ctx.ml["mild"]}  # noqa: E731
    _, alone = run(ALL, vids=("va",), slots=1, force=mixed)
    _, after = run(ALL, vids=("vb", "va"), slots=1, order=["vb", "va"], force=mixed)
    dd = max(mx({"va": alone[n]["va"]}, {"va": after[n]["va"]}) for n in alone)
    check("episodic reset: a video after another video in the same lane == the video alone (mixed forced scores)", dd <= tol, f"{dd:.1e}")
    _, packed = run(ALL, slots=2, force=mixed)
    worst = 0.0
    for n in ALL:
        for v in tests2.TV:
            _, single = run({n: ALL[n]}, vids=(v,), slots=1, force=mixed)
            worst = max(worst, float(np.abs(single[n][v] - packed[n][v]).max()))
    check("batched lanes (2 slots, 5 rows, 3 videos) == single-lane runs (mixed forced scores)", worst <= tol, f"{worst:.1e}")
    check("weights, affine values and buffers unchanged", all(torch.equal(v, bb.net.state_dict()[k]) for k, v in before.items()))
    shutil.rmtree(tmp, ignore_errors=True)
    _ = c5
    return res


if __name__ == "__main__":
    dev = sys.argv[1] if len(sys.argv) > 1 else "cpu"
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    r = run_tests(dev)
    bad = [k for k, v in r.items() if not v["pass"]]
    print(f"{len(r) - len(bad)}/{len(r)} passed")
    sys.exit(1 if bad else 0)
