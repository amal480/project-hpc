"""Unit tests for version 2 (job section 3). Real source model, small synthetic videos (group 1's tests2.synth).
CPU:  .venv/bin/python experiments/ours_tta3/code/tests3.py cpu     (the driver also runs them on the GPU first)."""
import shutil
import sys
import tempfile

import numpy as np
import torch

import c3
from c3 import OUT, ROWS_FORCED, ROWS_TEST, WARM, AlarmLevel, AlarmScore, n_schedule
from engine3 import MixGroup
from runner4 import run_unit

import tests2                      # group 1: synth(), make_ctx()
from engine import LaneGroup       # group 1 engine (BN-prior reference)
from runner2 import Unit

ALL = dict(ROWS_TEST, **ROWS_FORCED)
SRC_LANE = {"src0": {"N": [0, 0, 0], "target": "frame"}}


def run_tests(dev="cpu"):
    res = {}

    def check(name, ok, detail=""):
        res[name] = {"pass": bool(ok), "detail": str(detail)}
        print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}", flush=True)
    import os
    os.makedirs(OUT, exist_ok=True)
    tmp = tempfile.mkdtemp(prefix="tests3_", dir=OUT)
    ctx = tests2.make_ctx(dev, tmp)
    ctx.fp32_probs, ctx.force_level = True, None
    bb = ctx.bb
    tol = 1e-4 if dev == "cpu" else 1e-3
    before = {k: v.clone() for k, v in bb.net.state_dict().items()}
    k_ = [0]

    def run(rows, vids=("va", "vb", "vc"), cond="bad", slots=None, order=None, force=None, frame_fn=None):
        k_[0] += 1
        ctx.force_level = force
        old = ctx.frame_fn
        if frame_fn is not None:
            ctx.frame_fn = frame_fn
        try:
            d = run_unit(ctx, f"t{k_[0]:03d}", list(vids), (cond, "persistent"), rows, order=order, slots=slots)
        finally:
            ctx.force_level, ctx.frame_fn = None, old
        u = Unit(d)
        return {n: u.probs(n) for n in ["noadapt"] + list(rows)}

    def mx(a, b, vids=None, upto=None):
        vids = vids or list(a)
        return max(float(np.abs(a[v][:upto] - b[v][:upto]).max()) for v in vids)

    def eq(a, b):
        return all(np.array_equal(a[v], b[v]) for v in a)
    r = np.random.RandomState(1)
    off = lambda v, T: np.zeros(T, np.int8)                                         # noqa: E731
    on7 = lambda lvl: (lambda v, T: np.r_[np.zeros(7), np.full(T - 7, lvl)].astype(np.int8))  # noqa: E731
    pat = {v: r.randint(0, 2, tests2.TV[v]).astype(np.int8) for v in tests2.TV}              # none / mild only
    pat3 = {v: np.repeat(r.randint(0, 3, tests2.TV[v] // 3 + 1), 3)[:tests2.TV[v]].astype(np.int8) for v in tests2.TV}
    no_strong = lambda v, T: pat[v]                                                 # noqa: E731
    mixed = lambda v, T: pat3[v]                                                    # noqa: E731

    # ------------------------------------------------------------ alarm (group-1 classes, unchanged)
    g = np.random.RandomState(0).normal(size=(30, 5))
    d = AlarmScore(np.zeros(5), np.ones(5), 0.1).video(g, True)
    w = [np.array([0.1 * 0.9 ** (t - i) for i in range(t + 1)]) for t in range(30)]
    check("alarm: bias-corrected average (group-1 AlarmScore)",
          np.allclose(d, [np.mean(((w[t][:, None] * g[:t + 1]).sum(0) / w[t].sum()) ** 2) for t in range(30)], atol=1e-12))
    x = np.array([9.] * 8 + [1.5] * 3 + [0.] + [1.5] * 4 + [2.5] * 4 + [1.7] * 20 + [1.5] * 8 + [0.7] * 8 + [0.] * 3)
    lv = AlarmLevel(1.0, 2.0).video(x, True)
    exp = np.zeros(len(x), int)
    exp[15:19], exp[19:] = 1, 2
    exp[47:], exp[55:] = 1, 0
    check("alarm: up after 4 steps, down after 8 steps below 0.8x, warm-up ignored (group-1 AlarmLevel)", (lv == exp).all())

    # ------------------------------------------------------------ schedule: delay 1, warm-up, levels
    lv = np.array([0] * 12 + [1] * 5 + [2] * 5 + [0] * 3)
    used = np.r_[0, lv[:-1]]
    ok = True
    for n, row in ALL.items():
        e = np.array(row["N"], float)[used]
        e[:WARM] = 0
        ok &= np.array_equal(n_schedule(row, lv), e)
    v2 = n_schedule(ROWS_TEST["v2"], lv)
    ok &= v2[12] == 0 and v2[13] == 16 and v2[18] == 8 and v2[23] == 0 and n_schedule(ROWS_TEST["bnprior16"], lv)[8] == 16
    check("schedule: the level after step t-1 decides step t; source for t < 8; V2 none/mild/strong = source/16/8", ok)

    # ------------------------------------------------------------ engine math vs an independent float64 reference
    fr = torch.from_numpy(tests2.synth("bad", "va"))
    for target in ("frame", "average"):
        G = MixGroup(bb, [{"cond": 0, "average": target == "average"}])
        T1, T2 = bb.S1.clone(), bb.S2.clone()
        worst = 0.0
        for t in range(14):
            N = 0.0 if t < WARM else (16.0 if t % 2 else 8.0)
            G.set_step(torch.tensor([N], device=bb.dev, dtype=torch.float64), torch.tensor([t >= WARM], device=bb.dev))
            G.trace = []
            G.predict(bb.norm(fr[t:t + 1]))
            F1, F2 = G.F1[0].double(), G.F2[0].double()
            if target == "average" and t >= WARM:
                T1, T2 = 0.95 * T1 + 0.05 * F1, 0.95 * T2 + 0.05 * F2
            X1, X2 = (T1, T2) if target == "average" else (F1, F2)
            if N == 0:
                e1, e2 = bb.Sm.double(), bb.Sv.double()
            else:
                e1 = (N * bb.S1 + X1) / (N + 1)
                e2 = ((N * bb.S2 + X2) / (N + 1) - e1 ** 2).clamp_min(1e-5)
            for i, mean, var in G.trace:
                a, b = bb.off[i]
                worst = max(worst, float(((mean[0].double() - e1[a:b]).abs() / (e1[a:b].abs() + 1e-3)).max()),
                            float(((var[0].double() - e2[a:b]).abs() / e2[a:b].abs()).max()))
                if N == 0:
                    ok_src = torch.equal(mean[0], bb.Sm[a:b]) and torch.equal(var[0], bb.Sv[a:b])
                    if not ok_src:
                        worst = 1.0
        check(f"engine: mixed moments, N/(N+1) source weight, floor 1e-5, {target} target; N=0 is the source exactly",
              worst < 1e-5, f"max relative error {worst:.1e}")

    # ------------------------------------------------------------ BN-prior row = group 1's BN-prior row
    lanes1 = [{"cond": 0, "layers": "all", "m": 0.05, "alpha": 0.9, "revert": False, "delay": 1, "policy": "episodic", "prior_n": 16}]
    G1 = LaneGroup(bb, lanes1)
    G1.begin_video()
    G = MixGroup(bb, [{"cond": 0, "average": False}])
    worst = 0.0
    z1 = torch.zeros(1, dtype=torch.bool, device=bb.dev)
    for t in range(len(fr)):
        x0 = bb.norm(fr[t:t + 1])
        a = G1.predict(x0, None, None, torch.tensor([t >= WARM], device=bb.dev))
        G1.update(z1, torch.zeros(1, device=bb.dev, dtype=torch.float64), t < WARM)
        G.set_step(torch.tensor([16.0 if t >= WARM else 0.0], device=bb.dev, dtype=torch.float64), z1)
        worst = max(worst, float((G.predict(x0) - a).abs().max()))
    check("BN-prior N=16 equals group 1's BN-prior row (group-1 engine)", worst == 0.0, f"max feature difference {worst:.1e}")

    # ------------------------------------------------------------ job section 3
    def solo(name, row, force):
        """One row alone, one slot (the three videos one after another in the same lane): identical computation
        for identical statistics, so "exactly" means bitwise equal."""
        return run({name: row}, slots=1, force=force)[name]
    na = run({"src0": SRC_LANE["src0"]}, slots=1, force=off)
    v2off = solo("v2", ROWS_TEST["v2"], off)
    diff = mx(v2off, na["noadapt"])
    check("V2 with the alarm forced off == NoAdapt exactly (bitwise equal to a source-statistics lane; "
          "vs the source pass within float tolerance)", eq(v2off, na["src0"]) and diff <= tol,
          f"bitwise {eq(v2off, na['src0'])}; vs the source pass {diff:.1e}")
    bp = solo("bnprior16", ROWS_TEST["bnprior16"], on7(1))
    a = solo("v2_no_levels", ROWS_TEST["v2_no_levels"], on7(1))
    check("V2-no-levels with the alarm forced on from step 8 == BN-prior N=16 exactly", eq(a, bp), f"max difference {mx(a, bp):.1e}")
    a = solo("v2", ROWS_TEST["v2"], on7(1))
    check("V2 with the alarm forced mild from step 8 == BN-prior N=16 exactly", eq(a, bp), f"max difference {mx(a, bp):.1e}")
    a = solo("bnprior_boost", ROWS_TEST["bnprior_boost"], no_strong)
    check("Boost row with the alarm never strong == BN-prior N=16 exactly", eq(a, bp), f"max difference {mx(a, bp):.1e}")
    f8 = solo("forced_frame8", ROWS_FORCED["forced_frame8"], on7(2))
    a = solo("bnprior_boost", ROWS_TEST["bnprior_boost"], on7(2))
    b = solo("v2", ROWS_TEST["v2"], on7(2))
    check("Boost row and V2 with the alarm forced strong from step 8 == current frame N=8 exactly", eq(a, f8) and eq(b, f8),
          f"max difference {max(mx(a, f8), mx(b, f8)):.1e}")
    for name, force in (("forced none/mild/strong pattern", mixed), ("live alarm", None)):
        base = run(ALL, force=force)
        fut = run(ALL, force=force, frame_fn=lambda cond, v: tests2.synth(cond, v, future=("va", 20)))
        before_ = max(mx({"va": base[n]["va"]}, {"va": fut[n]["va"]}, upto=20) for n in base)
        after_ = max(float(np.abs(base[n]["va"][20:] - fut[n]["va"][20:]).max()) for n in base)
        others = max(mx({v: base[n][v]}, {v: fut[n][v]}) for n in base for v in ("vb", "vc"))
        check(f"causality ({name}): outputs at steps < 20 unchanged when frames from step 20 on change",
              before_ == 0.0 and others == 0.0 and after_ > 0, f"before {before_:.1e}, other videos {others:.1e}, after {after_:.1e}")
    alone = run(ALL, vids=("va",), slots=1, force=mixed)
    after = run(ALL, vids=("vb", "va"), slots=1, order=["vb", "va"], force=mixed)
    dd = max(mx({"va": alone[n]["va"]}, {"va": after[n]["va"]}) for n in alone)
    check("episodic reset: a video after another video in the same lane == the video alone", dd <= tol, f"{dd:.1e}")
    for name, force in (("forced pattern", mixed), ("live alarm", None)):
        packed = run(ALL, slots=2, force=force)
        worst = 0.0
        for n in ALL:
            for v in tests2.TV:
                single = run({n: ALL[n]}, vids=(v,), slots=1, force=force)
                worst = max(worst, float(np.abs(single[n][v] - packed[n][v]).max()))
        check(f"batched lanes (2 slots, 9 rows, 3 videos) == single-lane runs ({name})", worst <= tol, f"{worst:.1e}")
    check("weights, affine values and buffers unchanged", all(torch.equal(v, bb.net.state_dict()[k]) for k, v in before.items()))
    shutil.rmtree(tmp, ignore_errors=True)
    _ = c3
    return res


if __name__ == "__main__":
    dev = sys.argv[1] if len(sys.argv) > 1 else "cpu"
    if dev == "cuda":
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
    r = run_tests(dev)
    bad = [k for k, v in r.items() if not v["pass"]]
    print(f"{len(r) - len(bad)}/{len(r)} passed")
    sys.exit(1 if bad else 0)
