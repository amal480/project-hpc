"""Unit tests for redesign #2 (job stage 1). Real source model, small synthetic videos (group 1's tests2.synth).
CPU:  .venv/bin/python experiments/ours_tta4/code/tests4.py cpu     (the driver runs them on the GPU before any check)."""
import copy
import os
import shutil
import sys
import tempfile

import numpy as np
import torch

import c4
from c4 import OUT, ROW_C, ROWS_AB, ROWS_FORCED, WARM
from engine3 import MixGroup
from engine4 import MixGroupL4, VittaLanes, hooked_bns
from runner5 import run_unit
from c3 import ROWS_TEST as V2ROWS

import tests2                      # group 1: synth(), make_ctx()
from runner2 import Unit

BNP, BOOST = V2ROWS["bnprior16"], V2ROWS["bnprior_boost"]
A, B = ROWS_AB["a_bnprior_l4src"], ROWS_AB["b_boost_l4src"]
FB = ROWS_FORCED["forced_b_strong"]
C = ROW_C["c_vitta"]
AB_ALL = {"a_bnprior_l4src": A, "b_boost_l4src": B, "forced_b_strong": FB}


def synth_src_stats(bb):
    """Source statistics for the tests, computed as stats4 does, from the clean synthetic videos."""
    mods = [m for _, m in hooked_bns(bb.net)]
    sm = [0.0] * len(mods)
    sv = [0.0] * len(mods)
    n = 0
    with torch.no_grad():
        for v in tests2.TV:
            outs = []
            hs = [m.register_forward_hook(lambda m_, i_, o: outs.append(o)) for m in mods]
            x = bb.norm(torch.from_numpy(tests2.synth("clean", v)))
            net = bb.net
            net.layer4(net.layer3(net.layer2(net.layer1(net.maxpool(net.relu(net.bn1(net.conv1(x))))))))
            for h in hs:
                h.remove()
            for j, o in enumerate(outs):
                sm[j] = sm[j] + o.mean((2, 3)).double().sum(0)
                sv[j] = sv[j] + o.var((2, 3), unbiased=False).double().sum(0)
            n += x.shape[0]
    return [((a / n).float(), (b / n).float()) for a, b in zip(sm, sv)]


def ref_vitta(bb, src, frames, upd, row):
    """Independent single-lane reference: a deep copy of the network, forward hooks, torch.optim.SGD."""
    net = copy.deepcopy(bb.net)
    for p in net.parameters():
        p.requires_grad_(True)
    opt = torch.optim.SGD(net.parameters(), lr=row["lr"], momentum=row["momentum"], dampening=row["dampening"],
                          weight_decay=row["weight_decay"], nesterov=row["nesterov"])
    mods = [m for _, m in hooked_bns(net)]
    outs = []
    for m in mods:
        m.register_forward_hook(lambda m_, i_, o: outs.append(o))

    def feat(x):
        h = net.maxpool(net.relu(net.bn1(net.conv1(x))))
        return net.layer4(net.layer3(net.layer2(net.layer1(h)))).mean(dim=(2, 3))
    mu = var = None
    res, g1 = [], None
    for t in range(len(frames)):
        x = bb.norm(torch.from_numpy(frames[t:t + 1]))
        if upd[t]:
            outs.clear()
            feat(x)
            loss, nm, nv = 0.0, [], []
            for j, (o, (sm, sv)) in enumerate(zip(outs, src)):
                fm, fv = o.mean((0, 2, 3)), o.var((0, 2, 3), unbiased=False)
                m_ = fm if mu is None else row["ema"] * fm + (1 - row["ema"]) * mu[j].detach()
                v_ = fv if var is None else row["ema"] * fv + (1 - row["ema"]) * var[j].detach()
                loss = loss + ((v_ - sv).abs().mean() + (m_ - sm).abs().mean())
                nm.append(m_.detach())
                nv.append(v_.detach())
            mu, var = nm, nv
            opt.zero_grad()
            loss.backward()
            if g1 is None:
                g1 = {"net." + n: p.grad.detach().clone() for n, p in net.named_parameters()}
            opt.step()
        with torch.no_grad():
            outs.clear()
            res.append(feat(x)[0])
    return torch.stack(res), net, g1


def run_tests(dev="cpu"):
    res = {}

    def check(name, ok, detail=""):
        res[name] = {"pass": bool(ok), "detail": str(detail)}
        print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}", flush=True)
    os.makedirs(OUT, exist_ok=True)
    tmp = tempfile.mkdtemp(prefix="tests4_", dir=OUT)
    ctx = tests2.make_ctx(dev, tmp)
    ctx.fp32_probs, ctx.force_level = True, None
    ctx.c_lanes = 4
    bb = ctx.bb
    ctx.vitta_src = synth_src_stats(bb)
    ctx.vitta_src_hash = "synthetic"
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
    on7 = lambda lvl: (lambda v, T: np.r_[np.zeros(7), np.full(T - 7, lvl)].astype(np.int8))  # noqa: E731
    pat = {v: r.randint(0, 2, tests2.TV[v]).astype(np.int8) for v in tests2.TV}
    pat3 = {v: np.repeat(r.randint(0, 3, tests2.TV[v] // 3 + 1), 3)[:tests2.TV[v]].astype(np.int8) for v in tests2.TV}
    no_strong = lambda v, T: pat[v]                                                 # noqa: E731
    mixed = lambda v, T: pat3[v]                                                    # noqa: E731
    fr = torch.from_numpy(tests2.synth("bad", "va"))
    st4 = [s for s, _ in bb.bns]

    # ------------------------------------------------------------ A/B engine
    lanes = [{"cond": 0, "average": False}, {"cond": 0, "average": False}, {"cond": 0, "average": False}]
    G3 = MixGroup(bb, lanes)
    G0 = MixGroupL4(bb, [dict(l, l4src=False) for l in lanes])
    G1 = MixGroupL4(bb, [dict(lanes[0], l4src=True), dict(lanes[1], l4src=False), dict(lanes[2], l4src=True)])
    same0, l4src_ok, other_ok, worst4 = True, True, True, 0.0
    for t in range(len(fr)):
        N = torch.tensor([0.0 if t < WARM else 16.0, 0.0 if t < WARM else 8.0, 0.0 if t < WARM else (16.0 if t % 2 else 8.0)],
                         device=bb.dev, dtype=torch.float64)
        z = torch.zeros(3, dtype=torch.bool, device=bb.dev)
        x0 = bb.norm(fr[t:t + 1])
        for G in (G3, G0, G1):
            G.set_step(N, z)
            G.trace = []
        a, b, c = G3.predict(x0), G0.predict(x0), G1.predict(x0)
        same0 &= torch.equal(a, b) and all(torch.equal(p[1], q[1]) and torch.equal(p[2], q[2]) for p, q in zip(G3.trace, G0.trace))
        for (i, m3, v3), (_, m1, v1) in zip(G3.trace, G1.trace):
            a_, b_ = bb.off[i]
            if st4[i] == 4:
                l4src_ok &= torch.equal(m1[0], bb.Sm[a_:b_]) and torch.equal(v1[0], bb.Sv[a_:b_]) and torch.equal(m1[2], bb.Sm[a_:b_]) \
                    and torch.equal(v1[2], bb.Sv[a_:b_])
                worst4 = max(worst4, float((m3[0] - m1[0]).abs().max()))
            other_ok &= torch.equal(m1[1], m3[1]) and torch.equal(v1[1], v3[1])
        other_ok &= torch.equal(c[1], a[1])
    check("A/B engine with layer4 not frozen == version-2 engine (BN-prior / boost mixing) bitwise", same0)
    check("A/B engine: every layer4 BN of an l4src lane uses the source statistics exactly (N = 16 and 8 lanes); "
          "lanes without the flag unchanged", l4src_ok and other_ok and worst4 > 0, f"layer4 mixed-vs-source mean difference {worst4:.1e}")
    early = True
    for t in range(WARM, WARM + 4):
        x0 = bb.norm(fr[t:t + 1])
        N = torch.full((3,), 16.0, device=bb.dev, dtype=torch.float64)
        z = torch.zeros(3, dtype=torch.bool, device=bb.dev)
        for G in (G3, G1):
            G.set_step(N, z)
            G.trace = []
        G3.predict(x0)
        G1.predict(x0)
        early &= all(torch.equal(p[1], q[1]) and torch.equal(p[2], q[2]) for p, q in zip(G3.trace, G1.trace) if st4[p[0]] < 4)
    check("A/B engine: stem and layers 1-3 identical to BN-prior N=16 (only layer4 differs)", early)

    # ------------------------------------------------------------ A/B runner
    def solo(name, row, force):
        return run({name: row}, slots=1, force=force)[name]
    bp = solo("bnprior16", BNP, on7(1))
    a0 = solo("a_nofreeze", dict(A, l4src=False), on7(1))
    check("A with layer4 not frozen == BN-prior N=16 row exactly", eq(a0, bp), f"max difference {mx(a0, bp):.1e}")
    bo = solo("bnprior_boost", BOOST, mixed)
    b0 = solo("b_nofreeze", dict(B, l4src=False), mixed)
    check("B with layer4 not frozen == BN-prior + alarm boost row exactly (mixed none/mild/strong alarm)", eq(b0, bo),
          f"max difference {mx(b0, bo):.1e}")
    aa = solo("a_bnprior_l4src", A, no_strong)
    bb_ = solo("b_boost_l4src", B, no_strong)
    check("B with the alarm never strong == A exactly", eq(aa, bb_), f"max difference {mx(aa, bb_):.1e}")
    fb = solo("forced_b_strong", FB, on7(2))
    bs = solo("b_boost_l4src", B, on7(2))
    check("B with the alarm forced strong from step 8 == forced-on B strong setting exactly", eq(fb, bs), f"max difference {mx(fb, bs):.1e}")
    check("A differs from BN-prior N=16 (layer4 frozen has an effect)", mx(aa, bp) > 0, f"{mx(aa, bp):.1e}")

    # ------------------------------------------------------------ C engine: math vs an independent reference
    frn = tests2.synth("bad", "va")
    upd = np.arange(len(frn)) >= 2
    G = VittaLanes(bb, [{"cond": 0}], C, ctx.vitta_src)
    feats, eg1 = [], None
    for t in range(len(frn)):
        G.set_step(None, torch.tensor([bool(upd[t])], device=bb.dev))
        feats.append(G.predict(bb.norm(torch.from_numpy(frn[t:t + 1])))[0])
        if eg1 is None and upd[t]:
            eg1 = {k: v[0].clone() for k, v in G.last_grads.items()}
    ref, rnet, rg1 = ref_vitta(bb, ctx.vitta_src, frn, upd, C)
    gs = max(float(rg1[k].abs().max()) for k in rg1)
    gd = max(float((eg1[k] - rg1[k]).abs().max()) for k in rg1)
    check("C gradients (vmapped, first adapted step) == plain autograd gradients", gd <= 1e-4 * gs and gs > 0,
          f"max difference {gd:.1e} (largest gradient {gs:.1e})")
    # optimizer update alone, identical gradients, lane masking: must equal torch.optim.SGD
    G2 = VittaLanes(bb, [{"cond": 0}, {"cond": 0}], C, ctx.vitta_src)
    refp = [{k: v[l].detach().clone().requires_grad_(True) for k, v in G2.P.items()} for l in range(2)]
    opts = [torch.optim.SGD(list(rp.values()), lr=C["lr"], momentum=C["momentum"], dampening=C["dampening"],
                            weight_decay=C["weight_decay"], nesterov=C["nesterov"]) for rp in refp]
    gen = torch.Generator(device="cpu").manual_seed(0)
    act = [[True, True], [True, False], [True, True], [False, True], [True, True], [True, True]]
    for st in act:
        u = torch.tensor(st, device=bb.dev)
        g = {k: torch.randn(v.shape, generator=gen).to(bb.dev) for k, v in G2.P.items()}
        G2.sgd(g, u)
        for l in range(2):
            if st[l]:
                for k, q in refp[l].items():
                    q.grad = g[k][l].clone()
                opts[l].step()
    sd = max(float((G2.P[k][l] - refp[l][k].detach()).abs().max()) for l in range(2) for k in G2.P)
    sm = max(float((G2.P[k][l] - G2.P0[k]).abs().max()) for l in range(2) for k in G2.P)
    check("C optimizer update == torch.optim.SGD (same gradients, per-lane masking, 6 steps)", sd <= 1e-7 * max(1.0, sm) and sm > 0,
          f"max difference {sd:.1e} (weights moved {sm:.1e})")
    f_ = torch.stack(feats)
    rel = float(((f_ - ref).abs().max() / ref.abs().max()))
    moved = float((f_ - bb.source(torch.from_numpy(frn))[0]).abs().max())
    wd = max(float((G.P[k][0] - dict(G.mod.named_parameters())[k]).abs().max()) for k in G.P)
    wref = max(float((G.P[k][0] - dict((("net." + n), p) for n, p in rnet.named_parameters())[k].detach()).abs().max()) for k in G.P)
    check("C engine == independent reference (deep copy + hooks + torch.optim.SGD(lr 5e-5, momentum 0.9, wd 5e-4)), "
          f"{int(upd.sum())} adapted steps (float tolerance: features 1e-4 relative, weights 1e-3 of their movement)",
          rel < 1e-4 and wref < 1e-3 * wd and wd > 0 and moved > 0,
          f"feature rel. diff {rel:.1e}; weights vs reference {wref:.1e}; weights moved {wd:.1e}; features moved {moved:.1e}")
    G.reset_lanes(torch.ones(1, dtype=torch.bool, device=bb.dev))
    check("C reset: weights = source bitwise, momentum buffer zero, running estimates cleared",
          G.weights_equal_source() and all(float(b.abs().max()) == 0 for b in G.buf.values()) and not bool(G.has_buf.any())
          and not bool(G.ema_on.any()))

    # ------------------------------------------------------------ C with learning rate 0
    C0 = dict(C, lr=0.0)
    G = VittaLanes(bb, [{"cond": 0}], C0, ctx.vitta_src)
    f0 = []
    for t in range(len(frn)):
        G.set_step(None, torch.tensor([t >= WARM], device=bb.dev))
        f0.append(G.predict(bb.norm(torch.from_numpy(frn[t:t + 1])))[0])
    d0 = float((torch.stack(f0) - bb.source(torch.from_numpy(frn))[0]).abs().max())
    check("C with learning rate 0: weights bitwise unchanged after every step (engine)", G.weights_equal_source())
    c0 = run({"c_lr0": C0}, slots=1)
    na = c0["noadapt"]
    check("C with learning rate 0 == NoAdapt (probabilities; same weights, a vmapped kernel)", mx(c0["c_lr0"], na) <= tol,
          f"features {d0:.1e}; probabilities {mx(c0['c_lr0'], na):.1e}")

    # ------------------------------------------------------------ causality, episodic reset, batched == single
    ALL = dict(AB_ALL)
    for name, rows, force in (("A/B rows, mixed alarm", ALL, mixed), ("A/B rows, live alarm", ALL, None), ("C", {"c_vitta": C}, None)):
        base = run(rows, force=force)
        fut = run(rows, force=force, frame_fn=lambda cond, v: tests2.synth(cond, v, future=("va", 20)))
        before_ = max(mx({"va": base[n]["va"]}, {"va": fut[n]["va"]}, upto=20) for n in base)
        after_ = max(float(np.abs(base[n]["va"][20:] - fut[n]["va"][20:]).max()) for n in base)
        others = max(mx({v: base[n][v]}, {v: fut[n][v]}) for n in base for v in ("vb", "vc"))
        check(f"causality ({name}): outputs at steps < 20 and of other videos unchanged when frames from step 20 on change",
              before_ == 0.0 and others == 0.0 and after_ > 0, f"before {before_:.1e}, other videos {others:.1e}, after {after_:.1e}")
    for name, rows, force in (("A/B rows", ALL, mixed), ("C", {"c_vitta": C}, None)):
        alone = run(rows, vids=("va",), slots=1, force=force)
        after = run(rows, vids=("vb", "va"), slots=1, order=["vb", "va"], force=force)
        dd = max(mx({"va": alone[n]["va"]}, {"va": after[n]["va"]}) for n in alone)
        check(f"episodic reset ({name}): a video after another video in the same lane == the video alone", dd <= tol, f"{dd:.1e}")
    for name, rows, force in (("A/B rows, mixed alarm", ALL, mixed), ("C", {"c_vitta": C}, None)):
        packed = run(rows, slots=2, force=force)
        worst = 0.0
        for n in rows:
            for v in tests2.TV:
                single = run({n: rows[n]}, vids=(v,), slots=1, force=force)
                worst = max(worst, float(np.abs(single[n][v] - packed[n][v]).max()))
        check(f"batched lanes (2 slots, 3 videos) == single-lane runs ({name})", worst <= tol, f"{worst:.1e}")
    check("source network weights, affine values and buffers unchanged (C adapts private copies)",
          all(torch.equal(v, bb.net.state_dict()[k]) for k, v in before.items()))
    shutil.rmtree(tmp, ignore_errors=True)
    _ = c4
    return res


if __name__ == "__main__":
    dev = sys.argv[1] if len(sys.argv) > 1 else "cpu"
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    r = run_tests(dev)
    bad = [k for k, v in r.items() if not v["pass"]]
    print(f"{len(r) - len(bad)}/{len(r)} passed")
    sys.exit(1 if bad else 0)
