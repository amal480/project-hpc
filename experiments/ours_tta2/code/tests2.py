"""Unit tests (tta.md section 8, Stage 0 item 4). CPU: `.venv/bin/python experiments/ours_tta2/code/tests2.py cpu`.
Real source model; small synthetic videos (64x64 frames). Engine/alarm tests are copied from experiments/ours_tta/tests.py."""
import os
import shutil
import sys
import tempfile

import numpy as np
import torch

import c2
from c2 import OUT, WARM, AlarmLevel, AlarmScore, corrupted_mask
from engine import LaneGroup
import runner3
from runner2 import Ctx, Unit, row_defs, run_unit, schedule

TV = {"va": 40, "vb": 34, "vc": 21}


def synth(cond, v, future=None):
    T = TV[v]
    r = np.random.RandomState(len(v) * 7 + ord(v[-1]))
    x = r.randint(40, 200, (1, 8, 8, 3)).repeat(8, 1).repeat(8, 2) + r.randint(-12, 12, (T, 64, 64, 3))
    if cond == "bad":
        x = x + np.random.RandomState(99 + ord(v[-1])).normal(0, 90, x.shape)
    if future is not None and future[0] == v:
        x = x.copy()
        x[future[1]:] = np.random.RandomState(5).randint(0, 255, x[future[1]:].shape)
    return np.clip(x, 0, 255).astype(np.uint8)


def ref_bn(F1, F2, S1, S2, on, beta, m, alpha, delay, revert=True, warm=lambda t: False):
    """Plain single-lane reference of the BN update (copied from ours_tta/tests.py)."""
    T1, T2, b, src, pend, out = S1.copy(), S2.copy(), 0.0, True, None, []
    for t in range(len(on)):
        if pend and pend[0] <= t:
            _, _, T1, T2, b, src = pend
            pend = None
        out.append((T1.copy(), T2.copy(), b, src))
        if warm(t):
            continue
        if pend and ((pend[1] == "a" and not on[t]) or (pend[1] == "r" and on[t])):
            pend = None
        if pend:
            continue
        if on[t]:
            pend = (t + delay, "a", (1 - m) * T1 + m * F1[t], (1 - m) * T2 + m * F2[t], beta[t], False)
        elif not src and revert:
            R1, R2 = alpha * T1 + (1 - alpha) * S1, alpha * T2 + (1 - alpha) * S2
            rel = np.sqrt(((R1 - S1) ** 2 + (R2 - S2) ** 2).sum()) / np.sqrt((S1 ** 2 + S2 ** 2).sum())
            snap = rel < 1e-4
            pend = (t + delay, "r", S1.copy() if snap else R1, S2.copy() if snap else R2, b, snap)
    return out


def make_ctx(dev, root, loaded=None):
    c = Ctx("source", c2.MODELS["source"], dev=dev, precision="fp32_strict", root=root, loaded=loaded)
    c.frame_fn = synth
    c.nsteps = lambda v: TV[v]
    c.enforce_noadapt = c.check_noadapt = False
    g = torch.cat([c.bb.source(torch.from_numpy(synth("clean", v)))[1] for v in TV]).double().cpu().numpy()
    c.mu_s, var = g.mean(0), g.var(0)
    c.var_s = np.maximum(var, 0.01 * np.median(var))
    c.th = {"99": 20.0, "95": 10.0}
    c.saved = lambda model, cond, v, kind="feat_last": c.bb.source(torch.from_numpy(synth(cond, v)))[0].cpu().numpy()
    return c


def run_tests(dev="cpu"):
    res = {}

    def check(name, ok, detail=""):
        res[name] = {"pass": bool(ok), "detail": str(detail)}
        print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}", flush=True)
    tmp = tempfile.mkdtemp(prefix="tests2_", dir=OUT)
    ctx = make_ctx(dev, tmp)
    bb = ctx.bb
    tol = 1e-5 if dev == "cpu" else 1e-4
    before = {k: v.clone() for k, v in bb.net.state_dict().items()}
    # ---------------------------------------------------------------- alarm
    g = np.random.RandomState(0).normal(size=(30, 5))
    d = AlarmScore(np.zeros(5), np.ones(5), 0.1).video(g, True)
    w = [np.array([0.1 * 0.9 ** (t - i) for i in range(t + 1)]) for t in range(30)]
    check("alarm: bias-corrected average", np.allclose(d, [np.mean(((w[t][:, None] * g[:t + 1]).sum(0) / w[t].sum()) ** 2) for t in range(30)], atol=1e-12))
    x = np.array([9.] * 8 + [1.5] * 3 + [0.] + [1.5] * 4 + [2.5] * 4 + [1.7] * 20 + [1.5] * 8 + [0.7] * 8 + [0.] * 3)
    lv = AlarmLevel(1.0, 2.0).video(x, True)
    i = 12
    exp = np.zeros(len(x), int)
    exp[i + 3:i + 7], exp[i + 7:] = 1, 2
    j = i + 28
    exp[j + 7:] = 1
    exp[j + 15:] = 0
    check("alarm: 4-up / 8-down rules, warm-up ignored", (lv == exp).all(), lv.tolist() if (lv != exp).any() else "")
    # --------------------------------------------------------------- engine
    fr = torch.from_numpy(synth("bad", "va"))
    f_src, g_src = bb.source(fr)
    mk = lambda la, **k: dict({"cond": 0, "layers": la, "m": 0.05, "alpha": 0.9, "revert": True, "delay": 1, "policy": "episodic"}, **k)  # noqa: E731
    G = LaneGroup(bb, [mk("l34"), mk("all"), mk("l24")])
    x0 = bb.norm(fr[:1])
    s1, s2 = bb.low(x0)
    f0 = G.predict(x0, s1, s2)
    check("adaptation off equals the source network", float((f0 - f_src[:1]).abs().max()) < tol * 10, f"{float((f0 - f_src[:1]).abs().max()):.1e}")
    got, hk = {}, []
    for k, (_, m) in enumerate(bb.bns):
        hk.append(m.register_forward_pre_hook(lambda mod, inp, k=k: got.__setitem__(k, inp[0].float().clone())))
    with bb.ctx():
        bb.net.layer4(bb.net.layer3(bb.low(x0)[1]))
    [h.remove() for h in hk]
    pos = G.ids.index(1)
    e1 = max(float((G.F1[pos, s:e] - got[k].mean((2, 3))[0]).abs().max()) for k, (s, e) in enumerate(bb.off))
    check("BN-input first/second moments equal hook values", e1 < tol * 10, f"{e1:.1e}")
    on = torch.ones(3, dtype=torch.bool, device=bb.dev)
    be = torch.full((3,), 0.5, device=bb.dev, dtype=torch.float64)
    Dm0 = G.Dm.clone()
    G.update(on, be, False)
    check("frame t does not change the statistics that predicted step t", torch.equal(Dm0, G.Dm))
    F1, F2 = G.F1.double().clone(), G.F2.double().clone()
    G.predict(x0, s1, s2)
    t1, t2 = 0.95 * bb.S1 + 0.05 * F1[pos], 0.95 * bb.S2 + 0.05 * F2[pos]
    m1 = 0.5 * bb.S1 + 0.5 * t1
    check("D from mixed moments, variance floor 1e-5", torch.allclose(G.Dm[pos], m1.float())
          and torch.allclose(G.Dv[pos], (0.5 * bb.S2 + 0.5 * t2 - m1 ** 2).clamp_min(1e-5).float()))
    for _ in range(400):
        G.update(~on, be, False)
        G.commit()
    check("a full revert restores the source exactly", torch.equal(G.Dm, bb.Sm.expand_as(G.Dm)) and torch.equal(G.Dv, bb.Sv.expand_as(G.Dv)) and bool(G.at_src.all()))
    check("only BN statistics in use change; weights, affine values and buffers never", all(torch.equal(v, bb.net.state_dict()[k]) for k, v in before.items()))
    worst = 0.0
    for delay in (1, 2, 4):
        rr = np.random.RandomState(delay)
        ls = [mk("all", delay=delay), mk("all", delay=delay, revert=False), mk("all", delay=delay, m=0.01, alpha=0.5)]
        G = LaneGroup(bb, ls)
        T = 60
        onn = np.repeat(rr.rand(3, T // 3) < 0.5, 3, axis=1)
        bet = np.where(rr.rand(3, T) < 0.5, 0.25, 0.8)
        fa = bb.S1.cpu().numpy()[None, None] + rr.normal(0, 0.3, (3, T, 1))
        fb = bb.S2.cpu().numpy()[None, None] + 1.0 + rr.rand(3, T, 1)
        refs = [ref_bn(fa[k].astype(np.float32).astype(float), fb[k].astype(np.float32).astype(float), bb.S1.cpu().numpy(),
                       bb.S2.cpu().numpy(), onn[k], bet[k], ls[q]["m"], ls[q]["alpha"], delay, ls[q]["revert"], warm=lambda t: t < 8)
                for k, q in enumerate(G.ids)]
        for t in range(T):
            G.commit()
            for k in range(3):
                a1, a2, b, src = refs[k][t]
                worst = max(worst, np.abs(G.T1[k].cpu().numpy() - a1).max(), np.abs(G.T2[k].cpu().numpy() - a2).max(),
                            abs(float(G.beta[k]) - b) if not src else 0, float(bool(G.at_src[k]) != src))
            G.F1, G.F2 = (torch.as_tensor(z[:, t], device=bb.dev).float().expand(3, bb.C).clone() for z in (fa, fb))
            G.update(torch.as_tensor(onn[:, t], device=bb.dev), torch.as_tensor(bet[:, t], device=bb.dev), t < 8)
    check("delays 1/2/4, cancelled updates, reverts, warm-up, no-revert match the reference", worst < 1e-9, f"{worst:.1e}")
    # --------------------------------------------------------------- runner
    check("switch / transient boundaries", corrupted_mask(7, "switch").tolist() == [False] * 3 + [True] * 4
          and corrupted_mask(10, "transient").tolist() == [False] * 3 + [True] * 3 + [False] * 4)
    rows = row_defs([0.5, 1.0], {"all": 1, "l34": 1}, sensitivity=True)
    vids = list(TV)
    U = Unit(run_unit(ctx, "full", vids, ("bad", "transient"), rows))
    lv = U.alarm("level99")["va"]
    check("alarm turns on only after the corruption starts", lv[:13].max() == 0 and lv[13:27].max() > 0, lv.tolist())
    gg = {v: np.where(corrupted_mask(TV[v], "transient")[:, None], bb.source(torch.from_numpy(synth("bad", v)))[1].double().cpu().numpy(),
                      bb.source(torch.from_numpy(synth("clean", v)))[1].double().cpu().numpy()) for v in vids}
    dd = max(float(np.abs(U.alarm("d")[v] - AlarmScore(ctx.mu_s, ctx.var_s, c2.RHO).video(gg[v], True).astype(np.float32)).max()) for v in vids)
    check("alarm input comes from the source pass, unaffected by adaptation", dd < 1e-3, f"{dd:.1e}")
    ctx.frame_fn = lambda c, v: synth(c, v, future=("vb", 20))
    U2 = Unit(run_unit(ctx, "future", vids, ("bad", "transient"), rows))
    ctx.frame_fn = synth
    w1 = max(float(np.abs(U.probs(n)["vb"][:20].astype(np.float32) - U2.probs(n)["vb"][:20].astype(np.float32)).max()) for n in ["noadapt"] + list(rows))
    w2 = max(float(np.abs(U.probs(n)["vb"][20:] - U2.probs(n)["vb"][20:]).max()) for n in rows)
    check("changing future frames does not change earlier outputs", w1 <= (0 if dev == "cpu" else 1e-3) and w2 > 0, f"before {w1:.1e}, after {w2:.1e}")
    off = {k: dict(r, mode="alarm", pct="99") for k, r in rows.items() if r["mode"] == "alarm"}
    th = ctx.th
    ctx.th = {"99": 1e12, "95": 1e12}
    Uo = Unit(run_unit(ctx, "off", vids, ("bad", "persistent"), off))
    ctx.th = th
    wo = max(float(np.abs(Uo.probs(n)[v] - Uo.probs("noadapt")[v]).max()) for n in off for v in vids)
    check("with the alarm never on, every alarm row equals NoAdapt", wo <= 2e-3, f"{wo:.1e} (float16 storage)")
    wb = 0.0
    for n in rows:
        u1 = Unit(run_unit(ctx, f"single_{n}", ["vb"], ("bad", "transient"), {n: rows[n]}))
        wb = max(wb, float(np.abs(u1.probs(n)["vb"] - U.probs(n)["vb"]).max()))
    check("batched (3 videos x 10 rows) equals one lane alone; episodic reset per video", wb <= 2e-3, f"{wb:.1e}")
    ctx.lane_cap = 10
    run_unit(ctx, "resume", vids, ("bad", "transient"), rows, stop_after_wave=0)
    Ur = Unit(run_unit(ctx, "resume", vids, ("bad", "transient"), rows))
    ctx.lane_cap = c2.LANE_CAP
    wr = max(float(np.abs(Ur.probs(n)[v] - U.probs(n)[v]).max()) for n in rows for v in vids)
    check("stop after wave 1 and resume gives the same result (with smaller waves)", wr <= 2e-3, f"{wr:.1e}")
    sc = schedule(rows["ours"], np.array([0, 1, 2]))
    sa = schedule(rows["ema"], np.array([0, 1, 2]))
    sn = schedule(rows["ours_no_levels"], np.array([0, 1, 2]))
    check("schedules: levels pick beta; no-levels uses 1.0; always-on ignores the alarm",
          sc[0].tolist() == [False, True, True] and sc[1][1:].tolist() == [0.5, 1.0] and sa[0].all() and (sa[1] == 1).all()
          and sn[1][1:].tolist() == [1.0, 1.0])
    # ------------------------------------------------- BN-prior row and the packed runner (relaunch 2026-12-04)
    import copy
    net2 = copy.deepcopy(bb.net)

    class PriorBN(torch.nn.Module):          # independent reference: D = (16 S + F_t) / 17 from mixed moments
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, x):
            m, N = self.m, 16.0
            S1 = m.running_mean.double()
            S2 = S1 ** 2 + m.running_var.double()
            xd = x.double()
            d1 = (N * S1 + xd.mean((2, 3))[0]) / (N + 1)
            d2 = (N * S2 + xd.square().mean((2, 3))[0]) / (N + 1)
            var = (d2 - d1 ** 2).clamp_min(1e-5)
            y = (xd - d1[None, :, None, None]) / (var[None, :, None, None] + m.eps).sqrt()
            return (y * m.weight.double()[None, :, None, None] + m.bias.double()[None, :, None, None]).float()

    def swap(mod):
        for k, ch in mod.named_children():
            if isinstance(ch, torch.nn.BatchNorm2d):
                setattr(mod, k, PriorBN(ch))
            else:
                swap(ch)
    swap(net2)
    with torch.no_grad():
        ref = net2.layer4(net2.layer3(net2.layer2(net2.layer1(net2.maxpool(net2.relu(net2.bn1(net2.conv1(x0)))))))).mean((2, 3))
    G = LaneGroup(bb, [mk("all", prior_n=16), mk("all")])
    act = torch.tensor([True, True], device=bb.dev)
    fp = G.predict(x0, s1, s2, act)
    pp = G.ids.index(0)
    ep = float((fp[pp] - ref[0]).abs().max() / ref.abs().max())
    es = float((fp[1 - pp] - f_src[0]).abs().max())
    check("BN-prior N=16 equals an independent per-frame reference; other lanes unaffected", ep < 1e-4 and es < tol * 10, f"rel {ep:.1e}, other lane {es:.1e}")
    G.predict(x0, s1, s2, torch.tensor([False, False], device=bb.dev))
    ew = float((G.predict(x0, s1, s2, torch.tensor([False, False], device=bb.dev))[pp] - f_src[0]).abs().max())
    check("BN-prior lane before its warm-up ends equals the source network", ew < tol * 10, f"{ew:.1e}")
    ctx.fp32_probs = True
    rows2 = row_defs([0.5, 1.0], {"all": 1, "l34": 1}, sensitivity=True)
    Uw = Unit(run_unit(ctx, "eq_waves", vids, ("bad", "transient"), rows2))
    variants = {"packed, 2 slots (refills)": dict(slots=2), "packed, 1 slot (all refills)": dict(slots=1),
                "packed, other order, 3 slots": dict(slots=3, order=["vc", "va", "vb"]),
                "packed, other order, 2 slots": dict(slots=2, order=["vb", "vc", "va"])}
    for k, (name, kw) in enumerate(variants.items()):
        Up = Unit(runner3.run_unit(ctx, f"eq_packed{k}", vids, ("bad", "transient"), rows2, **kw))
        wp = max(float(np.abs(Up.probs(n)[v] - Uw.probs(n)[v]).max()) for n in ["noadapt"] + list(rows2) for v in vids)
        al = all(np.array_equal(Up.alarm(q)[v], Uw.alarm(q)[v]) for q in ("d", "level99", "level95") for v in vids)
        check(f"packed runner equals the wave runner ({name}), every row", wp <= (1e-4 if dev == "cpu" else 1e-3) and al, f"{wp:.1e}")
    no_new = {n: r for n, r in rows2.items() if n != "bnprior16"}
    Un = Unit(runner3.run_unit(ctx, "eq_without_new_row", vids, ("bad", "transient"), no_new, slots=2))
    Up = Unit(runner3.run_unit(ctx, "eq_packed0", vids, ("bad", "transient"), rows2, slots=2))
    wn = max(float(np.abs(Un.probs(n)[v] - Up.probs(n)[v]).max()) for n in ["noadapt"] + list(no_new) for v in vids)
    check("adding the BN-prior row changes no other row", wn <= (1e-4 if dev == "cpu" else 1e-3), f"{wn:.1e}")
    ctx.fp32_probs = False
    from sklearn.metrics import average_precision_score
    rr = np.random.RandomState(3)
    Pm, Ym = np.round(rr.rand(300, 4), 2), (rr.rand(300, 4) < 0.2).astype(float)
    vi = rr.randint(0, 6, 300)
    W = np.array([[1] * 6, [2, 0, 1, 1, 0, 2]])
    got_ = c2.boot_map(Pm, Ym, vi, W, dev)
    exp_ = [100 * np.mean([average_precision_score(Ym[np.concatenate([np.repeat(np.nonzero(vi == q)[0], w_[q]) for q in range(6)]), c],
                                                   Pm[np.concatenate([np.repeat(np.nonzero(vi == q)[0], w_[q]) for q in range(6)]), c])
                           for c in range(4)]) for w_ in W]
    check("bootstrap mAP equals scikit-learn on resampled videos (ties)", np.allclose(got_, exp_, atol=1e-3), f"{got_} {exp_}")
    shutil.rmtree(tmp)
    return res


if __name__ == "__main__":
    torch.set_num_threads(4)
    r = run_tests(sys.argv[1] if len(sys.argv) > 1 else "cpu")
    bad = [k for k, v in r.items() if not v["pass"]]
    print(f"{len(r) - len(bad)}/{len(r)} passed", ("FAILED: " + "; ".join(bad)) if bad else "")
    sys.exit(1 if bad else 0)
