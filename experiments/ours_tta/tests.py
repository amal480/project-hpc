"""Unit tests of phase_c.md section 8, Stage 0 item 4. Run on the CPU or the GPU:
  .venv/bin/python experiments/ours_tta/tests.py [cpu|cuda]
Small synthetic videos (64x64 frames) go through the real (b) backbone and heads."""
import copy
import os
import shutil
import sys
import tempfile

import numpy as np
import torch
import torch.nn.functional as F

import common as Cm
from common import OUT, AlarmLevel, AlarmScore, corrupted_mask
from engine import LaneGroup
from headlanes import BUF, HeadLanes, entropy, guard_mask, run_head
from runner import Ctx, Unit, additions_on_saved, lane, run_additions, run_unit, schedule

TV = {"va": 40, "vb": 34}


def synth(cond, v, future=None):
    """Deterministic uint8 frames; 'bad' = strong noise. future=(v, t): random frames from step t on."""
    T = TV[v]
    r = np.random.RandomState(len(v) * 7 + ord(v[-1]))
    base = r.randint(40, 200, (1, 8, 8, 3)).repeat(8, 1).repeat(8, 2)
    x = base + r.randint(-12, 12, (T, 64, 64, 3))
    if cond == "bad":
        x = x + np.random.RandomState(99).normal(0, 90, x.shape)
    if future is not None and future[0] == v:
        x = x.copy()
        x[future[1]:] = np.random.RandomState(5).randint(0, 255, x[future[1]:].shape)
    return np.clip(x, 0, 255).astype(np.uint8)


def make_ctx(dev, precision="fp32_strict", net=None, root=None):
    c = Ctx(dev=dev, precision=precision, root=root)
    c.frame_fn = synth
    c.nsteps = lambda v: TV[v]
    g = torch.cat([c.bb.source(torch.from_numpy(synth("clean", v)))[1] for v in TV]).double().cpu().numpy()
    c.mu_s = g.mean(0)
    v = g.var(0)
    c.var_s = np.maximum(v, 0.01 * np.median(v))
    c.th = {f"{p}|{r}|{q}": 20.0 for p in Cm.POLICIES for r in (0.05, 0.1, 0.5) for q in (95, 99)}
    return c


def ref_bn(F1, F2, S1, S2, on, beta, m, alpha, delay, revert=True, warm=lambda t: False):
    """Plain single-lane reference of section 3.1: list of (T1, T2, beta, at_source) in use at each step."""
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


def ref_head(h, feats, level, gru, head, alpha, delay, fisher, floor):
    """Plain single-lane reference of section 3.2 for one video (GRU options, LayerNorm update)."""
    net = copy.deepcopy(h[0]).eval()
    x = (feats - h[1]) / h[2]
    ln = net.proj[1]
    th0 = torch.cat([ln.weight, ln.bias]).detach().clone()
    th, mom, pend, low, wait = th0.clone(), torch.zeros_like(th0), None, 0, 0
    hprev, P, hh, prev, cnt = [], [], None, False, [0, 0, 0, 0]

    def fwd(z, h0, t):
        u = F.layer_norm(net.proj[0](z), (512,), eps=ln.eps)
        o, hn = net.gru(torch.relu(u * t[:512] + t[512:])[None], h0)
        return net.cls(o)[0], hn
    zero = torch.zeros(1, 1, 1024, device=x.device)
    hh = zero
    for t in range(len(x)):
        if pend and pend[0] <= t:
            th, pend = pend[2], None
        hprev.append(hh)
        with torch.no_grad():
            lg, hh = fwd(x[t:t + 1], hh, th)
        P.append(lg[0].float().softmax(-1))
        if t < 8:
            continue
        on = level[t] > 0
        changed, prev = on != prev, on
        if changed and gru == "reset":
            hh = zero
        if gru == "replay":
            if changed:
                wait = 16
            elif wait:
                wait -= 1
                if wait == 0:
                    with torch.no_grad():
                        _, hh = fwd(x[t - 15:t + 1], zero, th)
        if head is None:
            continue
        if not on:
            if pend and pend[1] == "u":
                pend = None
            mom = torch.zeros_like(mom)
            if not pend:
                new = alpha * th + (1 - alpha) * th0
                pend = (t + delay, "r", th0.clone() if (new - th0).norm() / th0.norm() < 1e-4 else new)
            continue
        if pend and pend[1] == "r":
            pend = None
        if t + 1 < BUF or (t + 1) % 4 or pend:
            continue
        p = th.clone().requires_grad_(True)
        net.gru.train()
        lg, _ = fwd(x[t - BUF + 1:t + 1], hprev[t - BUF + 1], p)
        net.gru.eval()
        H = entropy(lg)
        low = low + 1 if float(H.mean()) < floor else 0
        if low >= 3:
            pend, mom, low = (t + delay, "u", th0.clone()), torch.zeros_like(mom), 0
            cnt[3] += 1
            continue
        pred = lg.argmax(-1).tolist()
        keep = list(range(BUF))
        if head["guard"]:
            act = [i for i in range(BUF) if pred[i] > 0]
            if len(act) < 4:
                cnt[2] += 1
                continue
            keep = sorted(act + [i for i in range(BUF) if pred[i] == 0][::-1][:len(act)])
        loss = H[keep].mean() + head["lam"] * (fisher * (p - th0) ** 2).sum()
        g, = torch.autograd.grad(loss, p)
        mom = 0.9 * mom + g
        pend = (t + delay, "u", (th - head["lr"] * (1.0 if level[t] == 2 else 0.5) * mom).detach())
        cnt[0] += 1
        cnt[1] += len(keep)
    return torch.stack(P), th, cnt


def run_tests(dev="cpu", precision="fp32_strict"):
    res = {}

    def check(name, ok, detail=""):
        res[name] = {"pass": bool(ok), "detail": str(detail)}
        print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}", flush=True)

    tmp = tempfile.mkdtemp(prefix="tests_", dir=OUT)
    ctx = make_ctx(dev, precision, root=tmp)
    bb = ctx.bb
    vids = ["va", "vb"]
    tol = 1e-5 if dev == "cpu" else 1e-4
    net_before = {k: v.clone() for k, v in bb.net.state_dict().items()}

    # ---------------------------------------------------------------- alarm
    r = np.random.RandomState(0)
    g = r.normal(size=(30, 5))
    mu, var = np.zeros(5), np.ones(5)
    a = AlarmScore(mu, var, 0.1)
    d = a.video(g, True)
    w = [np.array([0.1 * 0.9 ** (t - i) for i in range(t + 1)]) for t in range(30)]
    ref = [np.mean(((w[t][:, None] * g[:t + 1]).sum(0) / w[t].sum()) ** 2) for t in range(30)]
    check("alarm: score equals the bias-corrected weighted mean", np.allclose(d, ref, atol=1e-12))
    x = np.array([9.] * 8 + [1.5] * 3 + [0.] + [1.5] * 4 + [2.5] * 4 + [1.7] * 20 + [1.5] * 8 + [0.7] * 8 + [0.] * 3)
    lv = AlarmLevel(1.0, 2.0).video(x, True)
    i = 8 + 3 + 1
    exp = np.zeros(len(x), int)
    exp[i + 3:i + 7] = 1                                # 4th step >= mild -> mild
    exp[i + 7:] = 2                                     # 4th step >= strong -> strong
    j = i + 8 + 20                                      # 1.5 < 0.8 * 2 for 8 steps -> mild (1.5 >= 1)
    exp[j + 7:] = 1
    exp[j + 8 + 7:] = 0                                 # 0.7 < 0.8 for 8 steps -> none
    check("alarm: 4-up / 8-down rules, warm-up ignored", (lv == exp).all(), lv.tolist() if (lv != exp).any() else "")
    L2 = AlarmLevel(1.0, 2.0)
    L2.video(np.full(20, 5.0), True)
    cont, epi = L2.video(np.full(6, 5.0), False), AlarmLevel(1.0, 2.0)
    epi.video(np.full(20, 5.0), True)
    check("alarm: continual carries the level, episodic resets it",
          (cont == 2).all() and (epi.video(np.full(6, 5.0), True) == 0).all())
    g2 = g.copy(); g2[20:] += 50
    check("alarm: future g does not change earlier scores",
          np.array_equal(AlarmScore(mu, var, 0.1).video(g, True)[:20], AlarmScore(mu, var, 0.1).video(g2, True)[:20]))

    # ------------------------------------------------------------- engine
    fr = torch.from_numpy(synth("bad", "va"))
    f_src, g_src = bb.source(fr)
    mk = lambda la, **k: dict({"cond": 0, "layers": la, "m": 0.05, "alpha": 0.9, "revert": True, "delay": 1,      # noqa: E731
                               "policy": "continual"}, **k)
    lanes = [mk("l34"), mk("all"), mk("l24")]
    G = LaneGroup(bb, lanes)
    x0 = bb.norm(fr[:1])
    s1, s2 = bb.low(x0)
    f0 = G.predict(x0, s1, s2)
    check("engine: adaptation off equals the source network", float((f0 - f_src[:1]).abs().max()) < tol * 10,
          f"max |df| = {float((f0 - f_src[:1]).abs().max()):.1e}")
    check("alarm input: layer1 statistics come from the source pass", torch.allclose(bb.g_of(s1), g_src[:1], atol=tol))
    # moments vs hooks on the source network
    got, hk = {}, []
    for k, (_, m) in enumerate(bb.bns):
        hk.append(m.register_forward_pre_hook(lambda mod, inp, k=k: got.__setitem__(k, inp[0].float().clone())))
    with bb.ctx():
        bb.net.layer4(bb.net.layer3(bb.low(x0)[1]))
    [h.remove() for h in hk]
    pos = G.ids.index(1)                                                  # the "all" lane collects every layer
    e1 = max(float((G.F1[pos, s:e] - got[k].mean((2, 3))[0]).abs().max()) for k, (s, e) in enumerate(bb.off))
    e2 = max(float(((G.F2[pos, s:e] - (got[k] ** 2).mean((2, 3))[0]).abs() / (1 + (got[k] ** 2).mean((2, 3))[0])).max())
             for k, (s, e) in enumerate(bb.off))
    check("engine: first/second BN-input moments equal hook values", max(e1, e2) < tol * 10, f"{e1:.1e} {e2:.1e}")
    on = torch.ones(3, dtype=torch.bool, device=bb.dev)
    be = torch.full((3,), 0.5, device=bb.dev, dtype=torch.float64)
    Dm0 = G.Dm.clone()
    G.update(on, be, False)
    check("causality: frame t does not change the statistics that predicted step t", torch.equal(Dm0, G.Dm))
    F1, F2 = G.F1.double().clone(), G.F2.double().clone()
    G.predict(x0, s1, s2)
    t1 = 0.95 * bb.S1 + 0.05 * F1[pos]
    t2 = 0.95 * bb.S2 + 0.05 * F2[pos]
    m1 = 0.5 * bb.S1 + 0.5 * t1
    var = (0.5 * bb.S2 + 0.5 * t2 - m1 ** 2).clamp_min(1e-5)
    check("engine: D mean/variance come from mixed moments (available at t+1)",
          torch.allclose(G.Dm[pos], m1.float()) and torch.allclose(G.Dv[pos], var.float()) and not torch.equal(Dm0, G.Dm))
    st = bb.stage
    ok = all(torch.equal(G.Dm[k][st < s], bb.Sm[st < s]) and torch.equal(G.Dv[k][st < s], bb.Sv[st < s])
             and not torch.equal(G.Dm[k][st >= s], bb.Sm[st >= s])
             for k, s in ((G.ids.index(0), 3), (G.ids.index(1), 0), (G.ids.index(2), 2)))
    check("engine: only the chosen layers' statistics change", ok)
    for _ in range(400):
        G.update(~on, be, False)
        G.commit()
    check("engine: a full revert restores the source exactly",
          torch.equal(G.Dm, bb.Sm.expand_as(G.Dm)) and torch.equal(G.Dv, bb.Sv.expand_as(G.Dv))
          and torch.equal(G.T1, bb.S1.expand_as(G.T1)) and bool(G.at_src.all()))
    check("engine: network weights, BN affine values and buffers never change",
          all(torch.equal(v, bb.net.state_dict()[k]) for k, v in net_before.items()))

    # delays, cancelling, warm-up and no-revert against the plain reference
    T, worst = 60, 0.0
    for delay in (1, 2, 4):
        rr = np.random.RandomState(delay)
        ls = [mk("all", delay=delay), mk("all", delay=delay, revert=False), mk("all", delay=delay, m=0.01, alpha=0.5)]
        G = LaneGroup(bb, ls)
        onn = np.repeat(rr.rand(3, T // 3) < 0.5, 3, axis=1)
        bet = np.where(rr.rand(3, T) < 0.5, 0.25, 0.8)
        f1 = bb.S1.cpu().numpy()[None, None] + rr.normal(0, 0.3, (3, T, 1))
        f2 = bb.S2.cpu().numpy()[None, None] + 1.0 + rr.rand(3, T, 1)
        refs = [ref_bn(f1[k].astype(np.float32).astype(float), f2[k].astype(np.float32).astype(float),
                       bb.S1.cpu().numpy(), bb.S2.cpu().numpy(), onn[k], bet[k], ls[q]["m"], ls[q]["alpha"], delay,
                       ls[q]["revert"], warm=lambda t: t < 8) for k, q in enumerate(G.ids)]
        for t in range(T):
            G.commit()
            for k in range(3):
                a1, a2, b, src = refs[k][t]
                e = max(np.abs(G.T1[k].cpu().numpy() - a1).max(), np.abs(G.T2[k].cpu().numpy() - a2).max())
                worst = max(worst, e, abs(float(G.beta[k]) - b) if not src else 0, float(bool(G.at_src[k]) != src))
            G.F1, G.F2 = (torch.as_tensor(z[:, t], device=bb.dev).float().expand(3, bb.C).clone() for z in (f1, f2))
            G.update(torch.as_tensor(onn[:, t], device=bb.dev), torch.as_tensor(bet[:, t], device=bb.dev), t < 8)
    check("engine: delays 1/2/4, cancelled updates, reverts, warm-up, no-revert match the reference", worst < 1e-9, f"{worst:.1e}")

    # ------------------------------------------------------ streams, runner
    check("streams: switch and transient boundaries",
          corrupted_mask(7, "switch").tolist() == [False] * 3 + [True] * 4 and
          corrupted_mask(10, "transient").tolist() == [False] * 3 + [True] * 3 + [False] * 4)
    cells = [("bad", "persistent"), ("bad", "switch"), ("bad", "transient")]
    rows = []
    for c in range(3):
        for pol in Cm.POLICIES:
            rows += [lane("ema", pol, c, "all", 0.05, (1.0, 1.0), mode="always"),
                     lane("core", pol, c, "l34", 0.05, (0.25, 0.5), rho=0.5),
                     lane("no_levels", pol, c, "l24", 0.05, (0.25, 0.5), levels=False, rho=0.5)]
    U = run_unit(ctx, "full", vids, cells, rows, fresh_rows=("ema", "core"), track_rows=("core",), save_core=True,
                 check_saved=False)
    lv = U.alarm("episodic", 0.5, cells[2], 99)["va"]
    k = corrupted_mask(40, "transient")
    check("runner: the alarm turns on only after corruption starts", lv[:13].max() == 0 and lv[13:30].max() > 0, lv.tolist())
    # future frames
    ctx.frame_fn = lambda c, v: synth(c, v, future=("vb", 20))
    U2 = run_unit(ctx, "future", vids, cells, rows, check_saved=False)
    ctx.frame_fn = synth
    worst, later = 0.0, 0.0
    for l in rows + [{"row": "noadapt", "policy": "none", "cond": c} for c in range(3)]:
        a, b = (u.probs(l["row"], l["policy"], cells[l["cond"]]) for u in (U, U2))
        worst = max(worst, np.abs(a["va"] - b["va"]).max(), np.abs(a["vb"][:20] - b["vb"][:20]).max())
        later = max(later, np.abs(a["vb"][20:] - b["vb"][20:]).max())
    check("causality: changing future frames does not change earlier outputs", worst <= (0 if dev == "cpu" else 1e-5) and later > 0,
          f"before {worst:.1e}, after {later:.1e}")
    # reset policies
    Ub = run_unit(ctx, "alone", ["vb"], cells, rows, check_saved=False)
    de = max(np.abs(U.probs(l["row"], "episodic", cells[l["cond"]])["vb"] - Ub.probs(l["row"], "episodic", cells[l["cond"]])["vb"]).max()
             for l in rows if l["policy"] == "episodic")
    dc = np.abs(U.probs("ema", "continual", cells[0])["vb"] - Ub.probs("ema", "continual", cells[0])["vb"]).max()
    check("policies: episodic video 2 equals running it alone; continual carries state over", de <= tol and dc > 1e-6,
          f"episodic {de:.1e}, continual {dc:.1e}")
    # batched vs one lane at a time (small version of Stage 0 check 5)
    w1 = 0.0
    for l in [rows[0], rows[1], rows[2], rows[7], rows[10], rows[16]]:
        u1 = run_unit(ctx, f"single_{l['row']}_{l['policy']}_{l['cond']}", vids, [cells[l["cond"]]], [dict(l, cond=0)], check_saved=False)
        a, b = U.probs(l["row"], l["policy"], cells[l["cond"]]), u1.probs(l["row"], l["policy"], cells[l["cond"]])
        w1 = max(w1, max(np.abs(a[v] - b[v]).max() for v in vids))
    check("runner: lanes do not share statistics (batched equals single-lane)", w1 <= 1e-3, f"{w1:.1e}")
    ctx.max_sub = 5
    Us = run_unit(ctx, "sub", vids, cells, rows, check_saved=False)
    ctx.max_sub = 400
    w2 = max(np.abs(U.probs(l["row"], l["policy"], cells[l["cond"]])[v] - Us.probs(l["row"], l["policy"], cells[l["cond"]])[v]).max()
             for l in rows for v in vids)
    check("runner: smaller sub-batches give the same results", w2 <= 1e-3, f"{w2:.1e}")

    # ------------------------------------------------------------ additions
    heads = ctx.heads["joint"]
    vname = Cm.videos()["heldout"][1]
    fa = torch.as_tensor(Cm.saved("feat_last", "clean", vname).astype(np.float32), device=dev)
    fb_ = torch.as_tensor(Cm.saved("feat_last", "jpeg_s5", vname).astype(np.float32), device=dev)
    n = len(fa)
    level = np.zeros(n, np.int8)
    level[20:110], level[60:80], level[118:170], level[176:200] = 1, 2, 2, 1
    fish = torch.rand(1024, generator=torch.Generator().manual_seed(0)).to(dev) * 1e-3
    P, _ = run_head(heads, torch.stack([fa, fb_]))
    hl = HeadLanes(heads, [dict(src=s, policy="episodic", gru="none", head=None, alpha=0.9, delay=1) for s in (0, 1)], dev)
    Q = run_additions(hl, torch.stack([fa, fb_]), np.stack([level, level]))
    check("additions: off equals the plain streaming head", np.abs(Q - P.cpu().numpy()).max() < 1e-4, f"{np.abs(Q - P.cpu().numpy()).max():.1e}")
    specs = []
    for gru in ("none", "reset", "replay"):
        for hd in (None, {"lr": 4e-3, "lam": 500.0, "guard": False}, {"lr": 1.6e-2, "lam": 2000.0, "guard": True}):
            specs.append(dict(gru=gru, head=hd, alpha=0.9, delay=1 + (gru == "replay") * 2))
    for floor in (0.0, 1e9):
        al = [dict(s, src=q % 2, policy="episodic") for q, s in enumerate(specs)]
        hl = HeadLanes(heads, al, dev, [fish[:512], fish[512:]], floor)
        Q = run_additions(hl, torch.stack([fa, fb_]), np.stack([level, level]))
        worst, cok, cs = 0.0, True, []
        for q, s in enumerate(al):
            p, th, cnt = ref_head(heads, (fa, fb_)[s["src"]], level, s["gru"], s["head"], s["alpha"], s["delay"], fish, floor)
            worst = max(worst, float(np.abs(Q[q] - p.cpu().numpy()).max()))
            cok &= hl.cnt[q, :4].tolist() == cnt
            cs.append(cnt)
        check(f"additions: GRU options, guard, updates, collapse reset and delays match the reference (floor {floor:g})",
              worst < 1e-3 and cok, f"max |dp| {worst:.1e}; counts ok {cok}; e.g. {cs[1]} {cs[2]}")
        if floor == 0.0:
            ch = float(np.abs(Q[1] - Q[0 if al[1]["src"] == 0 else 0]).max())
            moved = float((hl.th - hl.th0).abs().max())
            check("additions: head updates really change the predictions", ch > 0 and (hl.cnt[:, 0] > 0).any(), f"theta moved {moved:.1e}")
    off = np.zeros(400, np.int8)
    off[8:120] = 2
    hl = HeadLanes(heads, [dict(src=0, policy="episodic", gru="none", head=specs[1]["head"], alpha=0.9, delay=1)], dev,
                   [fish[:512], fish[512:]], 0.0)
    run_additions(hl, fb_[:1].expand(400, 2048)[None] + torch.randn(1, 400, 2048, device=dev) * fb_.std(), off[None])
    check("additions: LayerNorm returns exactly to the source values after the alarm turns off",
          torch.equal(hl.th[0], hl.th0) and int(hl.cnt[0, 0]) > 0, f"{int(hl.cnt[0, 0])} updates")
    check("additions: only the 1,024 LayerNorm values can change (shared head unchanged)",
          all(not p.requires_grad for p in heads[0].parameters()) and hl.th0.numel() == 1024)
    sel, na = guard_mask(torch.tensor([[0, 0, 3, 0, 0, 5, 0, 0]]))
    check("guard: all action steps plus as many of the most recent background steps",
          sel[0].tolist() == [False, False, True, False, False, True, True, True] and int(na) == 2, sel[0].tolist())
    # saved core features vs in-line additions
    adds = [{"row": r_, "policy": p, "cond": c, "gru": g_, "head": None, "alpha": 0.9, "delay": 1}
            for c in range(3) for p in Cm.POLICIES for r_, g_ in (("x_reset", "reset"), ("x_replay", "replay"))]
    Ua = run_unit(ctx, "adds", vids, cells, rows, additions=adds, check_saved=False)
    for _, ad, rs, _ in additions_on_saved(ctx, [U], vids, lambda cl, co: adds):
        w3 = max(np.abs(rs[j][v] - Ua.probs(q["row"], q["policy"], cells[q["cond"]])[v]).max() for j, q in enumerate(ad) for v in vids)
    check("additions: saved-feature run equals the in-line run", w3 <= 1e-3, f"{w3:.1e}")

    # --------------------------------------------------------------- resume
    run_unit(ctx, "resume", vids, cells, rows, additions=adds, check_saved=False, stop_after=1)
    Ur = run_unit(ctx, "resume", vids, cells, rows, additions=adds, check_saved=False)
    w4 = max(np.abs(Ua.probs(l["row"], l["policy"], cells[l["cond"]])[v] - Ur.probs(l["row"], l["policy"], cells[l["cond"]])[v]).max()
             for l in rows + adds for v in vids)
    check("resume: stop after video 1 and continue gives the same result", w4 <= (0 if dev == "cpu" else 1e-5), f"{w4:.1e}")
    check("resume: alarm state also resumes", all(np.array_equal(Ua.alarm(p, 0.5, c)["vb"], Ur.alarm(p, 0.5, c)["vb"])
                                                    for p in Cm.POLICIES for c in cells))
    # -------------------------------------------------------------- scoring
    from report import boot_map
    from sklearn.metrics import average_precision_score
    rr = np.random.RandomState(3)
    Pm, Ym = np.round(rr.rand(300, 4), 2), (rr.rand(300, 4) < 0.2).astype(float)      # rounding makes ties
    vi = rr.randint(0, 6, 300)
    W = np.array([[1] * 6, [2, 0, 1, 1, 0, 2]])
    got_ = boot_map(Pm, Ym, vi, W, dev)
    exp_ = []
    for w_ in W:
        ix = np.concatenate([np.repeat(np.nonzero(vi == q)[0], w_[q]) for q in range(6)])
        exp_.append(100 * np.mean([average_precision_score(Ym[ix, c], Pm[ix, c]) for c in range(4)]))
    check("bootstrap: weighted mAP equals scikit-learn on the resampled steps (with ties)", np.allclose(got_, exp_, atol=1e-3),
          f"{got_} {exp_}")
    sc = schedule(lane("core", "episodic", 0, "all", .05, (0.25, 0.5)), np.array([0, 1, 2]))
    sa = schedule(lane("ema", "episodic", 0, "all", .05, (1., 1.), mode="always"), np.array([0, 1, 2]))
    check("schedules: levels choose beta; always-on ignores the alarm", sc[0].tolist() == [False, True, True]
          and sc[1][1:].tolist() == [0.25, 0.5] and sa[0].all() and (sa[1] == 1).all())
    shutil.rmtree(tmp)
    return res


if __name__ == "__main__":
    torch.set_num_threads(4)
    out = run_tests(sys.argv[1] if len(sys.argv) > 1 else "cpu")
    bad = [k for k, v in out.items() if not v["pass"]]
    print(f"{len(out) - len(bad)}/{len(out)} passed", "FAILED: " + "; ".join(bad) if bad else "")
    sys.exit(1 if bad else 0)
