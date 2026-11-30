"""Unit tests for the head-level TTA methods on 2 videos, plus a batch-1 latency benchmark.

  .venv/bin/python experiments/head_tta/htta_test.py   -> prints PASS/FAIL per test and writes
                                                          experiments/head_tta/results/unit_tests.json
"""
import copy
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import htta_data as D                                                     # noqa: E402
import htta_methods as M                                                  # noqa: E402
from htta_run import PAPER, RES, Context, run_one                         # noqa: E402

torch.backends.cudnn.benchmark = False
REPORT = {"tests": {}, "runs": [], "latency": {}}


def check(name, ok, detail=""):
    REPORT["tests"][name] = {"pass": bool(ok), "detail": detail}
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}", flush=True)


def maxdiff(a, b):
    return float((a - b).abs().max())


def main():
    ctx = Context()
    S = ctx.S
    vids = {"val": S["vids"]["val"][:2], "test": S["vids"]["test"][:2]}
    head = ctx.head(0)
    xs, _, _, _ = ctx.stream("val", "gaussian_noise_s5", "persistent", vids["val"])
    x = xs[vids["val"][0]]
    x2 = xs[vids["val"][1]]
    print(f"videos {vids}, T = {[len(v) for v in xs.values()]}")

    # 1. streaming == whole-video forward == step-by-step forward at batch 1
    full = M.NoAdapt(); full.reset(head); p_full = full.video(x)
    with torch.no_grad():
        h, steps = None, []
        for t in range(len(x)):
            lg, h = head(x[t].view(1, 1, -1), h)
            steps.append(lg[0, 0].softmax(-1))
    d1 = maxdiff(p_full, torch.stack(steps))
    for name in ("tent", "eata", "eatac"):          # lr = 0: windowed forward must equal the source head
        hp = dict(PAPER[name], lr=0.0, win=16, beta=0.0) if name != "tent" else dict(PAPER[name], lr=0.0, win=16)
        m = M.METHODS[name](**hp); m.reset(head)
        d = maxdiff(m.video(x), p_full)
        check(f"{name}: lr=0 windowed stream equals source head", d < 1e-4, f"max |dp| = {d:.1e}")
    check("noadapt: whole-video forward equals step-by-step batch-1 forward", d1 < 1e-4, f"max |dp| = {d1:.1e}")

    # 2. causality: changing the future must not change past predictions
    fis = ctx.fisher(0, 64)
    T = len(x)
    t_cut = 300
    xf = x.clone(); xf[t_cut + 1:] = torch.randn_like(xf[t_cut + 1:]) * 3
    for name in ("noadapt", "lame", "tent", "eata", "eatac"):
        hp = dict(PAPER[name])
        if name in ("eata", "eatac"):
            hp["fisher"] = fis
        torch.manual_seed(0); a = M.METHODS[name](**hp); a.reset(head); pa = a.video(x)
        torch.manual_seed(0); b = M.METHODS[name](**hp); b.reset(head); pb = b.video(xf)
        # gradient methods: steps up to the end of the window containing t_cut use only steps <= that end
        W = hp.get("win", 1)
        last = (t_cut + 1) // W * W - 1 if name in ("tent", "eata", "eatac") else t_cut
        d = maxdiff(pa[:last + 1], pb[:last + 1])
        check(f"{name}: causal (future steps do not change past outputs)", d == 0.0,
              f"steps 0..{last}, max |dp| = {d:.1e}")

    # 3. TENT: one update lowers the window entropy and changes only the LayerNorm affine parameters
    m = M.Tent(lr=1e-2, win=64); m.reset(head)
    xw = x[:64][None]
    with torch.no_grad():
        e_before = M.entropy(m.net(xw)[0][0]).mean().item()
    m.window(xw, None)
    with torch.no_grad():
        e_after = M.entropy(m.net(xw)[0][0]).mean().item()
    src = head.state_dict()
    changed = [k for k, v in m.net.state_dict().items() if not torch.equal(v, src[k])]
    check("tent: one SGD step lowers the window entropy", e_after < e_before, f"{e_before:.4f} -> {e_after:.4f}")
    check("tent: only the LayerNorm affine parameters change", sorted(changed) == sorted(M.LN), str(changed))

    # 4. EATA: selection, weights and loss vs a direct transcription of the official forward_and_adapt_eata
    hp = dict(PAPER["eata"]); m = M.Eata(fisher=fis, **hp); m.reset(head)
    ref_net = copy.deepcopy(m.net); ref_params = [dict(ref_net.named_parameters())[n] for n in M.LN]
    ref_opt = torch.optim.SGD(ref_params, lr=hp["lr"], momentum=0.9)
    e_margin, d_margin, cur = 0.4 * math.log(21), hp["eps"], None
    ok, dsel = True, []
    h = hr = None
    for s in range(0, 640, 64):
        xw = x[s:s + 64][None]
        # reference (official code, eata.py), batch = window
        outputs, hr1 = ref_net(xw, hr); outputs = outputs[0]
        ent = M.entropy(outputs)
        ids1 = torch.where(ent < e_margin)
        ent = ent[ids1]
        if cur is not None:
            cos = F.cosine_similarity(cur.unsqueeze(0), outputs[ids1].softmax(1), dim=1)
            ids2 = torch.where(torch.abs(cos) < d_margin)
            ent = ent[ids2]
            newp = outputs[ids1][ids2].softmax(1)
        else:
            newp = outputs[ids1].softmax(1)
        if newp.size(0) > 0:
            cur = newp.mean(0).detach() if cur is None else (0.9 * cur + 0.1 * newp.mean(0)).detach()
        coeff = 1 / (torch.exp(ent.clone().detach() - e_margin))
        loss = ent.mul(coeff).mean(0)
        ewc = sum(hp["beta"] * (f * (p - p0) ** 2).sum() for f, p, p0 in zip(fis, ref_params, m.theta0))
        loss = loss + ewc
        if ent.size(0) != 0:
            loss.backward(); ref_opt.step()
        ref_opt.zero_grad()
        hr = hr1.detach()
        n_before = m.stats["steps_selected"]
        _, h = m.window(xw, h)
        dsel.append((m.stats["steps_selected"] - n_before, int(ent.size(0))))
    dpar = max(maxdiff(a, b) for a, b in zip(m.params, ref_params))
    check("eata: same selections and parameters as the official code (10 windows)",
          all(a == b for a, b in dsel) and dpar < 1e-6, f"selected per window {dsel}, max |dtheta| {dpar:.1e}")
    check("eata: Fisher weights are non-negative and finite",
          all(bool((f >= 0).all() and torch.isfinite(f).all()) for f in fis),
          f"mean {np.mean([float(f.mean()) for f in fis]):.2e}")

    # 5. EATA-C: with drop = 0 the sub-network is the full network: KL = 0, C = +1, loss = alpha * E
    hp = dict(PAPER["eatac"], drop=0.0, beta=0.0, eps=2.0, e0_frac=10.0)   # every step selected
    m = M.EataC(**hp); m.reset(head)
    m2 = M.Tent(lr=hp["lr"] * hp["alpha"], win=64); m2.reset(head)
    for s in range(0, 320, 64):
        m.window(x[s:s + 64][None], None); m2.window(x[s:s + 64][None], None)
    d = max(maxdiff(a, b) for a, b in zip(m.params, m2.params))
    check("eatac: drop=0, all selected -> identical to TENT with lr*alpha (KL term vanishes)", d < 1e-6,
          f"max |dtheta| = {d:.1e}, disagreements {m.stats.get('disagree', 0)}")
    hp = dict(PAPER["eatac"]); hp["fisher"] = fis
    torch.manual_seed(0); a = M.EataC(**hp); a.reset(head); pa = a.video(x)
    torch.manual_seed(0); b = M.EataC(**hp); b.reset(head); pb = b.video(x)
    check("eatac: deterministic with a fixed seed", maxdiff(pa, pb) == 0.0, f"updates {a.stats['updates']}, "
          f"selected {a.stats['steps_selected']}/{a.stats['steps_seen']}, disagree {a.stats.get('disagree', 0)}")

    # 6. LAME: batched sliding-window solver vs a direct transcription of the official laplacian_optimization
    with torch.no_grad():
        z, _ = head.gru(head.proj(x[None]))
        p = head.cls(z)[0].softmax(-1); f = F.normalize(z[0], dim=-1)
    for aff, k, W in (("rbf", 5, 16), ("knn", 5, 16), ("rbf", 3, 64), ("knn", 10, 64)):
        out = M.lame_sliding(p, f, W, k, aff)
        worst = 0.0
        for t in (0, 1, 2, 7, W - 1, W, 150, T - 1):
            P, Fe = p[max(0, t - W + 1):t + 1], f[max(0, t - W + 1):t + 1]
            N = len(P)
            if N == 1:
                ref = P[-1]
            else:
                dist = torch.norm(Fe.unsqueeze(0) - Fe.unsqueeze(1), dim=-1, p=2)
                if aff == "knn":
                    nn_ = min(k + 1, N)
                    ki = dist.topk(nn_, -1, largest=False).indices[:, 1:]
                    Kr = torch.zeros(N, N, device=p.device).scatter_(-1, ki, 1.0)
                else:
                    nn_ = min(k, N)
                    sigma = dist.topk(k=nn_, dim=-1, largest=False).values[:, -1].mean()
                    Kr = torch.exp(-dist ** 2 / (2 * sigma ** 2))
                unary = -torch.log(P + 1e-10)
                Y = (-unary).softmax(-1)
                for i in range(100):
                    pair = Kr.matmul(Y)
                    Y = (-unary + pair).softmax(-1)
                    E = (unary * Y - pair * Y + Y * torch.log(Y.clip(1e-20))).sum().item()
                    if i > 1 and abs(E - oldE) <= 1e-8 * abs(oldE):
                        break
                    oldE = E
                ref = Y[-1]
            worst = max(worst, maxdiff(out[t], ref))
        check(f"lame ({aff}, k={k}, W={W}): batched solver equals the official loop", worst < 1e-4,
              f"max |dz| = {worst:.1e}")

    # 7. episodic reset: video 2 after a reset equals video 2 run alone
    hp = dict(PAPER["tent"], lr=1e-2)
    a = M.Tent(**hp); a.reset(head); a.video(x); a.reset(head); pa = a.video(x2)
    b = M.Tent(**hp); b.reset(head); pb = b.video(x2)
    c = M.Tent(**hp); c.reset(head); c.video(x); pc = c.video(x2)
    check("episodic: reset restores the source head and optimiser", maxdiff(pa, pb) == 0.0,
          f"continual differs by {maxdiff(pa, pc):.1e} (must be > 0)")

    # 8. 2-video runs of every method (paper settings), validation and test, both policies
    for split, cond in (("val", "gaussian_noise_s5"), ("val", "defocus_blur_s3"), ("test", "motion_blur_s5"),
                        ("test", "clean")):
        for stream in ("persistent", "switch"):
            if cond == "clean" and stream == "switch":
                continue
            for name in ("noadapt", "lame", "tent", "eata", "eatac"):
                for pol in (("continual", "episodic") if M.METHODS[name].stateful else ("none",)):
                    r = {"split": split, "method": name, "setting": "paper", "hp": PAPER[name], "cond": cond,
                         "stream": stream, "policy": pol, "seed": 0}
                    res, _ = run_one(ctx, r, vids[split])
                    REPORT["runs"].append(res)
                    print(f"  {split:4s} {cond:18s} {stream:10s} {name:7s} {pol:9s} mAP {res['mAP']:5.1f}  "
                          f"bg {res['pred_bg_pct']:5.1f}% (gt {res['gt_bg_pct']:.1f})  miss "
                          f"{res['missed_action_pct']:5.1f}%  FA {res['false_alarm_pct']:4.1f}%  "
                          f"upd {res['method_stats'].get('updates', 0):3d}  sel "
                          f"{res['method_stats'].get('steps_selected', 0)}/{res['method_stats'].get('steps_seen', 0)}"
                          f"  {res['sec']:.2f}s", flush=True)

    # 9. latency at batch 1: prediction per step, plus the update at the end of each window (LAME: solve)
    def timeit(fn, n=50):
        for _ in range(5):
            fn()
        torch.cuda.synchronize(); ts = []
        for _ in range(n):
            t0 = time.perf_counter(); fn(); torch.cuda.synchronize(); ts.append(1000 * (time.perf_counter() - t0))
        return float(np.median(ts)), float(np.percentile(ts, 99))

    h0 = torch.zeros(1, 1, 1024, device="cuda")
    with torch.no_grad():
        step_ms, step_p99 = timeit(lambda: head(x[:1][None], h0))
    for name in ("noadapt", "lame", "tent", "eata", "eatac"):
        hp = dict(PAPER[name])
        if name in ("eata", "eatac"):
            hp["fisher"] = fis
        m = M.METHODS[name](**hp); m.reset(head)
        W = hp.get("win", 1)
        if name == "noadapt":
            upd = (0.0, 0.0)
        elif name == "lame":
            pw, fw = p[:W], f[:W]                          # one window = the solve made at every step
            upd = timeit(lambda: M.lame_sliding(pw, fw, W, hp["k"], hp["affinity"], t_from=W - 1))
        else:
            if name == "eatac":                            # force the update path (selection may skip it)
                m.hp["e0_frac"], m.hp["eps"] = 10.0, 2.0; m.e0 = 10.0 * math.log(21)
            if name == "eata":
                m.e0, m.hp["eps"] = 10.0 * math.log(21), 2.0
            upd = timeit(lambda: m.window(x[:W][None], None))
        every = 1 if name == "lame" else W
        worst = step_p99 + upd[1]
        REPORT["latency"][name] = {"predict_ms_median": step_ms, "predict_ms_p99": step_p99,
                                   "update_ms_median": upd[0], "update_ms_p99": upd[1], "update_every_steps": every,
                                   "amortised_ms_per_step": step_ms + upd[0] / max(every, 1) if name != "noadapt" else step_ms,
                                   "worst_step_ms": worst, "deadline_ms": 250.0, "meets_deadline": worst < 250.0}
        print(f"  latency {name:7s} predict {step_ms:.2f} ms/step, update {upd[0]:.2f} ms every {every} steps, "
              f"worst step {worst:.2f} ms (deadline 250)", flush=True)

    os.makedirs(RES, exist_ok=True)
    REPORT["env"] = D.environment()
    json.dump(REPORT, open(os.path.join(RES, "unit_tests.json"), "w"), indent=1)
    n_fail = sum(not t["pass"] for t in REPORT["tests"].values())
    print(f"\n{len(REPORT['tests']) - n_fail}/{len(REPORT['tests'])} tests passed")


if __name__ == "__main__":
    main()
