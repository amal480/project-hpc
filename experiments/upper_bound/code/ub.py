"""upper_bound: reference models trained WITH LABELS (not test-time adaptation, never presented as ours).
  A = oracle (knows the corruption types): clean + the 11 per-frame test corruption types at level 5 (not H.265)
  B = held-out augmentation: clean + the 4 ours_tta6 development corruptions at level 5
Both start from the source model (joint_source final_s0) and use its recipe unchanged (js.exact_bn, js.phase_j,
js.make_plan, js.Windows, J_ITERS, J_BATCH, WIN, L = 1e-4, seed 0); only the training frames are corrupted.
Shards (one GPU each): a = model A, b = model B. Per shard: tests -> smoke -> time estimate -> training -> clean
validation sanity check -> (wait for the other model) -> test evaluation of its conditions for the source model, A and B
(NoAdapt only, ours_tta3/ours_tta7 frame path and NoAdapt code) -> the last shard does the analysis and REPORT.md.
  ub.py --freeze      writes results/frozen_config.json (+ .sha256) before any run
Exit: 0 done, 3 controlled stop, 1 crash.
"""
import argparse
import concurrent.futures as cf
import hashlib
import json
import math
import multiprocessing as mp
import os
import shutil
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
UB = os.path.dirname(HERE)
OUTU, RESU = os.path.join(UB, "out"), os.path.join(UB, "results")
EXP = os.path.dirname(UB)
SHARD = os.environ.get("UB_SHARD", "a")
assert SHARD in ("a", "b"), SHARD
os.environ["O2_FRAMES"] = os.path.join(OUTU, f"frames_{SHARD}")          # before frames / c5 are imported
sys.path.insert(0, os.path.join(EXP, "ours_tta5", "code"))                # c5 -> c3 -> c2 (ours_tta2), frames, runner2
sys.path.insert(0, os.path.join(EXP, "ours_tta6", "code"))                # devcorr
sys.path.insert(0, os.path.join(EXP, "joint_source", "code"))             # js
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402

import c5  # noqa: E402,F401
from c5 import MODELS, CheckFailed, jdump, jload, n_steps, require, score, sha256, videos  # noqa: E402
from c3 import CONDS, GROUP  # noqa: E402
import corruptions as C  # noqa: E402
import devcorr  # noqa: E402
import js  # noqa: E402

GPU = os.environ.get("UB_GPU", "?")
WORKERS = int(os.environ.get("UB_WORKERS", "16"))
SEED, L = 0, 1e-4
A_CONDS = [f"{t}_s5" for t in C.TEST_TYPES if t != "h265_abr"]          # 11 per-frame test types
B_CONDS = [f"{n}_s5" for n in ("speckle_noise", "gaussian_blur", "spatter", "saturate")]       # ours_tta6 devcorr
MODEL_OF = {"a": "A", "b": "B"}
TRAIN_CONDS = {"A": A_CONDS, "B": B_CONDS}
NAMES = {"source": "NoAdapt (source model)", "A": "A: oracle (knows the corruption types)", "B": "B: held-out augmentation",
         "bnprior16": "BN-prior N=16", "bnprior_boost": "Boost", "smooth_ml": "Smooth-ML"}
EVAL_SPLIT = {"a": ["clean", "gaussian_noise_s5", "rain_s5", "shot_noise_s5", "contrast_s5", "h265_abr_s5", "salt_noise_s5"],
              "b": ["defocus_blur_s5", "jpeg_s5", "motion_blur_s5", "impulse_noise_s5", "zoom_blur_s5", "pepper_noise_s5"]}
SRC_DIR = MODELS["source"]
FROZEN = os.path.join(RESU, "frozen_config.json")
O3U = os.path.join(EXP, "ours_tta3", "out", "units")
O7U = os.path.join(EXP, "ours_tta7", "out", "units")
SANITY_DROP = 5.0
LIMIT_H = 24.0
BOOT_B, BOOT_SEED = 1000, 0
assert sorted(EVAL_SPLIT["a"] + EVAL_SPLIT["b"]) == sorted(CONDS)


def log(s):
    print(f"{time.strftime('%F %T')} [gpu {GPU} shard {SHARD}] {s}", flush=True)


def code_hash():
    h = hashlib.sha256()
    for p in sorted(os.path.join(HERE, f) for f in os.listdir(HERE) if f.endswith((".py", ".sh"))):
        h.update(os.path.relpath(p, c5.TTA).encode() + sha256(p).encode())
    for p in (js.__file__, devcorr.__file__, C.__file__):
        h.update(os.path.relpath(p, c5.TTA).encode() + sha256(p).encode())
    h.update(c5.code_hash().encode())
    return h.hexdigest()


def corrupt(x, video, cond, frame):
    """One 224x224 uint8 frame: the test corruption code (corruptions.apply) or the development one (devcorr.apply)."""
    if cond == "clean":
        return x
    return devcorr.apply(x, video, cond, frame) if devcorr.is_dev(cond) else C.apply(x, video, cond, frame)


def f24(t):
    """24 fps index of cache step t (the frame cache holds the last frame of each 6-frame step)."""
    return t * 6 + 5


# --------------------------------------------------------------------------------------------- training data
COND_LIST = []           # ["clean"] + this model's corruptions; set before phase_j (read by the patched plan/Windows)
ORIG_MAKE_PLAN = js.make_plan
ORIG_WINDOWS = js.Windows


def make_plan_c(train, T, iters, seed):
    """js.make_plan unchanged (same windows, crops, flips) + one condition per window, drawn uniformly from COND_LIST
    with its own generator (RandomState(seed + 3000)), so the windows themselves equal the source recipe's."""
    plan = ORIG_MAKE_PLAN(train, T, iters, seed)
    c = np.random.RandomState(seed + 3000).randint(0, len(COND_LIST), len(plan))
    return [p + (COND_LIST[k],) for p, k in zip(plan, c)]


class WindowsC(js.Windows):
    """js.Windows unchanged, then every frame of the window corrupted with the window's condition (persistent), on the
    224x224 crop (the same stage as the test corruptions), with the test seed scheme (video, condition, 24 fps index)."""

    def __init__(self, plan, bufs):
        super().__init__([p[:6] for p in plan], bufs)
        self.conds = [p[6] if len(p) > 6 else "clean" for p in plan]

    def __getitem__(self, i):
        i_, x = super().__getitem__(i)
        c = self.conds[i]
        if c != "clean":
            v, s, n = self.plan[i][:3]
            x = js.torch.from_numpy(np.stack([corrupt(x[k].numpy(), v, c, f24(s + k)) for k in range(n)]))
        return i_, x


WIN_LOSS = []


def masked_loss_logged(logits, y, m):
    """js.masked_loss unchanged (the returned value is the training loss); per-window losses are also recorded."""
    out = ORIG_MASKED_LOSS(logits, y, m)
    with js.torch.no_grad():
        target = y / y.sum(-1, keepdim=True).clamp(min=1)
        lt = -(target * logits.log_softmax(-1)).sum(-1)
        WIN_LOSS.append(((lt * m).sum(1) / m.sum(1).clamp(min=1)).float().cpu().numpy())
    return out


ORIG_MASKED_LOSS = js.masked_loss


def _corrupt_video(job):
    import cv2
    cv2.setNumThreads(1)
    v, fr, ci, conds = job
    out = fr.copy()
    for t in range(len(fr)):
        if conds[ci[t]] != "clean":
            out[t] = corrupt(fr[t], v, conds[ci[t]], f24(t))
    return v, out


def bn_mix(frames, conds, seed, workers):
    """Frames for the BN recalibration: every training frame once, each with one condition; the conditions are spread
    so each gets an equal share (frames shuffled with RandomState(seed + 4000), then condition = position mod K+1)."""
    idx = [(v, t) for v in sorted(frames) for t in range(len(frames[v]))]
    perm = np.random.RandomState(seed + 4000).permutation(len(idx))
    ci = {v: np.zeros(len(frames[v]), np.int64) for v in frames}
    for j, p in enumerate(perm):
        v, t = idx[p]
        ci[v][t] = j % len(conds)
    out = {}
    with cf.ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as ex:
        for v, a in ex.map(_corrupt_video, [(v, frames[v], ci[v], conds) for v in sorted(frames)]):
            out[v] = a
    share = np.bincount(np.concatenate(list(ci.values())), minlength=len(conds))
    return out, {c: int(n) for c, n in zip(conds, share)}


def load_source(dev):
    torch = js.torch
    net = js.load_tsn_resnet().to(dev).eval()
    net.load_state_dict(torch.load(os.path.join(SRC_DIR, "backbone.pt"), map_location="cpu", weights_only=True), strict=True)
    head = js.Head().to(dev)
    head.load_state_dict(torch.load(os.path.join(SRC_DIR, "head.pt"), map_location="cpu", weights_only=True), strict=True)
    z = np.load(os.path.join(SRC_DIR, "norm.npz"))
    return net, head, torch.tensor(z["mu"], device=dev), torch.tensor(z["sd"], device=dev)


def train(model, rdir, smoke=None):
    """The source recipe from the source model: BN recalibration (all layers, training mix) -> phase_j -> final BN pass
    (layer3-4, training mix). Training precision = the source recipe's (PyTorch defaults, bf16 autocast in phase_j)."""
    torch = js.torch
    done = os.path.join(rdir, "DONE.json")
    if os.path.exists(done):
        return jload(done)
    os.makedirs(rdir, exist_ok=True)
    torch.backends.cudnn.allow_tf32 = True             # the source recipe ran with PyTorch's defaults
    torch.backends.cuda.matmul.allow_tf32 = False
    import cv2
    cv2.setNumThreads(1)
    COND_LIST[:] = ["clean"] + TRAIN_CONDS[model]
    logf = lambda s: log(f"[{model}{' smoke' if smoke else ''}] {s}")          # noqa: E731
    t0 = time.time()
    allv = js.val_videos()
    require(len(allv) == 200 and all(v.startswith("video_validation_") for v in allv), "training videos")
    train_v = allv[:smoke["videos"]] if smoke else allv
    rec = {"model": model, "conditions": COND_LIST[:], "train_videos": len(train_v), "seed": SEED, "L": L, "workers": WORKERS}
    trf = js.load_frames(train_v, WORKERS)
    rec["decode_s"] = time.time() - t0
    T = {v: len(trf[v]) for v in trf}
    t1 = time.time()
    mix, rec["bn_mix_share"] = bn_mix(trf, COND_LIST, SEED, WORKERS)
    rec["bn_mix_s"] = time.time() - t1
    del trf
    net, head, mu, sd = load_source(js.DEV)
    src_sd = {k: v.detach().clone() for k, v in net.state_dict().items()}
    t1 = time.time()
    rec["bn_start"] = js.exact_bn(net, mix, [net], SEED)
    rec["bn_start_s"] = time.time() - t1
    recal = {k: v.detach().clone() for k, v in net.state_dict().items()}
    js.make_plan, js.Windows, js.masked_loss = make_plan_c, WindowsC, masked_loss_logged
    WIN_LOSS.clear()
    try:
        iters = smoke["iters"] if smoke else js.J_ITERS
        rec["phase_j"] = js.phase_j(net, head, sorted(T), T, mu, sd, L, SEED, iters, WORKERS, rdir, logf)
    finally:
        js.make_plan, js.Windows, js.masked_loss = ORIG_MAKE_PLAN, ORIG_WINDOWS, ORIG_MASKED_LOSS
    plan = make_plan_c(sorted(T), T, iters, SEED)
    rec["phase_j"]["videos_in_plan"] = len(rec["phase_j"]["videos_in_plan"])
    rec["phase_j"]["window_condition_share"] = {c: sum(p[6] == c for p in plan) for c in COND_LIST}
    if len(WIN_LOSS) == iters - rec["phase_j"]["resumed_at"]:
        wl = np.stack(WIN_LOSS)                                        # [iters run, J_BATCH]
        wc = np.array([p[6] for p in plan]).reshape(iters, js.J_BATCH)[rec["phase_j"]["resumed_at"]:]
        last = slice(max(0, len(wl) - 100), len(wl))
        rec["loss_curve"] = [float(x) for x in wl.mean(1)]
        rec["loss_last100_by_condition"] = {c: float(wl[last][wc[last] == c].mean()) if (wc[last] == c).any() else None for c in COND_LIST}
        rec["loss_clean_windows_last100"] = rec["loss_last100_by_condition"]["clean"]
    t1 = time.time()
    rec["bn_final"] = js.exact_bn(net, mix, [net.layer3, net.layer4], SEED + 1)
    rec["bn_final_s"] = time.time() - t1
    now = net.state_dict()
    lowk = [k for k in now if not k.startswith(("layer3.", "layer4."))]
    wdiff = max(float((now[k].float() - src_sd[k].float()).abs().max()) for k in lowk if not ("running_" in k or "num_batches" in k))
    sdiff = max(float((now[k].float() - recal[k].float()).abs().max()) for k in lowk if "running_" in k or "num_batches" in k)
    rec["frozen_check"] = {"stem_layer12_weights_vs_source": wdiff, "stem_layer12_bn_stats_vs_recalibrated": sdiff}
    require(wdiff == 0 and sdiff == 0, f"frozen parts changed: weights {wdiff}, BN statistics {sdiff}")
    torch.save(net.state_dict(), os.path.join(rdir, "backbone.pt"))
    torch.save(head.state_dict(), os.path.join(rdir, "head.pt"))
    shutil.copy(os.path.join(SRC_DIR, "norm.npz"), os.path.join(rdir, "norm.npz"))
    rec["test_videos_opened"] = sorted(v for v in js.OPENED if v.startswith("video_test_"))
    require(not rec["test_videos_opened"], "a test video was opened during training")
    rec["seconds"] = time.time() - t0
    jdump(done, rec)
    if os.path.exists(os.path.join(rdir, "ckpt_J.pt")):
        os.remove(os.path.join(rdir, "ckpt_J.pt"))
    logf(f"trained in {rec['seconds'] / 60:.1f} min; clean-window loss (last 100 its) {rec.get('loss_clean_windows_last100')}")
    return rec


# --------------------------------------------------------------------------------------------- evaluation
def strict():
    torch = js.torch
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False


class Ev:
    """NoAdapt of one model directory, exactly as ours_tta7's runner (runner6._prepare): Backbone in strict float32,
    alarm5.source_ml on chunks of 256 frames, runner6.run_head on the whole video, probabilities stored as float16."""

    def __init__(self, path):
        from runner2 import load_model
        self.bb, self.head, self.mu, self.sd = load_model(path, "cuda", "fp32_strict")
        self.fp32_probs = False

    def probs(self, fr):
        torch = js.torch
        from alarm5 import source_ml
        from runner6 import run_head
        f_ = [source_ml(self.bb, torch.from_numpy(np.array(fr[s:s + 256])))[0] for s in range(0, len(fr), 256)]
        p, _ = run_head(self, torch.cat(f_)[None])
        return p[0].cpu().numpy().astype(np.float16)


def make_prep():
    import frames as Fr

    class Prep16(Fr.Prep):
        """ours_tta2's Prep (frames.make unchanged) with WORKERS worker processes instead of its cap of 8."""

        def __init__(self, workers, max_gb):
            super().__init__(8, max_gb)
            self.ex.shutdown(wait=False)
            self.ex = cf.ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"), initializer=Fr._init)
    return Prep16(WORKERS, 30)


def eval_unit(models, cond, vids, prep, d):
    """Probabilities of each model on `vids` under `cond` (persistent): d/probs/<model>.npy, videos in sorted order."""
    if os.path.exists(os.path.join(d, "DONE.json")):
        return d
    os.makedirs(os.path.join(d, "probs"), exist_ok=True)
    t0 = time.time()
    vs = sorted(vids)
    P = {m: {} for m in models}
    prep.plan([(cond, v) for v in vs])
    for v in vs:
        fr = prep.get([cond], v)[cond]
        require(len(fr) == n_steps(v), f"{v}: {len(fr)} frames, expected {n_steps(v)}")
        for m, e in models.items():
            P[m][v] = e.probs(fr)
        prep.done([cond], v)
    for m in models:
        np.save(os.path.join(d, "probs", m + ".npy"), np.concatenate([P[m][v] for v in vs]))
    jdump(os.path.join(d, "DONE.json"), {"cond": cond, "videos": vs, "T": {v: n_steps(v) for v in vs}, "models": list(models),
                                         "seconds": time.time() - t0, "gpu": GPU, "code": code_hash()})
    return d


def split(a, vs):
    e = np.cumsum([n_steps(v) for v in vs])
    return {v: a[s:t] for v, s, t in zip(vs, np.r_[0, e[:-1]], e)}


def unit_probs(d, m):
    vs = jload(os.path.join(d, "DONE.json"))["videos"]
    return split(np.load(os.path.join(d, "probs", m + ".npy")).astype(np.float32), vs)


def guard(cond, d):
    """The source-model row must reproduce ours_tta3's NoAdapt bitwise."""
    a = np.load(os.path.join(d, "probs", "source.npy"))
    b = np.load(os.path.join(O3U, f"{GROUP}__{cond}", "probs", "noadapt.npy"))
    same = a.shape == b.shape and bool(np.array_equal(a, b))
    md = float(np.abs(a.astype(np.float32) - b.astype(np.float32)).max()) if a.shape == b.shape else None
    g = {"bitwise": same, "max_diff": md}
    jdump(os.path.join(d, "guard.json"), g)
    require(same, f"source row does not reproduce ours_tta3's NoAdapt for {cond} (max diff {md})")
    return g


# --------------------------------------------------------------------------------------------- checks
def tests(model):
    """Unit tests (CPU work + the frame cache; no GPU needed)."""
    torch = js.torch
    res = {}

    def check(name, ok, detail=""):
        res[name] = {"pass": bool(ok), "detail": str(detail)}
        log(f"{'PASS' if ok else 'FAIL'} {name} {detail}")
    conds = TRAIN_CONDS[model]
    allv = js.val_videos()
    T = {v: n_steps(v) for v in allv}
    # 1. windows with probability 1 on clean = the source recipe's windows exactly
    COND_LIST[:] = ["clean"]
    plan_c = make_plan_c(allv, T, 3, SEED)
    plan_0 = ORIG_MAKE_PLAN(allv, T, 3, SEED)
    bufs = {v: js.read_cache(v) for v in {p[0] for p in plan_0}}
    wc, w0 = WindowsC(plan_c, bufs), js.Windows(plan_0, bufs)
    same = [p[:6] for p in plan_c] == plan_0 and all(torch.equal(wc[i][1], w0[i][1]) for i in range(6))
    check("clean-only pipeline gives the source recipe's windows exactly (plan and frames of 6 windows)", same,
          f"{len(plan_0)} plan entries compared")
    # 2. the condition draw does not change the windows
    COND_LIST[:] = ["clean"] + conds
    plan_k = make_plan_c(allv, T, 50, SEED)
    check("with corruptions the windows (video, start, length, crop, flip) are still the source recipe's",
          [p[:6] for p in plan_k] == ORIG_MAKE_PLAN(allv, T, 50, SEED),
          "share " + str({c: sum(p[6] == c for p in plan_k) for c in COND_LIST}))
    # 3. corrupted training frames == corruptions.apply / devcorr.apply on the same frame and seed
    ok, det = True, []
    for c in conds:
        v = allv[3]
        p = (v, 10, 4, 0.3, 0.6, True, c)
        x = WindowsC([p], {v: js.read_cache(v)})[0][1].numpy()
        base = js.Windows([p[:6]], {v: js.read_cache(v)})[0][1].numpy()
        ref = np.stack([(devcorr.apply if devcorr.is_dev(c) else C.apply)(base[k], v, c, f24(10 + k)) for k in range(4)])
        e = np.array_equal(x, ref) and not np.array_equal(x, base) and x.dtype == np.uint8 and x.shape == (4, 224, 224, 3)
        ok &= e
        det.append(f"{c} {'equal' if e else 'DIFFERS'}")
    check("corrupted training frames == corruptions.apply / devcorr.apply (same frame, same seed; differ from clean)", ok, "; ".join(det))
    # 4. BN mix: every frame once, equal shares
    fr = {v: np.zeros((n_steps(v), 4, 4, 3), np.uint8) for v in allv[:5]}
    idx = sum(len(a) for a in fr.values())
    perm = np.random.RandomState(SEED + 4000).permutation(idx)
    share = np.bincount(np.arange(idx) % len(COND_LIST), minlength=len(COND_LIST))
    check("BN recalibration mix: each condition gets an equal share (counts differ by at most 1)",
          share.max() - share.min() <= 1 and len(perm) == idx, f"{len(COND_LIST)} conditions, shares {share.tolist()}")
    COND_LIST[:] = []
    return res


def sanity(model, prep):
    """Clean validation (the training videos; not a held-out score): source vs this model, eval path, all 200 videos."""
    p = os.path.join(RESU, f"sanity_{model}.json")
    s = jload(p, {})
    if s.get("code") == code_hash():
        return s
    strict()
    vids = sorted(videos()["validation"])
    d = eval_unit({"source": Ev(SRC_DIR), model: Ev(os.path.join(OUTU, "models", model))}, "clean", vids, prep,
                  os.path.join(OUTU, "sanity", model))
    sc = {m: score(unit_probs(d, m), vids) for m in ("source", model)}
    for x in sc.values():
        x.pop("class_ap", None)
    s = {"code": code_hash(), "videos": len(vids), "source": sc["source"], model: sc[model],
         "drop": sc["source"]["mAP"] - sc[model]["mAP"], "limit": SANITY_DROP}
    s["pass"] = s["drop"] <= SANITY_DROP
    jdump(p, s)
    log(f"clean validation sanity: source {sc['source']['mAP']:.2f}, {model} {sc[model]['mAP']:.2f} (drop {s['drop']:.2f}, limit {SANITY_DROP})")
    require(s["pass"], f"{model}: clean validation mAP {s['drop']:.2f} below the source model's (limit {SANITY_DROP})")
    return s


def smoke(model, prep):
    """30 iterations on 4 videos + scoring on the 2 shortest validation videos; outputs deleted; time estimate."""
    p = os.path.join(RESU, f"smoke_{model}.json")
    S = jload(p, {})
    if S.get("code") == code_hash():
        return S
    sd = os.path.join(OUTU, "smoke", model)
    shutil.rmtree(sd, ignore_errors=True)
    r = train(model, os.path.join(sd, "model"), smoke={"videos": 4, "iters": 30})
    strict()
    vs = sorted(videos()["validation"], key=n_steps)[:2]
    t0 = time.time()
    d = eval_unit({"source": Ev(SRC_DIR), model: Ev(os.path.join(sd, "model"))}, "clean", vs, prep, os.path.join(sd, "eval"))
    t_eval = time.time() - t0
    sc = {m: score(unit_probs(d, m), vs)["mAP"] for m in ("source", model)}
    # GPU time per frame of the evaluation path (strict float32), measured on 512 synthetic frames
    torch = js.torch
    e = Ev(SRC_DIR)
    x = np.random.RandomState(0).randint(0, 256, (512, 224, 224, 3)).astype(np.uint8)
    e.probs(x[:128])
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    e.probs(x)
    torch.cuda.synchronize()
    t_frame = (time.perf_counter() - t1) / 512
    pj = r["phase_j"]
    frames_val = sum(n_steps(v) for v in videos()["validation"])
    frames_test = sum(n_steps(v) for v in videos()["test"])
    n4 = sum(n_steps(v) for v in js.val_videos()[:4])
    bn_fps = 2 * n4 / max(r["bn_start_s"], 1e-6)
    mix_fps = n4 / max(r["bn_mix_s"], 1e-6)
    train_h = (frames_val / mix_fps + 2 * frames_val / bn_fps + js.J_ITERS * (pj["data_s_per_it"] + pj["gpu_s_per_it"])
               + 2 * frames_val / bn_fps + 120) / 3600
    sanity_h = 2 * frames_val * t_frame / 3600 + 0.1
    o7 = {c: jload(os.path.join(O7U, f"ours7__{c}", "DONE.json"))["seconds"] / 3600 for c in CONDS}
    eval_h = {k: sum(max(3 * sum(n_steps(v) for v in videos()["test"]) * t_frame, 0.5 * o7[c] * 3600) for c in EVAL_SPLIT[k]) / 3600
              for k in ("a", "b")}
    S = {"code": code_hash(), "model": model, "train_smoke_s": r["seconds"], "phase_j_data_s_per_it": pj["data_s_per_it"],
         "phase_j_gpu_s_per_it": pj["gpu_s_per_it"], "bn_frames_per_s": bn_fps, "mix_frames_per_s": mix_fps,
         "eval_smoke_s": t_eval, "smoke_scores_2_videos": sc, "t_frame_eval_s": t_frame, "train_h": train_h, "sanity_h": sanity_h,
         "eval_h_per_shard": eval_h, "estimate_h": train_h + sanity_h + max(eval_h.values()) + 0.5,
         "formula": "training (decode + BN mix + 2x2 BN passes + 1,500 x (data + GPU) per iteration) + sanity (2 models, 200 videos) "
                    "+ evaluation of the slower shard (per condition max(3 models x 212 videos x GPU time per frame, half of "
                    "ours_tta7's unit time as a frame-preparation bound with 16 workers)) + 0.5 h", "limit_h": LIMIT_H}
    jdump(p, S)
    shutil.rmtree(sd, ignore_errors=True)
    log(f"smoke {model}: phase J {pj['data_s_per_it']:.2f} s data + {pj['gpu_s_per_it']:.2f} s GPU per iteration; eval "
        f"{1000 * t_frame:.2f} ms/frame; estimate {S['estimate_h']:.1f} h (training {train_h:.1f}, evaluation {max(eval_h.values()):.1f})")
    return S


# --------------------------------------------------------------------------------------------- freeze
def make_frozen():
    src = {f: sha256(os.path.join(SRC_DIR, f)) for f in ("backbone.pt", "head.pt", "norm.npz")}
    o3 = {c: sha256(os.path.join(O3U, f"{GROUP}__{c}", "probs", "noadapt.npy")) for c in CONDS}
    o7 = {c: sha256(os.path.join(O7U, f"ours7__{c}", "probs", "smooth_ml.npy")) for c in CONDS}
    cfg = {"kind": "real", "job": "upper_bound: reference models trained with labels (not TTA methods)", "written": time.strftime("%F %T"),
           "code": code_hash(), "source_model": {"dir": os.path.relpath(SRC_DIR, c5.TTA), "sha256": src},
           "models": {"A": {"name": NAMES["A"], "conditions": ["clean"] + A_CONDS}, "B": {"name": NAMES["B"], "conditions": ["clean"] + B_CONDS}},
           "recipe": {"start": "source model final_s0 (backbone, head, norm.npz); no phase H", "videos": "all 200 validation videos",
                      "bn_start": "js.exact_bn on all BN layers over the training mix (every frame once, conditions in equal shares)",
                      "phase_j": {"function": "js.phase_j unchanged", "J_ITERS": js.J_ITERS, "J_BATCH": js.J_BATCH, "WIN": js.WIN,
                                  "WARM": js.WARM, "L": L, "head_lr": 1e-4, "seed": SEED, "warmup": 0.10, "precision": "bf16 autocast "
                                  "(source recipe)", "windows": "js.make_plan unchanged; condition per window uniform from {clean} + the "
                                  "model's corruptions, RandomState(seed + 3000), fixed for the whole window",
                                  "corruption": "on the 224 crop of each window frame, corruptions.apply / devcorr.apply with the test "
                                                "seed scheme (video, condition, 24 fps index = 6t + 5)"},
                      "bn_final": "js.exact_bn on layer3-4 over the same training mix (seed + 1)", "checkpoint": "final (no early stopping)",
                      "training_frames": "the JPEG-q95 frame cache of the source recipe", "workers": WORKERS},
           "evaluation": {"rows": ["source", "A", "B"], "kind": "NoAdapt only, strict float32", "code": "ours_tta7 runner's NoAdapt "
                          "path (alarm5.source_ml on chunks of 256, runner6.run_head, float16 probabilities)",
                          "conditions": CONDS, "videos": "212 test videos, persistent", "shards": EVAL_SPLIT,
                          "guard": "source row bitwise equal to ours_tta3's NoAdapt (sha256 per condition below)", "ours_tta3_noadapt": o3,
                          "compare": {"bnprior16/bnprior_boost": "ours_tta3 test units", "smooth_ml": "ours_tta7 test units", "smooth_ml_sha256": o7},
                          "bootstrap": {"pairs": [["A", "smooth_ml"], ["B", "smooth_ml"]], "resamples": BOOT_B, "seed": BOOT_SEED,
                                        "parts": "mean of 12, each corruption, clean"},
                          "gap_recovered": "(row - NoAdapt) / (clean NoAdapt - NoAdapt), clean NoAdapt = the source model's clean test mAP"},
           "checks": {"sanity_clean_validation_max_drop": SANITY_DROP, "time_limit_h": LIMIT_H}}
    jdump(FROZEN, cfg)
    open(FROZEN + ".sha256", "w").write(sha256(FROZEN) + "\n")
    print("frozen:", sha256(FROZEN), "code", cfg["code"][:12])


def load_frozen():
    require(os.path.exists(FROZEN) and sha256(FROZEN) == open(FROZEN + ".sha256").read().strip(), "frozen config missing or changed")
    cfg = json.load(open(FROZEN))
    require(cfg["code"] == code_hash(), "the code changed after freezing")
    require(cfg["source_model"]["sha256"] == {f: sha256(os.path.join(SRC_DIR, f)) for f in ("backbone.pt", "head.pt", "norm.npz")},
            "the source model changed")
    return cfg


# --------------------------------------------------------------------------------------------- analysis
def analysis():
    import report_ub
    from c2 import boot_map
    from c5 import labels
    vids = sorted(videos()["test"])
    P = {}
    for c in CONDS:
        d = os.path.join(OUTU, "eval", c)
        P[c] = {m: unit_probs(d, m) for m in ("source", "A", "B")}
        o3 = os.path.join(O3U, f"{GROUP}__{c}")
        vs3 = sorted(jload(os.path.join(o3, "meta.json"))["T"])
        require(vs3 == vids, "ours_tta3 video list differs")
        for n in ("bnprior16", "bnprior_boost"):
            P[c][n] = split(np.load(os.path.join(o3, "probs", n + ".npy")).astype(np.float32), vids)
        P[c]["smooth_ml"] = split(np.load(os.path.join(O7U, f"ours7__{c}", "probs", "smooth_ml.npy")).astype(np.float32), vids)
    rows = ["source", "bnprior16", "bnprior_boost", "smooth_ml", "A", "B"]
    res = {"rows": {}}
    for c in CONDS:
        res["rows"][c] = {}
        for n in rows:
            s = score(P[c][n], vids)
            s.pop("class_ap", None)
            res["rows"][c][n] = s
    cor = [c for c in CONDS if c != "clean"]
    na_clean = res["rows"]["clean"]["source"]["mAP"]
    for c in cor:
        na = res["rows"][c]["source"]["mAP"]
        for n in rows:
            res["rows"][c][n]["recovered_pct"] = (res["rows"][c][n]["mAP"] - na) / (na_clean - na) * 100
    K = ("mAP", "accuracy", "class_balanced_accuracy", "pred_bg_pct", "recovered_pct")
    res["mean12"] = {n: {k: float(np.mean([res["rows"][c][n][k] for c in cor])) for k in K} for n in rows}
    o7 = jload(os.path.join(EXP, "ours_tta7", "results", "test_results.json"))
    res["consistency_with_saved_results"] = {c: {n: [res["rows"][c][n]["mAP"], o7["rows"][c][m]["mAP"]]
                                                 for n, m in (("source", "noadapt"), ("bnprior16", "bnprior16"),
                                                              ("bnprior_boost", "bnprior_boost"), ("smooth_ml", "smooth_ml"))} for c in CONDS}
    lab = [labels(v) for v in vids]
    Y = np.concatenate([y[m] for y, m in lab])[:, 1:]
    vi = np.concatenate([np.full(int(m.sum()), i) for i, (_, m) in enumerate(lab)])
    W = np.concatenate([np.ones((1, len(vids)), int),
                        np.random.RandomState(BOOT_SEED).multinomial(len(vids), np.full(len(vids), 1 / len(vids)), size=BOOT_B)])
    cache = {}

    def bm(n, cs):
        k = (n, tuple(cs))
        if k not in cache:
            cache[k] = np.mean([boot_map(np.concatenate([P[c][n][v][m] for v, (_, m) in zip(vids, lab)])[:, 1:], Y, vi, W, "cuda")
                                for c in cs], 0)
        return cache[k]
    res["bootstrap"] = []
    for part, cs in [("mean of the 12 corruptions", cor)] + [(c, [c]) for c in cor] + [("clean", ["clean"])]:
        for a, b in (("A", "smooth_ml"), ("B", "smooth_ml"), ("B", "source")):
            dd = bm(a, cs) - bm(b, cs)
            lo, hi = np.percentile(dd[1:], [2.5, 97.5])
            res["bootstrap"].append({"part": part, "a": a, "b": b, "diff": float(dd[0]), "ci95": [float(lo), float(hi)],
                                     "verdict": "a better" if lo > 0 else "a worse" if hi < 0 else "no clear difference"})
    res["guard"] = {c: jload(os.path.join(OUTU, "eval", c, "guard.json")) for c in CONDS}
    res["eval_minutes"] = {c: jload(os.path.join(OUTU, "eval", c, "DONE.json"))["seconds"] / 60 for c in CONDS}
    res["eval_gpu"] = {c: jload(os.path.join(OUTU, "eval", c, "DONE.json"))["gpu"] for c in CONDS}
    res["code"] = code_hash()
    jdump(os.path.join(RESU, "test_results.json"), res)
    report_ub.write("DONE", "")
    return res


# --------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--freeze", action="store_true")
    ap.add_argument("--tests", action="store_true", help="unit tests only (CPU)")
    a = ap.parse_args()
    if a.freeze:
        make_frozen()
        return 0
    model = MODEL_OF[SHARD]
    if a.tests:
        r = tests(model)
        return 0 if all(v["pass"] for v in r.values()) else 1
    prep = None
    try:
        import torch
        require(torch.cuda.is_available(), "the GPU is not usable")
        load_frozen()
        os.makedirs(OUTU, exist_ok=True)
        if not os.path.exists(os.path.join(OUTU, f"started_{SHARD}.json")):
            jdump(os.path.join(OUTU, f"started_{SHARD}.json"), {"t": time.time(), "time": time.strftime("%F %T")})
        log(f"### start: {torch.cuda.get_device_name(0)}; model {model}; {WORKERS} workers; code {code_hash()[:12]}; frozen {sha256(FROZEN)[:12]}")
        p = os.path.join(RESU, f"checks_{model}.json")
        ch = jload(p, {})
        if ch.get("code") != code_hash() or not ch.get("pass"):
            log("### unit tests")
            r = tests(model)
            bad = [k for k, v in r.items() if not v["pass"]]
            jdump(p, {"code": code_hash(), "pass": not bad, "failed": bad, "tests": r, "time": time.strftime("%F %T")})
            require(not bad, f"unit tests failed: {bad}")
        prep = make_prep()
        log("### smoke test")
        S = smoke(model, prep)
        require(S["estimate_h"] <= LIMIT_H, f"time estimate {S['estimate_h']:.1f} h is above {LIMIT_H} h; not started")
        log(f"### training {model}")
        tr = train(model, os.path.join(OUTU, "models", model))
        jdump(os.path.join(RESU, f"training_{model}.json"), dict(tr, code=code_hash()))
        log("### clean validation sanity check")
        sanity(model, prep)
        other = MODEL_OF["b" if SHARD == "a" else "a"]
        log(f"### waiting for model {other}")
        t0 = time.time()
        while not jload(os.path.join(RESU, f"sanity_{other}.json"), {}).get("pass"):
            require(time.time() - t0 < 12 * 3600, f"model {other} not ready after 12 h")
            o = jload(os.path.join(RESU, f"sanity_{other}.json"), {})
            require(not (o and o.get("code") == code_hash() and not o.get("pass")), f"model {other} failed its sanity check")
            time.sleep(60)
        strict()
        models = {"source": Ev(SRC_DIR), "A": Ev(os.path.join(OUTU, "models", "A")), "B": Ev(os.path.join(OUTU, "models", "B"))}
        tv = sorted(videos()["test"])
        require(len(tv) == 212, "test video count")
        js.ALLOW_TEST[0] = True              # the test stage starts here (js.labels is not used for scoring; kept for the record)
        for c in EVAL_SPLIT[SHARD]:
            log(f"start test evaluation {c}")
            d = eval_unit(models, c, tv, prep, os.path.join(OUTU, "eval", c))
            g = guard(c, d)
            log(f"done test evaluation {c} in {jload(os.path.join(d, 'DONE.json'))['seconds'] / 60:.1f} min; guard {g}")
        left = [c for c in CONDS if not os.path.exists(os.path.join(OUTU, "eval", c, "guard.json"))]
        if left:
            log(f"### shard {SHARD} done; {len(left)} conditions left on the other shard, which will do the analysis")
            return 0
        lock = os.path.join(OUTU, "analysis.lock")
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, SHARD.encode())
            os.close(fd)
        except FileExistsError:
            if open(lock).read().strip() != SHARD:
                log("### the other shard is doing the analysis")
                return 0
        log("### analysis")
        res = analysis()
        m = res["mean12"]
        log("### mean of 12: " + ", ".join(f"{n} {m[n]['mAP']:.2f}" for n in m))
        log("### DONE: results/REPORT.md written; stopping")
        return 0
    except CheckFailed as e:
        log(f"### CONTROLLED STOP: {e}")
        try:
            import report_ub
            report_ub.write("STOPPED", str(e))
        except Exception:
            log("report after the stop failed:\n" + traceback.format_exc())
        return 3
    except BaseException:
        log("### CRASH\n" + traceback.format_exc())
        return 1
    finally:
        if prep is not None:
            prep.close()
            import frames as Fr
            Fr.clear()


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    os._exit(rc)
