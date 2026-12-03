"""Joint source training with 4-fold cross-validation (tta/check/train2.md + the answers of 2026-12-02).

Stages: folds -> smoke test + time check -> 8 cross-validation runs -> choice -> 3 final runs -> clean test
extraction (experiments/features/extract.py, unchanged) and scoring -> REPORT.md. Resumable; run by run.sh.
Exit codes: 0 done, 3 controlled stop (never retried), other = crash (retried by run.sh from checkpoints).
"""
import io
import json
import math
import multiprocessing as mp
import os
import re
import shutil
import subprocess
import sys
import time
import traceback

import numpy as np
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
import torchvision.transforms.functional as TF
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
JS = os.path.dirname(HERE)
TTA = JS
while not os.path.exists(os.path.join(TTA, "SPEC.md")):
    TTA = os.path.dirname(TTA)
sys.path.insert(0, HERE)
from train_eval import load_classes, load_segments, step_labels   # noqa: E402  (unchanged copy of common/train_eval.py)

OUT, RES, SPL = os.path.join(JS, "out"), os.path.join(JS, "results"), os.path.join(JS, "splits")
DATA = os.path.join(TTA, "data")
CACHE = os.path.join(DATA, "frames_last", "validation")
WEIGHTS = os.path.join(DATA, "weights", "tsn_r50_k400.pth")
PY = "/workspace/tta/.venv/bin/python"
WIN, WARM, NCLS = 128, 32, 20
H_ITERS, H_BATCH, J_ITERS, J_BATCH = 2500, 32, 1500, 16
LRS = (1e-5, 1e-4)
MAX_H = 18.0
CENTRE = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224)])   # SPEC / extract.PREPROCESS
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
DEV = "cuda"
ALLOW_TEST = [False]
OPENED = set()


class CheckFailed(RuntimeError):
    pass


def require(ok, msg):
    if not ok:
        raise CheckFailed(msg)


def log(s):
    print(f"{time.strftime('%F %T')} {s}", flush=True)


def jdump(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w") as fh:
        json.dump(obj, fh, indent=1, default=float)
    os.replace(path + ".tmp", path)


def jload(path, default=None):
    return json.load(open(path)) if os.path.exists(path) else default


CLOCK = []


def status(stage, last="", extra=""):
    if CLOCK:
        CLOCK[0].tick()
    st = jload(os.path.join(OUT, "job_state.json"), {})
    hrs = st.get("seconds", 0) / 3600
    txt = (f"# Status: {stage}\n\n- Updated: {time.strftime('%F %T')} (container clock, 5.5 h behind the server)\n"
           f"- Job time so far: {hrs:.2f} h\n- Last result: {last or '-'}\n{extra}\n- Log: `experiments/joint_source/out/run.log`\n")
    tmp = os.path.join(RES, "STATUS.md.tmp")
    open(tmp, "w").write(txt)
    os.replace(tmp, os.path.join(RES, "STATUS.md"))


class Clock:
    """Job time, kept across restarts in out/job_state.json."""

    def __init__(self):
        self.p = os.path.join(OUT, "job_state.json")
        self.s = jload(self.p, {"seconds": 0.0, "retries": []})
        self.t = time.monotonic()

    def tick(self):
        now = time.monotonic()
        self.s["seconds"] += now - self.t
        self.t = now
        jdump(self.p, self.s)


# --------------------------------------------------------------------- labels
_L = {}


def classes():
    if "c" not in _L:
        _L["c"] = load_classes(DATA)
        ann = os.path.join(DATA, "annotations")
        _L["val"] = load_segments(os.path.join(ann, "validation", "annotation"), "val", _L["c"])
        _L["test"] = load_segments(os.path.join(ann, "test", "TH14_Temporal_Annotations_Test", "annotations",
                                                "annotation"), "test", _L["c"])
    return _L["c"]


def labels(v, T):
    classes()
    if v.startswith("video_test_"):
        require(ALLOW_TEST[0], f"a test video ({v}) was used before the final stage")
        return step_labels(T, _L["test"].get(v, []), NCLS)
    return step_labels(T, _L["val"].get(v, []), NCLS)


def val_videos():
    return sorted(f[:-4] for f in os.listdir(CACHE) if f.endswith(".npz"))


def video_classes():
    cl = classes()
    return {v: {cl[c] for c, _, _ in _L["val"].get(v, []) if c >= 0} for v in val_videos()}


# --------------------------------------------------------------------- folds
def make_folds():
    """4 folds of 50, class-stratified (iterative stratification, seed 0): videos with the rarest classes first;
    each goes to the fold whose counts for its classes are furthest below target, then the smaller fold, then
    random."""
    p = [os.path.join(SPL, f"fold{k}.txt") for k in range(4)]
    vc, cl = video_classes(), classes()
    if not all(os.path.exists(x) for x in p):
        rng = np.random.RandomState(0)
        vids = list(vc)
        rng.shuffle(vids)
        tot = {c: sum(c in s for s in vc.values()) for c in cl}
        vids.sort(key=lambda v: min([tot[c] for c in vc[v]] or [10 ** 9]))
        cnt = np.zeros((4, len(cl)))
        folds = [[] for _ in range(4)]
        for v in vids:
            ci = [cl.index(c) for c in vc[v]]
            need = [(-(sum(np.array([tot[cl[i]] for i in ci]) / 4 - cnt[k, ci])), len(folds[k]), rng.rand(), k)
                    for k in range(4) if len(folds[k]) < 50]
            k = min(need)[3]
            folds[k].append(v)
            cnt[k, ci] += 1
        for k in range(4):
            open(p[k], "w").write("".join(x + "\n" for x in sorted(folds[k])))
    folds = [[l.strip() for l in open(x) if l.strip()] for x in p]
    allv = set(val_videos())
    require(all(len(f) == 50 for f in folds), "folds are not 50 videos each")
    require(len(set().union(*map(set, folds))) == 200 and set().union(*map(set, folds)) == allv, "folds don't cover the 200 videos")
    require(sum(map(len, folds)) == 200, "folds overlap")
    table = {c: [sum(c in vc[v] for v in f) for f in folds] for c in cl}
    for k in range(4):
        tr = [v for j, f in enumerate(folds) if j != k for v in f]
        missing = [c for c in cl if not any(c in vc[v] for v in tr)]
        require(not missing, f"fold {k}: classes missing from the 150 training videos: {missing}")
    lines = ["| Class | fold0 | fold1 | fold2 | fold3 | total |", "|---|---|---|---|---|---|"]
    lines += [f"| {c} | " + " | ".join(map(str, t)) + f" | {sum(t)} |" for c, t in table.items()]
    open(os.path.join(SPL, "fold_class_counts.md"), "w").write("\n".join(lines) + "\n")
    return folds, table


# --------------------------------------------------------------------- frames
def read_cache(v):
    require(v.startswith("video_validation_"), f"tried to read {v} from the frame cache")
    OPENED.add(v)
    z = np.load(os.path.join(CACHE, v + ".npz"))
    return z["jpeg"], z["offsets"]


def jpeg(buf, off, t):
    return Image.open(io.BytesIO(buf[off[t]:off[t + 1]].tobytes())).convert("RGB")


def centre_frames(v):
    buf, off = read_cache(v)
    return v, np.stack([np.asarray(CENTRE(jpeg(buf, off, t))) for t in range(len(off) - 1)])


def _init_worker():
    torch.set_num_threads(1)


def load_frames(vids, workers, limit=None):
    """{video: uint8 [T, 224, 224, 3]} (centre crop), decoded in parallel and kept in RAM."""
    out = {}
    with mp.get_context("spawn").Pool(workers, initializer=_init_worker) as pool:
        for v, a in pool.imap_unordered(centre_frames, vids):
            out[v] = a if limit is None else a[:limit]
    return out


class Windows(torch.utils.data.Dataset):
    """Item i = one training window: (index, uint8 [n, 224, 224, 3]); random crop of the short-side-256 resize and
    a flip, the same for every frame of the window (drawn in the plan, not in the worker)."""

    def __init__(self, plan, bufs):
        self.plan, self.bufs = plan, bufs            # JPEG bytes of the training videos, in RAM (shared by fork)

    def __len__(self):
        return len(self.plan)

    def __getitem__(self, i):
        v, s, n, u, w, flip = self.plan[i]
        buf, off = self.bufs[v]
        fr = []
        for t in range(s, s + n):
            im = TF.resize(jpeg(buf, off, t), 256)
            W_, H_ = im.size
            im = TF.crop(im, int(u * (H_ - 224 + 1)), int(w * (W_ - 224 + 1)), 224, 224)
            fr.append(np.asarray(TF.hflip(im) if flip else im))
        return i, torch.from_numpy(np.stack(fr))


# --------------------------------------------------------------------- model
def load_tsn_resnet(path=WEIGHTS):
    """MMAction2 TSN ResNet-50 (K400) -> torchvision resnet50, fc = Identity (copy of extract.load_tsn_resnet)."""
    sd = torch.load(path, map_location="cpu", weights_only=True)
    sd = sd.get("state_dict", sd)

    def rename(k):
        k = k[len("backbone."):]
        if k.startswith("conv1.conv."):
            k = "conv1." + k[len("conv1.conv."):]
        elif k.startswith("conv1.bn."):
            k = "bn1." + k[len("conv1.bn."):]
        k = re.sub(r"conv(\d)\.conv\.", r"conv\1.", k)
        k = re.sub(r"conv(\d)\.bn\.", r"bn\1.", k)
        return k.replace("downsample.conv.", "downsample.0.").replace("downsample.bn.", "downsample.1.")
    r = torchvision.models.resnet50()
    r.fc = nn.Identity()
    r.load_state_dict({rename(k): v for k, v in sd.items() if k.startswith("backbone.")}, strict=True)
    return r


class Head(nn.Module):
    """GRUHead layout (proj = Linear, LayerNorm, ReLU, Dropout 0.2; GRU 1024; cls) + dropout 0.2 before the
    classifier, applied in forward() so the state-dict keys stay those of GRUHead."""

    def __init__(self, d_in=2048, n_out=21, d_proj=512, d_hid=1024, drop=0.2):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(d_in, d_proj), nn.LayerNorm(d_proj), nn.ReLU(), nn.Dropout(drop))
        self.gru = nn.GRU(d_proj, d_hid, batch_first=True)
        self.cls = nn.Linear(d_hid, n_out)
        self.drop_out = nn.Dropout(drop)

    def forward(self, x, h=None):
        z, h = self.gru(self.proj(x), h)
        return self.cls(self.drop_out(z)), h


def norm_in(u8):
    x = u8.to(DEV, non_blocking=True).permute(0, 3, 1, 2).float() / 255
    return (x - MEAN.to(DEV)) / STD.to(DEV)


def low(net, x):
    return net.layer2(net.layer1(net.maxpool(net.relu(net.bn1(net.conv1(x))))))


def high(net, x):
    return net.layer4(net.layer3(x)).mean(dim=(2, 3))


def bns(mods):
    return [m for mod in mods for m in mod.modules() if isinstance(m, nn.BatchNorm2d)]


def low_mods(net):
    return [net.conv1, net.bn1, net.layer1, net.layer2]


def frame_batches(frames, batch, seed=None):
    """Batches of frames over all videos (shuffled across videos when seed is given)."""
    idx = [(v, t) for v in sorted(frames) for t in range(len(frames[v]))]
    if seed is not None:
        idx = [idx[i] for i in np.random.RandomState(seed).permutation(len(idx))]
    for s in range(0, len(idx), batch):
        yield torch.from_numpy(np.stack([frames[v][t] for v, t in idx[s:s + batch]]))


@torch.no_grad()
def exact_bn(net, frames, mods, seed, batch=256):
    """Exact per-channel BN statistics for the BN layers in `mods`, from sums of x and x^2 over every frame.
    Pass 1: the BN layers being recomputed normalise with batch statistics (frames shuffled across videos);
    pass 2: everything in evaluation form with the pass-1 statistics. The pass-2 sums are kept, so each layer's
    statistics are computed with the (new) statistics of the layers before it."""
    layers = bns(mods)
    for p in (1, 2):
        acc = {id(m): [0.0, 0.0, 0] for m in layers}

        def hook(m, inp):
            x = inp[0].float()
            a = acc[id(m)]
            a[0] = a[0] + x.sum((0, 2, 3)).double()
            a[1] = a[1] + (x * x).sum((0, 2, 3)).double()
            a[2] += x.numel() // x.shape[1]
        hs = [m.register_forward_pre_hook(hook) for m in layers]
        net.eval()
        if p == 1:
            for m in layers:
                m.train()
        for u8 in frame_batches(frames, batch, seed):
            high(net, low(net, norm_in(u8)))
        for h in hs:
            h.remove()
        for m in layers:
            s1, s2, n = acc[id(m)]
            mean = s1 / n
            m.running_mean.copy_(mean.float())
            m.running_var.copy_((s2 / n - mean ** 2).clamp_min(0).float())
        net.eval()
    return {"layers": len(layers), "frames": sum(len(f) for f in frames.values())}


@torch.no_grad()
def features(net, frames, batch=512):
    """{video: float32 [T, 2048]}, evaluation form, fp16 autocast as the SPEC extraction."""
    net.eval()
    out = {}
    for v in sorted(frames):
        f = []
        for s in range(0, len(frames[v]), batch):
            with torch.autocast("cuda", dtype=torch.float16):
                f.append(high(net, low(net, norm_in(torch.from_numpy(frames[v][s:s + batch])))).float())
        out[v] = torch.cat(f).cpu().numpy()
    return out


def lr_at(i, total, warm):
    w = max(1, int(round(warm * total)))
    return (i + 1) / w if i < w else 0.5 * (1 + math.cos(math.pi * (i - w) / max(1, total - w)))


def masked_loss(logits, y, m):
    target = y / y.sum(-1, keepdim=True).clamp(min=1)
    loss = -(target * logits.log_softmax(-1)).sum(-1)
    return (loss * m).sum() / m.sum().clamp(min=1)


# --------------------------------------------------------------------- scoring
def metrics(P, Y):
    from sklearn.metrics import average_precision_score
    aps = [average_precision_score(Y[:, c], P[:, c]) for c in range(1, Y.shape[1]) if Y[:, c].sum() > 0]
    pred = P.argmax(1)
    hit = Y[np.arange(len(Y)), pred] > 0
    rec = [float((pred[Y[:, c] > 0] == c).mean()) for c in range(Y.shape[1]) if Y[:, c].sum() > 0]
    return {"mAP": 100 * float(np.mean(aps)), "accuracy": 100 * float(hit.mean()),
            "class_balanced_accuracy": 100 * float(np.mean(rec)), "pred_bg_pct": 100 * float((pred == 0).mean()),
            "true_bg_pct": 100 * float((Y[:, 0] > 0).mean()), "steps": int(len(Y)), "classes_scored": len(aps)}


@torch.no_grad()
def score(head, feats, mu, sd):
    """Head streamed over each whole video (GRU state carried); Ambiguous steps ignored."""
    head.eval()
    P, Y = [], []
    for v, f in feats.items():
        lg, _ = head(((torch.as_tensor(f, device=DEV) - mu) / sd)[None])
        y, m = labels(v, len(f))
        P.append(lg[0].softmax(-1).cpu().numpy()[m]); Y.append(y[m])
    return metrics(np.concatenate(P), np.concatenate(Y))


# --------------------------------------------------------------------- one run
def phase_h(feats, train, mu, sd, seed, iters, logf):
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    head = Head().to(DEV)
    opt = torch.optim.Adam(head.parameters(), lr=1e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: lr_at(i, iters, 0.05))
    lab = {v: labels(v, len(feats[v])) for v in train}
    head.train()
    t0, losses = time.time(), []
    for it in range(iters):
        xb, yb, mb = [], [], []
        for v in rng.choice(train, H_BATCH):
            x, (y, m) = feats[v], lab[v]
            if len(x) < WIN:
                p = WIN - len(x)
                x, y, m = np.pad(x, ((p, 0), (0, 0))), np.pad(y, ((p, 0), (0, 0))), np.pad(m, (p, 0))
            s = rng.randint(0, len(x) - WIN + 1)
            xb.append(x[s:s + WIN]); yb.append(y[s:s + WIN]); mb.append(m[s:s + WIN])
        x = (torch.tensor(np.stack(xb), device=DEV) - mu) / sd
        y, m = torch.tensor(np.stack(yb), device=DEV), torch.tensor(np.stack(mb), device=DEV)
        m[:, :WARM] = False
        loss = masked_loss(head(x)[0], y, m)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        opt.step(); sch.step()
        losses.append(float(loss))
        if (it + 1) % 500 == 0 or it + 1 == iters:
            logf(f"  phase H it {it + 1}/{iters} loss {np.mean(losses[-100:]):.4f}")
    return head, {"seconds": time.time() - t0, "s_per_it": (time.time() - t0) / iters, "loss_last100": float(np.mean(losses[-100:]))}


def make_plan(train, T, iters, seed):
    rng = np.random.RandomState(seed + 1000)
    plan = []
    for _ in range(iters):
        for v in rng.choice(train, J_BATCH):
            n = min(WIN, T[v])
            plan.append((v, int(rng.randint(0, T[v] - n + 1)), int(n), float(rng.rand()), float(rng.rand()), bool(rng.rand() < 0.5)))
    return plan


def phase_j(net, head, train, T, mu, sd, L, seed, iters, workers, rdir, logf):
    """Joint phase: layer3-4 (BN in train mode) + head; AdamW; 10% warm-up + cosine; checkpoints every 250."""
    lab = {v: labels(v, T[v]) for v in train}
    plan = make_plan(train, T, iters, seed)
    for p in net.parameters():
        p.requires_grad_(False)
    hp = list(net.layer3.parameters()) + list(net.layer4.parameters())
    for p in hp:
        p.requires_grad_(True)
    opt = torch.optim.AdamW([{"params": list(head.parameters()), "lr": 1e-4, "weight_decay": 0.05},
                             {"params": hp, "lr": L, "weight_decay": 1e-4}])
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: lr_at(i, iters, 0.10))
    ck = os.path.join(rdir, "ckpt_J.pt")
    start = 0
    torch.manual_seed(seed + 2000)
    if os.path.exists(ck):
        c = torch.load(ck, map_location="cpu", weights_only=False)
        net.layer3.load_state_dict(c["layer3"]); net.layer4.load_state_dict(c["layer4"])
        head.load_state_dict(c["head"]); opt.load_state_dict(c["opt"]); sch.load_state_dict(c["sch"])
        torch.set_rng_state(c["rng"]); torch.cuda.set_rng_state(c["cuda_rng"])
        start = c["it"]
        logf(f"  phase J resumed at iteration {start}")
    bufs = {v: read_cache(v) for v in train}
    loader = torch.utils.data.DataLoader(Windows(plan[start * J_BATCH:], bufs), batch_size=None, num_workers=workers,
                                         prefetch_factor=4, worker_init_fn=lambda _: torch.set_num_threads(1))
    itr = iter(loader)
    t_data = t_gpu = 0.0
    losses = []
    torch.cuda.reset_peak_memory_stats()
    tp = time.perf_counter()
    for it in range(start, iters):
        wins = [next(itr)[1] for _ in range(J_BATCH)]
        t1 = time.perf_counter()
        t_data += t1 - tp
        net.eval(); net.layer3.train(); net.layer4.train()
        head.train()
        feats = torch.zeros(J_BATCH, WIN, 2048, device=DEV)
        y = torch.zeros(J_BATCH, WIN, NCLS + 1, device=DEV)
        m = torch.zeros(J_BATCH, WIN, dtype=torch.bool, device=DEV)
        wl, gl, wpos, gpos = [], [], [], []
        for b, fr in enumerate(wins):
            v, s, n = plan[it * J_BATCH + b][:3]
            pad = WIN - n
            yy, mm = lab[v]
            y[b, pad:] = torch.as_tensor(yy[s:s + n], device=DEV)
            m[b, pad:] = torch.as_tensor(mm[s:s + n], device=DEV)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                lo = low(net, norm_in(fr))
            g0 = max(0, WARM - pad)
            if g0:
                wl.append(lo[:g0]); wpos += [(b, pad + i) for i in range(g0)]
            if g0 < n:
                gl.append(lo[g0:]); gpos += [(b, pad + i) for i in range(g0, n)]
        if wl:
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                fw = high(net, torch.cat(wl)).float()
            bi, ti = map(list, zip(*wpos))
            feats[bi, ti] = fw
        with torch.autocast("cuda", dtype=torch.bfloat16):
            fg = high(net, torch.cat(gl)).float()
        bi, ti = map(list, zip(*gpos))
        feats = feats.index_put((torch.tensor(bi, device=DEV), torch.tensor(ti, device=DEV)), fg)
        m[:, :WARM] = False
        loss = masked_loss(head((feats - mu) / sd)[0], y, m)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(list(head.parameters()) + hp, 1.0)
        opt.step(); sch.step()
        torch.cuda.synchronize()
        tp = time.perf_counter()
        t_gpu += tp - t1
        losses.append(float(loss))
        require(math.isfinite(losses[-1]), f"phase J loss is {losses[-1]} at iteration {it}")
        if (it + 1) % 250 == 0 and it + 1 < iters:
            torch.save({"it": it + 1, "layer3": net.layer3.state_dict(), "layer4": net.layer4.state_dict(),
                        "head": head.state_dict(), "opt": opt.state_dict(), "sch": sch.state_dict(),
                        "rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state()}, ck + ".tmp")
            os.replace(ck + ".tmp", ck)
        if (it + 1) % 100 == 0 or it + 1 == iters:
            logf(f"  phase J it {it + 1}/{iters} loss {np.mean(losses[-100:]):.4f} data {t_data / (it + 1 - start):.2f}s/it "
                 f"gpu {t_gpu / (it + 1 - start):.2f}s/it peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
    for p in hp:
        p.requires_grad_(False)
    n_it = max(1, iters - start)
    return {"data_s_per_it": t_data / n_it, "gpu_s_per_it": t_gpu / n_it, "peak_gib": torch.cuda.max_memory_allocated() / 2**30,
            "loss_last100": float(np.mean(losses[-100:])) if losses else None, "videos_in_plan": sorted({p[0] for p in plan}),
            "resumed_at": start}


def run(name, train, held, L, seed, recipe, workers, clock, smoke=None):
    """One run. recipe: 'joint' or 'head_only'. smoke: dict of shortened sizes. Returns the run summary."""
    rdir = os.path.join(OUT, "smoke" if smoke else "runs", name)
    done = os.path.join(rdir, "DONE.json")
    if os.path.exists(done):
        return jload(done)
    os.makedirs(rdir, exist_ok=True)
    logf = lambda s: log(f"[{name}] {s}")                                      # noqa: E731
    logf(f"start: {len(train)} training videos, {len(held)} held-out, L={L}, seed {seed}, recipe {recipe}, workers {workers}")
    require(not set(train) & set(held), "held-out videos are in the training set")
    status(f"RUNNING: {name}", f"started run {name}")
    t0 = time.time()
    rec = {"name": name, "L": L, "seed": seed, "recipe": recipe, "train": len(train), "heldout": len(held), "workers": workers}
    tv = train[:smoke["bn_videos"]] if smoke else train
    trf = load_frames(tv, workers)
    hof = load_frames(held, workers) if held else {}
    rec["decode_s"] = time.time() - t0
    T = {v: len(trf[v]) for v in trf}
    k400 = load_tsn_resnet().to(DEV).eval()
    k400_sd = {k: v.detach().clone() for k, v in k400.state_dict().items()}
    net = load_tsn_resnet().to(DEV).eval()
    t1 = time.time()
    rec["bn_start"] = exact_bn(net, trf, [net], seed)                          # all layers, this run's training videos
    rec["bn_start_s"] = time.time() - t1
    recal = {k: v.detach().clone() for k, v in net.state_dict().items()}
    torch.save(net.state_dict(), os.path.join(rdir, "backbone_recalibrated.pt"))
    t1 = time.time()
    ftr = features(net, trf)
    rec["feature_pass_s"] = time.time() - t1
    allf = np.concatenate(list(ftr.values()))
    mu_np, sd_np = allf.mean(0), np.sqrt(allf.var(0) + 1e-6)
    np.savez(os.path.join(rdir, "norm.npz"), mu=mu_np, sd=sd_np)
    mu, sd = torch.tensor(mu_np, device=DEV), torch.tensor(sd_np, device=DEV)
    head, rec["phase_h"] = phase_h(ftr, sorted(ftr), mu, sd, seed, smoke["h_iters"] if smoke else H_ITERS, logf)
    del ftr, allf
    torch.save(head.state_dict(), os.path.join(rdir, "head_H.pt"))
    fho = features(net, hof) if held else None
    if held:
        if smoke:
            fho = {v: fho[v] for v in list(fho)[:smoke["score_videos"]]}
        rec["score_phase_h"] = score(head, fho, mu, sd)
        logf(f"phase H only: held-out mAP {rec['score_phase_h']['mAP']:.2f}")
    if recipe == "joint":
        # Phase J uses every training video through the frame cache (smoke: the same few videos)
        Tj = T if smoke else {v: len(trf[v]) for v in train}
        rec["phase_j"] = phase_j(net, head, sorted(Tj), Tj, mu, sd, L, seed, smoke["j_iters"] if smoke else J_ITERS,
                                 workers, rdir, logf)
        require(not set(rec["phase_j"]["videos_in_plan"]) & set(held), "a held-out video appears in a training batch")
        rec["phase_j"]["videos_in_plan"] = len(rec["phase_j"]["videos_in_plan"])
        if held:
            rec["score_before_bn_pass"] = score(head, {v: f for v, f in features(net, {v: hof[v] for v in fho}).items()}, mu, sd)
        t1 = time.time()
        bnf = {v: trf[v] for v in list(trf)[:smoke["bn_videos"]]} if smoke else trf
        rec["bn_final"] = exact_bn(net, bnf, [net.layer3, net.layer4], seed + 1)
        rec["bn_final_s"] = time.time() - t1
        if held:
            rec["score"] = score(head, {v: f for v, f in features(net, {v: hof[v] for v in fho}).items()}, mu, sd)
            logf(f"joint: held-out mAP before BN pass {rec['score_before_bn_pass']['mAP']:.2f}, after {rec['score']['mAP']:.2f}")
    elif held:
        rec["score"] = rec["score_phase_h"]
    # frozen parts: stem/layer1-2 weights = K400; their BN statistics = start-of-run recalibrated values
    now = net.state_dict()
    lowk = [k for k in now if not k.startswith(("layer3.", "layer4."))]
    wdiff = max(float((now[k].float() - k400_sd[k].float()).abs().max()) for k in lowk
                if not ("running_" in k or "num_batches" in k))
    sdiff = max(float((now[k].float() - recal[k].float()).abs().max()) for k in lowk if "running_" in k or "num_batches" in k)
    rec["frozen_check"] = {"stem_layer12_weights_vs_k400": wdiff, "stem_layer12_bn_stats_vs_recalibrated": sdiff}
    require(wdiff == 0 and sdiff == 0, f"frozen parts changed: weights {wdiff}, BN statistics {sdiff}")
    torch.save(net.state_dict(), os.path.join(rdir, "backbone.pt"))
    torch.save(head.state_dict(), os.path.join(rdir, "head.pt"))
    rec["seconds"] = time.time() - t0
    rec["test_videos_opened"] = sorted(v for v in OPENED if v.startswith("video_test_"))
    require(not rec["test_videos_opened"], "a test video was opened")
    jdump(os.path.join(rdir, "config.json"), {k: rec[k] for k in ("name", "L", "seed", "recipe", "train", "heldout", "workers")}
          | {"train_videos": train, "heldout_videos": held, "H_iters": smoke["h_iters"] if smoke else H_ITERS,
             "J_iters": (smoke["j_iters"] if smoke else J_ITERS) if recipe == "joint" else 0})
    jdump(done, rec)
    if os.path.exists(os.path.join(rdir, "ckpt_J.pt")):
        os.remove(os.path.join(rdir, "ckpt_J.pt"))
    clock.tick()
    logf(f"done in {rec['seconds'] / 60:.1f} min")
    return rec


# --------------------------------------------------------------------- stages
def workers_now():
    load = os.getloadavg()[0]
    w = 16 if load < 200 else 12 if load < 232 else 8
    return w, load


def extract(out, ckpt, splits, vids, workers):
    cmd = [PY, "-W", "ignore", os.path.join(TTA, "experiments", "features", "extract.py"), "--out", out, "--splits", splits,
           "--conditions", "clean", "--kinds", "feat_last,stats_last", "--workers", str(workers)]
    if ckpt:
        cmd += ["--backbone-ckpt", ckpt]
    if vids:
        cmd += ["--videos", ",".join(vids)]
    r = subprocess.run(cmd, cwd=TTA, capture_output=True, text=True)
    log("extract: " + " ".join(r.stdout.strip().splitlines()[-1:]))
    require(r.returncode == 0, f"extraction failed ({out}): {r.stderr[-800:]}")


def main():
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(RES, exist_ok=True)
    clock = Clock()
    CLOCK.append(clock)
    torch.backends.cudnn.benchmark = False
    try:
        require(torch.cuda.is_available(), "the GPU is not usable")
        gpu = torch.cuda.get_device_name(0)
        workers, load = workers_now()
        log(f"### start: GPU {gpu}, {workers} data workers (load {load:.0f} of {os.cpu_count()} threads)")
        info = jload(os.path.join(RES, "job_info.json"), {})
        info.setdefault("workers", []).append({"time": time.strftime("%F %T"), "workers": workers, "load": load})
        info["gpu_device"] = os.environ.get("JS_GPU", "?")
        info["gpu_reason"] = os.environ.get("JS_GPU_REASON", "")
        jdump(os.path.join(RES, "job_info.json"), info)

        # 3. folds
        status("RUNNING: folds")
        folds, table = make_folds()
        log("### folds: 4 x 50, every class in every run's 150 training videos")

        # 5. smoke test + time check
        sm = jload(os.path.join(RES, "smoke.json"))
        if sm is None:
            log("### smoke test started (fold 0, L = 1e-4)")
            status("RUNNING: smoke test", "smoke test started")
            tr = [v for k in (1, 2, 3) for v in folds[k]]
            r = run("smoke_fold0", tr, folds[0][:2], 1e-4, 0, "joint", workers, clock,
                    smoke={"h_iters": 100, "j_iters": 30, "bn_videos": 2, "score_videos": 2})
            pj, ph = r["phase_j"], r["phase_h"]
            fps = 2 * r["bn_start"]["frames"] / max(r["bn_start_s"], 1e-6)           # the start pass reads every frame twice
            dec = r["bn_start"]["frames"] / max(r["decode_s"], 1e-6)                   # decoding into RAM (2 training videos)
            jt = pj["data_s_per_it"] + pj["gpu_s_per_it"]                              # data wait + GPU per iteration
            cv_train, cv_held = 3 * 167037 / 4, 167037 / 4                              # frames (= steps) per run
            # decode; start BN pass (2) + feature pass (1); phase H; phase J; final BN pass (2); held-out features (3)
            per_cv = (cv_train + cv_held) / dec + 3 * cv_train / fps + H_ITERS * ph["s_per_it"] + J_ITERS * jt \
                + 2 * cv_train / fps + 3 * cv_held / fps
            per_final = 167037 / dec + 3 * 167037 / fps + H_ITERS * ph["s_per_it"] + J_ITERS * jt + 2 * 167037 / fps
            extr = (3 * 212 + 200) / 412 * 0.16 * 3600 * 8 / workers
            proj = (8 * per_cv + 3 * per_final + extr) / 3600 * 1.1
            sm = {"phase_h_s_per_it": ph["s_per_it"], "phase_j_data_s_per_it": pj["data_s_per_it"],
                  "phase_j_gpu_s_per_it": pj["gpu_s_per_it"], "phase_j_peak_gib": pj["peak_gib"],
                  "bn_pass_frames_per_s": fps, "decode_frames_per_s": dec, "workers": workers,
                  "projected_hours_cv_runs": 8 * per_cv / 3600, "projected_hours_final_runs": 3 * per_final / 3600,
                  "projected_hours_extraction": extr / 3600, "projected_total_hours": proj,
                  "checks": {"frozen": r["frozen_check"], "heldout_in_training_batches": False,
                             "test_videos_opened": r["test_videos_opened"]}, "smoke_run": r}
            jdump(os.path.join(RES, "smoke.json"), sm)
            log(f"### smoke test passed: H {ph['s_per_it']:.3f} s/it, J {pj['data_s_per_it']:.2f} data + {pj['gpu_s_per_it']:.2f} GPU s/it, "
                f"peak {pj['peak_gib']:.1f} GiB; projected total {proj:.1f} h")
        if sm["projected_total_hours"] > MAX_H:
            status("STOPPED: projected time over 18 h", f"projected total {sm['projected_total_hours']:.1f} h; cross-validation not started")
            write_report(clock, "PARTIAL", f"projected total {sm['projected_total_hours']:.1f} h > {MAX_H} h")
            return 3

        # 6. cross-validation
        cv = jload(os.path.join(RES, "cv_results.json"), {"runs": {}})
        for L in LRS:
            for k in range(4):
                name = f"cv_L{L:g}_fold{k}"
                if name in cv["runs"]:
                    continue
                tr = [v for j in range(4) if j != k for v in folds[j]]
                r = run(name, tr, folds[k], L, 0, "joint", workers_now()[0], clock)
                cv["runs"][name] = {"fold": k, "L": L, "phase_h": r["score_phase_h"], "before_bn_pass": r["score_before_bn_pass"],
                                    "after_bn_pass": r["score"], "minutes": r["seconds"] / 60, "phase_j": r["phase_j"]}
                jdump(os.path.join(RES, "cv_results.json"), cv)
                status(f"RUNNING: cross-validation {len(cv['runs'])}/8", f"{name}: held-out mAP {r['score']['mAP']:.2f} "
                       f"(phase H only {r['score_phase_h']['mAP']:.2f})")
        mean = lambda L, key: float(np.mean([cv["runs"][f"cv_L{L:g}_fold{k}"][key]["mAP"] for k in range(4)]))   # noqa: E731
        mh = float(np.mean([cv["runs"][f"cv_L{LRS[0]:g}_fold{k}"]["phase_h"]["mAP"] for k in range(4)]))
        mj = {L: mean(L, "after_bn_pass") for L in LRS}
        best = LRS[1] if mj[LRS[1]] - mj[LRS[0]] > 0.3 else LRS[0]
        recipe = "joint" if mj[best] - mh >= 0.3 else "head_only"
        cv["choice"] = {"phase_h_mean": mh, "joint_mean": {f"{L:g}": v for L, v in mj.items()}, "chosen_L": best,
                        "final_recipe": recipe,
                        "rule": "higher mean out-of-fold mAP (within 0.3 -> 1e-5); joint only if >= 0.3 above phase H's mean"}
        jdump(os.path.join(RES, "cv_results.json"), cv)
        status("RUNNING: final runs", f"choice: L={best:g}, final recipe {recipe} (joint means {mj}, phase H {mh:.2f})")
        log(f"### choice: L = {best:g}; final recipe = {recipe}")

        # 7. final runs and clean test
        allv = sorted(val_videos())
        fin = {}
        for seed in (0, 1, 2):
            fin[seed] = run(f"final_s{seed}", allv, [], best, seed, recipe, workers_now()[0], clock)
        ALLOW_TEST[0] = True
        status("RUNNING: clean test extraction", "final models trained")
        te = sorted(f[:-4] for f in os.listdir(os.path.join(DATA, "videos", "test")) if f.endswith(".mp4"))
        chk = os.path.join(OUT, "extract_check_k400")
        extract(chk, None, "test", te[:2], workers_now()[0])
        worst = 1.0
        for v in te[:2]:
            a = np.load(os.path.join(chk, "feat_last", "clean", v + ".npy")).astype(np.float32)
            b = np.load(os.path.join(DATA, "features", "feat_last", "clean", v + ".npy")).astype(np.float32)
            require(a.shape == b.shape, f"step count differs for {v}")
            worst = min(worst, float(((a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))).min()))
        require(worst >= 0.999, f"extraction check: cosine {worst:.5f} < 0.999 against the existing K400 features")
        test = {"extraction_check_min_cosine": worst, "seeds": {}}
        for seed in (0, 1, 2):
            rdir = os.path.join(OUT, "runs", f"final_s{seed}")
            fo = os.path.join(OUT, f"features_final_s{seed}")
            extract(fo, os.path.join(rdir, "backbone.pt"), "test", None, workers_now()[0])
            if seed == 0:
                extract(fo, os.path.join(rdir, "backbone.pt"), "validation", None, workers_now()[0])
            z = np.load(os.path.join(rdir, "norm.npz"))
            head = Head().to(DEV)
            head.load_state_dict(torch.load(os.path.join(rdir, "head.pt"), map_location=DEV, weights_only=True))
            feats = {v: np.load(os.path.join(fo, "feat_last", "clean", v + ".npy")).astype(np.float32) for v in te}
            test["seeds"][seed] = score(head, feats, torch.tensor(z["mu"], device=DEV), torch.tensor(z["sd"], device=DEV))
            jdump(os.path.join(RES, "test_clean.json"), test)
        for k in ("mAP", "accuracy", "class_balanced_accuracy", "pred_bg_pct"):
            v = [test["seeds"][s][k] for s in (0, 1, 2)]
            test[f"{k}_mean"], test[f"{k}_std"] = float(np.mean(v)), float(np.std(v))
        jdump(os.path.join(RES, "test_clean.json"), test)
        clock.tick()
        write_report(clock, "DONE", "")
        status("DONE", f"clean test mAP {test['mAP_mean']:.1f} ± {test['mAP_std']:.1f} (reference only)")
        log("### DONE")
        return 0
    except CheckFailed as e:
        log(f"### CONTROLLED STOP: {e}")
        clock.tick()
        write_report(clock, "PARTIAL", str(e))
        status("STOPPED (check failed)", str(e))
        return 3
    except BaseException as e:
        log("### CRASH\n" + traceback.format_exc())
        clock.tick()
        status("CRASHED (run.sh retries from the last checkpoint)", f"{type(e).__name__}: {e}"[:400])
        return 1


# --------------------------------------------------------------------- report
def write_report(clock, state, reason):
    cv, sm, te, info = (jload(os.path.join(RES, f)) for f in ("cv_results.json", "smoke.json", "test_clean.json", "job_info.json"))
    L = [f"# Joint source training with 4-fold cross-validation: {state}", "",
         f"Written {time.strftime('%F %T')} (container clock). " + (f"**Stopped:** {reason}" if reason else ""), ""]
    ch = (cv or {}).get("choice")
    L += ["## 1. Summary", ""]
    if ch:
        L.append(f"Phase H only (recalibrated K400 + GRU) scored {ch['phase_h_mean']:.2f} mean out-of-fold mAP; joint training "
                 + ", ".join(f"L = {k}: {v:.2f}" for k, v in ch["joint_mean"].items()) + f". Chosen L = {ch['chosen_L']:g}. "
                 f"**Final recipe: {ch['final_recipe']}**"
                 + (" (joint training was not at least 0.3 mAP above Phase H only, so the final models use the Phase H recipe)"
                    if ch["final_recipe"] == "head_only" else "") + ".")
    else:
        L.append("Cross-validation did not finish; no choice was made.")
    if te and "mAP_mean" in te:
        L.append(f"Clean test mAP of the final models (reference only): {te['mAP_mean']:.1f} ± {te['mAP_std']:.1f} over 3 seeds.")
    L += ["", "## 2. Cross-validation (out-of-fold, 50 unseen videos per fold)", ""]
    if cv and cv["runs"]:
        L += ["| Model | Fold | mAP | Accuracy | Class-balanced accuracy | Predicted / true background % |", "|---|---|---|---|---|---|"]
        for L_ in LRS:
            for k in range(4):
                r = cv["runs"].get(f"cv_L{L_:g}_fold{k}")
                if not r:
                    continue
                for lab, s in (("Phase H only (recalibrated K400)", r["phase_h"]) if L_ == LRS[0] else (None, None),
                               (f"Joint L={L_:g}, before BN pass", r["before_bn_pass"]), (f"Joint L={L_:g}, after BN pass (kept)", r["after_bn_pass"])):
                    if lab:
                        L.append(f"| {lab} | {k} | {s['mAP']:.2f} | {s['accuracy']:.1f} | {s['class_balanced_accuracy']:.1f} | "
                                 f"{s['pred_bg_pct']:.1f} / {s['true_bg_pct']:.1f} |")
        L.append("")
        for lab, key, Ls in (("Phase H only", "phase_h", LRS[:1]), ("before BN pass", "before_bn_pass", LRS), ("after BN pass", "after_bn_pass", LRS)):
            for L_ in Ls:
                v = [cv["runs"][f"cv_L{L_:g}_fold{k}"][key] for k in range(4) if f"cv_L{L_:g}_fold{k}" in cv["runs"]]
                if v:
                    L.append(f"- {lab}" + ("" if key == "phase_h" else f", L = {L_:g}") + ": mAP "
                             f"{np.mean([x['mAP'] for x in v]):.2f} ± {np.std([x['mAP'] for x in v]):.2f}, accuracy "
                             f"{np.mean([x['accuracy'] for x in v]):.1f}, class-balanced {np.mean([x['class_balanced_accuracy'] for x in v]):.1f}, "
                             f"predicted background {np.mean([x['pred_bg_pct'] for x in v]):.1f}% ({len(v)} folds)")
        if ch:
            L += ["", f"Choice rule (fixed before any run): {ch['rule']}. Result: L = {ch['chosen_L']:g}, recipe {ch['final_recipe']}."]
    L += ["", "## 3. Final models, clean test (reference only; nothing was changed because of these numbers)", ""]
    if te and te.get("seeds"):
        L += ["| Seed | mAP | Accuracy | Class-balanced accuracy | Predicted / true background % |", "|---|---|---|---|---|"]
        for s, r in te["seeds"].items():
            L.append(f"| {s} | {r['mAP']:.2f} | {r['accuracy']:.1f} | {r['class_balanced_accuracy']:.1f} | {r['pred_bg_pct']:.1f} / {r['true_bg_pct']:.1f} |")
        if "mAP_mean" in te:
            L.append(f"| mean ± std | {te['mAP_mean']:.2f} ± {te['mAP_std']:.2f} | {te['accuracy_mean']:.1f} | {te['class_balanced_accuracy_mean']:.1f} | |")
        L += ["", "For reference: frozen K400 + GRU 52.5 ± 0.6; old (b) joint head, seed 0: 53.8. "
              f"The extraction check against the existing K400 features gave minimum cosine {te['extraction_check_min_cosine']:.5f}.", ""]
    else:
        L.append("Not reached.")
    L += ["", "## 4. Time, memory, workers, retries and changes from the prompt", "",
          f"- Job time: {clock.s['seconds'] / 3600:.2f} h. Crashes retried by run.sh: "
          f"{open(os.path.join(OUT, 'run.log')).read().count('### CRASH') if os.path.exists(os.path.join(OUT, 'run.log')) else 0}.",
          f"- GPU: {(info or {}).get('gpu_device')} ({(info or {}).get('gpu_reason')}); data workers: {(info or {}).get('workers')}."]
    if sm:
        L.append(f"- Smoke test: Phase H {sm['phase_h_s_per_it']:.3f} s/it; Phase J {sm['phase_j_data_s_per_it']:.2f} s data wait + "
                 f"{sm['phase_j_gpu_s_per_it']:.2f} s GPU per iteration; peak {sm['phase_j_peak_gib']:.1f} GiB; projected total "
                 f"{sm['projected_total_hours']:.1f} h (limit {MAX_H} h). No gradient checkpointing or accumulation was needed.")
    if cv and cv["runs"]:
        L.append("- Per cross-validation run (min): " + ", ".join(f"{n}: {r['minutes']:.0f}" for n, r in cv["runs"].items()))
    L += ["- Changes from the prompt (answers of 2026-12-02): every run first recomputes the BN statistics of all layers on its own "
          "training videos (frame cache, centre crop; exact sums, two passes); Phase H trains on features of that recalibrated "
          "backbone, so the feature normalisation is the mean/std of those features (not of the old K400 `feat_last`); "
          "the 'Phase H only' reference is the recalibrated K400 backbone + Phase H head; stem and layer1-2 BN statistics "
          "differ from K400 (expected; `stats_last` changes).",
          "- Cross-validation scores use the frame cache (JPEG q95); test scores use raw video through `extract.py` (unchanged).",
          "- Extra dropout before the classifier is applied in `forward()`, so the head checkpoints keep the GRUHead keys.",
          "- Accuracy = top-1 is one of the step's labels; class-balanced accuracy = mean recall over the 21 classes "
          "(background included), Ambiguous steps excluded.", "",
          "## 5. Files", "",
          "- Splits: `experiments/joint_source/splits/fold{0..3}.txt`, `fold_class_counts.md`",
          "- Runs: `experiments/joint_source/out/runs/<run>/` (`backbone.pt`, `head.pt`, `head_H.pt`, `norm.npz`, "
          "`backbone_recalibrated.pt`, `config.json`, `DONE.json`); the source model is `final_s0`.",
          "- Clean features: `experiments/joint_source/out/features_final_s{0,1,2}/` (test; seed 0 also validation).",
          "- Results: `experiments/joint_source/results/` (`STATUS.md`, `REPORT.md`, `cv_results.json`, `smoke.json`, "
          "`test_clean.json`, `job_info.json`). Log: `experiments/joint_source/out/run.log`.",
          "- Safe to commit: `experiments/joint_source/code/`, `splits/`, `results/` and `check/train2.md`. "
          "Never commit `experiments/joint_source/out/`."]
    with open(os.path.join(RES, "REPORT.md"), "w") as fh:
        fh.write("\n".join(L) + "\n")


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    os._exit(rc)
