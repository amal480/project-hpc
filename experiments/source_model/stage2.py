"""train.md Step 3: stage 2, checkpoint (b) — fine-tune layer3-4 and the GRU head on clean THUMOS frames.

| Part                     | Setting                                                                        |
| stem, layer1, layer2     | frozen, eval mode, run under no_grad                                           |
| layer3, layer4 convs     | trainable, lr 1e-5                                                              |
| BN in layer3-4           | affine trainable (lr 1e-5); running stats frozen at (a) (backbone always eval) |
| GRU head                 | warm start from head_a_s<seed>.pt, lr 1e-4, train mode (dropout 0.2), as train_eval |
| mu, sd                   | fixed at stage-1 values (head_a_norm.npz)                                      |
Adam, weight decay 1e-4, two groups, grad-norm clip 1.0, loss/labels/Ambiguous masking as common/train_eval.py.
Clips of 96 consecutive steps from the 180 training videos (8 per iteration); the first 32 steps are GRU warm-up
(backbone under no_grad, no loss), the last 64 get backbone gradients. Per clip one random 224 crop of the
short-side-256 resize and one random horizontal flip, the same for every frame. bf16 autocast for the backbone.
Every random choice (video, start, crop, flip) is drawn in the main process from RandomState(seed) before
training, so results do not depend on the number of loader workers or on other runs in parallel.
Held-out evaluation: all 20 held-out videos, centre crop, fp16 autocast as extraction, GRU streamed over the
whole video (common/train_eval.evaluate).

  .venv/bin/python experiments/source_model/stage2.py --smoke                # 2 epochs x 20 iterations
  .venv/bin/python experiments/source_model/stage2.py --seed 0               # full run (10 x 100)
"""
import argparse
import datetime
import json
import os
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms.functional as TF
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import frames as Fr                                                     # noqa: E402
TTA = Fr.TTA
sys.path.insert(0, os.path.join(TTA, "common"))
sys.path.insert(0, os.path.join(TTA, "experiments", "features"))
import extract as E                                                     # noqa: E402
from train_eval import GRUHead, evaluate, load_classes, load_segments, step_labels   # noqa: E402

OUT = os.path.join(HERE, "out")
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def read_list(name):
    return [l.strip() for l in open(os.path.join(TTA, "splits", name)) if l.strip()]


class Clips(torch.utils.data.Dataset):
    """Item i = iteration i: the clips of plan[i], uint8 [n, 224, 224, 3] each, plus their positions."""

    def __init__(self, bufs, plan):
        self.bufs, self.plan = bufs, plan

    def __len__(self):
        return len(self.plan)

    def __getitem__(self, i):
        out = []
        for v, s, n, u, w, flip in self.plan[i]:
            buf, off = self.bufs[v]
            fr = []
            for t in range(s, s + n):
                im = TF.resize(Image.fromarray(Fr.decode_jpeg(buf, off, t)), 256)      # short side 256 (as Resize(256))
                W, H = im.size
                y, x = int(u * (H - 224 + 1)), int(w * (W - 224 + 1))
                im = TF.crop(im, y, x, 224, 224)
                if flip:
                    im = TF.hflip(im)
                fr.append(np.asarray(im))
            out.append(torch.from_numpy(np.stack(fr)))
        return out


def make_plan(rng, vids, lengths, iters, n_clips, L):
    """Per iteration: n_clips x (video, first step, real length, crop u, crop w, flip). Videos shorter than L are
    used whole and padded at the front with zero features (as train_eval pads features)."""
    plan = []
    for _ in range(iters):
        it = []
        for v in rng.choice(vids, n_clips):
            T = lengths[v]
            n = min(L, T)
            s = rng.randint(0, T - n + 1)
            it.append((v, int(s), int(n), float(rng.rand()), float(rng.rand()), bool(rng.rand() < 0.5)))
        plan.append(it)
    return plan


class Backbone(nn.Module):
    def __init__(self, ckpt):
        super().__init__()
        self.net = E.load_tsn_resnet(os.path.join(TTA, "data", "weights", "tsn_r50_k400.pth"))
        self.net.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True), strict=True)

    def low(self, x):                                    # stem + layer1 + layer2, frozen
        n = self.net
        return n.layer2(n.layer1(n.maxpool(n.relu(n.bn1(n.conv1(x))))))

    def high(self, x):                                   # layer3 + layer4 + global average pool
        return self.net.layer4(self.net.layer3(x)).mean(dim=(2, 3))

    def trainable(self):
        return list(self.net.layer3.parameters()) + list(self.net.layer4.parameters())


def to_input(u8, dev):
    x = u8.to(dev, non_blocking=True).permute(0, 3, 1, 2).float() / 255
    return (x - MEAN.to(dev)) / STD.to(dev)


def features_batch(bb, clips, L, warm, dev):
    """Padded clip features [B, L, 2048]: real steps at the end, zeros in front (train_eval padding).
    Positions < warm (warm-up) run the backbone under no_grad; positions >= warm get gradients."""
    B = len(clips)
    feats = torch.zeros(B, L, 2048, device=dev)
    for b, fr in enumerate(clips):
        n = len(fr)
        pad = L - n
        x = to_input(fr, dev)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            low = bb.low(x)
        g0 = max(0, warm - pad)                          # first real frame with gradients
        if g0 > 0:
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                feats[b, pad:pad + g0] = bb.high(low[:g0]).float()
        if g0 < n:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                f = bb.high(low[g0:]).float()
            feats[b, pad + g0:] = f
    return feats


class HeldOut(torch.utils.data.Dataset):
    def __init__(self, bufs, vids):
        self.bufs, self.vids = bufs, vids

    def __len__(self):
        return len(self.vids)

    def __getitem__(self, i):
        buf, off = self.bufs[self.vids[i]]
        return self.vids[i], torch.from_numpy(np.stack([np.asarray(E.PREPROCESS(Image.fromarray(Fr.decode_jpeg(buf, off, t))))
                                                        for t in range(len(off) - 1)]))


@torch.no_grad()
def heldout_map(bb, head, loader, ys, ms, mu, sd, dev):
    """Centre crop, fp16 autocast (as extraction), features then the streaming GRU over each whole video."""
    xs = {}
    for v, fr in loader:
        f = []
        for s in range(0, len(fr), 256):
            with torch.autocast("cuda", dtype=torch.float16):
                f.append(bb.high(bb.low(to_input(fr[s:s + 256], dev))).float().cpu())
        xs[v] = torch.cat(f).half().float().numpy()   # features as they would be stored (float16)
    r = evaluate(head, xs, {v: ys[v] for v in xs}, {v: ms[v] for v in xs}, mu, sd)
    head.train()
    return r["mAP"]


def git_commit():
    try:
        return subprocess.run(["git", "-C", TTA, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", action="store_true", help="2 epochs x 20 iterations, one held-out evaluation")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--clips", type=int, default=8)
    ap.add_argument("--clip-len", type=int, default=96)
    ap.add_argument("--warm", type=int, default=32)
    ap.add_argument("--lr-backbone", type=float, default=1e-5)
    ap.add_argument("--lr-head", type=float, default=1e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--tag", default="")
    ap.add_argument("--eval-start", action="store_true", help="only evaluate the starting point (ckpt_a + head_a) "
                    "through the stage-2 held-out path (cached JPEG frames), then exit")
    a = ap.parse_args()
    if a.smoke:
        a.epochs, a.iters = 2, 20
    tag = a.tag or (f"smoke_s{a.seed}" if a.smoke else f"s{a.seed}")
    dev = torch.device("cuda")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.manual_seed(a.seed)
    log = open(os.path.join(HERE, "logs", f"stage2_{tag}.log"), "a")

    def say(s):
        line = f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S} {s}"
        print(line, flush=True)
        log.write(line + "\n"); log.flush()

    classes = load_classes(os.path.join(TTA, "data"))
    segs = load_segments(os.path.join(TTA, "data", "annotations", "validation", "annotation"), "val", classes)
    train, held = read_list("train180.txt"), read_list("heldout20.txt")
    bufs = {v: Fr.read_cache(v)[:2] for v in train + held}
    lengths = {v: len(bufs[v][1]) - 1 for v in bufs}
    lab = {v: step_labels(lengths[v], segs.get(v, []), len(classes)) for v in bufs}
    plan_rng = np.random.RandomState(a.seed)
    plan = make_plan(plan_rng, sorted(train), lengths, a.epochs * a.iters, a.clips, a.clip_len)

    bb = Backbone(os.path.join(OUT, "ckpt_a_backbone.pt")).to(dev).eval()
    head = GRUHead(2048, len(classes) + 1).to(dev)
    head.load_state_dict(torch.load(os.path.join(OUT, f"head_a_s{a.seed}.pt"), map_location=dev, weights_only=True))
    z = np.load(os.path.join(OUT, "head_a_norm.npz"))
    mu, sd = torch.tensor(z["mu"], device=dev), torch.tensor(z["sd"], device=dev)
    for p in bb.parameters():
        p.requires_grad_(False)
    for p in bb.trainable():
        p.requires_grad_(True)
    frozen0 = {k: v.detach().clone() for k, v in bb.net.state_dict().items()
               if not k.startswith(("layer3.", "layer4.")) or "running_" in k or "num_batches" in k}
    opt = torch.optim.Adam([{"params": bb.trainable(), "lr": a.lr_backbone},
                            {"params": head.parameters(), "lr": a.lr_head}], weight_decay=a.wd)
    params = bb.trainable() + list(head.parameters())

    loader = torch.utils.data.DataLoader(Clips(bufs, plan), batch_size=None, shuffle=False, num_workers=a.workers,
                                         prefetch_factor=2, worker_init_fn=lambda _: torch.set_num_threads(1),
                                         persistent_workers=False)
    hl = torch.utils.data.DataLoader(HeldOut(bufs, sorted(held)), batch_size=None, num_workers=min(a.workers, 20))
    hy = {v: lab[v][0] for v in held}
    hm = {v: lab[v][1] for v in held}

    cfg = dict(vars(a), tag=tag, frames="data/frames_last (JPEG q95, frame index 5)", aug="per clip: random crop 224 "
               "of short-side-256 resize + hflip p=0.5", precision="bf16 autocast backbone (train), fp16 (held-out eval)",
               plan="RandomState(seed), drawn before training", git_commit=os.environ.get("GIT_COMMIT") or git_commit(),
               warm_start="head_a_s%d.pt" % a.seed, norm="head_a_norm.npz", backbone_start="ckpt_a_backbone.pt",
               stage1_clip_len=128, date=datetime.datetime.now().isoformat(timespec="seconds"))
    if a.eval_start:
        m0 = heldout_map(bb, head, hl, hy, hm, mu, sd, dev)
        say(f"starting point (ckpt_a + head_a_s{a.seed}) via cached frames: held-out mAP {m0:.2f}")
        json.dump({"seed": a.seed, "heldout_mAP_start_cached_frames": m0},
                  open(os.path.join(HERE, "results", f"stage2_start_s{a.seed}.json"), "w"), indent=1)
        return
    say(f"stage 2 {tag}: {json.dumps(cfg)}")
    t_wall0 = time.time()
    head.train()
    bb.eval()
    torch.cuda.reset_peak_memory_stats()
    hist, best, best_ep = [], -1.0, -1
    if not a.smoke:                                   # epoch 0 = starting point on the same (cached-frame) path;
        te = time.time()                              # logged only, not eligible as the best epoch
        m0 = heldout_map(bb, head, hl, hy, hm, mu, sd, dev)
        hist.append({"epoch": 0, "mean_loss": None, "heldout_mAP": m0})
        say(f"epoch 0 (start, no training): held-out mAP {m0:.2f} (eval {time.time() - te:.0f}s)")
        torch.cuda.reset_peak_memory_stats()
    t_data = t_gpu = 0.0
    it_global = 0
    it_loader = iter(loader)
    t_prev = time.perf_counter()
    for ep in range(a.epochs):
        ep_losses = []
        for _ in range(a.iters):
            clips = next(it_loader)
            t1 = time.perf_counter()
            t_data += t1 - t_prev
            spec = plan[it_global]
            L, B = a.clip_len, len(clips)
            feats = features_batch(bb, clips, L, a.warm, dev)
            y = torch.zeros(B, L, len(classes) + 1, device=dev)
            m = torch.zeros(B, L, dtype=torch.bool, device=dev)
            for b, (v, s, n, _, _, _) in enumerate(spec):
                yy, mm = lab[v]
                y[b, L - n:] = torch.as_tensor(yy[s:s + n], device=dev)
                m[b, L - n:] = torch.as_tensor(mm[s:s + n], device=dev)
            m[:, :a.warm] = False                         # loss only on warmed-up memory
            logits, _ = head((feats - mu) / sd)
            target = y / y.sum(-1, keepdim=True).clamp(min=1)
            loss = -(target * logits.log_softmax(-1)).sum(-1)
            loss = (loss * m).sum() / m.sum().clamp(min=1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            torch.cuda.synchronize()
            t_prev = time.perf_counter()
            t_gpu += t_prev - t1
            it_global += 1
            ep_losses.append(float(loss))
            hist.append({"iter": it_global, "loss": float(loss)})
            if it_global % 10 == 0 or a.smoke:
                say(f"ep {ep} it {it_global} loss {float(loss):.4f}  data {t_data / it_global:.2f}s/it "
                    f"gpu {t_gpu / it_global:.2f}s/it  peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
        do_eval = (not a.smoke) or ep == a.epochs - 1
        hmap = None
        if do_eval:
            te = time.time()
            hmap = heldout_map(bb, head, hl, hy, hm, mu, sd, dev)
            say(f"epoch {ep + 1}: mean loss {np.mean(ep_losses):.4f}, held-out mAP {hmap:.2f} (eval {time.time() - te:.0f}s)")
            if hmap > best and not a.smoke:               # best of epochs 1..N
                best, best_ep = hmap, ep + 1
                torch.save(bb.net.state_dict(), os.path.join(OUT, f"ckpt_b_backbone_{tag}.pt"))
                torch.save(head.state_dict(), os.path.join(OUT, f"ckpt_b_head_{tag}.pt"))
        hist.append({"epoch": ep + 1, "mean_loss": float(np.mean(ep_losses)), "heldout_mAP": hmap})

    now = bb.net.state_dict()
    frozen_diff = max(float((now[k].float() - v.float()).abs().max()) for k, v in frozen0.items())
    res = {"config": cfg, "history": hist, "best_epoch": best_ep, "best_heldout_mAP": best,
           "peak_gpu_mem_GiB": torch.cuda.max_memory_allocated() / 2**30, "wall_min": (time.time() - t_wall0) / 60,
           "time_per_iter_s": {"data_wait": t_data / it_global, "gpu": t_gpu / it_global},
           "est_epoch_min": (t_data + t_gpu) / it_global * 100 / 60,
           "frozen_parts_max_abs_diff": frozen_diff, "frozen_tensors_checked": len(frozen0)}
    path = os.path.join(HERE, "results", f"stage2_{tag}.json")
    json.dump(res, open(path, "w"), indent=1)
    if not a.smoke:
        json.dump(dict(cfg, best_epoch=best_ep, best_heldout_mAP=best),
                  open(os.path.join(HERE, "results", f"ckpt_b_config_{tag}.json"), "w"), indent=1)
    say(f"done: peak {res['peak_gpu_mem_GiB']:.1f} GiB, {t_data / it_global:.2f}s data + {t_gpu / it_global:.2f}s gpu "
        f"per iteration, est {res['est_epoch_min']:.1f} min per 100-iteration epoch, frozen max |diff| {frozen_diff:.3g}")


if __name__ == "__main__":
    main()
