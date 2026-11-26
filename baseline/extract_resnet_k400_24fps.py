"""Kinetics-400 TSN ResNet-50 features on the standard online action detection
grid: 24 fps, 6-frame chunks, 4 steps per second (LSTR, TeSTra, MiniROAD,
TLS-RWKV, CMeRT all use this grid).

Same weights, preprocessing, corruptions and videos as extract_resnet_k400.py;
only the frame grid changes (20 fps / 5 frames -> 24 fps / 6 frames).
Per 0.25 s step it saves:
  resnet50_k400_24fps_centre : feature of the centre frame (index 3 of 6, +0.125 s)
  resnet50_k400_24fps_last   : feature of the last frame (index 5 of 6, freshest)
  resnet50_k400_24fps_early  : early-layer statistics of the centre frame
                               (per-channel mean and std after layer1, 512 values)
All frames lie inside the step, so all features are causal.

Usage: python extract_resnet_k400_24fps.py --data D:/TTA --out D:/TTA/features
"""
import argparse
import os
from paths import ROOT
import time

import numpy as np
import torch

from extract_features import (CONDITIONS, DEFOCUS_RADIUS, MOTION_LEN, VideoChunks,
                              collate, corrupt_all, disk_kernel)
from extract_resnet_k400 import TSN

FPS = 24
PER_STEP = 6                  # 6 frames x 1/24 s = 0.25 s per step
CENTRE = 3                    # frames at +0/24 .. +5/24 s; index 3 = +0.125 s (step centre)
NAMES = {"centre": "resnet50_k400_24fps_centre", "last": "resnet50_k400_24fps_last",
         "early": "resnet50_k400_24fps_early"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=ROOT)
    ap.add_argument("--out", default=os.path.join(ROOT, "features"))
    ap.add_argument("--weights", default=os.path.join(ROOT, "weights/tsn_r50_k400.pth"))
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--limit", type=int, default=0, help="debug: videos per split")
    args = ap.parse_args()

    dev = torch.device("cuda")
    torch.manual_seed(0)
    model = TSN(args.weights, dev)
    kernels = {"motion": torch.full((1, MOTION_LEN), 1.0 / MOTION_LEN, device=dev),
               "defocus": disk_kernel(DEFOCUS_RADIUS, dev)}

    def out_path(kind, cond, vid):
        return os.path.join(args.out, NAMES[kind], cond, vid + ".npy")

    items = []
    for split, corrupt in (("validation", False), ("test", True)):
        vids = sorted(f[:-4] for f in os.listdir(os.path.join(args.data, "videos", split))
                      if f.endswith(".mp4"))
        if args.limit:
            vids = vids[:args.limit]
        conds = CONDITIONS if corrupt else ["clean"]
        for v in vids:
            if all(os.path.exists(out_path(k, c, v)) for k in NAMES for c in conds):
                continue
            items.append((v, os.path.join(args.data, "videos", split, v + ".mp4"), corrupt))
    print(f"{len(items)} videos to process ({FPS} fps, {PER_STEP} frames per step)", flush=True)
    for k in NAMES:
        for c in CONDITIONS:
            os.makedirs(os.path.join(args.out, NAMES[k], c), exist_ok=True)

    loader = torch.utils.data.DataLoader(VideoChunks(items, keep=1.0 / FPS), batch_size=1,
                                         collate_fn=collate, num_workers=args.workers,
                                         prefetch_factor=2)
    state, done, t0 = {}, 0, time.time()

    def flush(st, final=False):
        for cond in st["conds"]:
            q = st["queue"][cond]
            while q and (final or len(q) >= args.batch):
                batch, q[:] = q[:args.batch], q[args.batch:]
                centre = torch.stack([b[0] for b in batch])
                last = torch.stack([b[1] for b in batch])
                f_centre, early = model(centre, early=True)
                f_last, _ = model(last)
                st["feat"]["centre"][cond].append(f_centre.half().cpu())
                st["feat"]["last"][cond].append(f_last.half().cpu())
                st["feat"]["early"][cond].append(early.half().cpu())

    for vid, frames, jpegs, is_last in loader:
        if vid not in state:
            state[vid] = {"conds": None, "step": [], "queue": {}, "feat": None}
        st = state[vid]
        if frames is not None:
            if st["conds"] is None:
                st["conds"] = CONDITIONS if jpegs is not None else ["clean"]
                st["step"] = {c: [] for c in st["conds"]}
                st["queue"] = {c: [] for c in st["conds"]}
                st["feat"] = {k: {c: [] for c in st["conds"]} for k in NAMES}
            x = torch.from_numpy(frames).to(dev).permute(0, 3, 1, 2).float() / 255
            if jpegs is not None:
                jp = torch.from_numpy(jpegs).to(dev).permute(0, 3, 1, 2).float() / 255
                versions = corrupt_all(x, jp, kernels)
            else:
                versions = {"clean": x}
            for n in range(x.shape[0]):
                for cond in st["conds"]:
                    s = st["step"][cond]
                    s.append(versions[cond][n].half())
                    if len(s) == PER_STEP:               # end of a 0.25 s step
                        st["queue"][cond].append((s[CENTRE], s[-1]))
                        s.clear()
            flush(st)
        if is_last:
            if st["conds"] is not None:
                flush(st, final=True)
                for k in NAMES:
                    for cond in st["conds"]:
                        parts = st["feat"][k][cond]
                        dim = 512 if k == "early" else 2048
                        arr = torch.cat(parts).numpy() if parts else np.zeros((0, dim), np.float16)
                        np.save(out_path(k, cond, vid), arr)
            del state[vid]
            done += 1
            el = time.time() - t0
            print(f"[{done}/{len(items)}] {vid} done  {el / 60:.1f} min elapsed, "
                  f"~{el / done * (len(items) - done) / 60:.0f} min left", flush=True)
    print("all done", flush=True)


if __name__ == "__main__":
    main()
