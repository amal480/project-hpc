"""Second ResNet-50 run: Kinetics-400 weights, the same RGB features as the
online action detection papers (LSTR, TeSTra, MiniROAD, TLS-RWKV, ...).

Weights: MMAction2 TSN ResNet-50, Kinetics-400 RGB
  tsn_r50_320p_1x1x3_100e_kinetics400_rgb_20200702-cc665e2a.pth
  (download to D:/TTA/weights/tsn_r50_k400.pth; loaded as tensors only).

Same decoding, step grid (0.25 s), corruptions and test videos as
extract_features.py. Per step it saves three things:
  resnet50_k400_mid   : feature of the middle frame of the step (as in the papers)
  resnet50_k400_last  : feature of the last frame of the step (freshest)
  resnet50_k400_early : early-layer statistics of the last frame
                        (per-channel spatial mean and std after layer1, 512 values),
                        for testing a shift alarm that reads early layers.
Both frames are inside the step, so both are causal: the decision for a step
is made after its last frame arrives.

Preprocessing follows the MMAction2 test pipeline: short side 256, centre crop
224, ImageNet mean/std.

Usage: python extract_resnet_k400.py --data D:/TTA --out D:/TTA/features
"""
import argparse
import os
from paths import ROOT
import re
import time

import numpy as np
import torch
import torchvision

from extract_features import (CONDITIONS, DEFOCUS_RADIUS, MOTION_LEN, PER_STEP,
                              Backbones, VideoChunks, collate, corrupt_all, disk_kernel)

NAMES = {"mid": "resnet50_k400_mid", "last": "resnet50_k400_last",
         "early": "resnet50_k400_early"}
MID = PER_STEP // 2          # kept frames at +0.00 .. +0.20 s; index 2 = +0.10 s


def load_tsn_resnet(path):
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
    r.fc = torch.nn.Identity()
    r.load_state_dict({rename(k): v for k, v in sd.items() if k.startswith("backbone.")},
                      strict=True)
    return r


class TSN:
    def __init__(self, path, device):
        self.net = load_tsn_resnet(path).eval().to(device)
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    @torch.no_grad()
    def __call__(self, frames, early=False):            # frames [B,3,H,W] in [0,1]
        x = Backbones.resize_crop(frames.float(), 256)
        top = (256 - 224) // 2
        x = (x[..., top:top + 224, top:top + 224] - self.mean) / self.std
        n = self.net
        with torch.autocast("cuda", dtype=torch.float16):
            x = n.maxpool(n.relu(n.bn1(n.conv1(x))))
            x1 = n.layer1(x)
            x = n.layer4(n.layer3(n.layer2(x1)))
            feat = x.mean(dim=(2, 3)).float()
        if not early:
            return feat, None
        x1 = x1.float()
        stats = torch.cat([x1.mean(dim=(2, 3)), x1.std(dim=(2, 3))], 1)
        return feat, stats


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
    print(f"{len(items)} videos to process", flush=True)
    for k in NAMES:
        for c in CONDITIONS:
            os.makedirs(os.path.join(args.out, NAMES[k], c), exist_ok=True)

    loader = torch.utils.data.DataLoader(VideoChunks(items), batch_size=1, collate_fn=collate,
                                         num_workers=args.workers, prefetch_factor=2)
    state, done, t0 = {}, 0, time.time()

    def flush(st, final=False):
        for cond in st["conds"]:
            q = st["queue"][cond]
            while q and (final or len(q) >= args.batch):
                batch, q[:] = q[:args.batch], q[args.batch:]
                mid = torch.stack([b[0] for b in batch])
                last = torch.stack([b[1] for b in batch])
                f_mid, _ = model(mid)
                f_last, early = model(last, early=True)
                st["feat"]["mid"][cond].append(f_mid.half().cpu())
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
                        st["queue"][cond].append((s[MID], s[-1]))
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
