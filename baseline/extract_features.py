"""Extract causal per-step features from THUMOS'14 with two frozen backbones.

One step = 0.25 s (4 decisions per second). For step k, only frames up to the
end of that step are used:
  * ResNet-50 (ImageNet): the latest frame.
  * X3D-S (Kinetics-400): 13 frames spaced 0.2 s apart, ending at the latest frame.

Validation videos are processed clean only (they train the head). Test videos
are processed clean plus five corruptions applied to every frame:
  noise, motion_blur, defocus_blur, low_light, jpeg.

Output: <out>/<model>/<condition>/<video>.npy, float16 array [steps, 2048].
Finished files are skipped, so the script can be stopped and re-run.

Usage: python extract_features.py --data D:/TTA --out D:/TTA/features
"""
import argparse
import os
from paths import ROOT
import time
from collections import deque

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import torchvision

STEP = 0.25          # seconds per decision step
KEEP = 0.05          # keep one decoded frame every 0.05 s (20 fps grid)
PER_STEP = int(round(STEP / KEEP))       # 5 kept frames per step
X3D_FRAMES, X3D_GAP = 13, 4              # 13 frames, every 4th kept frame (0.2 s)
HISTORY = (X3D_FRAMES - 1) * X3D_GAP + 1  # kept frames needed per X3D clip
CHUNK = 40           # kept frames sent from a decode worker at a time (2 s)
CONDITIONS = ["clean", "noise", "motion_blur", "defocus_blur", "low_light", "jpeg"]

# Corruption strengths (one medium severity; frames are 320x180 RGB in [0, 1]).
NOISE_STD = 0.18      # ImageNet-C Gaussian noise, severity 3
MOTION_LEN = 11       # horizontal motion-blur kernel length (pixels)
DEFOCUS_RADIUS = 4    # disk blur radius (pixels)
LOW_LIGHT = (0.3, 1.5)  # x -> 0.3 * x ** 1.5
JPEG_QUALITY = 15     # ImageNet-C JPEG compression, severity 3


# ------------------------------------------------------------------ decoding
class VideoChunks(torch.utils.data.IterableDataset):
    """Yields (video, frames[N,H,W,3] uint8 RGB, jpeg frames or None, is_last)."""

    def __init__(self, items, keep=None):
        self.items = items  # list of (video_id, path, corrupt: bool)
        self.keep = KEEP if keep is None else keep   # seconds between kept frames

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        items = self.items if info is None else self.items[info.id::info.num_workers]
        for vid, path, corrupt in items:
            cap = cv2.VideoCapture(path)
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            frames, jpegs, i, next_t = [], [], 0, 0.0
            while True:
                ok = cap.grab()
                if not ok:
                    break
                t = i / fps
                i += 1
                if t + 1e-6 < next_t:
                    continue
                next_t += self.keep
                ok, bgr = cap.retrieve()
                if not ok:
                    break
                frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                if corrupt:
                    _, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
                    jpegs.append(cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB))
                if len(frames) == CHUNK:
                    yield vid, np.stack(frames), (np.stack(jpegs) if corrupt else None), False
                    frames, jpegs = [], []
            cap.release()
            yield vid, (np.stack(frames) if frames else None), \
                (np.stack(jpegs) if corrupt and jpegs else None), True


def collate(batch):
    return batch[0]


# ---------------------------------------------------------------- corruption
def disk_kernel(r, device):
    y, x = torch.meshgrid(torch.arange(-r, r + 1), torch.arange(-r, r + 1), indexing="ij")
    k = ((x ** 2 + y ** 2) <= r ** 2).float()
    return (k / k.sum()).to(device)


def blur(x, kernel):
    """Depthwise blur of x [N,3,H,W] with a 2-D kernel, reflect padding."""
    kh, kw = kernel.shape
    w = kernel.expand(3, 1, kh, kw)
    x = F.pad(x, (kw // 2, kw // 2, kh // 2, kh // 2), mode="reflect")
    return F.conv2d(x, w, groups=3)


def corrupt_all(x, jpeg, kernels):
    """x, jpeg: [N,3,H,W] float in [0,1] on GPU. Returns dict condition -> tensor."""
    return {
        "clean": x,
        "noise": (x + NOISE_STD * torch.randn_like(x)).clamp(0, 1),
        "motion_blur": blur(x, kernels["motion"]).clamp(0, 1),
        "defocus_blur": blur(x, kernels["defocus"]).clamp(0, 1),
        "low_light": (LOW_LIGHT[0] * x.clamp(min=0) ** LOW_LIGHT[1]).clamp(0, 1),
        "jpeg": jpeg,
    }


# ------------------------------------------------------------------- models
class Backbones:
    def __init__(self, device):
        self.device = device
        r = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2)
        r.fc = torch.nn.Identity()
        self.resnet = r.eval().to(device)
        x3d = torch.hub.load("facebookresearch/pytorchvideo", "x3d_s", pretrained=True,
                             trust_repo=True)
        self.x3d = x3d.eval().to(device)
        self.r_mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        self.r_std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
        self.x_mean = torch.tensor([0.45] * 3, device=device).view(1, 3, 1, 1, 1)
        self.x_std = torch.tensor([0.225] * 3, device=device).view(1, 3, 1, 1, 1)

    @staticmethod
    def resize_crop(x, size):
        """x [N,3,H,W] -> short side resized to `size`, centre crop size x size."""
        h, w = x.shape[-2:]
        s = size / min(h, w)
        x = F.interpolate(x, size=(round(h * s), round(w * s)), mode="bilinear",
                          align_corners=False, antialias=True)
        h, w = x.shape[-2:]
        top, left = (h - size) // 2, (w - size) // 2
        return x[..., top:top + size, left:left + size]

    @torch.no_grad()
    def resnet_feat(self, frames):                 # frames [B,3,H,W]
        x = (self.resize_crop(frames.float(), 224) - self.r_mean) / self.r_std
        with torch.autocast("cuda", dtype=torch.float16):
            return self.resnet(x).float()

    @torch.no_grad()
    def x3d_feat(self, clips):                     # clips [B,T,3,H,W]
        b, t = clips.shape[:2]
        x = self.resize_crop(clips.flatten(0, 1).float(), 182)
        x = x.view(b, t, 3, 182, 182).permute(0, 2, 1, 3, 4)
        x = (x - self.x_mean) / self.x_std
        with torch.autocast("cuda", dtype=torch.float16):
            for blk in self.x3d.blocks[:-1]:
                x = blk(x)
            x = self.x3d.blocks[-1].pool(x)        # [B,2048,t,h,w]
        return x.float().mean(dim=(2, 3, 4))


# --------------------------------------------------------------- main loop
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=ROOT)
    ap.add_argument("--out", default=os.path.join(ROOT, "features"))
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0, help="debug: videos per split")
    args = ap.parse_args()

    dev = torch.device("cuda")
    torch.manual_seed(0)
    models = Backbones(dev)
    kernels = {"motion": torch.full((1, MOTION_LEN), 1.0 / MOTION_LEN, device=dev),
               "defocus": disk_kernel(DEFOCUS_RADIUS, dev)}

    def out_path(model, cond, vid):
        return os.path.join(args.out, model, cond, vid + ".npy")

    items = []
    for split, corrupt in (("validation", False), ("test", True)):
        vids = sorted(f[:-4] for f in os.listdir(os.path.join(args.data, "videos", split))
                      if f.endswith(".mp4"))
        if args.limit:
            vids = vids[:args.limit]
        conds = CONDITIONS if corrupt else ["clean"]
        for v in vids:
            if all(os.path.exists(out_path(m, c, v)) for m in ("resnet50", "x3d_s") for c in conds):
                continue
            items.append((v, os.path.join(args.data, "videos", split, v + ".mp4"), corrupt))
    print(f"{len(items)} videos to process", flush=True)
    for m in ("resnet50", "x3d_s"):
        for c in CONDITIONS:
            os.makedirs(os.path.join(args.out, m, c), exist_ok=True)

    loader = torch.utils.data.DataLoader(VideoChunks(items), batch_size=1, collate_fn=collate,
                                         num_workers=args.workers, prefetch_factor=2)
    state, done, t0 = {}, 0, time.time()

    def flush(st, final=False):
        """Run backbones on queued steps of one video."""
        for cond in st["conds"]:
            q = st["queue"][cond]
            while q and (final or len(q) >= args.batch):
                batch, q[:] = q[:args.batch], q[args.batch:]
                last = torch.stack([b[-1] for b in batch])
                clips = torch.stack([torch.stack(b) for b in batch])
                st["feat"]["resnet50"][cond].append(models.resnet_feat(last).half().cpu())
                st["feat"]["x3d_s"][cond].append(models.x3d_feat(clips).half().cpu())

    for vid, frames, jpegs, is_last in loader:
        if vid not in state:
            state[vid] ={"conds": None, "hist": {}, "count": 0, "queue": {}, "feat": None}
        st = state[vid]
        if frames is not None:
            if st["conds"] is None:
                st["conds"] = CONDITIONS if jpegs is not None else ["clean"]
                st["hist"] = {c: deque(maxlen=HISTORY) for c in st["conds"]}
                st["queue"] = {c: [] for c in st["conds"]}
                st["feat"] = {m: {c: [] for c in st["conds"]} for m in ("resnet50", "x3d_s")}
            x = torch.from_numpy(frames).to(dev).permute(0, 3, 1, 2).float() / 255
            if jpegs is not None:
                jp = torch.from_numpy(jpegs).to(dev).permute(0, 3, 1, 2).float() / 255
                versions = corrupt_all(x, jp, kernels)
            else:
                versions = {"clean": x}
            for n in range(x.shape[0]):
                st["count"] += 1
                for cond in st["conds"]:
                    st["hist"][cond].append(versions[cond][n].half())
                if st["count"] % PER_STEP == 0:     # end of a 0.25 s step
                    for cond in st["conds"]:
                        h = list(st["hist"][cond])
                        idx = [max(0, len(h) - 1 - X3D_GAP * j) for j in range(X3D_FRAMES)][::-1]
                        st["queue"][cond].append([h[i] for i in idx])
            flush(st)
        if is_last:
            if st["conds"] is not None:
                flush(st, final=True)
                for m in ("resnet50", "x3d_s"):
                    for cond in st["conds"]:
                        arr = torch.cat(st["feat"][m][cond]).numpy() if st["feat"][m][cond] \
                            else np.zeros((0, 2048), np.float16)
                        np.save(out_path(m, cond, vid), arr)
            del state[vid]
            done += 1
            el = time.time() - t0
            print(f"[{done}/{len(items)}] {vid} done  {el / 60:.1f} min elapsed, "
                  f"~{el / done * (len(items) - done) / 60:.0f} min left", flush=True)
    print("all done", flush=True)


if __name__ == "__main__":
    main()
