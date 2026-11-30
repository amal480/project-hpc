"""Feature extraction for THUMOS'14, exactly as SPEC.md (sections 2-7) describes.

One work unit = (split, video, condition). A DataLoader worker
  1. (h265_abr only) re-encodes the original video with ffmpeg/libx265 (Yi et al.),
  2. decodes the video at exactly 24 fps with ffmpeg (-vf fps=24),
  3. keeps the centre (index 3) and last (index 5) frame of each complete 6-frame step,
  4. resizes them (short side 256) and centre-crops 224, as Yi et al. (transforms.Resize/CenterCrop),
  5. applies the per-frame corruption with a fixed per-frame seed,
and sends chunks of steps to the main process, which runs the frozen TSN ResNet-50 on the GPU and saves
  feat_last/<cond>/<video>.npy    [T, 2048] float16
  feat_centre/<cond>/<video>.npy  [T, 2048] float16
  stats_last/<cond>/<video>.npy   [T, 1536] float16  (layer1 mean, layer1 std, layer2 mean, layer2 std)

Resumable: units whose three files exist are skipped; files are written atomically.
Deterministic: fixed seeds, fixed chunking, cuDNN/cuBLAS deterministic mode.

Usage (inside the 25.04 container, from ~/tta):
  .venv/bin/python experiments/features/extract.py --out data/features
  .venv/bin/python experiments/features/extract.py --out experiments/features/out/smoketest --videos video_test_0000004,video_test_0000006
"""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")      # deterministic cuBLAS; before CUDA init

import argparse
import datetime
import glob
import hashlib
import json
import random
import re
import subprocess
import sys
import time

import numpy as np
import torch
import torchvision
import torchvision.transforms as transforms
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import corruptions as C                                           # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
TTA = HERE
while not os.path.exists(os.path.join(TTA, "SPEC.md")):
    TTA = os.path.dirname(TTA)
DATA = os.path.join(TTA, "data")
FPS, PER_STEP, CENTRE, LAST = 24, 6, 3, 5                         # SPEC section 2
KINDS = ("feat_last", "feat_centre", "stats_last")
SPLITS = ("validation", "test")
MISSING = {"video_test_0001292"}                                  # SPEC section 1 (not in data/videos)


def ffmpeg_exe():
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


# ------------------------------------------------------------------ frames
PREPROCESS = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224)])   # Yi lines 316-325


def decode_24fps(path, ffmpeg):
    """Yield (frame_index, uint8 [H, W, 3] RGB) on the exact 24 fps grid (ffmpeg -vf fps=24)."""
    import av
    with av.open(path) as c:
        s = c.streams.video[0]
        w, h = s.codec_context.width, s.codec_context.height
    cmd = [ffmpeg, "-nostdin", "-loglevel", "error", "-threads", "1", "-i", path,
           "-vf", f"fps={FPS}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=w * h * 3 * 8)
    size, f, complete = w * h * 3, 0, False
    try:
        while True:
            buf = p.stdout.read(size)
            if len(buf) < size:
                complete = True
                break
            yield f, np.frombuffer(buf, np.uint8).reshape(h, w, 3)
            f += 1
    finally:
        if not complete:                       # caller stopped early: stop ffmpeg, not an error
            p.kill()
        p.stdout.close()
        err = p.stderr.read().decode(errors="replace")
        p.stderr.close()
        rc = p.wait()
    if complete and rc != 0:
        raise RuntimeError(f"ffmpeg decode failed for {path}: {err[-500:]}")


def container_bit_rate(path):
    """ffprobe's format.bit_rate (what Yi's h265_abr reads), via PyAV (same libavformat 7.0)."""
    import av
    with av.open(path) as c:
        return c.bit_rate


def unit_steps(video, cond, src, tmpdir, ffmpeg, chunk):
    """Yield dicts {centre, last: uint8 [n,224,224,3], first_step} for one (video, condition)."""
    name, level = C.parse_condition(cond)
    tmp = None
    if name == "h265_abr":
        os.makedirs(tmpdir, exist_ok=True)
        tmp = os.path.join(tmpdir, f"{video}_{cond}_{os.getpid()}.mp4")
        cmd, _ = C.h265_abr_cmd(ffmpeg, src, tmp, level, container_bit_rate(src))
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"x265 encode failed for {video} {cond}: {r.stderr[-500:]}")
        src = tmp
    try:
        centre, last, pending, step0 = [], [], None, 0
        for f, frame in decode_24fps(src, ffmpeg):
            pos = f % PER_STEP
            if pos not in (CENTRE, LAST):
                continue
            x = np.asarray(PREPROCESS(Image.fromarray(frame)))
            x = C.apply(x, video, cond, f)
            if pos == CENTRE:
                pending = x
            else:                                  # step complete: keep both frames
                centre.append(pending)
                last.append(x)
                if len(last) == chunk:
                    yield {"centre": np.stack(centre), "last": np.stack(last), "first_step": step0}
                    step0 += len(last)
                    centre, last = [], []
        if last:
            yield {"centre": np.stack(centre), "last": np.stack(last), "first_step": step0}
    finally:
        if tmp and os.path.exists(tmp):
            os.remove(tmp)


class Units(torch.utils.data.IterableDataset):
    def __init__(self, units, tmpdir, chunk):
        self.units, self.tmpdir, self.chunk = units, tmpdir, chunk

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        units = self.units if info is None else self.units[info.id::info.num_workers]
        ffmpeg = ffmpeg_exe()
        for u in units:
            key = f'{u["split"]}|{u["video"]}|{u["cond"]}'       # a string: the DataLoader keeps it as is
            t0, cpu = time.time(), 0.0
            try:
                gen = unit_steps(u["video"], u["cond"], u["path"], self.tmpdir, ffmpeg, self.chunk)
                while True:                        # CPU time of this worker + its ffmpeg/x265 children,
                    c0 = cpu_now()                 # excluding time spent waiting for the main process
                    ch = next(gen, None)
                    cpu += cpu_now() - c0
                    if ch is None:
                        break
                    yield {"key": key, **ch, "done": False}
                yield {"key": key, "done": True, "cpu_s": cpu, "wall_s": time.time() - t0}
            except Exception as e:                  # log, skip the unit; a re-run retries it
                yield {"key": key, "done": True, "error": f"{type(e).__name__}: {e}"}


def cpu_now():
    import resource
    s, c = resource.getrusage(resource.RUSAGE_SELF), resource.getrusage(resource.RUSAGE_CHILDREN)
    return s.ru_utime + s.ru_stime + c.ru_utime + c.ru_stime


def worker_init(_):
    import cv2
    cv2.setNumThreads(1)
    torch.set_num_threads(1)


# ------------------------------------------------------------------ backbone (SPEC section 3)
def load_tsn_resnet(path):
    """MMAction2 TSN ResNet-50 (K400) checkpoint -> torchvision resnet50 (as experiments/laptop_baseline/extract_resnet_k400.py)."""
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
    r.load_state_dict({rename(k): v for k, v in sd.items() if k.startswith("backbone.")}, strict=True)
    return r


class TSN:
    def __init__(self, path, dev, ckpt=None):
        net = load_tsn_resnet(path)
        if ckpt:                                       # train.md: a THUMOS source backbone (torchvision state dict)
            net.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True), strict=True)
        self.net = net.eval().to(dev)
        self.dev = dev
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)

    @torch.no_grad()
    def __call__(self, frames, stats=False):          # frames uint8 [B, 224, 224, 3]
        x = torch.as_tensor(frames).to(self.dev).permute(0, 3, 1, 2).float() / 255   # DataLoader gives tensors
        x = (x - self.mean) / self.std
        n = self.net
        with torch.autocast("cuda", dtype=torch.float16):
            x = n.maxpool(n.relu(n.bn1(n.conv1(x))))
            x1 = n.layer1(x)
            x2 = n.layer2(x1)
            feat = n.layer4(n.layer3(x2)).mean(dim=(2, 3)).float()
        if not stats:
            return feat, None
        x1, x2 = x1.float(), x2.float()
        st = torch.cat([x1.mean(dim=(2, 3)), x1.std(dim=(2, 3)), x2.mean(dim=(2, 3)), x2.std(dim=(2, 3))], 1)
        return feat, st


# ------------------------------------------------------------------ bookkeeping
def out_path(out, kind, cond, video):
    return os.path.join(out, kind, cond, video + ".npy")


def save_atomic(path, arr):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "wb") as fh:
        np.save(fh, arr)
    os.replace(tmp, path)


def sha256(path, block=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(block), b""):
            h.update(b)
    return h.hexdigest()


def build_meta(args):
    import PIL, scipy, skimage, cv2, av, imageio_ffmpeg
    ff = subprocess.run([ffmpeg_exe(), "-version"], capture_output=True, text=True).stdout.splitlines()[0]
    img = open(os.path.join(TTA, "env", "image.txt")).read() if os.path.exists(os.path.join(TTA, "env", "image.txt")) else None
    return {
        "spec_file": "SPEC.md", "spec_sha256": sha256(os.path.join(TTA, "SPEC.md")),
        "docker_image": img,
        "packages": {"python": sys.version.split()[0], "torch": torch.__version__, "torchvision": torchvision.__version__,
                     "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(), "numpy": np.__version__,
                     "scipy": scipy.__version__, "scikit-image": skimage.__version__, "pillow": PIL.__version__,
                     "opencv": cv2.__version__, "av": av.__version__, "imageio-ffmpeg": imageio_ffmpeg.__version__,
                     "ffmpeg": ff},
        "frame_grid": {"fps": FPS, "frames_per_step": PER_STEP, "centre_index": CENTRE, "last_index": LAST,
                       "decode": "ffmpeg -vf fps=24 -pix_fmt rgb24", "steps": "floor(frames / 6)"},
        "backbone": {"weights": "data/weights/tsn_r50_k400.pth", "weights_sha256": sha256(args.weights),
                     "preprocess": "PIL transforms.Resize(256) + CenterCrop(224) (before corruption), ImageNet mean/std",
                     "precision": "fp16 autocast, features stored float16",
                     "stats_last": "layer1 mean(256), layer1 std(256), layer2 mean(512), layer2 std(512); torch.std unbiased",
                     **({"backbone_ckpt": os.path.relpath(os.path.abspath(args.backbone_ckpt), TTA),
                         "backbone_ckpt_sha256": sha256(args.backbone_ckpt)} if args.backbone_ckpt else {})},
        **({"kinds": list(args.kinds)} if tuple(args.kinds) != KINDS else {}),
        "corruptions": {"params": C.PARAMS, "sources": C.SOURCES, "levels": list(C.LEVELS),
                        "test_types": C.TEST_TYPES, "validation_types": C.TUNE_TYPES,
                        "x265_params": C.X265_PARAMS,
                        "reference_src_sha256": {f: sha256(os.path.join(HERE, "reference_src", f))
                                                 for f in sorted(os.listdir(os.path.join(HERE, "reference_src")))}},
        "seeds": {"base": 'zlib.crc32(f"{video}|{corruption}|{severity}")',
                  "per_frame": "np.random.SeedSequence([base, frame_index_24fps]).generate_state(1)[0]",
                  "rng": "np.random.RandomState(seed); skimage random_noise(rng=seed)"},
        "conditions": {s: C.conditions(s) for s in SPLITS},
        "chunk_steps": args.chunk,
    }


def check_meta(out, meta, reextract=None):
    """Write meta.json, or refuse to mix outputs made under a different spec/code/environment.

    reextract: set of conditions this run re-extracts from scratch. A change of corruption parameters
    (and hence of SPEC.md) is accepted only if every condition of every changed corruption type is in it
    and none of its outputs exist yet; meta.json is then updated and the change appended to its history.
    """
    path = os.path.join(out, "meta.json")
    if os.path.exists(path):
        old = json.load(open(path))
        new = json.loads(json.dumps(meta))
        keys = ["spec_sha256", "packages", "frame_grid", "backbone", "corruptions", "seeds", "chunk_steps"]
        diff = [k for k in keys if old.get(k) != new.get(k)]
        if not diff:
            return
        if not reextract or not set(diff) <= {"spec_sha256", "corruptions"}:
            sys.exit(f"meta.json in {out} differs in {diff}: refusing to mix outputs. Use a new --out "
                     f"(or --reextract for a corruption-parameter change).")
        oc, nc = old["corruptions"], new["corruptions"]
        if {k for k in nc if oc.get(k) != nc.get(k)} - {"params", "sources"}:
            sys.exit(f"meta.json: corruption settings other than params/sources changed; use a new --out.")
        changed = sorted(t for t in nc["params"] if oc["params"].get(t) != nc["params"][t])
        need = {f"{t}_s{lv}" for t in changed for lv in C.LEVELS}
        if not need <= reextract:
            sys.exit(f"parameters changed for {changed}; --reextract must include {sorted(need)}")
        left = [p for c in need for k in KINDS for p in glob.glob(os.path.join(out, k, c, "*.npy"))]
        if left:
            sys.exit(f"{len(left)} old outputs of {sorted(need)} still exist (e.g. {left[0]}); move them first.")
        hist = old.get("history", []) + [{
            "date": datetime.datetime.now().isoformat(timespec="seconds"), "changed_types": changed,
            "old_params": {t: oc["params"].get(t) for t in changed},
            "new_params": {t: nc["params"][t] for t in changed},
            "old_spec_sha256": old["spec_sha256"], "reextracted_conditions": sorted(need)}]
        with open(path, "w") as fh:
            json.dump(dict(old, **{k: new[k] for k in diff}, history=hist), fh, indent=2)
        print(f"meta.json updated: {changed} re-extracted with new parameters", flush=True)
        return
    os.makedirs(out, exist_ok=True)
    meta = dict(meta, created=datetime.datetime.now().isoformat(timespec="seconds"))
    with open(path, "w") as fh:
        json.dump(meta, fh, indent=2)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(DATA, "features"))
    ap.add_argument("--weights", default=os.path.join(DATA, "weights", "tsn_r50_k400.pth"))
    ap.add_argument("--splits", default="validation,test")
    ap.add_argument("--videos", default="", help="comma-separated video ids (default: all)")
    ap.add_argument("--conditions", default="", help="comma-separated conditions (default: all of the split)")
    ap.add_argument("--reextract", default="", help="conditions re-extracted after a parameter change (see check_meta)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--chunk", type=int, default=128, help="steps per GPU batch (fixed: affects bit-exactness)")
    ap.add_argument("--backbone-ckpt", default="", help="torchvision resnet50 state dict replacing the K400 weights "
                    "(train.md source model); path and sha256 go into meta.json")
    ap.add_argument("--kinds", default=",".join(KINDS), help="outputs to save (default: all three)")
    args = ap.parse_args()
    args.kinds = tuple(k for k in KINDS if k in args.kinds.split(","))
    assert args.kinds, "nothing to save"

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)

    only_v = set(filter(None, args.videos.split(",")))
    only_c = set(filter(None, args.conditions.split(",")))
    units, skipped = [], 0
    for split in args.splits.split(","):
        vdir = os.path.join(DATA, "videos", split)
        vids = sorted(f[:-4] for f in os.listdir(vdir) if f.endswith(".mp4"))
        for v in vids:
            if v in MISSING or (only_v and v not in only_v):
                continue
            for cond in C.conditions(split):
                if only_c and cond not in only_c:
                    continue
                if all(os.path.exists(out_path(args.out, k, cond, v)) for k in args.kinds):
                    skipped += 1
                    continue
                units.append({"split": split, "video": v, "cond": cond, "path": os.path.join(vdir, v + ".mp4")})
    random.Random(0).shuffle(units)                 # balances expensive conditions across workers

    meta = build_meta(args)
    check_meta(args.out, meta, set(filter(None, args.reextract.split(","))))
    timings = open(os.path.join(args.out, "timings.jsonl"), "a")
    print(f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S}  {len(units)} units to do, {skipped} already done; "
          f"out={args.out} workers={args.workers} chunk={args.chunk} gpu={torch.cuda.get_device_name(0)}", flush=True)
    if not units:
        print("nothing to do", flush=True)
        return

    model = TSN(args.weights, torch.device("cuda"), args.backbone_ckpt or None)
    loader = torch.utils.data.DataLoader(Units(units, os.path.join(args.out, "_tmp"), args.chunk),
                                         batch_size=None, num_workers=args.workers, worker_init_fn=worker_init,
                                         prefetch_factor=2 if args.workers else None,
                                         in_order=False)   # take whichever worker is ready (chunks carry their unit key)
    acc, done, errors, steps_done, gpu_s, t0 = {}, 0, 0, 0, 0.0, time.time()
    for item in loader:
        key = item["key"]
        if not item["done"]:
            a = acc.setdefault(key, {k: [] for k in KINDS} | {"next": 0, "gpu": 0.0})   # unused kinds stay empty
            assert item["first_step"] == a["next"], (key, item["first_step"], a["next"])
            tg = time.time()
            f_last, st = model(item["last"], stats=True)
            a["feat_last"].append(f_last.half().cpu().numpy())
            if "feat_centre" in args.kinds:
                f_centre, _ = model(item["centre"])
                a["feat_centre"].append(f_centre.half().cpu().numpy())
            a["stats_last"].append(st.half().cpu().numpy())
            gpu_s += time.time() - tg
            a["gpu"] += time.time() - tg
            a["next"] += len(item["last"])
            continue
        split, video, cond = key.split("|")
        a = acc.pop(key, None)
        done += 1
        if "error" in item:
            errors += 1
            print(f"ERROR {split} {video} {cond}: {item['error']}", flush=True)
            continue
        T = a["next"] if a else 0
        for k in args.kinds:
            dim = 1536 if k == "stats_last" else 2048
            arr = np.concatenate(a[k]) if a and a[k] else np.zeros((0, dim), np.float16)
            save_atomic(out_path(args.out, k, cond, video), arr)
        steps_done += T
        timings.write(json.dumps({"split": split, "video": video, "cond": cond, "T": T,
                                  "cpu_s": round(item["cpu_s"], 3), "wall_s": round(item["wall_s"], 3),
                                  "gpu_s": round(a["gpu"] if a else 0.0, 3)})
                       + "\n")
        timings.flush()
        el = time.time() - t0
        eta = el / done * (len(units) - done)
        print(f"[{done}/{len(units)}] {split} {video} {cond} T={T} cpu={item['cpu_s']:.1f}s | "
              f"elapsed {el / 60:.1f} min, ETA {eta / 3600:.2f} h, {steps_done / el:.0f} steps/s, "
              f"GPU busy {100 * gpu_s / el:.0f}%", flush=True)
    print(f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S}  finished: {done - errors} units saved, {errors} errors, "
          f"{(time.time() - t0) / 3600:.2f} h", flush=True)
    if errors:
        sys.exit(1)


if __name__ == "__main__":
    main()
