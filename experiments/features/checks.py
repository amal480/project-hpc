"""Checks of SPEC.md section 8, plus example frames and run estimates.

  steps        check 1: T per video vs experiments/laptop_baseline/lengths.json and the old features; T equal across conditions/kinds
  cosine       check 2: cosine similarity of new vs old clean feat_last
  determinism  check 5: two outputs of the same units must be bit-identical
  examples     one example frame per corruption and level (PNG + grid)
  estimate     time and disk for the full run, from timings.jsonl of a (smoke) run

Usage (inside the container, from ~/tta):
  .venv/bin/python experiments/features/checks.py steps --feat experiments/features/out/smoketest --videos video_test_0000004,video_test_0000006
"""
import argparse
import glob
import hashlib
import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import corruptions as C                                           # noqa: E402

TTA = os.path.dirname(os.path.abspath(__file__))
while not os.path.exists(os.path.join(TTA, "SPEC.md")):
    TTA = os.path.dirname(TTA)
OLD = os.path.join(TTA, "data", "features_old", "resnet50_k400_24fps_last", "clean")   # deleted 2026-11-30
LENGTHS = os.path.join(TTA, "experiments", "laptop_baseline", "lengths.json")
KINDS = ("feat_last", "feat_centre", "stats_last")
SPEC_STEPS = {"validation": 167028, "test": 183629}               # SPEC section 6


def split_of(video):
    return "test" if "_test_" in video else "validation"


def load(feat, kind, cond, video):
    return np.load(os.path.join(feat, kind, cond, video + ".npy"))


def check_steps(a):
    lengths = json.load(open(LENGTHS))
    ok = True
    print("CHECK 1 - step counts")
    print(f"{'video':22s} {'T new':>7s} {'lengths.json':>12s} {'old feat':>9s}  conditions/kinds consistent")
    for v in a.videos:
        T = load(a.feat, "feat_last", "clean", v).shape[0]
        ref = lengths.get(v)
        old_p = os.path.join(OLD, v + ".npy")
        old_T = np.load(old_p, mmap_mode="r").shape[0] if os.path.exists(old_p) else None
        bad = []
        for cond in C.conditions(split_of(v)):
            for k in KINDS:
                p = os.path.join(a.feat, k, cond, v + ".npy")
                if not os.path.exists(p):
                    bad.append(f"{k}/{cond} missing")
                    continue
                x = np.load(p, mmap_mode="r")
                dim = 1536 if k == "stats_last" else 2048
                if x.shape != (T, dim) or x.dtype != np.float16:
                    bad.append(f"{k}/{cond} {x.shape} {x.dtype}")
                elif not np.isfinite(x).all():
                    bad.append(f"{k}/{cond} non-finite")
        match = T == ref
        ok &= match and not bad
        print(f"{v:22s} {T:7d} {str(ref):>12s} {str(old_T):>9s}  "
              f"{'yes' if not bad else 'NO: ' + '; '.join(bad[:5])}{'' if match else '   <-- T MISMATCH'}")
    print("PASS" if ok else "FAIL")


def check_cosine(a):
    print("CHECK 2 - cosine similarity, new vs old clean feat_last")
    print(f"{'video':22s} {'T new/old':>10s} {'mean':>7s} {'median':>7s} {'min':>7s} {'>0.99':>6s}")
    means = []
    for v in a.videos:
        new = load(a.feat, "feat_last", "clean", v).astype(np.float32)
        old = np.load(os.path.join(OLD, v + ".npy")).astype(np.float32)
        T = min(len(new), len(old))
        n, o = new[:T], old[:T]
        cos = (n * o).sum(1) / (np.linalg.norm(n, axis=1) * np.linalg.norm(o, axis=1) + 1e-12)
        means.append(cos.mean())
        print(f"{v:22s} {len(new):4d}/{len(old):<5d} {cos.mean():7.4f} {np.median(cos):7.4f} {cos.min():7.4f} "
              f"{(cos > 0.99).mean():6.1%}")
        if a.shifts:                                   # is the old grid offset by a few frames?
            best = []
            for s in range(-3, 4):
                lo, hi = max(0, s), min(len(new), len(old) + s)
                if hi - lo < 10:
                    continue
                nn, oo = new[lo:hi], old[lo - s:hi - s]
                c = ((nn * oo).sum(1) / (np.linalg.norm(nn, axis=1) * np.linalg.norm(oo, axis=1))).mean()
                best.append((c, s))
            print("    best step offset (cos, shift):", ", ".join(f"{c:.4f}@{s:+d}" for c, s in sorted(best)[::-1][:3]))
    print(f"mean over videos: {np.mean(means):.4f}")


def file_sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def check_determinism(a):
    print(f"CHECK 5 - determinism: {a.feat} vs {a.feat2}")
    ok = True
    for v in a.videos:
        for cond in a.conds.split(","):
            for k in KINDS:
                p1, p2 = (os.path.join(d, k, cond, v + ".npy") for d in (a.feat, a.feat2))
                same = file_sha(p1) == file_sha(p2)
                ok &= same
                x1, x2 = np.load(p1), np.load(p2)
                info = "" if same else f"  max abs diff {np.abs(x1.astype(np.float32) - x2.astype(np.float32)).max():.3g}"
                print(f"  {v} {cond:20s} {k:12s} {'bit-identical' if same else 'DIFFERENT'}{info}")
    print("PASS" if ok else "FAIL")


def examples(a):
    """Last frame of the middle step of one video, every corruption at levels 3 and 5."""
    from PIL import Image, ImageDraw
    import extract as E
    ff = E.ffmpeg_exe()
    v = a.videos[0]
    src = os.path.join(TTA, "data", "videos", split_of(v), v + ".mp4")
    frames = [f for f, _ in E.decode_24fps(src, ff)]
    T = len(frames) // E.PER_STEP
    target = (T // 2) * E.PER_STEP + E.LAST
    os.makedirs(a.out, exist_ok=True)
    tiles = []
    for cond in C.conditions("test"):
        name, level = C.parse_condition(cond)
        if name == "h265_abr":
            got = None
            for ch in E.unit_steps(v, cond, src, os.path.join(a.out, "_tmp"), ff, chunk=10 ** 9):
                got = ch["last"][T // 2]
            x = got
        else:
            frame = next(fr for f, fr in E.decode_24fps(src, ff) if f == target)
            x = C.apply(np.asarray(E.PREPROCESS(Image.fromarray(frame))), v, cond, target)
        Image.fromarray(x).save(os.path.join(a.out, f"{cond}.png"))
        tiles.append((cond, x))
    cols, pad = 5, 18
    rows = (len(tiles) + cols - 1) // cols
    grid = Image.new("RGB", (cols * 224, rows * (224 + pad)), "white")
    d = ImageDraw.Draw(grid)
    for i, (cond, x) in enumerate(tiles):
        r, c = divmod(i, cols)
        grid.paste(Image.fromarray(x), (c * 224, r * (224 + pad) + pad))
        d.text((c * 224 + 4, r * (224 + pad) + 3), cond, fill="black")
    grid.save(os.path.join(a.out, "grid.png"))
    print(f"saved {len(tiles)} frames of {v} (24 fps frame {target}, step {T // 2}) and grid.png to {a.out}")


def estimate(a):
    rows = [json.loads(l) for l in open(os.path.join(a.feat, "timings.jsonl"))]
    cpu, gpu, steps = defaultdict(float), defaultdict(float), defaultdict(int)
    for r in rows:
        name, _ = C.parse_condition(r["cond"])
        key = r["cond"]
        cpu[key] += r["cpu_s"]
        gpu[key] += r.get("gpu_s", 0.0)
        steps[key] += r["T"]
    print("Per-condition cost from the smoke run (seconds per 1000 steps, one worker / the GPU):")
    print(f"{'condition':22s} {'CPU':>8s} {'GPU':>8s}")
    for k in sorted(steps, key=lambda k: -cpu[k] / max(steps[k], 1)):
        print(f"{k:22s} {1000 * cpu[k] / steps[k]:8.1f} {1000 * gpu[k] / steps[k]:8.2f}")
    tot_cpu = tot_gpu = 0.0
    sc = 0
    for split, n in SPEC_STEPS.items():
        for cond in C.conditions(split):
            if cond not in steps:
                continue
            tot_cpu += n * cpu[cond] / steps[cond]
            tot_gpu += n * gpu[cond] / steps[cond]
            sc += n
    wall_cpu = tot_cpu / a.workers
    print(f"\nFull run: {sc:,} step-conditions (SPEC: 7,096,145)")
    print(f"  CPU work {tot_cpu / 3600:.1f} h -> {wall_cpu / 3600:.1f} h with {a.workers} workers")
    print(f"  GPU work {tot_gpu / 3600:.1f} h")
    print(f"  estimated wall time ~{max(wall_cpu, tot_gpu) / 3600:.1f} h "
          f"({'CPU' if wall_cpu > tot_gpu else 'GPU'}-bound)")
    per = 0
    for k in KINDS:
        fs = glob.glob(os.path.join(a.feat, k, "*", "*.npy"))
        b = sum(os.path.getsize(f) for f in fs)
        t = sum(np.load(f, mmap_mode="r").shape[0] for f in fs)
        per += b / t
        print(f"  {k:12s} {b / t:8.0f} B/step-condition -> {sc * b / t / 1e9:5.1f} GB")
    print(f"  total disk ~{sc * per / 1e9:.0f} GB (SPEC estimate: about 80 GB)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("check", choices=["steps", "cosine", "determinism", "examples", "estimate"])
    ap.add_argument("--feat", default=os.path.join(TTA, "data", "features"))
    ap.add_argument("--feat2", help="second output dir (determinism)")
    ap.add_argument("--videos", default="")
    ap.add_argument("--conds", default="", help="conditions (determinism)")
    ap.add_argument("--out", help="output dir (examples)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--shifts", action="store_true", help="cosine: also test step offsets -3..+3")
    a = ap.parse_args()
    a.videos = [v for v in a.videos.split(",") if v]
    {"steps": check_steps, "cosine": check_cosine, "determinism": check_determinism,
     "examples": examples, "estimate": estimate}[a.check](a)


if __name__ == "__main__":
    main()
