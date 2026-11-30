"""train.md Step 1: JPEG frame cache of the 200 validation videos, plus its checks.

One file per video, data/frames_last/validation/<video>.npz, holding
  jpeg     uint8 [total bytes]   the T JPEG files concatenated
  offsets  int64 [T + 1]         frame t = jpeg[offsets[t]:offsets[t+1]]
  hw       int64 [2]             native height, width
Frame t is the 24 fps frame 6t + 5 (frame index 5 of step t, the feat_last frame), decoded exactly as
experiments/features/extract.py does (ffmpeg -vf fps=24, rgb24), stored at native resolution, JPEG quality 95
(PIL, default 4:2:0 chroma subsampling). No resize or crop.

  .venv/bin/python experiments/source_model/frames.py build --videos v1,v2,...   # or --all
  .venv/bin/python experiments/source_model/frames.py check --videos v1,v2       # cosine vs data/features
"""
import argparse
import io
import json
import os
import sys
import time

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
TTA = HERE
while not os.path.exists(os.path.join(TTA, "SPEC.md")):
    TTA = os.path.dirname(TTA)
sys.path.insert(0, os.path.join(TTA, "experiments", "features"))
CACHE = os.path.join(TTA, "data", "frames_last", "validation")
VIDEOS = os.path.join(TTA, "data", "videos", "validation")
QUALITY = 95
PER_STEP, LAST = 6, 5


def cache_path(video):
    return os.path.join(CACHE, video + ".npz")


def read_cache(video):
    z = np.load(cache_path(video))
    return z["jpeg"], z["offsets"], tuple(z["hw"])


def decode_jpeg(buf, offsets, t):
    return np.asarray(Image.open(io.BytesIO(buf[offsets[t]:offsets[t + 1]].tobytes())).convert("RGB"))


def build_one(video):
    """Decode, keep frame index 5 of every complete step, JPEG-encode; atomic write. Returns timings."""
    import extract as E
    out = cache_path(video)
    if os.path.exists(out):
        return {"video": video, "skipped": True}
    t_dec = t_enc = 0.0
    bufs, hw = [], None
    t0 = time.perf_counter()
    for f, frame in E.decode_24fps(os.path.join(VIDEOS, video + ".mp4"), E.ffmpeg_exe()):
        if f % PER_STEP != LAST:
            continue
        t1 = time.perf_counter()
        t_dec += t1 - t0
        hw = frame.shape[:2]
        b = io.BytesIO()
        Image.fromarray(frame).save(b, "JPEG", quality=QUALITY)
        bufs.append(np.frombuffer(b.getvalue(), np.uint8))
        t0 = time.perf_counter()
        t_enc += t0 - t1
    t_dec += time.perf_counter() - t0                     # tail of the decode (frames after the last step)
    offsets = np.zeros(len(bufs) + 1, np.int64)
    offsets[1:] = np.cumsum([len(b) for b in bufs])
    os.makedirs(CACHE, exist_ok=True)
    tmp = out[:-4] + ".tmp.npz"
    np.savez(tmp, jpeg=np.concatenate(bufs) if bufs else np.zeros(0, np.uint8), offsets=offsets,
             hw=np.array(hw if hw else (0, 0), np.int64))
    os.replace(tmp, out)
    return {"video": video, "T": len(bufs), "hw": list(hw) if hw else None, "bytes": int(os.path.getsize(out)),
            "decode_s": t_dec, "encode_s": t_enc}


def _worker_init():
    import cv2
    cv2.setNumThreads(1)


def build(videos, workers, log):
    from multiprocessing import Pool
    t0 = time.time()
    rows = []
    with Pool(workers, initializer=_worker_init) as pool:
        for r in pool.imap_unordered(build_one, videos):
            rows.append(r)
            if not r.get("skipped"):
                print(f"[{len(rows)}/{len(videos)}] {r['video']} T={r['T']} {r['hw']} {r['bytes'] / 1e6:.1f} MB "
                      f"decode {r['decode_s']:.1f}s encode {r['encode_s']:.1f}s", flush=True)
            with open(log, "a") as fh:
                fh.write(json.dumps(r) + "\n")
    return rows, time.time() - t0


def check(videos, weights):
    """Frozen K400 backbone on cached frames (centre crop, as extraction) vs the stored clean features."""
    import torch
    import extract as E
    model = E.TSN(weights, torch.device("cuda"))
    res = {}
    for v in videos:
        buf, off, _ = read_cache(v)
        T = len(off) - 1
        fl, st = [], []
        for s in range(0, T, 128):
            x = np.stack([np.asarray(E.PREPROCESS(Image.fromarray(decode_jpeg(buf, off, t))))
                          for t in range(s, min(T, s + 128))])
            a, b = model(x, stats=True)
            fl.append(a.cpu().numpy()); st.append(b.cpu().numpy())
        fl, st = np.concatenate(fl), np.concatenate(st)
        ref_f = np.load(os.path.join(TTA, "data", "features", "feat_last", "clean", v + ".npy")).astype(np.float32)
        ref_s = np.load(os.path.join(TTA, "data", "features", "stats_last", "clean", v + ".npy")).astype(np.float32)
        assert len(ref_f) == T, (v, len(ref_f), T)

        def cos(a, b):
            return (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12)
        cf, cs = cos(fl, ref_f), cos(st, ref_s)
        res[v] = {"T": T, "feat_last_cos_mean": float(cf.mean()), "feat_last_cos_min": float(cf.min()),
                  "stats_last_cos_mean": float(cs.mean()), "stats_last_cos_min": float(cs.min())}
        print(f"{v}: T={T} feat_last cos mean {cf.mean():.5f} (min {cf.min():.5f}), "
              f"stats_last cos mean {cs.mean():.5f} (min {cs.min():.5f})", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "check"])
    ap.add_argument("--videos", default="")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--weights", default=os.path.join(TTA, "data", "weights", "tsn_r50_k400.pth"))
    ap.add_argument("--report", default="", help="JSON to write the result to")
    a = ap.parse_args()
    vids = sorted(f[:-4] for f in os.listdir(VIDEOS) if f.endswith(".mp4")) if a.all else a.videos.split(",")
    os.makedirs(os.path.join(HERE, "logs"), exist_ok=True)
    if a.cmd == "build":
        rows, wall = build(vids, a.workers, os.path.join(HERE, "logs", "frames_build.jsonl"))
        out = {"videos": len(vids), "wall_s": wall, "workers": a.workers, "rows": rows}
    else:
        out = check(vids, a.weights)
    if a.report:
        json.dump(out, open(a.report, "w"), indent=1)


if __name__ == "__main__":
    main()
