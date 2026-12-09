"""(Copied from experiments/ours_tta/frames.py; only the import changed.)
Preprocessed uint8 224x224 frames (last frame of each step), exactly as the source-model extraction makes them.

Same functions as experiments/features/extract.py (decode_24fps, PREPROCESS, corruptions.apply with its per-frame
seeds, the H.265 command on the original file); only the centre frame (index 3), which is not used here, is
skipped. Stage 0 checks that the result is bit-identical to extract.unit_steps(...)["last"].
Files: out/frames/<cond>/<video>.npy, uint8 [T, 224, 224, 3]; written atomically, deleted when used.
"""
import concurrent.futures as cf
import multiprocessing as mp
import os
import shutil
import subprocess
import time

import numpy as np

from c2 import DATA, OUT, n_steps, require, split_dir

ROOT = os.environ.get("O2_FRAMES") or os.path.join(OUT, "frames")     # one folder per worker (relaunch of 2026-12-04)


def path(cond, video):
    return os.path.join(ROOT, cond, video + ".npy")


def last_frames(video, cond):
    import extract as E
    from PIL import Image
    ff = E.ffmpeg_exe()
    src, tmp = os.path.join(DATA, "videos", split_dir(video), video + ".mp4"), None
    name, level = E.C.parse_condition(cond)
    if name == "h265_abr":
        d = os.path.join(ROOT, "_tmp")
        os.makedirs(d, exist_ok=True)
        tmp = os.path.join(d, f"{video}_{cond}_{os.getpid()}.mp4")
        cmd, _ = E.C.h265_abr_cmd(ff, src, tmp, level, E.container_bit_rate(src))
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"x265 encode failed for {video} {cond}: {r.stderr[-500:]}")
        src = tmp
    try:
        for f, frame in E.decode_24fps(src, ff):
            if f % E.PER_STEP == E.LAST:
                yield E.C.apply(np.asarray(E.PREPROCESS(Image.fromarray(frame))), video, cond, f)
    finally:
        if tmp and os.path.exists(tmp):
            os.remove(tmp)


def _init():
    import cv2
    import torch
    cv2.setNumThreads(1)
    torch.set_num_threads(1)


def make(job):
    """job = (cond, video) -> seconds used (0 if the file exists)."""
    cond, video = job
    p = path(cond, video)
    if os.path.exists(p):
        return 0.0
    t0 = time.time()
    x = np.stack(list(last_frames(video, cond)))
    if len(x) != n_steps(video):
        raise ValueError(f"step count mismatch {video} {cond}: frames {len(x)}, lengths.json {n_steps(video)}")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = f"{p}.{os.getpid()}.tmp"
    with open(tmp, "wb") as fh:
        np.save(fh, x)
    os.replace(tmp, p)
    return time.time() - t0


def load(cond, video):
    return np.load(path(cond, video), mmap_mode="r")


class Prep:
    """Background preparation with at most 8 worker processes and a limit on bytes waiting on disk."""

    def __init__(self, workers=8, max_gb=60):
        self.ex = cf.ProcessPoolExecutor(min(workers, 8), mp_context=mp.get_context("spawn"), initializer=_init)
        self.max_b, self.fut, self.queue = max_gb * 1e9, {}, []
        self.unit_s = []

    def plan(self, jobs):
        """jobs: (cond, video) in the order they will be needed."""
        self.queue = [j for j in jobs if j not in self.fut]
        self._fill()

    @staticmethod
    def _size(job):
        return n_steps(job[1]) * 224 * 224 * 3

    def _fill(self):
        used = sum(self._size(j) for j in self.fut)
        while self.queue and (not self.fut or used + self._size(self.queue[0]) <= self.max_b):
            j = self.queue.pop(0)
            self.fut[j] = self.ex.submit(make, j)
            used += self._size(j)

    def get(self, conds, video):
        """Wait until every (cond, video) is ready; returns {cond: memmap}."""
        out = {}
        for c in conds:
            j = (c, video)
            if j not in self.fut:
                if j in self.queue:
                    self.queue.remove(j)
                self.fut[j] = self.ex.submit(make, j)
            try:
                s = self.fut[j].result()
            except ValueError as e:
                require(False, str(e))
            if s:
                self.unit_s.append(s)
            out[c] = load(c, video)
        return out

    def done(self, conds, video, delete=True):
        for c in conds:
            self.fut.pop((c, video), None)
            if delete and os.path.exists(path(c, video)):
                os.remove(path(c, video))
        self._fill()

    def close(self):
        self.ex.shutdown(wait=False, cancel_futures=True)


def clear():
    """Remove this job's temporary frames only."""
    if os.path.isdir(ROOT):
        shutil.rmtree(ROOT)
