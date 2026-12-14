"""Frame preparation for the development corruptions: the same path as ours_tta2/frames.py (used by every earlier
run), i.e. extract.decode_24fps -> extract.PREPROCESS -> per-frame corruption with the frame's 24 fps index, last
frame of each 6-frame step, on the fly in at most 8 worker processes, written to out/frames/<cond>/<video>.npy and
deleted as soon as the video is done (at most max_gb waiting on disk). Clean frames use ours_tta2's frames.make
unchanged; only the corruption call differs (devcorr.apply instead of corruptions.apply).
"""
import os
import time

import numpy as np

import frames as Fr
from c2 import DATA, n_steps, split_dir

import devcorr


def last_frames(video, cond):
    import extract as E
    from PIL import Image
    ff = E.ffmpeg_exe()
    src = os.path.join(DATA, "videos", split_dir(video), video + ".mp4")
    for f, frame in E.decode_24fps(src, ff):
        if f % E.PER_STEP == E.LAST:
            yield devcorr.apply(np.asarray(E.PREPROCESS(Image.fromarray(frame))), video, cond, f)


def make(job):
    """job = (cond, video) -> seconds used (0 if the file exists). Clean: ours_tta2's frames.make."""
    cond, video = job
    if not devcorr.is_dev(cond):
        return Fr.make(job)
    p = Fr.path(cond, video)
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


class Prep(Fr.Prep):
    """ours_tta2's Prep with this module's make (same queue, worker limit and disk limit)."""

    def _fill(self):
        used = sum(self._size(j) for j in self.fut)
        while self.queue and (not self.fut or used + self._size(self.queue[0]) <= self.max_b):
            j = self.queue.pop(0)
            self.fut[j] = self.ex.submit(make, j)
            used += self._size(j)

    def get(self, conds, video):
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
                Fr.require(False, str(e))
            if s:
                self.unit_s.append((c, video, s))
            out[c] = Fr.load(c, video)
        return out
