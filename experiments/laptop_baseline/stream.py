"""Streaming test harness: replays test video one 0.25 s step at a time.

At each step t the live head predicts from feature x_t, carrying its GRU memory.
After the prediction, the adapter sees only the past (x_0..x_t, g_0..g_t) and
may start an update. Updates are modelled as running in the background:
  * an update that takes w ms becomes live at step t + 1 if it fits in the time
    left in the step (slack = deadline - backbone time), otherwise later;
  * until then the old head keeps predicting (a "stale" step);
  * no new update can start while one is pending.
The adapter works on its own copy of the head and returns the new values of the
parameters it changed; the harness copies them into the live head when ready.

Streams built from the stored features:
  persistent : the whole video is corrupted
  switch     : clean for the first half, corrupted from the middle on
  clean      : no corruption

Self-check: python stream.py   (streaming with no adaptation must match the
whole-video forward pass used in train_eval.py)
"""
import argparse
import copy
import json
import os
import time

import numpy as np
import torch

from common import (CONDITIONS, DEV, EARLY, MAIN, RESULTS, labelled, load_feats, load_head,
                    map_score, predict_batch, setup)

DELTA_MS = 250.0


# ----------------------------------------------------------------- adapters
class NoAdapt:
    """Source head, never updated."""
    name = "none"

    def reset(self, head):
        pass

    def new_video(self):
        pass

    def correct(self, t, prob, hs):
        """Optional output correction (e.g. LAME); prob [K+1], hs [t+1, H]. Returns prob."""
        return prob

    def observe(self, t, x, g, hs, busy):
        """Called after the prediction at step t, with the past only:
        x  normalised features   [t+1, D]
        g  early-layer stats     [t+1, G] or None
        hs live GRU memory after each step [t+1, H] (hs[i] = state after step i)
        Return {param_name: tensor} to update the live head, or None."""
        return None


class Adapter(NoAdapt):
    """Base class for adapters that update a private copy of the head."""
    name = "base"

    def reset(self, head):
        self.work = copy.deepcopy(head)
        self.source = {k: v.detach().clone() for k, v in head.state_dict().items()}


# ------------------------------------------------------------------ streams
def make_stream(clean, cor, mode, switch_frac=0.5):
    """Returns (stream [T, ...], corrupted mask [T])."""
    T = len(clean)
    if mode == "clean":
        return clean, np.zeros(T, bool)
    if mode == "persistent":
        return cor, np.ones(T, bool)
    if mode == "switch":
        k = int(T * switch_frac)
        mask = np.arange(T) >= k
        return np.concatenate([clean[:k], cor[k:]]), mask
    raise ValueError(mode)


# -------------------------------------------------------------------- run
def run(head, adapter, videos, mu, sd, backbone_ms=0.0, delta_ms=DELTA_MS,
        reset_per_video=False):
    """videos: list of (vid, x [T, D] numpy, g [T, G] numpy or None).

    Adaptation state carries over from one video to the next unless
    reset_per_video (the GRU memory is always reset at a new video).
    Returns ({vid: probs [T, K+1]}, stats)."""
    head.eval()
    initial = {k: v.detach().clone() for k, v in head.state_dict().items()}
    adapter.reset(head)
    slack = max(delta_ms - backbone_ms, 1e-3)
    probs, upd_ms = {}, []
    n_steps = n_stale = n_late = 0
    pending = None                                   # (params, step it becomes live)
    for i, (vid, x_np, g_np) in enumerate(videos):
        if pending is not None:                      # finish anything still running
            head.load_state_dict(pending[0], strict=False)
            pending = None
        if reset_per_video and i > 0:
            head.load_state_dict(initial)
            adapter.reset(head)
        x = (torch.tensor(x_np, device=DEV).float() - mu) / sd
        g = None if g_np is None else torch.tensor(g_np, device=DEV, dtype=torch.float32)
        T = len(x)
        out = torch.empty(T, head.cls.out_features, device=DEV)
        hs = torch.empty(T, head.gru.hidden_size, device=DEV)
        adapter.new_video()
        h = None
        for t in range(T):
            if pending is not None:
                if pending[1] <= t:
                    head.load_state_dict(pending[0], strict=False)
                    pending = None
                else:
                    n_stale += 1
            with torch.no_grad():
                logits, h = head(x[t].view(1, 1, -1), h)
            hs[t] = h[0, 0]
            out[t] = adapter.correct(t, logits[0, 0].softmax(-1), hs[:t + 1])
            t0 = time.perf_counter()
            new = adapter.observe(t, x[:t + 1], None if g is None else g[:t + 1], hs[:t + 1],
                                  busy=pending is not None)
            if new is not None:
                if DEV == "cuda":
                    torch.cuda.synchronize()
                w = (time.perf_counter() - t0) * 1000
                upd_ms.append(w)
                extra = int(w // slack)              # whole steps the update overran
                n_late += extra > 0
                pending = ({k: v.detach().clone() for k, v in new.items()}, t + 1 + extra)
                head.eval()
        probs[vid] = out.cpu().numpy()
        n_steps += T
    if pending is not None:
        head.load_state_dict(pending[0], strict=False)
    stats = {"steps": n_steps, "updates": len(upd_ms),
             "late_updates_pct": 100.0 * n_late / max(len(upd_ms), 1),
             "stale_steps_pct": 100.0 * n_stale / max(n_steps, 1),
             "update_ms_mean": float(np.mean(upd_ms)) if upd_ms else 0.0,
             "update_ms_p95": float(np.percentile(upd_ms, 95)) if upd_ms else 0.0}
    return probs, stats


def build_videos(S, cond, mode, model=MAIN, early=EARLY, with_g=True, vids=None):
    """Test videos for one corruption and stream mode, plus labels and corrupted masks."""
    vids = S["test_vids"] if vids is None else vids
    xk = load_feats(model, cond, vids)
    xc = xk if (cond == "clean" or mode == "persistent") else load_feats(model, "clean", vids)
    gk = load_feats(early, cond, vids) if with_g else None
    gc = None
    if with_g:
        gc = gk if (cond == "clean" or mode == "persistent") else load_feats(early, "clean", vids)
    videos, cmask = [], {}
    for v in vids:
        x, cmask[v] = make_stream(xc[v], xk[v], mode)
        g = make_stream(gc[v], gk[v], mode)[0] if with_g else None
        videos.append((v, x, g))
    del xk, gk
    ys, ms = labelled(xc, S["test_segs"], len(S["classes"]))
    return videos, ys, ms, cmask


# --------------------------------------------------------------- self-check
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    S = setup()
    head = load_head(MAIN, args.seed)
    out = {}
    print(f"self-check: streaming (no adaptation) vs whole-video forward, seed {args.seed}")
    for cond in CONDITIONS:
        videos, ys, ms, _ = build_videos(S, cond, "persistent", with_g=False)
        t0 = time.time()
        p_stream, stats = run(head, NoAdapt(), videos, S["mu"], S["sd"])
        el = time.time() - t0
        p_batch = {v: predict_batch(head, x, S["mu"], S["sd"]) for v, x, _ in videos}
        a, b = map_score(p_stream, ys, ms), map_score(p_batch, ys, ms)
        diff = max(float(np.abs(p_stream[v] - p_batch[v]).max()) for v in p_stream)
        out[cond] = {"stream_mAP": a, "batch_mAP": b, "max_prob_diff": diff,
                     "sec": el, "steps": stats["steps"]}
        print(f"{cond:<14} stream {a:5.1f}  batch {b:5.1f}  max |dp| {diff:.1e}  "
              f"{stats['steps']} steps in {el:.0f}s", flush=True)
    with open(os.path.join(RESULTS, "stream_selfcheck.json"), "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
