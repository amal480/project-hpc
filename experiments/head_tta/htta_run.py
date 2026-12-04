"""Run list, single runs and the resumable queue for head-level TTA (PROTOCOL.md).

One run = (split, method, setting, condition, stream, reset policy, seed) -> one JSON in
experiments/head_tta/results/<split>/<run id>.json. Workers claim groups of runs that share the same features
(split, condition, stream, seed) with an exclusive lock file, so several workers in one container never
duplicate work, and finished runs are skipped on restart.

Usage (inside the container, from ~/tta):
  .venv/bin/python experiments/head_tta/htta_run.py worker --stage val         # tuning runs
  .venv/bin/python experiments/head_tta/htta_run.py select                      # pick the tuned settings -> chosen.json
  .venv/bin/python experiments/head_tta/htta_run.py worker --stage test         # final runs
  .venv/bin/python experiments/head_tta/htta_run.py list --stage val|test       # print the run list and counts
"""
import argparse
import copy
import datetime
import itertools
import json
import os
import socket
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import htta_data as D                                              # noqa: E402
from htta_methods import METHODS, compute_fisher                    # noqa: E402

RES = os.path.join(D.HERE, "results") if D.SOURCE == "k400_old" else os.path.join(D.HERE, "results", D.SOURCE)
LOCKS = os.path.join(D.CACHE, "locks")
FISHER_Q = 2000

# ---------------------------------------------------------------- settings
# "paper": the paper's own hyper-parameters (ResNet-50 / ImageNet-C values where the paper lists several);
# "grid": validation tuning grid (contains the paper setting where it fits).
PAPER = {
    "noadapt": {},
    "lame": {"affinity": "rbf", "k": 5, "win": 16},
    "tent": {"lr": 2.5e-4, "win": 64},
    "eata": {"lr": 2.5e-4, "win": 64, "e0_frac": 0.4, "eps": 0.05, "beta": 2000.0},
    "eatac": {"lr": 5e-3, "win": 64, "e0_frac": 0.4, "eps": 0.07, "beta": 50.0, "alpha": 0.1,
              "drop": 0.2, "p_fuse": 0.2},
}


def _grid(base, **axes):
    keys = list(axes)
    return [dict(base, **dict(zip(keys, vals))) for vals in itertools.product(*axes.values())]


GRID = {
    "lame": _grid(PAPER["lame"], affinity=["rbf", "knn"], k=[3, 5, 10], win=[16, 64]),
    "tent": _grid(PAPER["tent"], lr=[2.5e-4, 1e-3, 4e-3, 1.6e-2], win=[16, 64]),
    "eata": _grid(PAPER["eata"], lr=[2.5e-4, 1e-3, 4e-3, 1.6e-2], win=[16, 64], eps=[0.05, 0.5, 0.95],
                  beta=[500.0, 2000.0]),
    "eatac": _grid(PAPER["eatac"], lr=[1.25e-3, 5e-3, 2e-2, 8e-2], win=[16, 64], eps=[0.07, 0.5, 0.95],
                   beta=[50.0, 500.0]),
}
POLICIES = ("continual", "episodic")


def policies(method):
    return POLICIES if METHODS[method].stateful else ("none",)


def hp_tag(hp):
    return "-".join(f"{k}{v:g}" if isinstance(v, float) else f"{k}{v}" for k, v in sorted(hp.items())) or "default"


def run_id(r):
    return (f"{r['method']}__{r['setting']}__{hp_tag(r['hp'])}__{r['cond']}__{r['stream']}__{r['policy']}"
            f"__s{r['seed']}")


def run_list(stage):
    """stage val: tuning on validation, seed 0, persistent stream, 7 types x levels 3+5 (pooled), every
    grid setting under each reset policy. stage test: paper and tuned settings, 3 seeds, clean +
    12 types x 2 levels (persistent) and 12 x 2 (switch), each reset policy."""
    runs = []
    if stage == "val":
        conds = D.corrupted_conditions("val")
        for m, grid in GRID.items():
            for hp, pol, c in itertools.product(grid, policies(m), conds):
                runs.append({"split": "val", "method": m, "setting": "grid", "hp": hp, "cond": c,
                             "stream": "persistent", "policy": pol, "seed": 0})
        for c in conds:                                    # reference
            runs.append({"split": "val", "method": "noadapt", "setting": "paper", "hp": {}, "cond": c,
                         "stream": "persistent", "policy": "none", "seed": 0})
        return runs
    chosen = json.load(open(os.path.join(RES, "chosen.json")))
    settings = [("noadapt", "paper", {}, "none")]
    for m in GRID:
        for pol in policies(m):
            settings.append((m, "paper", PAPER[m], pol))
            settings.append((m, "tuned", chosen[m][pol]["hp"], pol))
    conds = D.corrupted_conditions("test")
    for seed in range(3):
        for m, setting, hp, pol in settings:
            for stream, cs in (("persistent", ["clean"] + conds), ("switch", conds)):
                for c in cs:
                    runs.append({"split": "test", "method": m, "setting": setting, "hp": hp, "cond": c,
                                 "stream": stream, "policy": pol, "seed": seed})
    return runs


# --------------------------------------------------------------------- run
class Context:
    """Holds the setup, the loaded features of the current group, heads and Fisher matrices."""

    def __init__(self):
        self.S = D.setup()
        self.heads, self.fishers, self.feats = {}, {}, {}

    def head(self, seed):
        if seed not in self.heads:
            self.heads[seed] = D.load_head(seed)
        return self.heads[seed]

    def fisher(self, seed, win):
        if (seed, win) not in self.fishers:
            path = os.path.join(D.CACHE, f"fisher_s{seed}_w{win}_q{FISHER_Q}.pt")
            if os.path.exists(path):
                self.fishers[(seed, win)] = torch.load(path, map_location=D.DEV, weights_only=True)
            else:
                xs = [self.norm(x) for x in D.load_cond("clean", self.S["held"]).values()]
                fis, info = compute_fisher(self.head(seed), xs, win, FISHER_Q)
                torch.save(fis, path + ".tmp")
                os.replace(path + ".tmp", path)
                self.fishers[(seed, win)] = fis
        return self.fishers[(seed, win)]

    def norm(self, x):
        return (torch.as_tensor(x, device=D.DEV).float() - self.S["mu"]) / self.S["sd"]

    def stream(self, split, cond, stream, vids=None):
        """Normalised GPU tensors for the stream, labels, masks and corrupted masks (cached per group)."""
        vids = self.S["vids"][split] if vids is None else vids
        key = (split, cond, stream, tuple(vids))
        if key not in self.feats:
            self.feats.clear()
            torch.cuda.empty_cache()
            cor = D.load_cond(cond, vids)
            clean = cor if stream == "persistent" else D.load_cond("clean", vids)
            xs, cmask = {}, {}
            for v in vids:
                x, cmask[v] = D.make_stream(clean[v], cor[v], stream)
                xs[v] = self.norm(x)
            ys, ms = D.labelled({v: len(x) for v, x in xs.items()}, self.S["segs"][split])
            self.feats[key] = (xs, ys, ms, cmask)
        return self.feats[key]


def run_one(ctx, r, vids=None):
    torch.manual_seed(1000 + r["seed"])                    # EATA-C sub-network sampling
    xs, ys, ms, cmask = ctx.stream(r["split"], r["cond"], r["stream"], vids)
    order = list(xs)                                       # fixed order: sorted video names
    head = ctx.head(r["seed"])
    kw = dict(r["hp"])
    if r["method"] in ("eata", "eatac") and kw.get("beta", 0) > 0:
        kw["fisher"] = ctx.fisher(r["seed"], kw["win"])
    meth = METHODS[r["method"]](**kw)
    meth.reset(head)
    probs = {}
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for i, v in enumerate(order):
        if r["policy"] == "episodic" and i > 0:
            meth.reset(head)                               # back to the source head, fresh optimiser and m
        probs[v] = meth.video(xs[v]).float().cpu().numpy()
    torch.cuda.synchronize()
    sec = time.perf_counter() - t0
    res = dict(r, **D.metrics(probs, ys, ms, order, cmask if r["stream"] == "switch" else None))
    res.update({"videos": len(order), "sec": sec, "method_stats": meth.stats,
                "date": datetime.datetime.now().isoformat(timespec="seconds")})
    return res, probs


# ------------------------------------------------------------------ queue
def groups(runs):
    g = {}
    for r in runs:
        g.setdefault((r["split"], r["cond"], r["stream"], r["seed"]), []).append(r)
    return g


def out_path(r):
    return os.path.join(RES, r["split"], run_id(r) + ".json")


def worker(stage, wid):
    os.makedirs(LOCKS, exist_ok=True)
    runs = run_list(stage)
    ctx = Context()
    env = D.environment()
    log = lambda s: print(f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S} [w{wid}] {s}", flush=True)  # noqa
    todo = [(k, rs) for k, rs in groups(runs).items() if not all(os.path.exists(out_path(r)) for r in rs)]
    log(f"stage {stage}: {len(runs)} runs in {len(groups(runs))} groups, {len(todo)} groups not finished")
    for key, rs in todo:
        lock = os.path.join(LOCKS, f"{stage}__" + "__".join(map(str, key)) + ".lock")
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, f"{socket.gethostname()} w{wid} {os.getpid()}\n".encode())
            os.close(fd)
        except FileExistsError:
            continue
        t0 = time.time()
        n = 0
        for r in rs:
            path = out_path(r)
            if os.path.exists(path):
                continue
            try:
                res, _ = run_one(ctx, r)
            except Exception as e:                         # log and go on; the run stays unfinished
                log(f"ERROR {run_id(r)}: {type(e).__name__}: {e}")
                continue
            res["env"] = env
            os.makedirs(os.path.dirname(path), exist_ok=True)
            json.dump(res, open(path + ".tmp", "w"), indent=1)
            os.replace(path + ".tmp", path)
            n += 1
            log(f"{run_id(r)}  mAP {res['mAP']:5.1f}  bg {res['pred_bg_pct']:5.1f}% (gt {res['gt_bg_pct']:.1f})  "
                f"miss {res['missed_action_pct']:5.1f}%  FA {res['false_alarm_pct']:5.1f}%  {res['sec']:.0f}s")
        os.remove(lock)
        log(f"group {key} done: {n} runs in {time.time() - t0:.0f}s")
    log(f"stage {stage}: worker finished")


# ----------------------------------------------------------------- select
def select():
    """For each method and reset policy: the grid setting with the highest mean mAP over the 14
    validation conditions (7 tuning types x levels 3 and 5, pooled). One setting for both test levels."""
    rs = [json.load(open(os.path.join(RES, "val", f))) for f in os.listdir(os.path.join(RES, "val"))]
    chosen = {}
    for m in GRID:
        chosen[m] = {}
        for pol in policies(m):
            table = {}
            for r in rs:
                if r["method"] == m and r["policy"] == pol:
                    table.setdefault(hp_tag(r["hp"]), (r["hp"], {}))[1][r["cond"]] = r["mAP"]
            full = {t: (hp, np.mean(list(c.values()))) for t, (hp, c) in table.items() if len(c) == 14}
            assert len(full) == len(GRID[m]), f"{m}/{pol}: only {len(full)} of {len(GRID[m])} settings complete"
            best = max(full, key=lambda t: full[t][1])
            chosen[m][pol] = {"hp": full[best][0], "val_mAP_mean14": float(full[best][1]),
                              "paper_val_mAP_mean14": float(full.get(hp_tag(PAPER[m]), (None, np.nan))[1]),
                              "all": {t: float(v) for t, (_, v) in sorted(full.items(), key=lambda kv: -kv[1][1])}}
            print(f"{m:8s} {pol:10s} best {best}  val mAP {full[best][1]:.2f}")
    chosen["date"] = datetime.datetime.now().isoformat(timespec="seconds")
    json.dump(chosen, open(os.path.join(RES, "chosen.json"), "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["worker", "select", "list"])
    ap.add_argument("--stage", choices=["val", "test"], default="val")
    ap.add_argument("--wid", type=int, default=0)
    a = ap.parse_args()
    torch.backends.cudnn.benchmark = False
    if a.cmd == "worker":
        worker(a.stage, a.wid)
    elif a.cmd == "select":
        select()
    else:
        runs = run_list(a.stage)
        print(len(runs), "runs;", len(groups(runs)), "groups")
        by = {}
        for r in runs:
            by[(r["method"], r["setting"], r["policy"])] = by.get((r["method"], r["setting"], r["policy"]), 0) + 1
        for k, n in sorted(by.items()):
            print(k, n)


if __name__ == "__main__":
    main()
