"""Phase A probe on source (b): EATA / EATA-C update counts at the paper's redundancy threshold, and a time
estimate for the full Phase A queue (PROTOCOL.md). Run after htta_test.py.

1. Update counts: EATA (eps 0.05) and EATA-C (eps 0.05, and its paper value 0.07), paper settings otherwise,
   full validation stream (200 videos), persistent, continual and episodic, on clean + the 14 tuning conditions.
2. Timing: one full validation run per representative setting -> seconds per run -> estimated wall time of the
   validation and test stages with 4 workers.

  HTTA_SOURCE=b .venv/bin/python experiments/head_tta/htta_probe.py
Writes results/b/probe.json.
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import htta_data as D                                                     # noqa: E402
from htta_run import GRID, PAPER, RES, Context, policies, run_one          # noqa: E402


def main():
    ctx = Context()
    out = {"source": D.SOURCE, "updates": [], "timing": {}}
    conds = ["clean"] + D.corrupted_conditions("val")
    variants = [("eata", dict(PAPER["eata"], eps=0.05)), ("eatac", dict(PAPER["eatac"], eps=0.05)),
                ("eatac", dict(PAPER["eatac"]))]                         # eatac paper eps = 0.07
    for cond in conds:
        for m, hp in variants:
            for pol in ("continual", "episodic"):
                r = {"split": "val", "method": m, "setting": "probe", "hp": hp, "cond": cond, "stream": "persistent",
                     "policy": pol, "seed": 0}
                res, _ = run_one(ctx, r)
                st = res["method_stats"]
                row = {"method": m, "eps": hp["eps"], "policy": pol, "cond": cond, "updates": st["updates"],
                       "steps_selected": st["steps_selected"], "steps_seen": st["steps_seen"],
                       "windows": st["windows"], "mAP": res["mAP"], "pred_bg_pct": res["pred_bg_pct"], "sec": res["sec"]}
                out["updates"].append(row)
                print(f"{m:6s} eps {hp['eps']:.2f} {pol:9s} {cond:20s} updates {st['updates']:5d}/{st['windows']} windows, "
                      f"selected {st['steps_selected']}/{st['steps_seen']} steps, mAP {res['mAP']:.1f}, "
                      f"bg {res['pred_bg_pct']:.1f}%", flush=True)

    # timing: one run per representative setting on one tuning condition
    cond = "gaussian_noise_s5"
    reps = {"noadapt": [{}], "lame": [dict(PAPER["lame"]), dict(PAPER["lame"], win=64, k=10)],
            "tent": [dict(PAPER["tent"], win=16), dict(PAPER["tent"], win=64)],
            "eata": [dict(PAPER["eata"], win=16, eps=0.5), dict(PAPER["eata"], win=64, eps=0.5)],
            "eatac": [dict(PAPER["eatac"], win=16, eps=0.5), dict(PAPER["eatac"], win=64, eps=0.5)]}
    sec = {}
    for m, hps in reps.items():
        ts = []
        for hp in hps:
            for pol in policies(m):
                t0 = time.time()
                run_one(ctx, {"split": "val", "method": m, "setting": "probe", "hp": hp, "cond": cond,
                              "stream": "persistent", "policy": pol, "seed": 0})
                ts.append(time.time() - t0)
        sec[m] = float(np.mean(ts))
    n_val = {m: len(GRID[m]) * len(policies(m)) * 14 for m in GRID}
    n_val["noadapt"] = 14
    val_s = sum(n_val[m] * sec[m] for m in n_val)
    rows = {"noadapt": 1, "lame": 2, "tent": 4, "eata": 4, "eatac": 4}      # (paper, tuned) x policies
    test_per_seed = sum(rows[m] * 49 * sec[m] * 1.1 for m in rows)           # test stream ~1.1x validation length
    out["timing"] = {"sec_per_val_run": sec, "val_runs": n_val, "val_runs_total": sum(n_val.values()),
                     "val_hours_1_worker": val_s / 3600, "val_hours_4_workers": val_s / 3600 / 4,
                     "test_runs_per_seed": sum(rows.values()) * 49,
                     "test_hours_4_workers_1_seed": test_per_seed / 3600 / 4,
                     "test_hours_4_workers_3_seeds": 3 * test_per_seed / 3600 / 4,
                     "note": "4 workers on one GPU assumed to scale ~linearly (GPU mostly idle at batch-1 GRU)"}
    print(json.dumps(out["timing"], indent=1), flush=True)
    os.makedirs(RES, exist_ok=True)
    out["env"] = D.environment()
    json.dump(out, open(os.path.join(RES, "probe.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
