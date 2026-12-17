"""Unit tests for ours_tta7 on group 1's small synthetic videos (tests2.synth) with the real source model.
This job's runner call (ours_tta5's 5 rows, default slots) must be bitwise equal to ours_tta5's runner call: Smooth-ML
and every other row, NoAdapt, alarm outputs. Recorded as information: Smooth-ML run alone (1 row, 48 lanes) is not
bitwise equal (other GPU kernels for another batch size), which is why the job uses the 5-row call.
CPU:  .venv/bin/python experiments/ours_tta7/code/tests7.py cpu   (the driver runs them on the GPU)."""
import os
import shutil
import sys
import tempfile

import numpy as np
import torch

import c7
from c7 import OUT7, ROW, ROWS_RUN, SLOTS
from c5 import ROWS
from runner6 import run_unit
from alarm5 import smooth_schedule
import tests2
import tests5
from runner2 import Unit


def run_tests(dev="cpu"):
    res = {}

    def check(name, ok, detail=""):
        res[name] = {"pass": bool(ok), "detail": str(detail)}
        print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}", flush=True)
    os.makedirs(OUT7, exist_ok=True)
    tmp = tempfile.mkdtemp(prefix="tests7_", dir=OUT7)
    try:
        ctx = tests2.make_ctx(dev, tmp)
        ctx.fp32_probs, ctx.force_level, ctx.force_scores, ctx.l1_th = True, None, None, None
        ctx.ml, ctx.ml_sha = tests5.synth_ml_ref(ctx.bb), "synthetic"
        k = [0]

        def run(rows, slots=None, cond="bad", vids=("va", "vb", "vc")):
            k[0] += 1
            d = run_unit(ctx, f"t{k[0]:02d}", list(vids), (cond, "persistent"), rows, slots=slots)
            u = Unit(d)
            return u, {n: u.probs(n) for n in ["noadapt"] + list(rows)}, np.load(os.path.join(d, "alarm.npz"))

        notes = {}
        for cond in ("bad", "clean"):
            u5, P5, A5 = run(ROWS, cond=cond)          # ours_tta5's runner call (driver6.run): 5 rows, default slots
            uj, Pj, Aj = run(ROWS_RUN, cond=cond)      # this job's call (driver8.run_unit7)
            same = all(np.array_equal(P5[n][v], Pj[n][v]) for n in ["noadapt"] + list(ROWS) for v in u5.vids)
            same_a = all(np.array_equal(A5[x], Aj[x]) for x in A5.files)
            N = np.concatenate([smooth_schedule(ROWS["smooth_ml"], A5["r"][s:e].astype(np.float64), ctx.ml["mild"], ctx.ml["strong"])
                                for s, e in zip(np.r_[0, np.cumsum(u5.T)[:-1]], np.cumsum(u5.T))])
            check(f"this job's runner call == ours_tta5's runner call, bitwise: Smooth-ML, all rows, NoAdapt, alarm ({cond} synthetic videos)",
                  same and same_a, f"probabilities {'equal' if same else 'DIFFER'}; alarm {'equal' if same_a else 'DIFFERS'}; "
                  f"Smooth-ML N over steps >= 8: min {N[N > 0].min():.2f}, max {N.max():.2f}")
            u1, P1, A1 = run(ROW, slots=SLOTS, cond=cond)  # information only: Smooth-ML alone (48 lanes instead of 240)
            notes[f"smooth_ml_alone_48_lanes_vs_5_row_runner_{cond}"] = {
                "smooth_ml_max_diff": max(float(np.abs(P5["smooth_ml"][v] - P1["smooth_ml"][v]).max()) for v in u5.vids),
                "noadapt_bitwise": all(np.array_equal(P5["noadapt"][v], P1["noadapt"][v]) for v in u5.vids),
                "alarm_bitwise": all(np.array_equal(A5[x], A1[x]) for x in A5.files)}
        Sx = max(1, min(212, ctx.lane_cap // len(ROWS_RUN)))
        check("run configuration: rows = ours_tta5's 5 rows; runner default slots for 212 test videos = 48 (240 lanes)",
              ROWS_RUN == ROWS and Sx == SLOTS, f"rows {list(ROWS_RUN)}; slots {Sx}")
        res["_notes"] = notes
        print("notes:", notes, flush=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return res


if __name__ == "__main__":
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    r = run_tests(sys.argv[1] if len(sys.argv) > 1 else "cpu")
    sys.exit(0 if all(v["pass"] for k, v in r.items() if k != "_notes") else 1)
