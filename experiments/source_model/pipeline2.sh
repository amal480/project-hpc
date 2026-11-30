#!/bin/bash
# train.md after approval (2026-11-30): full stage 2 (seeds 0-2 in parallel on one GPU), (b) extraction from
# seed 0's best epoch, joint-head evaluation, fresh GRU on (b), decision rule, RESULTS.md. Stops at the first failure.
set -euo pipefail
cd /workspace/tta
PY=/workspace/tta/.venv/bin/python
SM=experiments/source_model
say() { echo "$(date '+%F %T') ### $*"; }

say "stage 2: seeds 0, 1, 2 in parallel, 5 data workers each (load $(cut -d' ' -f1 /proc/loadavg)), commit $GIT_COMMIT"
pids=()
for s in 0 1 2; do
  $PY -W ignore $SM/stage2.py --seed $s --workers 5 > $SM/logs/stage2_run_s$s.out 2>&1 &
  pids+=($!)
done
for i in 0 1 2; do
  if ! wait ${pids[$i]}; then echo "stage 2 seed $i FAILED:"; tail -20 $SM/logs/stage2_run_s$i.out; exit 1; fi
done
$PY - <<'PY'
import json
for s in range(3):
    r = json.load(open(f"experiments/source_model/results/stage2_s{s}.json"))
    assert r["frozen_parts_max_abs_diff"] == 0, (s, r["frozen_parts_max_abs_diff"])
    assert 1 <= r["best_epoch"] <= 10
    print(f"stage 2 seed {s}: best epoch {r['best_epoch']}, held-out {r['best_heldout_mAP']:.2f}, "
          f"{r['wall_min']:.1f} min, peak {r['peak_gpu_mem_GiB']:.1f} GiB, frozen diff 0")
PY

W=$(awk '{ print ($1 < 128) ? 16 : 8 }' /proc/loadavg)
say "(b) clean extraction with the seed-0 backbone from raw video ($W workers, load $(cut -d' ' -f1 /proc/loadavg))"
$PY experiments/features/extract.py --out data/features_b --backbone-ckpt $SM/out/ckpt_b_backbone_s0.pt \
  --conditions clean --kinds feat_last,stats_last --workers $W
$PY - <<'PY'
import glob, os, numpy as np
for k in ("feat_last", "stats_last"):
    n = len(glob.glob(f"data/features_b/{k}/clean/*.npy")); assert n == 412, (k, n)
# stem-layer2 and their BN statistics are frozen in stage 2, so stats_last must equal (a)'s
vids = sorted(os.path.basename(p)[:-4] for p in glob.glob("data/features_b/stats_last/clean/*.npy"))
diff = max(float(np.abs(np.load(f"data/features_b/stats_last/clean/{v}.npy").astype(np.float32)
                        - np.load(f"data/features_a/stats_last/clean/{v}.npy").astype(np.float32)).max()) for v in vids)
print(f"features_b: 412 + 412 files; stats_last (b) vs (a): max |diff| {diff:g} over {len(vids)} videos")
PY

say "joint head (seed 0) on the (b) features"
$PY -W ignore $SM/eval_head.py --feat data/features_b --head $SM/out/ckpt_b_head_s0.pt --norm $SM/out/head_a_norm.npz --name joint_b_s0

say "fresh GRU on the (b) features (check_map.py, new split, 25 epochs, 3 seeds)"
$PY -W ignore experiments/features/check_map.py --kind feat_last --clean-only --name b --split-file splits/heldout20.txt \
  --feat data/features_b --out $SM/results --heads $SM/out

say "decision rule and RESULTS.md"
$PY $SM/report.py
say "pipeline2 finished"
