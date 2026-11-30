#!/bin/bash
# train.md Steps 1 (rest of the cache), 2.1, 2.2, 2.3 and the stage-2 smoke test, in order; stops at the first
# failure. Every step skips work that is already done, so the script can be re-run after a fix.
set -euo pipefail
cd /workspace/tta
PY=/workspace/tta/.venv/bin/python
SM=experiments/source_model
workers() {   # 16 workers while the machine has room (load < 128 of 256 threads), else 8
  awk '{ print ($1 < 128) ? 16 : 8 }' /proc/loadavg
}
say() { echo "$(date '+%F %T') ### $*"; }

W=$(workers); say "Step 1: cache the remaining validation videos ($W workers, load $(cut -d' ' -f1 /proc/loadavg))"
$PY $SM/frames.py build --all --workers $W --report $SM/results/cache_build_all.json
$PY - <<'PY'
import os, numpy as np
d = "data/frames_last/validation"; vids = sorted(f[:-4] for f in os.listdir("data/videos/validation") if f.endswith(".mp4"))
bad = [v for v in vids if len(np.load(f"{d}/{v}.npz")["offsets"]) - 1 != len(np.load(f"data/features/feat_last/clean/{v}.npy", mmap_mode="r"))]
size = sum(os.path.getsize(f"{d}/{v}.npz") for v in vids)
assert not bad, f"entry count != feat_last T for {bad}"
print(f"cache check: {len(vids)} files, all entry counts match feat_last T, {size / 1e9:.2f} GB")
PY

if [ ! -f $SM/out/ckpt_a_backbone.pt ]; then
  say "2.1: BN recalibration on the 180 training videos"
  $PY $SM/bn_recal.py
fi

W=$(workers); say "2.2: clean extraction with backbone (a) ($W workers, load $(cut -d' ' -f1 /proc/loadavg))"
$PY experiments/features/extract.py --out data/features_a --backbone-ckpt $SM/out/ckpt_a_backbone.pt \
  --conditions clean --kinds feat_last,stats_last --workers $W
$PY - <<'PY'
import glob
for k in ("feat_last", "stats_last"):
    n = len(glob.glob(f"data/features_a/{k}/clean/*.npy"))
    assert n == 412, f"features_a/{k}: {n} files, expected 412"
print("features_a: 412 + 412 files")
PY

if [ ! -f $SM/results/check_map_a.json ]; then
  say "2.3: GRU on the (a) features (check_map.py, new split, 25 epochs, 3 seeds)"
  $PY -W ignore experiments/features/check_map.py --kind feat_last --clean-only --name a --split-file splits/heldout20.txt \
    --feat data/features_a --out $SM/results --heads $SM/out
fi

W=$(workers); say "Stage-2 smoke test: 2 epochs x 20 iterations + one held-out evaluation ($W workers)"
$PY -W ignore $SM/stage2.py --smoke --seed 0 --workers $W
say "pipeline finished"
