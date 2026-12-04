#!/bin/bash
# Source (b) chain (approved 2026-11-30), run detached in one container:
#   1. 2-video check of the corruption pipeline's clean path with the (b) backbone
#   2. full re-extraction of all corrupted conditions into data/features_b (feat_last + stats_last)
#   3. no-adaptation numbers with source (b)          -> results/noadapt_b.{json,md}
#   4. Phase A smoke test (unit tests on 2 videos) + probe (EATA/EATA-C updates at eps 0.05, time estimate)
# Exits non-zero with the reason in the log at the first failed check. Log: experiments/source_model/out/chain_b.log
set -euo pipefail
cd /workspace/tta
PY=/workspace/tta/.venv/bin/python
SM=experiments/source_model
CK=$SM/out/ckpt_b_backbone_s0.pt
say() { echo "$(date '+%F %T') ### $*"; }
fail() { echo "$(date '+%F %T') ### CHECK FAILED: $*"; exit 1; }
trap 'echo "$(date "+%F %T") ### chain stopped with an error (exit $?) at line $LINENO"' ERR

say "start: source (b) chain; backbone $CK; GPU $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"

# ---------------------------------------------------------------- 1. 2-video check
say "1/4 two held-out videos through the corruption pipeline's clean path (no corruption), backbone (b)"
CHK=$SM/out/check_b_clean2
rm -rf $CHK
$PY experiments/features/extract.py --out $CHK --backbone-ckpt $CK --splits validation \
  --videos video_validation_0000051,video_validation_0000154 --conditions clean --kinds feat_last,stats_last --workers 2
$PY - <<'PY' || fail "2-video check (reason above)"
import json, numpy as np, sys
chk = "experiments/source_model/out/check_b_clean2"
out, ok = {}, True
for v in ("video_validation_0000051", "video_validation_0000154"):
    f = np.load(f"{chk}/feat_last/clean/{v}.npy").astype(np.float32)
    fb = np.load(f"data/features_b/feat_last/clean/{v}.npy").astype(np.float32)
    s = np.load(f"{chk}/stats_last/clean/{v}.npy").astype(np.float32)
    sa = np.load(f"data/features_a/stats_last/clean/{v}.npy").astype(np.float32)
    sk = np.load(f"data/features/stats_last/clean/{v}.npy").astype(np.float32)
    cos = (f * fb).sum(1) / (np.linalg.norm(f, axis=1) * np.linalg.norm(fb, axis=1) + 1e-12)
    r = {"T": len(f), "feat_last_cos_mean_vs_features_b": float(cos.mean()), "feat_last_cos_min": float(cos.min()),
         "feat_last_max_abs_diff_vs_features_b": float(np.abs(f - fb).max()),
         "stats_last_max_abs_diff_vs_features_a": float(np.abs(s - sa).max()),
         "stats_last_max_abs_diff_vs_k400": float(np.abs(s - sk).max())}
    out[v] = r
    print(v, json.dumps(r))
    if len(f) != len(fb) or cos.min() < 0.9999:
        ok = False; print(f"FAIL {v}: feat_last cosine vs features_b/clean not ~1.0 (min {cos.min():.6f})")
    if r["stats_last_max_abs_diff_vs_features_a"] != 0:
        ok = False; print(f"FAIL {v}: stats_last differs from features_a/clean")
    if r["stats_last_max_abs_diff_vs_k400"] == 0:
        ok = False; print(f"FAIL {v}: stats_last equals the K400 version (backbone not loaded?)")
json.dump(out, open("experiments/source_model/results/check_b_clean2.json", "w"), indent=1)
sys.exit(0 if ok else 1)
PY
say "1/4 passed"

# ---------------------------------------------------------------- 2. full re-extraction
LOAD=$(cut -d' ' -f1 /proc/loadavg)
W=$(awk '{ print ($1 < 128) ? 16 : (($1 < 256) ? 12 : 8) }' /proc/loadavg)
say "2/4 re-extraction of all 25 test + 15 validation conditions into data/features_b ($W workers, load $LOAD, disk $(df -h /workspace | tail -1 | awk '{print $4}') free)"
$PY experiments/features/extract.py --out data/features_b --backbone-ckpt $CK --kinds feat_last,stats_last --workers $W
$PY - <<'PY' || fail "features_b file count"
import glob
for k in ("feat_last", "stats_last"):
    n = len(glob.glob(f"data/features_b/{k}/*/*.npy"))
    print(f"features_b/{k}: {n} files (expected 8300 = 200 x 15 + 212 x 25)")
    assert n == 8300
PY
say "2/4 done ($(du -sh data/features_b | cut -f1))"

# ---------------------------------------------------------------- 3. no-adapt numbers
say "3/4 no-adaptation numbers with source (b) (joint head, 3 fresh heads, K400 new split)"
$PY -W ignore $SM/noadapt_b.py
say "3/4 done: results in $SM/results/noadapt_b.md"

# ---------------------------------------------------------------- 4. Phase A smoke test
say "4/4 Phase A smoke test on features_b with the joint head (unit tests on 2 videos + latency)"
HTTA_SOURCE=b $PY -W ignore experiments/head_tta/htta_test.py
$PY - <<'PY' || fail "Phase A unit tests (see experiments/head_tta/results/b/unit_tests.json)"
import json, sys
r = json.load(open("experiments/head_tta/results/b/unit_tests.json"))
bad = [k for k, t in r["tests"].items() if not t["pass"]]
print(f"unit tests: {len(r['tests']) - len(bad)}/{len(r['tests'])} passed", *(["failed:"] + bad if bad else []))
sys.exit(1 if bad else 0)
PY
say "4/4 probe: EATA / EATA-C updates at eps 0.05 on the full validation stream, Phase A time estimate"
HTTA_SOURCE=b $PY -W ignore experiments/head_tta/htta_probe.py
say "chain finished"
