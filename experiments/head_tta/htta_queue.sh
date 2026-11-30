#!/bin/bash
# Whole head-TTA queue in one container (PROTOCOL.md section 7): validation tuning, selection, test, report.
# Resumable: finished runs (one JSON each in experiments/head_tta/results/) are skipped when restarted.
set -euo pipefail
cd /workspace/tta
PY=/workspace/tta/.venv/bin/python
N=${WORKERS:-4}
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
for stage in val test; do
  rm -f experiments/head_tta/out/locks/${stage}__*.lock          # only this container runs the queue
  if [ "$stage" = test ]; then $PY experiments/head_tta/htta_run.py select; fi
  for i in $(seq 0 $((N - 1))); do
    $PY -W ignore experiments/head_tta/htta_run.py worker --stage "$stage" --wid "$i" &
  done
  wait
  echo "$(date '+%F %T') stage $stage finished"
done
$PY experiments/head_tta/htta_report.py
echo "$(date '+%F %T') queue finished"
