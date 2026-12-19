#!/bin/bash
# Inside the container. UB_SHARD = a (model A) | b (model B). Crashes retried twice (finished stages and phase J
# checkpoints kept); a controlled stop (3) or a normal end (0) is not retried.
cd /workspace/tta
O=experiments/upper_bound
S=${UB_SHARD:-a}
L=$O/out/logs/run_$S.log
mkdir -p $O/out/logs
for try in 0 1 2; do
  echo "$(date '+%F %T') ### attempt $try (GPU $UB_GPU, shard $S, workers $UB_WORKERS)" >> $L
  /workspace/tta/.venv/bin/python -W ignore $O/code/ub.py >> $L 2>&1
  rc=$?
  echo "$(date '+%F %T') ### exit code $rc" >> $L
  [ $rc -eq 0 ] || [ $rc -eq 3 ] && break
  [ $try -lt 2 ] && sleep 60
done
echo "{\"exit\": $rc, \"time\": \"$(date '+%F %T')\", \"gpu\": \"$UB_GPU\", \"shard\": \"$S\"}" > $O/out/exit_$S.json
exit $rc
