#!/bin/bash
# Inside the container. Crashes retried twice (finished units kept); controlled stop (3) or normal end (0) not retried.
# O7_SHARD = a | b | all (two GPUs); with arguments (--reference) the log is run_ref.log. Each has its own log and exit file.
cd /workspace/tta
ARGS="$*"
O=experiments/ours_tta7
S=${O7_SHARD:-all}; [ -n "$ARGS" ] && S="ref"
L=$O/out/logs/run_$S.log
mkdir -p $O/out/logs
for try in 0 1 2; do
  echo "$(date '+%F %T') ### attempt $try (GPU $O7_GPU, shard $S)" >> $L
  /workspace/tta/.venv/bin/python -W ignore $O/code/driver8.py $ARGS >> $L 2>&1
  rc=$?
  echo "$(date '+%F %T') ### exit code $rc" >> $L
  [ $rc -eq 0 ] || [ $rc -eq 3 ] && break
  [ $try -lt 2 ] && sleep 60
done
echo "{\"exit\": $rc, \"time\": \"$(date '+%F %T')\", \"gpu\": \"$O7_GPU\", \"shard\": \"$S\"}" > $O/out/exit_$S.json
exit $rc
