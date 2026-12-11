#!/bin/bash
# Inside the container. Continue to the test stage (user decision). Crashes retried twice; finished units are kept.
cd /workspace/tta
O=experiments/ours_tta3
L=$O/out/logs/run.log
mkdir -p $O/out/logs
for try in 0 1 2; do
  echo "$(date '+%F %T') ### continue attempt $try (GPU $O3_GPU)" >> $L
  /workspace/tta/.venv/bin/python -W ignore $O/continue/driver_continue.py >> $L 2>&1
  rc=$?
  echo "$(date '+%F %T') ### exit code $rc" >> $L
  [ $rc -eq 0 ] || [ $rc -eq 3 ] && break
  [ $try -lt 2 ] && sleep 60
done
echo "{\"exit\": $rc, \"time\": \"$(date '+%F %T')\", \"gpu\": \"$O3_GPU\", \"stage\": \"continue\"}" > $O/out/exit_continue.json
exit $rc
