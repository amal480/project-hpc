#!/bin/bash
# Inside the container. Crashes retried twice (finished units kept); controlled stop (3) or normal end (0) not retried.
cd /workspace/tta
O=experiments/ours_tta5
L=$O/out/logs/run.log
mkdir -p $O/out/logs
for try in 0 1 2; do
  echo "$(date '+%F %T') ### attempt $try (GPU $O5_GPU)" >> $L
  /workspace/tta/.venv/bin/python -W ignore $O/code/driver6.py >> $L 2>&1
  rc=$?
  echo "$(date '+%F %T') ### exit code $rc" >> $L
  [ $rc -eq 0 ] || [ $rc -eq 3 ] && break
  [ $try -lt 2 ] && sleep 60
done
echo "{\"exit\": $rc, \"time\": \"$(date '+%F %T')\", \"gpu\": \"$O5_GPU\"}" > $O/out/exit.json
exit $rc
