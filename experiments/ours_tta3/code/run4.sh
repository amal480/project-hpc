#!/bin/bash
# Inside the container. Crashes are retried twice (finished units are kept, a crashed unit restarts from its beginning);
# a controlled stop (3) or a normal end (0) is not retried.
cd /workspace/tta
O=experiments/ours_tta3
L=$O/out/logs/run.log
mkdir -p $O/out/logs
for try in 0 1 2; do
  echo "$(date '+%F %T') ### attempt $try (GPU $O3_GPU)" >> $L
  /workspace/tta/.venv/bin/python -W ignore $O/code/driver4.py >> $L 2>&1
  rc=$?
  echo "$(date '+%F %T') ### exit code $rc" >> $L
  [ $rc -eq 0 ] || [ $rc -eq 3 ] && break
  [ $try -lt 2 ] && sleep 60
done
echo "{\"exit\": $rc, \"time\": \"$(date '+%F %T')\", \"gpu\": \"$O3_GPU\"}" > $O/out/exit.json
exit $rc
