#!/bin/bash
# Inside the container (relaunch of 2026-12-04). $1 = role (leader|worker), $2 = groups. Crashes and out-of-memory
# errors are retried twice in this container (a crashed unit restarts from its beginning; OOM halves this worker's
# lanes, same results); a controlled stop (3) or a normal end (0) is not retried. The exit code is written for the
# host supervisor.
cd /workspace/tta
O=experiments/ours_tta2
L=$O/out/v3/logs/$O2_NAME.log
mkdir -p $O/out/v3/logs $O/out/v3/exits
for try in 0 1 2; do
  echo "$(date '+%F %T') ### attempt $try (role $1, groups $2, GPU $O2_GPU)" >> $L
  /workspace/tta/.venv/bin/python -W ignore $O/code/driver3.py --role "$1" --groups "$2" >> $L 2>&1
  rc=$?
  echo "$(date '+%F %T') ### exit code $rc" >> $L
  [ $rc -eq 0 ] || [ $rc -eq 3 ] && break
  [ $try -lt 2 ] && sleep 60
done
echo "{\"exit\": $rc, \"time\": \"$(date '+%F %T')\", \"gpu\": \"$O2_GPU\", \"role\": \"$1\"}" > $O/out/v3/exits/$O2_NAME.json
exit $rc
