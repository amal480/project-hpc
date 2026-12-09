#!/bin/bash
# Inside the container. Crashes and out-of-memory errors (smaller lane batch, same results) are retried up to twice;
# a failed check (3) is never retried; 42 after the retries goes back to the host supervisor (next idle GPU).
cd /workspace/tta
O=experiments/ours_tta2
TGROUPS=${1:-g1_persistent_s5}
for try in 0 1 2; do
  echo "$(date '+%F %T') ### attempt $try (groups $TGROUPS)" >> $O/out/run.log
  /workspace/tta/.venv/bin/python -W ignore $O/code/driver2.py --groups "$TGROUPS" >> $O/out/run.log 2>&1
  rc=$?
  echo "$(date '+%F %T') ### exit code $rc" >> $O/out/run.log
  [ $rc -eq 0 ] || [ $rc -eq 3 ] && exit $rc
  [ $try -lt 2 ] && sleep 60
done
exit $rc
