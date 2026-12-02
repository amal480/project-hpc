#!/bin/bash
# Inside the container. Ordinary crashes are retried up to twice (resuming from the last checkpoint);
# a failed check (exit code 3) is never retried.
cd /workspace/tta
J=experiments/joint_source
for try in 0 1 2; do
  echo "$(date '+%F %T') ### attempt $try" >> $J/out/run.log
  /workspace/tta/.venv/bin/python -W ignore $J/code/js.py >> $J/out/run.log 2>&1
  rc=$?
  echo "$(date '+%F %T') ### exit code $rc" >> $J/out/run.log
  [ $rc -eq 0 ] || [ $rc -eq 3 ] && exit $rc
  [ $try -lt 2 ] && sleep 60
done
exit 1
