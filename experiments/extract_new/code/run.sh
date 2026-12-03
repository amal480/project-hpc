#!/bin/bash
# Inside the container: crashes are retried up to twice (finished files are skipped); a failed check (3) is never
# retried; out of GPU memory (42) is passed to the host supervisor, which restarts on another idle GPU.
cd /workspace/tta
X=experiments/extract_new
for try in 0 1 2; do
  echo "$(date '+%F %T') ### attempt $try" >> $X/out/run.log
  /workspace/tta/.venv/bin/python -W ignore $X/code/xn.py >> $X/out/run.log 2>&1
  rc=$?
  echo "$(date '+%F %T') ### exit code $rc" >> $X/out/run.log
  [ $rc -eq 0 ] || [ $rc -eq 3 ] || [ $rc -eq 42 ] && exit $rc
  [ $try -lt 2 ] && sleep 60
done
exit 1
