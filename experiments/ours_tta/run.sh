#!/bin/bash
# Inside the container. Retries ordinary crashes and out-of-memory errors up to 2 times, 10 minutes apart.
# Never retries a controlled stop (exit code 3).
cd /workspace/tta
PY="/workspace/tta/.venv/bin/python -W ignore"
D=experiments/ours_tta
mkdir -p $D/out $D/results
for try in 0 1 2; do
  echo "$(date '+%F %T') ### attempt $try" >> $D/out/run.log
  $PY $D/driver.py >> $D/out/run.log 2>&1
  rc=$?
  echo "$(date '+%F %T') ### driver exit code $rc" >> $D/out/run.log
  if [ $rc -eq 0 ] || [ $rc -eq 3 ]; then exit $rc; fi
  if [ $try -lt 2 ]; then
    $PY $D/driver.py --note "crashed (exit code $rc); retrying in 10 minutes" >> $D/out/run.log 2>&1
    sleep 590
  fi
done
$PY $D/driver.py --finalize "stopped after 2 retries (last exit code $rc)" >> $D/out/run.log 2>&1
exit 1
