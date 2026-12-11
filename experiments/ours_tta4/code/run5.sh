#!/bin/bash
# Inside the container. O4_WORKER=main runs every stage; any other name runs only C test units (--worker).
# Crashes are retried twice (finished units are kept; a crashed unit restarts from its beginning);
# a controlled stop (3) or a normal end (0) is not retried.
cd /workspace/tta
O=experiments/ours_tta4
W=${O4_WORKER:-main}
L=$O/out/logs/run_$W.log
mkdir -p $O/out/logs
ARGS=""
[ "$W" != "main" ] && ARGS="--worker"
for try in 0 1 2; do
  echo "$(date '+%F %T') ### attempt $try (GPU $O4_GPU, worker $W)" >> $L
  /workspace/tta/.venv/bin/python -W ignore $O/code/driver5.py $ARGS >> $L 2>&1
  rc=$?
  echo "$(date '+%F %T') ### exit code $rc" >> $L
  [ $rc -eq 0 ] || [ $rc -eq 3 ] && break
  [ $try -lt 2 ] && sleep 60
done
echo "{\"exit\": $rc, \"time\": \"$(date '+%F %T')\", \"gpu\": \"$O4_GPU\", \"worker\": \"$W\"}" > $O/out/exit_$W.json
exit $rc
