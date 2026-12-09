#!/bin/bash
# Host side: start the job on the idle GPU with the most free memory; if it ends with "out of GPU memory" (42),
# restart on the next idle GPU (finished units are kept). Usage:
#   setsid nohup experiments/ours_tta2/code/launch.sh g1_persistent_s5 > /dev/null 2>&1 < /dev/null &
H=/raid/Colleges/cet/CS/mtech/tve25csai03
O=$H/tta/experiments/ours_tta2
TGROUPS=${1:-g1_persistent_s5}
mkdir -p $O/out $O/results
exec 9> $O/out/launcher.lock; flock -n 9 || exit 1
log() { echo "$(date '+%F %T') [launcher $$] $*" >> $O/out/launcher.log; }
used=""
for attempt in 1 2 3; do
  G=$(nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits |
      awk -F', *' -v u=" $used " '$4 <= 5 && index(u, " " $1 " ") == 0 { print $3 - $2, $1, $2 }' | sort -rn | head -1)
  [ -z "$G" ] && { log "no idle GPU left"; exit 1; }
  read FREE IDX USED <<< "$G"
  used="$used $IDX"
  NAME=tve25csai03_ours_tta2; i=2
  while docker ps -a --format '{{.Names}}' | grep -qx "$NAME"; do NAME=tve25csai03_ours_tta2_$i; i=$((i + 1)); done
  REASON="idle GPU with the most free memory at start ($USED MiB used, $FREE MiB free)"
  log "starting $NAME on GPU $IDX ($REASON), groups $TGROUPS"
  echo "$NAME gpu $IDX $(date '+%F %T')" >> $O/out/launch_info.txt
  docker run -d --rm --name "$NAME" --gpus "\"device=$IDX\"" --shm-size 16g --user "$(id -u):$(id -g)" -e HOME=/workspace \
    -e OMP_NUM_THREADS=4 -e O2_GPU="$IDX" -e O2_GPU_REASON="$REASON" -v $H:/workspace -w /workspace/tta \
    nvcr.io/nvidia/pytorch:25.04-py3 bash experiments/ours_tta2/code/run.sh "$TGROUPS" >> $O/out/launcher.log 2>&1 || { log "docker run failed"; exit 1; }
  rc=$(docker wait "$NAME" 2>/dev/null)
  log "$NAME exited with $rc"
  [ "$rc" = "42" ] || exit 0
done
