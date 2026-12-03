#!/bin/bash
# Host side: start the job on the idle GPU with the most free memory; if it runs out of GPU memory (exit 42),
# restart it on the next best idle GPU (finished files are kept). Start with:
#   setsid nohup experiments/extract_new/code/supervise.sh > /dev/null 2>&1 < /dev/null &
H=/raid/Colleges/cet/CS/mtech/tve25csai03
X=$H/tta/experiments/extract_new
exec 9> $X/out/supervisor.lock; flock -n 9 || exit 1
log() { echo "$(date '+%F %T') [supervisor $$] $*" >> $X/out/supervisor.log; }
used=""
for attempt in 1 2 3; do
  # idle (utilisation <= 5%) GPUs not tried yet, most free memory first
  G=$(nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits |
      awk -F', *' -v u=" $used " '$4 <= 5 && index(u, " " $1 " ") == 0 { print $3 - $2, $1, $2 }' | sort -rn | head -1)
  [ -z "$G" ] && { log "no idle GPU left"; exit 1; }
  read FREE IDX USED <<< "$G"
  used="$used $IDX"
  NAME=tve25csai03_extract_new; i=2
  while docker ps -a --format '{{.Names}}' | grep -qx "$NAME"; do NAME=tve25csai03_extract_new_$i; i=$((i + 1)); done
  REASON="idle GPU with the most free memory at start ($USED MiB used, $FREE MiB free, utilisation <= 5%)"
  log "starting $NAME on GPU $IDX: $REASON"
  echo "$NAME gpu $IDX $(date '+%F %T')" >> $X/out/launch_info.txt
  docker run -d --rm --name "$NAME" --gpus "\"device=$IDX\"" --shm-size 16g --user "$(id -u):$(id -g)" -e HOME=/workspace \
    -e OMP_NUM_THREADS=4 -e XN_GPU="$IDX" -e XN_GPU_REASON="$REASON" -v $H:/workspace -w /workspace/tta \
    nvcr.io/nvidia/pytorch:25.04-py3 bash experiments/extract_new/code/run.sh >> $X/out/supervisor.log 2>&1 || { log "docker run failed"; exit 1; }
  rc=$(docker wait "$NAME" 2>/dev/null)
  log "$NAME exited with $rc"
  [ "$rc" = "42" ] || exit 0
  log "out of GPU memory on GPU $IDX; trying the next idle GPU"
done
