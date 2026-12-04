#!/bin/bash
# Host-side launcher: waits (up to 12 h, checking every 10 minutes) for a free GPU, then starts ONE detached
# container. Free = 3 checks, 1 minute apart, all under 1 GB used and under 5% utilisation.
# Start it with:  setsid nohup experiments/ours_tta/launch.sh > /dev/null 2>&1 < /dev/null &
HOME_DIR=/raid/Colleges/cet/CS/mtech/tve25csai03
D=$HOME_DIR/tta/experiments/ours_tta
IMAGE=nvcr.io/nvidia/pytorch:25.04-py3
mkdir -p $D/out $D/results
exec 9> $D/out/launcher.lock
flock -n 9 || { echo "another launcher is running" >&2; exit 1; }
log() { echo "$(date '+%F %T') [launcher $$] $*" >> $D/out/launcher.log; }
status() {
  printf '# Status: %s\n\n- Updated: %s (server clock)\n- Stage: %s\n- Launcher PID: %s\n- Log: `experiments/ours_tta/out/launcher.log`\n' \
    "$1" "$(date '+%F %T')" "$2" "$$" > $D/results/STATUS.md.tmp && mv $D/results/STATUS.md.tmp $D/results/STATUS.md
}
free_now() {   # GPU indices that look free right now
  nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits |
    awk -F', *' '$2 < 1024 && $3 < 5 { print $1 }'
}
pick() {       # a GPU that is free in all 3 checks
  local a b
  a=$(free_now); [ -z "$a" ] && return 1
  for k in 1 2; do
    sleep 60
    b=$(free_now)
    a=$(comm -12 <(echo "$a" | sort) <(echo "$b" | sort))
    [ -z "$a" ] && return 1
  done
  echo "$a" | head -1
}
END=$(( $(date +%s) + 12 * 3600 ))
log "started"
while [ "$(date +%s)" -lt $END ]; do
  status WAITING_FOR_GPU "waiting for a free GPU (checks every 10 minutes until $(date -d @$END '+%F %T')); no GPU check of Stage 0 has run yet"
  if G=$(pick); then
    NAME=tve25csai03_ours_tta; i=2
    while docker ps -a --format '{{.Names}}' | grep -qx "$NAME"; do NAME=tve25csai03_ours_tta_$i; i=$((i + 1)); done
    log "GPU $G is free; starting $NAME"
    if docker run -d --rm --name "$NAME" --gpus "\"device=$G\"" --shm-size=16g \
        --user "$(id -u):$(id -g)" -e HOME=/workspace -e OMP_NUM_THREADS=1 -e MKL_NUM_THREADS=1 \
        -v $HOME_DIR:/workspace -w /workspace/tta $IMAGE bash experiments/ours_tta/run.sh >> $D/out/launcher.log 2>&1; then
      printf 'container %s\ngpu %s\nstarted %s\n' "$NAME" "$G" "$(date '+%F %T')" > $D/out/launch_info.txt
      log "started $NAME on GPU $G"
      exit 0
    fi
    log "docker run failed"
    status STOPPED "docker run failed; see the launcher log"
    exit 1
  fi
  log "no free GPU"
  sleep 600
done
log "timed out after 12 h without a free GPU"
status STOPPED "timed out: no GPU was free within 12 h; nothing was run"
exit 1
