#!/usr/bin/env bash
set -u

REPO=/media/aimlab/HDD00/users/byeongjae/workspace/teach2drive/code/teach2drive_adapter
RUN=/media/aimlab/HDD00/users/byeongjae/workspace/teach2drive/data/runs/lincoln_target_pair_3h_6gpu_v2_20260824
SUPERVISOR=${REPO}/scripts/supervise_lincoln_target_pair_3h_6gpu_dl2.sh

run_worker() {
  local gpu=$1
  local graphics=$2
  local port=$3
  local tm_port=$4
  local shard=$5
  local start_index=$6
  local shard_run=${RUN}/shard${shard}

  while [[ ! -f "${shard_run}/ALL_COMPLETE" ]]; do
    printf '[%s] watchdog launch shard=%s gpu=%s\n' "$(date --iso-8601=seconds)" "${shard}" "${gpu}" \
      >> "${shard_run}/watchdog.log"
    env GPU="${gpu}" CARLA_GRAPHICS_ADAPTER="${graphics}" \
      PORT="${port}" TRAFFIC_MANAGER_PORT="${tm_port}" SHARD="${shard}" \
      START_INDEX="${start_index}" EPISODE_COUNT=6 EPISODE_STRIDE=6 MAP=Town13 \
      bash "${SUPERVISOR}" >> "${shard_run}/supervisor.log" 2>&1
    status=$?
    [[ -f "${shard_run}/ALL_COMPLETE" ]] && break
    printf '[%s] watchdog restart shard=%s status=%s after 10s\n' \
      "$(date --iso-8601=seconds)" "${shard}" "${status}" >> "${shard_run}/watchdog.log"
    sleep 10
  done
}

launch_worker() {
  local session=$1
  shift
  tmux new-session -d -s "${session}" \
    "cd '${REPO}' && bash '${REPO}/scripts/ensure_lincoln_target_pair_dl2.sh' worker $*"
}

if [[ "${1:-}" == "worker" ]]; then
  shift
  run_worker "$@"
  exit $?
fi

while true; do
  all_complete=1

  if [[ ! -f "${RUN}/shard0/ALL_COMPLETE" ]]; then
    all_complete=0
    if ! tmux has-session -t lincoln_target_pair_dl2_gpu0 2>/dev/null; then
      launch_worker lincoln_target_pair_dl2_gpu0 0 1 2160 8160 0 0
    fi
  fi

  if [[ ! -f "${RUN}/shard1/ALL_COMPLETE" ]]; then
    all_complete=0
    if ! tmux has-session -t lincoln_target_pair_dl2_gpu1 2>/dev/null; then
      launch_worker lincoln_target_pair_dl2_gpu1 1 0 2180 8180 1 1
    fi
  fi

  [[ "${all_complete}" -eq 1 ]] && exit 0
  sleep 10
done
