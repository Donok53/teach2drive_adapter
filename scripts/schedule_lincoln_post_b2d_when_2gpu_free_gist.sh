#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-/home/jovyan/dataset/byeongjae}
CODE=${CODE:-/home/jovyan/teach2drive/workspace/teach2drive_adapter_tesla_helper_20260826}
TRAIN_RUN=${TRAIN_RUN:-${ROOT}/runs/tesla_disentangled_sensor_feature_3h_v1_20260831}
RUN_NAME=${RUN_NAME:-eval_bench2drive_tfv5_lincoln_disentangled_sensor_post_220_gist_2gpu_20260902}
RUN_DIR=${ROOT}/runs/${RUN_NAME}
LAUNCHER=${CODE}/scripts/launch_lincoln_disentangled_post_b2d220_2gpu_gist.sh
GPU_RESERVATIONS=${TRAIN_RUN}/gpu_reservations
GPU_ORDER_TEXT=${GPU_ORDER_TEXT:-"3 1 0 2"}
POLL_SEC=${POLL_SEC:-20}
read -r -a GPU_ORDER <<< "${GPU_ORDER_TEXT}"

mkdir -p "${TRAIN_RUN}/logs" "${GPU_RESERVATIONS}" "${RUN_DIR}"
exec 9>"${RUN_DIR}/scheduler.lock"
flock -n 9 || { echo 'Lincoln Sensor+Post B2D scheduler is already active'; exit 0; }
date --iso-8601=seconds > "${RUN_DIR}/SCHEDULER_STARTED"

status() {
  printf '[%s] %s\n' "$(date --iso-8601=seconds)" "$*" \
    | tee -a "${RUN_DIR}/scheduler.log"
}

pid_alive() {
  local pid=${1:-}
  [[ "${pid}" =~ ^[0-9]+$ ]] && kill -0 "${pid}" 2>/dev/null
}

release_dead_reservations() {
  local lock owner
  for lock in "${GPU_RESERVATIONS}"/gpu*.lock; do
    [[ -e "${lock}" ]] || continue
    owner=$(sed -n '1p' "${lock}" 2>/dev/null || true)
    pid_alive "${owner}" || rm -f "${lock}"
  done
}

gpu_is_free() {
  local gpu=$1 used lock
  lock=${GPU_RESERVATIONS}/gpu${gpu}.lock
  [[ ! -e "${lock}" ]] || return 1
  used=$(nvidia-smi --id="${gpu}" --query-gpu=memory.used \
    --format=csv,noheader,nounits | tr -d ' ')
  (( used < 1500 ))
}

reserve_gpu() {
  local gpu=$1 lock=${GPU_RESERVATIONS}/gpu${gpu}.lock
  (set -o noclobber; printf '%s\n' "$$" > "${lock}") 2>/dev/null
}

status "WAIT two free GPUs for Lincoln shifted Sensor+Post B2D220; run=${RUN_NAME}"
while [[ ! -e "${RUN_DIR}/ALL_EVAL_COMPLETE" ]]; do
  existing_pid=$(sed -n '1p' "${RUN_DIR}/launcher.pid" 2>/dev/null || true)
  if pid_alive "${existing_pid}"; then
    status "MONITOR existing launcher pid=${existing_pid}"
    while pid_alive "${existing_pid}"; do sleep "${POLL_SEC}"; done
    continue
  fi

  release_dead_reservations
  selected=()
  for gpu in "${GPU_ORDER[@]}"; do
    if gpu_is_free "${gpu}" && reserve_gpu "${gpu}"; then
      selected+=("${gpu}")
      (( ${#selected[@]} == 2 )) && break
    fi
  done
  if (( ${#selected[@]} < 2 )); then
    for gpu in "${selected[@]}"; do rm -f "${GPU_RESERVATIONS}/gpu${gpu}.lock"; done
    sleep "${POLL_SEC}"
    continue
  fi

  gpu_a=${selected[0]}
  gpu_b=${selected[1]}
  nohup env \
    TRAIN_RUN="${TRAIN_RUN}" RUN_NAME="${RUN_NAME}" \
    GPU_RESERVATION_DIR="${GPU_RESERVATIONS}" \
    bash "${LAUNCHER}" "${gpu_a}" "${gpu_b}" \
    > "${RUN_DIR}/launcher.log" 2>&1 < /dev/null &
  launcher_pid=$!
  printf '%s\n' "${launcher_pid}" > "${RUN_DIR}/launcher.pid"
  printf '%s\n' "${launcher_pid}" > "${GPU_RESERVATIONS}/gpu${gpu_a}.lock"
  printf '%s\n' "${launcher_pid}" > "${GPU_RESERVATIONS}/gpu${gpu_b}.lock"
  status "LAUNCH Lincoln Sensor+Post B2D220 pid=${launcher_pid} gpus=${gpu_a},${gpu_b}"
  while pid_alive "${launcher_pid}"; do sleep "${POLL_SEC}"; done
  [[ -e "${RUN_DIR}/ALL_EVAL_COMPLETE" ]] || status 'RETRY launcher exited before 220/220'
done

status 'COMPLETE Lincoln Sensor+Post B2D220 valid=220/220'
