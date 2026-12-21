#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-/home/jovyan/dataset/byeongjae}
CODE=${CODE:-/home/jovyan/teach2drive/workspace/teach2drive_adapter_tesla_helper_20260826}
SENSOR_RUN=${SENSOR_RUN:-${ROOT}/runs/tesla_disentangled_sensor_feature_3h_v1_20260831}
EVAL_RUN=${EVAL_RUN:-${ROOT}/runs/eval_bench2drive_tfv5_tesla_disentangled_sensor_post_vehicle_220_gist_2gpu_20260902}
RUN_NAME=${RUN_NAME:-tesla_single_expert_trajectory_vehicle_sensor_only_3h_v1_20260903}
RUN=${ROOT}/runs/${RUN_NAME}
TRAINER=${CODE}/scripts/run_tesla_single_expert_trajectory_vehicle_train_gist.sh
GPU_RESERVATIONS=${SENSOR_RUN}/gpu_reservations
GPU_IDS_TEXT=${GPU_IDS:-"0"}
POLL_SEC=${POLL_SEC:-20}
MAX_ATTEMPTS=${MAX_ATTEMPTS:-3}
read -r -a GPU_IDS <<< "${GPU_IDS_TEXT}"
[[ ${#GPU_IDS[@]} -eq 1 ]] || { echo 'GPU_IDS must contain exactly one id' >&2; exit 2; }

mkdir -p "${RUN}/logs" "${GPU_RESERVATIONS}"
exec 9>"${RUN}/scheduler.lock"
flock -n 9 || { echo 'single expert trajectory Vehicle scheduler is already active'; exit 0; }
date --iso-8601=seconds > "${RUN}/SCHEDULER_STARTED"

status() {
  printf '[%s] %s\n' "$(date --iso-8601=seconds)" "$*" | tee -a "${RUN}/scheduler.log"
}

pid_alive() {
  local pid=${1:-}
  [[ "${pid}" =~ ^[0-9]+$ ]] && kill -0 "${pid}" 2>/dev/null
}

valid_routes() {
  local count=0 file
  for file in "${EVAL_RUN}"/queue/done/*.done; do
    [[ -e "${file}" ]] || continue
    grep -qx 'result=valid' "${file}" && count=$((count + 1))
  done
  printf '%d\n' "${count}"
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
  local gpu=$1 used lock=${GPU_RESERVATIONS}/gpu${gpu}.lock
  [[ ! -e "${lock}" ]] || return 1
  used=$(nvidia-smi --id="${gpu}" --query-gpu=memory.used \
    --format=csv,noheader,nounits | tr -d ' ')
  (( used < 1500 ))
}

reserve_gpu() {
  local gpu=$1 lock=${GPU_RESERVATIONS}/gpu${gpu}.lock
  (set -o noclobber; printf '%s\n' "$$" > "${lock}") 2>/dev/null
}

status 'WAIT current Sensor+Post+Vehicle B2D evaluation valid=220/220'
while true; do
  valid=$(valid_routes)
  (( valid >= 220 )) && break
  status "WAIT evaluation valid=${valid}/220"
  sleep "${POLL_SEC}"
done
touch "${EVAL_RUN}/ALL_EVAL_COMPLETE"
status 'READY evaluation valid=220/220; Post comparison decision=Sensor-only'

attempt=0
while [[ ! -e "${RUN}/ALL_TRAIN_COMPLETE" ]]; do
  existing_pid=$(sed -n '1p' "${RUN}/trainer.pid" 2>/dev/null || true)
  if pid_alive "${existing_pid}"; then
    status "MONITOR existing trainer pid=${existing_pid}"
    while pid_alive "${existing_pid}"; do sleep "${POLL_SEC}"; done
    continue
  fi
  release_dead_reservations
  ready=1
  selected=()
  for gpu in "${GPU_IDS[@]}"; do
    if gpu_is_free "${gpu}" && reserve_gpu "${gpu}"; then
      selected+=("${gpu}")
    else
      ready=0
      break
    fi
  done
  if (( ready == 0 )); then
    for gpu in "${selected[@]}"; do rm -f "${GPU_RESERVATIONS}/gpu${gpu}.lock"; done
    sleep "${POLL_SEC}"
    continue
  fi
  attempt=$((attempt + 1))
  if (( attempt > MAX_ATTEMPTS )); then
    status "FAILED trainer attempts=${MAX_ATTEMPTS}"
    touch "${RUN}/SCHEDULER_FAILED"
    exit 4
  fi
  nohup env GPU_IDS="${GPU_IDS_TEXT}" USE_POST=0 RUN_NAME="${RUN_NAME}" \
    bash "${TRAINER}" > "${RUN}/logs/launcher_attempt${attempt}.log" 2>&1 < /dev/null &
  trainer_pid=$!
  printf '%s\n' "${trainer_pid}" > "${RUN}/trainer.pid"
  printf '%s\n' "${attempt}" > "${RUN}/trainer.attempt"
  for gpu in "${GPU_IDS[@]}"; do
    printf '%s\n' "${trainer_pid}" > "${GPU_RESERVATIONS}/gpu${gpu}.lock"
  done
  status "LAUNCH single expert trajectory Vehicle pid=${trainer_pid} gpus=${GPU_IDS_TEXT} attempt=${attempt}"
  while pid_alive "${trainer_pid}"; do sleep "${POLL_SEC}"; done
  for gpu in "${GPU_IDS[@]}"; do
    lock=${GPU_RESERVATIONS}/gpu${gpu}.lock
    [[ $(sed -n '1p' "${lock}" 2>/dev/null || true) == "${trainer_pid}" ]] && rm -f "${lock}"
  done
  [[ -e "${RUN}/ALL_TRAIN_COMPLETE" ]] || status 'RETRY trainer exited before completion; completed caches are preserved'
done

status 'COMPLETE single expert trajectory Vehicle adapter'
