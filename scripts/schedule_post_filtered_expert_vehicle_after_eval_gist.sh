#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-/home/jovyan/dataset/byeongjae}
CODE=${CODE:-/home/jovyan/teach2drive/workspace/teach2drive_adapter_tesla_helper_20260826}
BLOCKING_EVAL=${BLOCKING_EVAL:-${ROOT}/runs/eval_bench2drive_tfv5_official_tesla_shifted_no_adapter_220_gist_4gpu_20260903}
SENSOR_RUN=${SENSOR_RUN:-${ROOT}/runs/tesla_disentangled_sensor_feature_3h_v1_20260831}
RUN_NAME=${RUN_NAME:-tesla_single_filtered_expert_trajectory_vehicle_sensor_post_3h_v1_20260904}
RUN=${ROOT}/runs/${RUN_NAME}
TRAINER=${CODE}/scripts/run_tesla_single_expert_trajectory_vehicle_train_gist.sh
RESERVATIONS=${SENSOR_RUN}/gpu_reservations
GPU_IDS_TEXT=${GPU_IDS:-"2 3"}
POLL_SEC=${POLL_SEC:-30}
MAX_ATTEMPTS=${MAX_ATTEMPTS:-3}
read -r -a GPU_IDS <<< "${GPU_IDS_TEXT}"
[[ ${#GPU_IDS[@]} -eq 2 ]] || { echo 'GPU_IDS must contain exactly two ids' >&2; exit 2; }

mkdir -p "${RUN}/logs" "${RESERVATIONS}"
exec 9>"${RUN}/scheduler.lock"
flock -n 9 || { echo 'Post+filtered expert Vehicle scheduler is already active'; exit 0; }
exec > >(tee -a "${RUN}/scheduler.log") 2>&1
status() { printf '[%s] %s\n' "$(date --iso-8601=seconds)" "$*"; }
pid_alive() { [[ "${1:-}" =~ ^[0-9]+$ ]] && kill -0 "$1" 2>/dev/null; }

valid_routes() {
  local count=0 file
  for file in "${BLOCKING_EVAL}"/queue/done/*.done; do
    [[ -e "${file}" ]] || continue
    grep -qx 'result=valid' "${file}" && count=$((count + 1))
  done
  printf '%d\n' "${count}"
}

release_dead_lock() {
  local gpu=$1 lock=${RESERVATIONS}/gpu${gpu}.lock owner
  [[ -e "${lock}" ]] || return 0
  owner=$(sed -n '1p' "${lock}" 2>/dev/null || true)
  pid_alive "${owner}" || rm -f "${lock}"
}

gpu_free() {
  local gpu=$1 used
  release_dead_lock "${gpu}"
  [[ ! -e "${RESERVATIONS}/gpu${gpu}.lock" ]] || return 1
  used=$(nvidia-smi --id="${gpu}" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
  (( used < 1500 ))
}

reserve_all() {
  local selected=() gpu
  for gpu in "${GPU_IDS[@]}"; do
    if gpu_free "${gpu}" && (set -o noclobber; printf '%s\n' "$$" > "${RESERVATIONS}/gpu${gpu}.lock") 2>/dev/null; then
      selected+=("${gpu}")
    else
      for gpu in "${selected[@]}"; do rm -f "${RESERVATIONS}/gpu${gpu}.lock"; done
      return 1
    fi
  done
}

status "WAIT current GIST evaluation valid=220/220 at ${BLOCKING_EVAL}"
while [[ ! -e "${BLOCKING_EVAL}/ALL_EVAL_COMPLETE" ]]; do
  valid=$(valid_routes)
  if (( valid >= 220 )); then
    date --iso-8601=seconds > "${BLOCKING_EVAL}/ALL_EVAL_COMPLETE"
    status 'REPAIRED missing completion marker after valid=220/220'
    break
  fi
  sleep "${POLL_SEC}"
done

attempt=0
while [[ ! -e "${RUN}/ALL_TRAIN_COMPLETE" ]]; do
  while ! reserve_all; do sleep "${POLL_SEC}"; done
  attempt=$((attempt + 1))
  if (( attempt > MAX_ATTEMPTS )); then
    status "FAILED trainer attempts=${MAX_ATTEMPTS}"
    touch "${RUN}/SCHEDULER_FAILED"
    exit 4
  fi
  status "LAUNCH Sensor+Post -> filtered-expert Vehicle gpus=${GPU_IDS_TEXT} attempt=${attempt}"
  set +e
  env GPU_IDS="${GPU_IDS_TEXT}" USE_POST=1 TEACHER_MODE=agreement_filtered \
    RUN_NAME="${RUN_NAME}" bash "${TRAINER}"
  code=$?
  set -e
  for gpu in "${GPU_IDS[@]}"; do rm -f "${RESERVATIONS}/gpu${gpu}.lock"; done
  [[ -e "${RUN}/ALL_TRAIN_COMPLETE" ]] || status "RETRY trainer exit=${code}; completed caches are preserved"
done
status 'COMPLETE Sensor+Post+filtered-expert Vehicle adapter'
