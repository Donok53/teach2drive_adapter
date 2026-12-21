#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-/home/jovyan/dataset/byeongjae}
CODE=${CODE:-/home/jovyan/teach2drive/workspace/teach2drive_adapter_tesla_helper_20260826}
TRAIN_RUN=${TRAIN_RUN:-${ROOT}/runs/tesla_disentangled_sensor_feature_3h_v1_20260831}
EVAL_STAGE=${EVAL_STAGE:-post}
case "${EVAL_STAGE}" in
  post)
    DEFAULT_RUN_NAME=eval_bench2drive_tfv5_tesla_disentangled_sensor_post_220_gist_2gpu_20260902
    ;;
  vehicle)
    DEFAULT_RUN_NAME=eval_bench2drive_tfv5_tesla_disentangled_sensor_post_vehicle_220_gist_2gpu_20260902
    ;;
  *) echo "EVAL_STAGE must be post or vehicle: ${EVAL_STAGE}" >&2; exit 2 ;;
esac
RUN_NAME=${RUN_NAME:-${DEFAULT_RUN_NAME}}
RUN_DIR=${ROOT}/runs/${RUN_NAME}
LAUNCHER=${CODE}/scripts/launch_disentangled_post_b2d220_2gpu_gist.sh
GPU_RESERVATIONS=${TRAIN_RUN}/gpu_reservations
GPU_ORDER_TEXT=${GPU_ORDER_TEXT:-"0 3 1 2"}
read -r -a GPU_ORDER <<< "${GPU_ORDER_TEXT}"
MODELS=(model_0030_1 model_0030_0 model_0030_2)
POLL_SEC=${POLL_SEC:-20}

mkdir -p "${TRAIN_RUN}/logs" "${GPU_RESERVATIONS}" "${RUN_DIR}"
exec 9>"${RUN_DIR}/scheduler.lock"
flock -n 9 || { echo 'Post B2D scheduler is already active'; exit 0; }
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

all_stage_complete() {
  local model
  for model in "${MODELS[@]}"; do
    [[ -e "${TRAIN_RUN}/train/${EVAL_STAGE}/${model}/TRAIN_COMPLETE" ]] || return 1
    [[ -s "${TRAIN_RUN}/train/${EVAL_STAGE}/${model}/best_model.pt" ]] || return 1
  done
}

status "WAIT ${EVAL_STAGE} ensemble completion; run=${RUN_NAME}"
while ! all_stage_complete; do
  sleep "${POLL_SEC}"
done
status "READY ${EVAL_STAGE} ensemble members=3/3"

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
    EVAL_STAGE="${EVAL_STAGE}" \
    GPU_RESERVATION_DIR="${GPU_RESERVATIONS}" \
    bash "${LAUNCHER}" "${gpu_a}" "${gpu_b}" \
    > "${RUN_DIR}/launcher.log" 2>&1 < /dev/null &
  launcher_pid=$!
  printf '%s\n' "${launcher_pid}" > "${RUN_DIR}/launcher.pid"
  printf '%s\n' "${launcher_pid}" > "${GPU_RESERVATIONS}/gpu${gpu_a}.lock"
  printf '%s\n' "${launcher_pid}" > "${GPU_RESERVATIONS}/gpu${gpu_b}.lock"
  status "LAUNCH ${EVAL_STAGE} B2D220 pid=${launcher_pid} gpus=${gpu_a},${gpu_b}"
  while pid_alive "${launcher_pid}"; do sleep "${POLL_SEC}"; done
  [[ -e "${RUN_DIR}/ALL_EVAL_COMPLETE" ]] || status 'RETRY launcher exited before 220/220'
done

status "COMPLETE ${EVAL_STAGE} B2D220 valid=220/220"
