#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-/home/jovyan/dataset/byeongjae}
CODE=${CODE:-/home/jovyan/teach2drive/workspace/teach2drive_adapter_tesla_helper_20260826}
TRAIN_RUN=${TRAIN_RUN:-${ROOT}/runs/tesla_disentangled_sensor_feature_3h_v1_20260831}
PANEL_DIR=${PANEL_DIR:-${ROOT}/runs/eval_bench2drive_tfv5_tesla_shifted_se3_pre_post_220_gist_4gpu_20260831/panel}
SINGLE_VEHICLE_RUN=${SINGLE_VEHICLE_RUN:-${ROOT}/runs/tesla_single_expert_trajectory_vehicle_sensor_only_3h_v1_20260903}
SINGLE_VEHICLE_UPSTREAM_STAGE=${SINGLE_VEHICLE_UPSTREAM_STAGE:-sensor_only}
CONTROL_RESIDUAL_RUN=${CONTROL_RESIDUAL_RUN:-}
CONTROL_RESIDUAL_CHECKPOINT=${CONTROL_RESIDUAL_CHECKPOINT:-}
RUN_DIR=${RUN_DIR:-${ROOT}/runs/eval_bench2drive_tfv5_tesla_sensor_single_expert_vehicle_220_gist_1gpu_20260903}
WORKER=${CODE}/scripts/run_tesla_single_expert_vehicle_b2d220_worker_gist_paper.sh
RESERVATIONS=${TRAIN_RUN}/gpu_reservations
POLL_SEC=${POLL_SEC:-20}
EXPECTED_TASKS=${EXPECTED_TASKS:-220}
GPU_ORDER_TEXT=${GPU_ORDER_TEXT:-"1 2 3"}
EVAL_VARIANT=${EVAL_VARIANT:-disentangled}
EVAL_STAGE=${EVAL_STAGE:-single_vehicle}
EGO_VEHICLE_MODEL=${EGO_VEHICLE_MODEL:-vehicle.tesla.model3}
TEAM_CONFIG=${TEAM_CONFIG:-/home/jovyan/teach2drive/checkpoints/transfuserpp/pretrained_models/all_towns}
SCALE_SCHEDULER_LOCK=${SCALE_SCHEDULER_LOCK:-scale_scheduler.lock}
read -r -a GPU_ORDER <<< "${GPU_ORDER_TEXT}"
for gpu in "${GPU_ORDER[@]}"; do
  case "${gpu}" in 0|1|2|3) ;; *) echo "invalid GPU in GPU_ORDER_TEXT: ${gpu}" >&2; exit 2;; esac
done

mkdir -p "${RUN_DIR}" "${RESERVATIONS}"
exec 9>"${RUN_DIR}/${SCALE_SCHEDULER_LOCK}"
flock -n 9 || exit 0
date --iso-8601=seconds > "${RUN_DIR}/SCALE_SCHEDULER_STARTED"

status() {
  printf '[%s] %s\n' "$(date --iso-8601=seconds)" "$*" \
    | tee -a "${RUN_DIR}/scale_scheduler.log"
}

pid_alive() {
  local pid=${1:-}
  [[ "${pid}" =~ ^[0-9]+$ ]] && kill -0 "${pid}" 2>/dev/null
}

valid_count() {
  local count=0 done
  for done in "${RUN_DIR}"/queue/done/*.done; do
    [[ -e "${done}" ]] || continue
    grep -q '^result=valid$' "${done}" && count=$((count + 1))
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
  used=$(nvidia-smi --id="${gpu}" --query-gpu=memory.used \
    --format=csv,noheader,nounits | tr -d ' ')
  (( used < 1500 ))
}

reset_unresolved() {
  local done key
  for done in "${RUN_DIR}"/queue/done/*.done; do
    [[ -e "${done}" ]] || continue
    if grep -qE '^result=(infra_exhausted|outer_timeout)$' "${done}"; then
      key=$(basename "${done}" .done)
      rm -f "${done}" "${RUN_DIR}/queue/claims/${key}.claim"
    fi
  done
}

launch_worker() {
  local gpu=$1 port=$((42000 + gpu * 100)) tm_port=$((62000 + gpu * 100)) pid
  nohup env \
    TRAIN_RUN="${TRAIN_RUN}" PANEL_DIR="${PANEL_DIR}" RUN_DIR="${RUN_DIR}" \
    EXPECTED_TASKS="${EXPECTED_TASKS}" MAX_INFRA_RETRIES=2 ROUTE_TIMEOUT_SEC=7200 \
    PAPER_EVAL_MODE=1 CARLA_SERVER_ARGS=' ' CARLA_STARTUP_SLEEP=60 \
    EGO_VEHICLE_MODEL="${EGO_VEHICLE_MODEL}" DISENTANGLED_STAGE="${EVAL_STAGE}" \
    TEAM_CONFIG="${TEAM_CONFIG}" \
    SINGLE_VEHICLE_RUN="${SINGLE_VEHICLE_RUN}" \
    SINGLE_VEHICLE_UPSTREAM_STAGE="${SINGLE_VEHICLE_UPSTREAM_STAGE}" \
    CONTROL_RESIDUAL_RUN="${CONTROL_RESIDUAL_RUN}" \
    CONTROL_RESIDUAL_CHECKPOINT="${CONTROL_RESIDUAL_CHECKPOINT}" \
    bash "${WORKER}" "${EVAL_VARIANT}" "${gpu}" "${port}" "${tm_port}" \
    > "${RUN_DIR}/launcher_gpu${gpu}.log" 2>&1 < /dev/null &
  pid=$!
  printf '%s\n' "${pid}" > "${RUN_DIR}/worker_gpu${gpu}.pid"
  printf '%s\n' "${pid}" > "${RESERVATIONS}/gpu${gpu}.lock"
  status "LAUNCH gpu=${gpu} pid=${pid} valid=$(valid_count)/${EXPECTED_TASKS}"
}

status "MONITOR GPUs=${GPU_ORDER_TEXT} variant=${EVAL_VARIANT} stage=${EVAL_STAGE}"
while (( $(valid_count) < EXPECTED_TASKS )); do
  reset_unresolved
  for gpu in "${GPU_ORDER[@]}"; do
    pid=$(sed -n '1p' "${RUN_DIR}/worker_gpu${gpu}.pid" 2>/dev/null || true)
    if pid_alive "${pid}"; then
      continue
    fi
    if gpu_free "${gpu}"; then
      launch_worker "${gpu}"
    fi
  done
  sleep "${POLL_SEC}"
done

date --iso-8601=seconds > "${RUN_DIR}/ALL_EVAL_COMPLETE"
status "COMPLETE valid=${EXPECTED_TASKS}/${EXPECTED_TASKS}"
