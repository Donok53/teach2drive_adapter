#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-/home/jovyan/dataset/byeongjae}
CODE=${CODE:-/home/jovyan/teach2drive/workspace/teach2drive_adapter_tesla_helper_20260826}
SENSOR_RUN=${SENSOR_RUN:-${ROOT}/runs/tesla_disentangled_sensor_feature_3h_v1_20260831}
WAIT_RUN=${WAIT_RUN:-${ROOT}/runs/eval_bench2drive_tfv5_tesla_sensor_post_filtered_expert_vehicle_220_gist_2gpu_20260904}
RUN_DIR=${RUN_DIR:-${ROOT}/runs/eval_bench2drive_tfv5_tesla_sensor_advantage_behavior_v2_220_gist_2gpu_20260905}
PANEL_DIR=${PANEL_DIR:-${ROOT}/runs/eval_bench2drive_tfv5_tesla_shifted_se3_pre_post_220_gist_4gpu_20260831/panel}
WORKER=${WORKER:-${CODE}/scripts/run_tesla_single_expert_vehicle_b2d220_worker_gist_paper.sh}
AGENT=${AGENT:-${CODE}/scripts/tfpp_ensemble_sensor_advantage_behavior_bench2drive_agent.py}
CHECKPOINT=${CHECKPOINT:-${ROOT}/runs/tesla_advantage_filtered_behavior_sensor_only_3h_v2_20260904/train/best_model.pt}
RESERVATIONS=${SENSOR_RUN}/gpu_reservations
POLL_SEC=${POLL_SEC:-20}
EXPECTED_TASKS=220

mkdir -p "${RUN_DIR}" "${RESERVATIONS}"
exec 8>"${RUN_DIR}/expand_to_4gpu_scheduler.lock"
flock -n 8 || exit 0
exec > >(tee -a "${RUN_DIR}/expand_to_4gpu_scheduler.log") 2>&1
status() { printf '[%s] %s\n' "$(date --iso-8601=seconds)" "$*"; }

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

source_valid_count() {
  local count=0 done
  for done in "${WAIT_RUN}"/queue/done/*.done; do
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
    TRAIN_RUN="${SENSOR_RUN}" PANEL_DIR="${PANEL_DIR}" RUN_DIR="${RUN_DIR}" \
    EXPECTED_TASKS="${EXPECTED_TASKS}" MAX_INFRA_RETRIES=2 ROUTE_TIMEOUT_SEC=7200 \
    PAPER_EVAL_MODE=1 CARLA_SERVER_ARGS=' ' CARLA_STARTUP_SLEEP=60 \
    EGO_VEHICLE_MODEL=vehicle.tesla.model3 DISENTANGLED_STAGE=sensor_only \
    NATIVE_TEAM_AGENT="${AGENT}" \
    TFPP_ADVANTAGE_SENSOR_TRAIN_RUN="${SENSOR_RUN}" \
    TFPP_ADVANTAGE_BEHAVIOR_CHECKPOINT="${CHECKPOINT}" \
    bash "${WORKER}" native "${gpu}" "${port}" "${tm_port}" \
    > "${RUN_DIR}/launcher_gpu${gpu}.log" 2>&1 < /dev/null &
  pid=$!
  printf '%s\n' "${pid}" > "${RUN_DIR}/worker_gpu${gpu}.pid"
  printf '%s\n' "${pid}" > "${RESERVATIONS}/gpu${gpu}.lock"
  status "LAUNCH gpu=${gpu} pid=${pid} valid=$(valid_count)/${EXPECTED_TASKS}"
}

status "MONITOR current GPU0,1; wait GPU2,3 source=$(source_valid_count)/220"
while (( $(valid_count) < EXPECTED_TASKS )); do
  reset_unresolved
  source_complete=0
  if [[ -e "${WAIT_RUN}/ALL_EVAL_COMPLETE" ]] && (( $(source_valid_count) >= 220 )); then
    source_complete=1
  fi
  for gpu in 0 1 2 3; do
    if (( gpu >= 2 && source_complete == 0 )); then
      continue
    fi
    pid=$(sed -n '1p' "${RUN_DIR}/worker_gpu${gpu}.pid" 2>/dev/null || true)
    pid_alive "${pid}" && continue
    gpu_free "${gpu}" && launch_worker "${gpu}"
  done
  sleep "${POLL_SEC}"
done

date --iso-8601=seconds > "${RUN_DIR}/ALL_EVAL_COMPLETE"
status "COMPLETE valid=${EXPECTED_TASKS}/${EXPECTED_TASKS}"
