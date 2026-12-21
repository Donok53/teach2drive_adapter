#!/usr/bin/env bash
set -euo pipefail

VEHICLE=${1:?vehicle blueprint required}
GPU_A=${2:?first GPU required}
GPU_B=${3:?second GPU required}
PORT_A=${4:?first CARLA port required}
PORT_B=${5:?second CARLA port required}
TM_PORT_A=${6:?first traffic-manager port required}
TM_PORT_B=${7:?second traffic-manager port required}
RUN_NAME=${8:?run name required}

ROOT=${ROOT:-/home/jovyan/dataset/byeongjae}
CODE=${CODE:-/home/jovyan/teach2drive/workspace/teach2drive_adapter_tesla_helper_20260826}
TRAIN_RUN=${TRAIN_RUN:-${ROOT}/runs/tesla_disentangled_sensor_feature_3h_v1_20260831}
PANEL_DIR=${PANEL_DIR:-${ROOT}/runs/eval_bench2drive_tfv5_tesla_shifted_se3_pre_post_220_gist_4gpu_20260831/panel}
RUN_DIR=${ROOT}/runs/${RUN_NAME}
WORKER=${CODE}/scripts/run_tesla_se3_placement_b2d220_worker_gist_paper.sh
EXPECTED_TASKS=${EXPECTED_TASKS:-220}
MAX_RESCUE_CYCLES=${MAX_RESCUE_CYCLES:-5}

for model in model_0030_1 model_0030_0 model_0030_2; do
  [[ -s "${TRAIN_RUN}/train/sensor_only/${model}/best_model.pt" ]] || {
    echo "missing sensor-only checkpoint for ${model}" >&2
    exit 3
  }
done
[[ -s "${PANEL_DIR}/tasks.tsv" && -s "${PANEL_DIR}/PANEL_SHA256.txt" ]]
[[ -x "${WORKER}" ]]

mkdir -p "${RUN_DIR}/queue/claims" "${RUN_DIR}/queue/done" \
  "${RUN_DIR}/queue/attempts" "${RUN_DIR}/results" \
  "${RUN_DIR}/metric_data" "${RUN_DIR}/attempts"
if [[ ! -e "${RUN_DIR}/STARTED" ]]; then
  date --iso-8601=seconds > "${RUN_DIR}/STARTED"
  printf '%s\n' \
    'benchmark=Bench2Drive220_v0.0.3' \
    'carla=0.9.15' \
    'tasks=220' \
    'repetitions=1' \
    'traffic_manager_seed=0' \
    "ego_vehicle=${VEHICLE}" \
    'sensor_rig=shifted_camera_shifted_lidar' \
    'adapter=disentangled_camera_plus_lidar_before_post' \
    'post_adapter=disabled' \
    'ensemble_members=model_0030_1,model_0030_0,model_0030_2' \
    'quality=default_epic' \
    'forced_fps=none' \
    'outer_route_timeout_sec=7200' \
    > "${RUN_DIR}/PROTOCOL.txt"
fi

valid_count() {
  local count=0 done_file
  for done_file in "${RUN_DIR}"/queue/done/*.done; do
    [[ -e "${done_file}" ]] || continue
    if grep -q '^result=valid$' "${done_file}"; then
      count=$((count + 1))
    fi
  done
  printf '%d\n' "${count}"
}

reset_unresolved() {
  local done_file
  for done_file in "${RUN_DIR}"/queue/done/*.done; do
    [[ -e "${done_file}" ]] || continue
    if grep -qE '^result=(infra_exhausted|outer_timeout)$' "${done_file}"; then
      rm -f "${done_file}"
    fi
  done
}

launch_worker() {
  local gpu=$1 port=$2 tm_port=$3 delay=$4 cycle=$5
  (
    sleep "${delay}"
    exec env \
      TRAIN_RUN="${TRAIN_RUN}" PANEL_DIR="${PANEL_DIR}" RUN_DIR="${RUN_DIR}" \
      EXPECTED_TASKS="${EXPECTED_TASKS}" MAX_INFRA_RETRIES=2 ROUTE_TIMEOUT_SEC=7200 \
      PAPER_EVAL_MODE=1 CARLA_SERVER_ARGS=' ' CARLA_STARTUP_SLEEP=60 \
      EGO_VEHICLE_MODEL="${VEHICLE}" DISENTANGLED_STAGE=sensor_only \
      bash "${WORKER}" disentangled "${gpu}" "${port}" "${tm_port}"
  ) >> "${RUN_DIR}/launcher_gpu${gpu}.cycle${cycle}.log" 2>&1 &
}

cycle=0
while (( $(valid_count) < EXPECTED_TASKS )); do
  cycle=$((cycle + 1))
  if (( cycle > MAX_RESCUE_CYCLES )); then
    echo "evaluation unresolved after ${MAX_RESCUE_CYCLES} cycles: valid=$(valid_count)/${EXPECTED_TASKS}" >&2
    exit 8
  fi
  reset_unresolved
  launch_worker "${GPU_A}" "${PORT_A}" "${TM_PORT_A}" 0 "${cycle}"
  pid_a=$!
  launch_worker "${GPU_B}" "${PORT_B}" "${TM_PORT_B}" 30 "${cycle}"
  pid_b=$!
  echo "[$(date --iso-8601=seconds)] cycle=${cycle} vehicle=${VEHICLE} workers=${pid_a},${pid_b} valid=$(valid_count)/${EXPECTED_TASKS}"
  wait "${pid_a}" || true
  wait "${pid_b}" || true
done

date --iso-8601=seconds > "${RUN_DIR}/ALL_EVAL_COMPLETE"
echo "[$(date --iso-8601=seconds)] ALL_EVAL_COMPLETE vehicle=${VEHICLE} valid=$(valid_count)/${EXPECTED_TASKS} run=${RUN_DIR}"
