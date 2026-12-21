#!/usr/bin/env bash
set -euo pipefail

GPU_A=${1:?first GPU required}
GPU_B=${2:?second GPU required}

ROOT=${ROOT:-/home/jovyan/dataset/byeongjae}
CODE=${CODE:-/home/jovyan/teach2drive/workspace/teach2drive_adapter_tesla_helper_20260826}
TRAIN_RUN=${TRAIN_RUN:-${ROOT}/runs/tesla_disentangled_sensor_feature_3h_v1_20260831}
PANEL_DIR=${PANEL_DIR:-${ROOT}/runs/eval_bench2drive_tfv5_tesla_shifted_se3_pre_post_220_gist_4gpu_20260831/panel}
RUN_NAME=${RUN_NAME:-eval_bench2drive_tfv5_lincoln_disentangled_sensor_post_220_gist_2gpu_20260902}
RUN_DIR=${ROOT}/runs/${RUN_NAME}
WORKER=${CODE}/scripts/run_tesla_se3_placement_b2d220_worker_gist_paper.sh
EXPECTED_TASKS=${EXPECTED_TASKS:-220}
MAX_RESCUE_CYCLES=${MAX_RESCUE_CYCLES:-5}
GPU_RESERVATION_DIR=${GPU_RESERVATION_DIR:-${TRAIN_RUN}/gpu_reservations}
MODELS=(model_0030_1 model_0030_0 model_0030_2)

for model in "${MODELS[@]}"; do
  [[ -e "${TRAIN_RUN}/train/post/${model}/TRAIN_COMPLETE" ]] || {
    echo "post training is incomplete for ${model}" >&2
    exit 3
  }
  [[ -s "${TRAIN_RUN}/train/post/${model}/best_model.pt" ]] || {
    echo "missing post checkpoint for ${model}" >&2
    exit 3
  }
done
[[ -s "${PANEL_DIR}/tasks.tsv" && -s "${PANEL_DIR}/PANEL_SHA256.txt" ]]
[[ -x "${WORKER}" ]]

PORT_A=$((42000 + GPU_A * 100))
PORT_B=$((42000 + GPU_B * 100))
TM_PORT_A=$((62000 + GPU_A * 100))
TM_PORT_B=$((62000 + GPU_B * 100))

cleanup_reservations() {
  local gpu lock owner
  for gpu in "${GPU_A}" "${GPU_B}"; do
    lock=${GPU_RESERVATION_DIR}/gpu${gpu}.lock
    owner=$(sed -n '1p' "${lock}" 2>/dev/null || true)
    [[ "${owner}" == "$$" ]] && rm -f "${lock}"
  done
}
trap cleanup_reservations EXIT
trap 'exit 130' HUP INT TERM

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
    'ego_vehicle=vehicle.lincoln.mkz_2020' \
    'sensor_rig=shifted_camera_shifted_lidar' \
    'adapter=disentangled_camera_lidar_plus_post' \
    'post_adapter=enabled' \
    'vehicle_adapter=disabled' \
    'ensemble_members=model_0030_1,model_0030_0,model_0030_2' \
    'workers=2' \
    'quality=default_epic' \
    'forced_fps=none' \
    'outer_route_timeout_sec=7200' \
    > "${RUN_DIR}/PROTOCOL.txt"
fi

valid_count() {
  local count=0 done_file
  for done_file in "${RUN_DIR}"/queue/done/*.done; do
    [[ -e "${done_file}" ]] || continue
    grep -q '^result=valid$' "${done_file}" && count=$((count + 1))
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
      EGO_VEHICLE_MODEL=vehicle.lincoln.mkz_2020 DISENTANGLED_STAGE=post \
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
  echo "[$(date --iso-8601=seconds)] cycle=${cycle} Lincoln Sensor+Post gpus=${GPU_A},${GPU_B} workers=${pid_a},${pid_b} valid=$(valid_count)/${EXPECTED_TASKS}"
  wait "${pid_a}" || true
  wait "${pid_b}" || true
done

date --iso-8601=seconds > "${RUN_DIR}/ALL_EVAL_COMPLETE"
echo "[$(date --iso-8601=seconds)] ALL_EVAL_COMPLETE Lincoln Sensor+Post valid=$(valid_count)/${EXPECTED_TASKS} run=${RUN_DIR}"
