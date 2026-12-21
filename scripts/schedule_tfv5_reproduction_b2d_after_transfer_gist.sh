#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-/home/jovyan/dataset/byeongjae}
CODE=${CODE:-/home/jovyan/teach2drive/workspace/teach2drive_adapter_tesla_helper_20260826}
MODEL_DIR=${MODEL_DIR:-/home/jovyan/teach2drive/checkpoints/transfuserpp/reproduced_tesla_shifted_3h_3seed_20260904}
BLOCKING_EVAL=${BLOCKING_EVAL:-${ROOT}/runs/eval_bench2drive_tfv5_official_tesla_shifted_no_adapter_220_gist_4gpu_20260903}
RUN_DIR=${RUN_DIR:-${ROOT}/runs/eval_bench2drive_tfv5_reproduced_tesla_shifted_220_gist_2gpu_20260904}
SENSOR_RUN=${SENSOR_RUN:-${ROOT}/runs/tesla_disentangled_sensor_feature_3h_v1_20260831}
PANEL_DIR=${PANEL_DIR:-${ROOT}/runs/eval_bench2drive_tfv5_tesla_shifted_se3_pre_post_220_gist_4gpu_20260831/panel}
EVALUATOR=${CODE}/scripts/schedule_single_expert_vehicle_b2d_workers_gist.sh
POLL_SEC=${POLL_SEC:-30}
GPU_ORDER_TEXT=${GPU_ORDER_TEXT:-"0 1"}

mkdir -p "${RUN_DIR}"
exec 9>"${RUN_DIR}/transfer_wait_scheduler.lock"
flock -n 9 || { echo 'TFv5 reproduction evaluation scheduler is already active'; exit 0; }
exec > >(tee -a "${RUN_DIR}/transfer_wait_scheduler.log") 2>&1
status() { printf '[%s] %s\n' "$(date --iso-8601=seconds)" "$*"; }

status "WAIT model transfer=${MODEL_DIR}/TRANSFER_COMPLETE"
while [[ ! -e "${MODEL_DIR}/TRANSFER_COMPLETE" ]]; do sleep "${POLL_SEC}"; done
for required in "${MODEL_DIR}/config.json" "${MODEL_DIR}/model_0030_0.pth" \
  "${MODEL_DIR}/model_0030_1.pth" "${MODEL_DIR}/model_0030_2.pth"; do
  [[ -s "${required}" ]] || { status "missing model input=${required}"; exit 2; }
done

valid_routes() {
  local count=0 file
  for file in "${BLOCKING_EVAL}"/queue/done/*.done; do
    [[ -e "${file}" ]] || continue
    grep -qx 'result=valid' "${file}" && count=$((count + 1))
  done
  printf '%d\n' "${count}"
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

cat > "${RUN_DIR}/MANIFEST.txt" <<EOF
condition=reproduced TFv5 3-seed ensemble + Tesla Model 3 + shifted camera/LiDAR
training_dataset=Tesla shifted camera/LiDAR, 412 routes, 50,696 frames (3.52h)
team_config=${MODEL_DIR}
adapter=none
routes=Bench2Drive220 official panel
gpus=${GPU_ORDER_TEXT} dynamic queue
EOF
status 'LAUNCH B2D220 after transfer and GPU release'
env TRAIN_RUN="${SENSOR_RUN}" PANEL_DIR="${PANEL_DIR}" RUN_DIR="${RUN_DIR}" \
  TEAM_CONFIG="${MODEL_DIR}" EVAL_VARIANT=native EVAL_STAGE=sensor_only \
  EGO_VEHICLE_MODEL=vehicle.tesla.model3 GPU_ORDER_TEXT="${GPU_ORDER_TEXT}" EXPECTED_TASKS=220 \
  bash "${EVALUATOR}"

[[ -e "${RUN_DIR}/ALL_EVAL_COMPLETE" ]] || { status 'evaluation ended without completion marker'; exit 3; }
status 'COMPLETE B2D220 valid=220/220'
