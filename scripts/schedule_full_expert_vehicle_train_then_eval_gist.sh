#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-/home/jovyan/dataset/byeongjae}
CODE=${CODE:-/home/jovyan/teach2drive/workspace/teach2drive_adapter_tesla_helper_20260826}
TRAIN_RUN_NAME=${TRAIN_RUN_NAME:-tesla_single_full_expert_trajectory_vehicle_sensor_only_3h_v1_20260903}
TRAIN_RUN=${ROOT}/runs/${TRAIN_RUN_NAME}
CACHE_RUN=${CACHE_RUN:-${ROOT}/runs/tesla_single_expert_trajectory_vehicle_sensor_only_3h_v1_20260903}
EVAL_RUN=${EVAL_RUN:-${ROOT}/runs/eval_bench2drive_tfv5_tesla_sensor_full_expert_vehicle_220_gist_4gpu_20260903}
SENSOR_RUN=${SENSOR_RUN:-${ROOT}/runs/tesla_disentangled_sensor_feature_3h_v1_20260831}
PANEL_DIR=${PANEL_DIR:-${ROOT}/runs/eval_bench2drive_tfv5_tesla_shifted_se3_pre_post_220_gist_4gpu_20260831/panel}
TRAINER=${CODE}/scripts/run_tesla_single_expert_trajectory_vehicle_train_gist.sh
EVALUATOR=${CODE}/scripts/schedule_single_expert_vehicle_b2d_workers_gist.sh
GPU_ID=${GPU_ID:-0}
MAX_TRAIN_ATTEMPTS=${MAX_TRAIN_ATTEMPTS:-3}

mkdir -p "${TRAIN_RUN}" "${EVAL_RUN}"
exec 9>"${TRAIN_RUN}/full_expert_pipeline.lock"
flock -n 9 || { echo 'full-expert pipeline is already active'; exit 0; }
exec > >(tee -a "${TRAIN_RUN}/full_expert_pipeline.log") 2>&1

status() { printf '[%s] %s\n' "$(date --iso-8601=seconds)" "$*"; }

if [[ ! -e "${TRAIN_RUN}/ALL_TRAIN_COMPLETE" ]]; then
  complete=0
  for ((attempt=1; attempt<=MAX_TRAIN_ATTEMPTS; attempt++)); do
    status "TRAIN launch attempt=${attempt}/${MAX_TRAIN_ATTEMPTS} gpu=${GPU_ID} teacher=all_expert"
    if env RUN_NAME="${TRAIN_RUN_NAME}" CACHE_RUN="${CACHE_RUN}" GPU_IDS="${GPU_ID}" \
      TEACHER_MODE=all_expert bash "${TRAINER}"; then
      complete=1
      break
    fi
    status "TRAIN attempt=${attempt} failed; retrying from reusable caches"
    sleep 20
  done
  (( complete == 1 )) || { status 'TRAIN failed after retries'; exit 4; }
fi

[[ -s "${TRAIN_RUN}/train/best_model.pt" && -e "${TRAIN_RUN}/ALL_TRAIN_COMPLETE" ]] || {
  status 'TRAIN completion markers/checkpoint missing'; exit 5;
}
status 'TRAIN complete; launching Bench2Drive220 on GPUs 0 1 2 3'

env TRAIN_RUN="${SENSOR_RUN}" PANEL_DIR="${PANEL_DIR}" \
  SINGLE_VEHICLE_RUN="${TRAIN_RUN}" RUN_DIR="${EVAL_RUN}" \
  GPU_ORDER_TEXT="0 1 2 3" EXPECTED_TASKS=220 \
  bash "${EVALUATOR}"

[[ -e "${EVAL_RUN}/ALL_EVAL_COMPLETE" ]] || { status 'EVAL ended without completion marker'; exit 6; }
status 'PIPELINE complete train=1/1 eval=220/220'
