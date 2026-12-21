#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-/home/jovyan/dataset/byeongjae}
CODE=${CODE:-/home/jovyan/teach2drive/workspace/teach2drive_adapter_tesla_helper_20260826}
PY=${PY:-/home/jovyan_venv/.venv/torch2.3.0-py3.10-cuda11.8/bin/python}
TRAIN_RUN=${TRAIN_RUN:-${ROOT}/runs/tesla_single_filtered_expert_trajectory_vehicle_sensor_post_3h_v1_20260904}
SENSOR_RUN=${SENSOR_RUN:-${ROOT}/runs/tesla_disentangled_sensor_feature_3h_v1_20260831}
RUN_DIR=${RUN_DIR:-${ROOT}/runs/eval_bench2drive_tfv5_tesla_sensor_post_filtered_expert_vehicle_220_gist_2gpu_20260904}
PANEL_DIR=${PANEL_DIR:-${ROOT}/runs/eval_bench2drive_tfv5_tesla_shifted_se3_pre_post_220_gist_4gpu_20260831/panel}
TEAM_CONFIG=${TEAM_CONFIG:-/home/jovyan/teach2drive/checkpoints/transfuserpp/pretrained_models/all_towns}
EVALUATOR=${CODE}/scripts/schedule_single_expert_vehicle_b2d_workers_gist.sh
AGENT=${CODE}/scripts/tfpp_ensemble_sensor_post_filtered_expert_vehicle_bench2drive_agent.py
GPU_ORDER_TEXT=${GPU_ORDER_TEXT:-"2 3"}
POLL_SEC=${POLL_SEC:-20}

mkdir -p "${RUN_DIR}"
exec 9>"${RUN_DIR}/post_filtered_eval_scheduler.lock"
flock -n 9 || { echo 'Sensor+Post+filtered Vehicle evaluation scheduler already active'; exit 0; }
exec > >(tee -a "${RUN_DIR}/post_filtered_eval_scheduler.log") 2>&1
status() { printf '[%s] %s\n' "$(date --iso-8601=seconds)" "$*"; }

status "WAIT training=${TRAIN_RUN}/ALL_TRAIN_COMPLETE"
while [[ ! -e "${TRAIN_RUN}/ALL_TRAIN_COMPLETE" ]]; do sleep "${POLL_SEC}"; done
checkpoint=${TRAIN_RUN}/train/best_model.pt
[[ -s "${checkpoint}" ]] || { status "missing checkpoint=${checkpoint}"; exit 2; }
[[ -s "${AGENT}" ]] || { status "missing agent=${AGENT}"; exit 2; }

"${PY}" - "${checkpoint}" <<'PY'
import sys
import torch

checkpoint = torch.load(sys.argv[1], map_location="cpu")
metadata = checkpoint.get("metadata", {})
assert metadata.get("mode") == "tfv5_single_post_ensemble_expert_trajectory_vehicle_adapter"
assert metadata.get("upstream") == "sensor_post"
assert metadata.get("args", {}).get("teacher_mode") == "agreement_filtered"
print("checkpoint validation PASS: sensor_post + agreement_filtered", flush=True)
PY

{
  printf 'condition=Sensor Adapter + Post Adapter + filtered-expert Vehicle Adapter\n'
  printf 'ego_vehicle=vehicle.tesla.model3\n'
  printf 'sensor_rig=shifted_camera_shifted_lidar\n'
  printf 'base_model=official_all_towns_tfv5_3member_ensemble\n'
  printf 'sensor_post_run=%s\n' "${SENSOR_RUN}"
  printf 'vehicle_checkpoint=%s\n' "${checkpoint}"
  printf 'teacher=agreement_filtered_tesla_expert_route_and_target_speed\n'
  printf 'routes=Bench2Drive220_v0.0.3\n'
  printf 'gpus=%s\n' "${GPU_ORDER_TEXT}"
} > "${RUN_DIR}/MANIFEST.txt"

status "LAUNCH B2D220 GPUs=${GPU_ORDER_TEXT}"
env \
  TRAIN_RUN="${SENSOR_RUN}" PANEL_DIR="${PANEL_DIR}" RUN_DIR="${RUN_DIR}" \
  TEAM_CONFIG="${TEAM_CONFIG}" GPU_ORDER_TEXT="${GPU_ORDER_TEXT}" EXPECTED_TASKS=220 \
  EVAL_VARIANT=native EVAL_STAGE=post EGO_VEHICLE_MODEL=vehicle.tesla.model3 \
  NATIVE_TEAM_AGENT="${AGENT}" TFPP_SENSOR_POST_TRAIN_RUN="${SENSOR_RUN}" \
  TFPP_SENSOR_POST_FILTERED_VEHICLE_CHECKPOINT="${checkpoint}" \
  bash "${EVALUATOR}"

[[ -e "${RUN_DIR}/ALL_EVAL_COMPLETE" ]] || {
  status 'evaluation ended without ALL_EVAL_COMPLETE'
  exit 3
}
status 'COMPLETE B2D220 valid=220/220'
