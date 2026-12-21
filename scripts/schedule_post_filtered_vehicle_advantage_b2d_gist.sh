#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-/home/jovyan/dataset/byeongjae}
CODE=${CODE:-/home/jovyan/teach2drive/workspace/teach2drive_adapter_tesla_helper_20260826}
PY=${PY:-/home/jovyan_venv/.venv/torch2.3.0-py3.10-cuda11.8/bin/python}
WAIT_RUN=${WAIT_RUN:-${ROOT}/runs/eval_bench2drive_tfv5_tesla_sensor_post_filtered_expert_vehicle_220_gist_2gpu_20260904}
SENSOR_RUN=${SENSOR_RUN:-${ROOT}/runs/tesla_disentangled_sensor_feature_3h_v1_20260831}
FILTERED_RUN=${FILTERED_RUN:-${ROOT}/runs/tesla_single_filtered_expert_trajectory_vehicle_sensor_post_3h_v1_20260904}
FILTERED_CHECKPOINT=${FILTERED_CHECKPOINT:-${FILTERED_RUN}/train/best_model.pt}
ADVANTAGE_RUN=${ADVANTAGE_RUN:-${ROOT}/runs/tesla_advantage_filtered_behavior_sensor_only_3h_v2_20260904}
ADVANTAGE_CHECKPOINT=${ADVANTAGE_CHECKPOINT:-${ADVANTAGE_RUN}/train/best_model.pt}
RUN_DIR=${RUN_DIR:-${ROOT}/runs/eval_bench2drive_tfv5_tesla_sensor_post_filtered_vehicle_advantage_behavior_v2_220_gist_2gpu_20260905}
PANEL_DIR=${PANEL_DIR:-${ROOT}/runs/eval_bench2drive_tfv5_tesla_shifted_se3_pre_post_220_gist_4gpu_20260831/panel}
AGENT=${AGENT:-${CODE}/scripts/tfpp_ensemble_sensor_post_filtered_vehicle_advantage_behavior_bench2drive_agent.py}
EVALUATOR=${EVALUATOR:-${CODE}/scripts/schedule_single_expert_vehicle_b2d_workers_gist.sh}
GPU_ORDER_TEXT=${GPU_ORDER_TEXT:-"2 3"}
POLL_SEC=${POLL_SEC:-20}

mkdir -p "${RUN_DIR}"
exec 9>"${RUN_DIR}/reservation_scheduler.lock"
flock -n 9 || { echo 'reservation scheduler already active'; exit 0; }
exec > >(tee -a "${RUN_DIR}/reservation_scheduler.log") 2>&1
status() { printf '[%s] %s\n' "$(date --iso-8601=seconds)" "$*"; }

valid_count() {
  local count=0 done
  for done in "${WAIT_RUN}"/queue/done/*.done; do
    [[ -e "${done}" ]] || continue
    grep -q '^result=valid$' "${done}" && count=$((count + 1))
  done
  printf '%d\n' "${count}"
}

status "WAIT source evaluation=${WAIT_RUN} valid=$(valid_count)/220"
while [[ ! -e "${WAIT_RUN}/ALL_EVAL_COMPLETE" ]] || (( $(valid_count) < 220 )); do
  sleep "${POLL_SEC}"
done

for required in "${PY}" "${FILTERED_CHECKPOINT}" "${ADVANTAGE_CHECKPOINT}" \
  "${AGENT}" "${EVALUATOR}" "${PANEL_DIR}/tasks.tsv"; do
  [[ -s "${required}" ]] || { status "missing=${required}"; exit 2; }
done

"${PY}" - "${FILTERED_CHECKPOINT}" "${ADVANTAGE_CHECKPOINT}" <<'PY'
import sys
import torch

filtered = torch.load(sys.argv[1], map_location="cpu").get("metadata", {})
advantage = torch.load(sys.argv[2], map_location="cpu").get("metadata", {})
assert filtered.get("mode") == "tfv5_single_post_ensemble_expert_trajectory_vehicle_adapter"
assert filtered.get("upstream") == "sensor_post"
assert filtered.get("args", {}).get("teacher_mode") == "agreement_filtered"
assert advantage.get("mode") == "tfv5_single_advantage_filtered_expert_behavior_adapter_v1"
assert advantage.get("upstream") == "sensor_only"
assert advantage.get("post_adapter") is False
print("stack checkpoint validation PASS", flush=True)
PY

{
  printf 'condition=Sensor + Post + Filtered Vehicle + Advantage Behavior\n'
  printf 'ego_vehicle=vehicle.tesla.model3\n'
  printf 'sensor_rig=shifted_camera_shifted_lidar\n'
  printf 'base_model=official_all_towns_tfv5_3member_ensemble\n'
  printf 'sensor_post_run=%s\n' "${SENSOR_RUN}"
  printf 'filtered_vehicle_checkpoint=%s\n' "${FILTERED_CHECKPOINT}"
  printf 'advantage_behavior_checkpoint=%s\n' "${ADVANTAGE_CHECKPOINT}"
  printf 'adapter_order=ensemble_mean_then_filtered_vehicle_then_advantage_behavior_then_native_pid\n'
  printf 'routes=Bench2Drive220_v0.0.3\n'
  printf 'gpus=%s\n' "${GPU_ORDER_TEXT}"
} > "${RUN_DIR}/MANIFEST.txt"
date --iso-8601=seconds > "${RUN_DIR}/STARTED"

status "LAUNCH GPUs=${GPU_ORDER_TEXT}"
exec env \
  TRAIN_RUN="${SENSOR_RUN}" PANEL_DIR="${PANEL_DIR}" RUN_DIR="${RUN_DIR}" \
  GPU_ORDER_TEXT="${GPU_ORDER_TEXT}" EXPECTED_TASKS=220 \
  EVAL_VARIANT=native EVAL_STAGE=post \
  EGO_VEHICLE_MODEL=vehicle.tesla.model3 \
  NATIVE_TEAM_AGENT="${AGENT}" \
  TFPP_SENSOR_POST_TRAIN_RUN="${SENSOR_RUN}" \
  TFPP_SENSOR_POST_FILTERED_VEHICLE_CHECKPOINT="${FILTERED_CHECKPOINT}" \
  TFPP_ADVANTAGE_BEHAVIOR_CHECKPOINT="${ADVANTAGE_CHECKPOINT}" \
  bash "${EVALUATOR}"
