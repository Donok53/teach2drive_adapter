#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-/home/jovyan/dataset/byeongjae}
CODE=${CODE:-/home/jovyan/teach2drive/workspace/teach2drive_adapter_tesla_helper_20260826}
PY=${PY:-/home/jovyan_venv/.venv/torch2.3.0-py3.10-cuda11.8/bin/python}
SENSOR_RUN=${SENSOR_RUN:-${ROOT}/runs/tesla_disentangled_sensor_feature_3h_v1_20260831}
BEHAVIOR_RUN=${BEHAVIOR_RUN:-${ROOT}/runs/tesla_advantage_filtered_behavior_sensor_only_3h_v2_20260904}
CHECKPOINT=${CHECKPOINT:-${BEHAVIOR_RUN}/train/best_model.pt}
RUN_DIR=${RUN_DIR:-${ROOT}/runs/eval_bench2drive_tfv5_tesla_sensor_advantage_behavior_v2_220_gist_2gpu_20260905}
PANEL_DIR=${PANEL_DIR:-${ROOT}/runs/eval_bench2drive_tfv5_tesla_shifted_se3_pre_post_220_gist_4gpu_20260831/panel}
AGENT=${AGENT:-${CODE}/scripts/tfpp_ensemble_sensor_advantage_behavior_bench2drive_agent.py}
SCHEDULER=${SCHEDULER:-${CODE}/scripts/schedule_single_expert_vehicle_b2d_workers_gist.sh}
GPU_ORDER_TEXT=${GPU_ORDER_TEXT:-"0 1"}

for required in "${PY}" "${CHECKPOINT}" "${AGENT}" "${SCHEDULER}" \
  "${PANEL_DIR}/tasks.tsv"; do
  [[ -s "${required}" ]] || { echo "missing: ${required}" >&2; exit 2; }
done

"${PY}" - "${CHECKPOINT}" <<'PY'
import sys
import torch

checkpoint = torch.load(sys.argv[1], map_location="cpu")
metadata = checkpoint.get("metadata", {})
assert metadata.get("mode") == "tfv5_single_advantage_filtered_expert_behavior_adapter_v1"
assert metadata.get("upstream") == "sensor_only"
assert metadata.get("post_adapter") is False
assert metadata.get("single_after_ensemble") is True
print(
    f"checkpoint PASS epoch={checkpoint.get('epoch')} "
    f"selection={checkpoint.get('selection'):.6f}",
    flush=True,
)
PY

mkdir -p "${RUN_DIR}"
{
  printf 'condition=Sensor Adapter + Advantage-filtered Expert Behavior Adapter\n'
  printf 'ego_vehicle=vehicle.tesla.model3\n'
  printf 'sensor_rig=shifted_camera_shifted_lidar\n'
  printf 'base_model=official_all_towns_tfv5_3member_ensemble\n'
  printf 'sensor_run=%s\n' "${SENSOR_RUN}"
  printf 'post_adapter=disabled\n'
  printf 'behavior_checkpoint=%s\n' "${CHECKPOINT}"
  printf 'teacher=continuous_same_intent_confidence_weighted_tesla_expert\n'
  printf 'routes=Bench2Drive220_v0.0.3\n'
  printf 'gpus=%s\n' "${GPU_ORDER_TEXT}"
} > "${RUN_DIR}/MANIFEST.txt"
date --iso-8601=seconds > "${RUN_DIR}/STARTED"

exec env \
  TRAIN_RUN="${SENSOR_RUN}" PANEL_DIR="${PANEL_DIR}" RUN_DIR="${RUN_DIR}" \
  GPU_ORDER_TEXT="${GPU_ORDER_TEXT}" EXPECTED_TASKS=220 \
  EVAL_VARIANT=native EVAL_STAGE=sensor_only \
  EGO_VEHICLE_MODEL=vehicle.tesla.model3 \
  NATIVE_TEAM_AGENT="${AGENT}" \
  TFPP_ADVANTAGE_SENSOR_TRAIN_RUN="${SENSOR_RUN}" \
  TFPP_ADVANTAGE_BEHAVIOR_CHECKPOINT="${CHECKPOINT}" \
  bash "${SCHEDULER}"
