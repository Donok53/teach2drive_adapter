#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-/home/jovyan/dataset/byeongjae}
CODE=${CODE:-/home/jovyan/teach2drive/workspace/teach2drive_adapter_tesla_helper_20260826}
PY=${PY:-/home/jovyan_venv/.venv/torch2.3.0-py3.10-cuda11.8/bin/python}
SENSOR_CACHE_RUN=${SENSOR_CACHE_RUN:-${ROOT}/runs/tesla_single_expert_trajectory_vehicle_sensor_only_3h_v1_20260903}
EVAL_SENSOR_RUN=${EVAL_SENSOR_RUN:-${ROOT}/runs/tesla_disentangled_sensor_feature_3h_v1_20260831}
TRAIN_RUN_NAME=${TRAIN_RUN_NAME:-tesla_previous_sensor_state_intent_vehicle_3h_v2_gist_20260908}
TRAIN_RUN=${ROOT}/runs/${TRAIN_RUN_NAME}
EVAL_RUN_NAME=${EVAL_RUN_NAME:-eval_bench2drive_tfv5_tesla_previous_sensor_state_intent_vehicle_220_gist_4gpu_20260908}
EVAL_RUN=${ROOT}/runs/${EVAL_RUN_NAME}
VEHICLE_CHECKPOINT=${TRAIN_RUN}/train/state_intent_vehicle/best_model.pt
PANEL_DIR=${PANEL_DIR:-${ROOT}/runs/eval_bench2drive_tfv5_tesla_shifted_se3_pre_post_220_gist_4gpu_20260831/panel}

mkdir -p "${TRAIN_RUN}/logs" "${EVAL_RUN}"
echo $$ > "${TRAIN_RUN}/PIPELINE.pid"
trap 'rm -f "${TRAIN_RUN}/PIPELINE.pid"' EXIT

RUN_NAME="${TRAIN_RUN_NAME}" SENSOR_RUN="${SENSOR_CACHE_RUN}" GPU=0 \
  bash "${CODE}/scripts/run_state_intent_vehicle_training_gist.sh"

"${PY}" - "${VEHICLE_CHECKPOINT}" <<'PY'
import sys
import torch
checkpoint = torch.load(sys.argv[1], map_location="cpu")
metadata = checkpoint.get("metadata", {})
assert metadata.get("mode") == "tfv5_single_post_ensemble_expert_trajectory_vehicle_adapter"
assert metadata.get("upstream") == "sensor_only"
assert metadata.get("args", {}).get("teacher_mode") == "state_intent_selective"
report = metadata.get("agreement_report", {})
assert report.get("gate_semantics", "").startswith("soft correction need")
print(
    "validated state-intent checkpoint: "
    f"epoch={checkpoint.get('epoch')} selected={report.get('matched_fraction')} "
    f"gate_target={report.get('mean_selected_gate_target')}"
)
PY

date --iso-8601=seconds > "${EVAL_RUN}/EVAL_QUEUED"
TRAIN_RUN="${EVAL_SENSOR_RUN}" \
PANEL_DIR="${PANEL_DIR}" \
SINGLE_VEHICLE_RUN="${TRAIN_RUN}/train/state_intent_vehicle" \
SINGLE_VEHICLE_CHECKPOINT="${VEHICLE_CHECKPOINT}" \
RUN_DIR="${EVAL_RUN}" \
GPU_ORDER_TEXT="0 1 2 3" \
EVAL_VARIANT=disentangled \
EVAL_STAGE=single_vehicle \
EGO_VEHICLE_MODEL=vehicle.tesla.model3 \
EXPECTED_TASKS=220 \
bash "${CODE}/scripts/schedule_single_expert_vehicle_b2d_workers_gist.sh"
