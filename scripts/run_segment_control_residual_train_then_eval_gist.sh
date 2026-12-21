#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-/home/jovyan/dataset/byeongjae}
CODE=${CODE:-/home/jovyan/teach2drive/workspace/teach2drive_adapter_tesla_helper_20260826}
PY=${PY:-/home/jovyan_venv/.venv/torch2.3.0-py3.10-cuda11.8/bin/python}
TRAIN_RUN_NAME=${TRAIN_RUN_NAME:-tesla_previous_sensor_segment_control_residual_3h_v1_gist_20260908}
TRAIN_RUN=${ROOT}/runs/${TRAIN_RUN_NAME}
EVAL_SENSOR_RUN=${EVAL_SENSOR_RUN:-${ROOT}/runs/tesla_disentangled_sensor_feature_3h_v1_20260831}
EVAL_RUN_NAME=${EVAL_RUN_NAME:-eval_bench2drive_tfv5_tesla_previous_sensor_segment_control_residual_220_gist_4gpu_20260908}
EVAL_RUN=${ROOT}/runs/${EVAL_RUN_NAME}
CHECKPOINT=${TRAIN_RUN}/train/control_residual/best_model.pt
PANEL_DIR=${PANEL_DIR:-${ROOT}/runs/eval_bench2drive_tfv5_tesla_shifted_se3_pre_post_220_gist_4gpu_20260831/panel}

mkdir -p "${TRAIN_RUN}/logs" "${EVAL_RUN}"
echo $$ > "${TRAIN_RUN}/PIPELINE.pid"
trap 'rm -f "${TRAIN_RUN}/PIPELINE.pid"' EXIT

RUN_NAME="${TRAIN_RUN_NAME}" GPU=0 \
  bash "${CODE}/scripts/run_segment_control_residual_training_gist.sh"

"${PY}" - "${CHECKPOINT}" <<'PY'
import sys, torch
p = torch.load(sys.argv[1], map_location="cpu")
assert p["metadata"]["mode"] == "tfv5_post_pid_segment_control_residual"
assert p["metadata"]["upstream"] == "previous_sensor_only"
assert p["metadata"]["single_after_ensemble_and_pid"] is True
print(f"validated control residual epoch={p['epoch']} selection={p['selection']:.6f}")
PY

date --iso-8601=seconds > "${EVAL_RUN}/EVAL_QUEUED"
TRAIN_RUN="${EVAL_SENSOR_RUN}" \
PANEL_DIR="${PANEL_DIR}" \
CONTROL_RESIDUAL_RUN="${TRAIN_RUN}" \
CONTROL_RESIDUAL_CHECKPOINT="${CHECKPOINT}" \
RUN_DIR="${EVAL_RUN}" \
GPU_ORDER_TEXT="0 1 2 3" \
EVAL_VARIANT=disentangled \
EVAL_STAGE=control_residual \
EGO_VEHICLE_MODEL=vehicle.tesla.model3 \
EXPECTED_TASKS=220 \
bash "${CODE}/scripts/schedule_single_expert_vehicle_b2d_workers_gist.sh"
