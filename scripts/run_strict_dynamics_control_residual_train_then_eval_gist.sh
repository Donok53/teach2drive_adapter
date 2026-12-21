#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-/home/jovyan/dataset/byeongjae}
CODE=${CODE:-/home/jovyan/teach2drive/workspace/teach2drive_adapter_tesla_helper_20260826}
PY=${PY:-/home/jovyan_venv/.venv/torch2.3.0-py3.10-cuda11.8/bin/python}
TRAIN_RUN_NAME=${TRAIN_RUN_NAME:-tesla_previous_sensor_strict_dynamics_control_residual_3h_v2_gist_20260908}
TRAIN_RUN=${ROOT}/runs/${TRAIN_RUN_NAME}
EVAL_SENSOR_RUN=${EVAL_SENSOR_RUN:-${ROOT}/runs/tesla_disentangled_sensor_feature_3h_v1_20260831}
EVAL_RUN_NAME=${EVAL_RUN_NAME:-eval_bench2drive_tfv5_tesla_previous_sensor_strict_dynamics_control_residual_220_gist_4gpu_20260908}
EVAL_RUN=${ROOT}/runs/${EVAL_RUN_NAME}
CHECKPOINT=${TRAIN_RUN}/train/control_residual/best_model.pt
PANEL_DIR=${PANEL_DIR:-${ROOT}/runs/eval_bench2drive_tfv5_tesla_shifted_se3_pre_post_220_gist_4gpu_20260831/panel}

mkdir -p "${TRAIN_RUN}/logs" "${EVAL_RUN}"
echo $$ > "${TRAIN_RUN}/PIPELINE.pid"
trap 'rm -f "${TRAIN_RUN}/PIPELINE.pid"' EXIT

# Audit once before training.  Reject both a nearly empty selector and the
# previous overly broad regime.
RUN_NAME="${TRAIN_RUN_NAME}" GPU=0 AUDIT_ONLY=1 \
  bash "${CODE}/scripts/run_strict_dynamics_control_residual_training_gist.sh"
"${PY}" - "${TRAIN_RUN}/train/selector_audit/metadata.json" <<'PY'
import json, sys
p=json.load(open(sys.argv[1], encoding="utf-8"))
fraction=float(p["selected_fraction"])
selected=int(p["selection_report"]["matched"])
turn=int(p["selection_report"].get("selected_turn", 0))
interaction=int(p["selection_report"].get("selected_interaction", 0))
if not (0.05 <= fraction <= 0.30 and selected >= 500 and turn >= 100 and interaction >= 500):
    raise SystemExit(
        "unsafe strict-selector retention: "
        f"selected={selected} fraction={fraction:.4f} turn={turn} interaction={interaction}"
    )
print(
    f"validated strict selector selected={selected} fraction={fraction:.4f} "
    f"turn={turn} interaction={interaction}"
)
PY

RUN_NAME="${TRAIN_RUN_NAME}" GPU=0 AUDIT_ONLY=0 EPOCHS=80 \
  bash "${CODE}/scripts/run_strict_dynamics_control_residual_training_gist.sh"
"${PY}" - "${CHECKPOINT}" <<'PY'
import sys, torch
p=torch.load(sys.argv[1], map_location="cpu")
assert p["metadata"]["mode"] == "tfv5_post_pid_strict_dynamics_control_residual"
assert p["metadata"]["residual_target_base"] == "canonical_tfv5_pid"
assert p["metadata"]["strict_runtime_safety"] is True
print(f"validated strict control residual epoch={p['epoch']} selection={p['selection']:.6f}")
PY

date --iso-8601=seconds > "${EVAL_RUN}/EVAL_QUEUED"
TRAIN_RUN="${EVAL_SENSOR_RUN}" PANEL_DIR="${PANEL_DIR}" \
CONTROL_RESIDUAL_RUN="${TRAIN_RUN}" CONTROL_RESIDUAL_CHECKPOINT="${CHECKPOINT}" \
RUN_DIR="${EVAL_RUN}" GPU_ORDER_TEXT="0 1 2 3" \
EVAL_VARIANT=disentangled EVAL_STAGE=control_residual \
EGO_VEHICLE_MODEL=vehicle.tesla.model3 EXPECTED_TASKS=220 \
bash "${CODE}/scripts/schedule_single_expert_vehicle_b2d_workers_gist.sh"
