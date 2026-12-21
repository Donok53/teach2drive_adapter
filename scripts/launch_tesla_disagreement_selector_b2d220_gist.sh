#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-/home/jovyan/dataset/byeongjae}
CODE=${CODE:-/home/jovyan/teach2drive/workspace/teach2drive_adapter_tesla_helper_20260826}
PY=${PY:-/home/jovyan_venv/.venv/torch2.3.0-py3.10-cuda11.8/bin/python}
SENSOR_RUN=${SENSOR_RUN:-${ROOT}/runs/tesla_disentangled_sensor_feature_3h_v1_20260831}
SELECTOR_RUN=${SELECTOR_RUN:-${ROOT}/runs/tesla_disagreement_selector_vehicle_sensor_only_3h_v1_20260905}
SELECTOR_CHECKPOINT=${SELECTOR_CHECKPOINT:-${SELECTOR_RUN}/train/best_model.pt}
FILTERED_CHECKPOINT=${FILTERED_CHECKPOINT:-${ROOT}/runs/tesla_single_expert_trajectory_vehicle_sensor_only_3h_v1_20260903/train/best_model.pt}
RUN_DIR=${RUN_DIR:-${ROOT}/runs/eval_bench2drive_tfv5_tesla_sensor_disagreement_filtered_vehicle_selector_220_gist_4gpu_20260905}
PANEL_DIR=${PANEL_DIR:-${ROOT}/runs/eval_bench2drive_tfv5_tesla_shifted_se3_pre_post_220_gist_4gpu_20260831/panel}
AGENT=${AGENT:-${CODE}/scripts/tfpp_ensemble_disagreement_filtered_vehicle_selector_bench2drive_agent.py}
SCHEDULER=${SCHEDULER:-${CODE}/scripts/schedule_single_expert_vehicle_b2d_workers_gist.sh}
GPU_ORDER_TEXT=${GPU_ORDER_TEXT:-"0 1 2 3"}

for required in "${PY}" "${SELECTOR_CHECKPOINT}" "${FILTERED_CHECKPOINT}" \
  "${AGENT}" "${SCHEDULER}" "${PANEL_DIR}/tasks.tsv"; do
  [[ -s "${required}" ]] || { echo "missing: ${required}" >&2; exit 2; }
done

"${PY}" - "${SELECTOR_CHECKPOINT}" "${FILTERED_CHECKPOINT}" <<'PY'
import sys
import torch

selector = torch.load(sys.argv[1], map_location="cpu")
filtered = torch.load(sys.argv[2], map_location="cpu")
sm = selector.get("metadata", {})
fm = filtered.get("metadata", {})
assert sm.get("mode") == "tfv5_disagreement_filtered_vehicle_selector_v1"
assert sm.get("upstream") == "sensor_only"
assert sm.get("post_adapter") is False
assert sm.get("single_after_ensemble") is True
assert int(sm.get("input_dim", -1)) == 97
assert fm.get("mode") == "tfv5_single_post_ensemble_expert_trajectory_vehicle_adapter"
assert fm.get("upstream") == "sensor_only"
print(
    f"checkpoint PASS selector_epoch={selector.get('epoch')} "
    f"selection={selector.get('selection'):.6f} "
    f"filtered_epoch={filtered.get('epoch')}",
    flush=True,
)
PY

mkdir -p "${RUN_DIR}"
{
  printf 'condition=Sensor Adapter + disagreement-aware Filtered Vehicle Selector\n'
  printf 'ego_vehicle=vehicle.tesla.model3\n'
  printf 'sensor_rig=shifted_camera_shifted_lidar\n'
  printf 'base_model=official_all_towns_tfv5_3member_ensemble\n'
  printf 'sensor_run=%s\n' "${SENSOR_RUN}"
  printf 'post_adapter=disabled\n'
  printf 'filtered_vehicle_checkpoint=%s\n' "${FILTERED_CHECKPOINT}"
  printf 'selector_checkpoint=%s\n' "${SELECTOR_CHECKPOINT}"
  printf 'selector=sensor_only_fallback_disagreement_aware_route_speed_gate\n'
  printf 'maximum_route_residual=0.5m\n'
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
  TFPP_SELECTOR_SENSOR_TRAIN_RUN="${SENSOR_RUN}" \
  TFPP_SELECTOR_FILTERED_VEHICLE_CHECKPOINT="${FILTERED_CHECKPOINT}" \
  TFPP_DISAGREEMENT_SELECTOR_CHECKPOINT="${SELECTOR_CHECKPOINT}" \
  bash "${SCHEDULER}"
