#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-/home/jovyan/dataset/byeongjae}
CODE=${CODE:-/home/jovyan/teach2drive/workspace/teach2drive_adapter_tesla_helper_20260826}
PY=${PY:-/home/jovyan_venv/.venv/torch2.3.0-py3.10-cuda11.8/bin/python}
DATASET=${DATASET:-${ROOT}/datasets/pdm_lite_tesla_scenario_balanced_paired_rgb_lidar_3h_v1}
CANONICAL_RUN=${CANONICAL_RUN:-${ROOT}/runs/tesla_se3_placement_ablation_scenario_balanced_3h_v1_20260830}
SENSOR_CACHE_RUN=${SENSOR_CACHE_RUN:-${ROOT}/runs/tesla_single_expert_trajectory_vehicle_sensor_only_3h_v1_20260903}
RUN_NAME=${RUN_NAME:-tesla_previous_sensor_strict_dynamics_control_residual_3h_v2_gist_20260908}
RUN=${ROOT}/runs/${RUN_NAME}
GPU=${GPU:-0}
EPOCHS=${EPOCHS:-80}
AUDIT_ONLY=${AUDIT_ONLY:-0}
MODELS=(model_0030_1 model_0030_0 model_0030_2)

for required in "${PY}" "${DATASET}/data"; do
  [[ -e "${required}" ]] || { echo "missing prerequisite: ${required}" >&2; exit 2; }
done
for model in "${MODELS[@]}"; do
  [[ -e "${SENSOR_CACHE_RUN}/cache/${model}/CACHE_COMPLETE" ]] || exit 2
  [[ -e "${CANONICAL_RUN}/cache/${model}/CACHE_COMPLETE" ]] || exit 2
done

suffix=control_residual
[[ "${AUDIT_ONLY}" == 0 ]] || suffix=selector_audit
output=${RUN}/train/${suffix}
mkdir -p "${RUN}/logs" "${output}"
extra=()
[[ "${AUDIT_ONLY}" == 0 ]] || extra+=(--audit-only)
export PYTHONPATH="${CODE}:${PYTHONPATH:-}" PYTHONUNBUFFERED=1
CUDA_VISIBLE_DEVICES="${GPU}" "${PY}" -u \
  -m teach2drive_adapter.train_segment_control_residual_adapter \
  --member-cache "${SENSOR_CACHE_RUN}/cache/model_0030_1" \
  --member-cache "${SENSOR_CACHE_RUN}/cache/model_0030_0" \
  --member-cache "${SENSOR_CACHE_RUN}/cache/model_0030_2" \
  --canonical-cache "${CANONICAL_RUN}/cache/model_0030_1/target" \
  --canonical-cache "${CANONICAL_RUN}/cache/model_0030_0/target" \
  --canonical-cache "${CANONICAL_RUN}/cache/model_0030_2/target" \
  --pdm-dual-root "${DATASET}/data" \
  --output "${output}" \
  --selector-mode strict_dynamics_v2 \
  --minimum-consecutive-frames 12 \
  --maximum-steer-residual 0.08 \
  --maximum-throttle-residual 0.15 \
  --maximum-brake-residual 0.50 \
  --batch-size 1024 --num-workers 4 --epochs "${EPOCHS}" \
  "${extra[@]}" \
  2>&1 | tee "${RUN}/logs/${suffix}.log"

if [[ "${AUDIT_ONLY}" == 0 ]]; then
  [[ -s "${output}/best_model.pt" && -e "${output}/TRAIN_COMPLETE" ]]
  sha256sum "${output}/best_model.pt" > "${RUN}/control_residual_sha256.txt"
  touch "${RUN}/ALL_TRAIN_COMPLETE"
fi
