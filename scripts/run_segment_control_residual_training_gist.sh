#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-/home/jovyan/dataset/byeongjae}
CODE=${CODE:-/home/jovyan/teach2drive/workspace/teach2drive_adapter_tesla_helper_20260826}
PY=${PY:-/home/jovyan_venv/.venv/torch2.3.0-py3.10-cuda11.8/bin/python}
DATASET=${DATASET:-${ROOT}/datasets/pdm_lite_tesla_scenario_balanced_paired_rgb_lidar_3h_v1}
CANONICAL_RUN=${CANONICAL_RUN:-${ROOT}/runs/tesla_se3_placement_ablation_scenario_balanced_3h_v1_20260830}
SENSOR_CACHE_RUN=${SENSOR_CACHE_RUN:-${ROOT}/runs/tesla_single_expert_trajectory_vehicle_sensor_only_3h_v1_20260903}
RUN_NAME=${RUN_NAME:-tesla_previous_sensor_segment_control_residual_3h_v1_gist_20260908}
RUN=${ROOT}/runs/${RUN_NAME}
GPU=${GPU:-0}
EPOCHS=${EPOCHS:-80}
MODELS=(model_0030_1 model_0030_0 model_0030_2)

for required in "${PY}" "${DATASET}/data"; do
  [[ -e "${required}" ]] || { echo "missing prerequisite: ${required}" >&2; exit 2; }
done
for model in "${MODELS[@]}"; do
  [[ -e "${SENSOR_CACHE_RUN}/cache/${model}/CACHE_COMPLETE" ]] || {
    echo "incomplete sensor cache: ${model}" >&2; exit 2;
  }
  [[ -e "${CANONICAL_RUN}/cache/${model}/CACHE_COMPLETE" ]] || {
    echo "incomplete canonical cache: ${model}" >&2; exit 2;
  }
done

output=${RUN}/train/control_residual
mkdir -p "${RUN}/logs" "${output}"
if [[ -e "${output}/TRAIN_COMPLETE" ]]; then
  echo "control residual already complete: ${output}"
  exit 0
fi
{
  printf 'created_at=%s\n' "$(date --iso-8601=seconds)"
  printf 'architecture=previous_sensor_x3_then_ensemble_then_native_pid_then_single_control_residual\n'
  printf 'teacher=tesla_expert_steer_throttle_brake\n'
  printf 'selection=state_intent_stable_segment_min8_frames\n'
  printf 'behavior_balance=straight_turn_stop_interaction\n'
  printf 'post_adapter=disabled\nvehicle_adapter=single_after_native_pid\n'
  printf 'epochs=%s\n' "${EPOCHS}"
} > "${RUN}/training_manifest.txt"

export PYTHONPATH="${CODE}:${PYTHONPATH:-}" PYTHONUNBUFFERED=1
echo $$ > "${RUN}/TRAIN.pid"
trap 'rm -f "${RUN}/TRAIN.pid"' EXIT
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
  --minimum-consecutive-frames 8 \
  --batch-size 1024 --num-workers 4 --epochs "${EPOCHS}" \
  2>&1 | tee "${RUN}/logs/train_control_residual.log"

[[ -s "${output}/best_model.pt" && -e "${output}/TRAIN_COMPLETE" ]]
sha256sum "${output}/best_model.pt" > "${RUN}/control_residual_sha256.txt"
touch "${RUN}/ALL_TRAIN_COMPLETE"
echo "ALL_TRAIN_COMPLETE control_residual"
