#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-/home/jovyan/dataset/byeongjae}
CODE=${CODE:-/home/jovyan/teach2drive/workspace/teach2drive_adapter_tesla_helper_20260826}
PY=${PY:-/home/jovyan_venv/.venv/torch2.3.0-py3.10-cuda11.8/bin/python}
DATASET=${DATASET:-${ROOT}/datasets/pdm_lite_tesla_scenario_balanced_paired_rgb_lidar_3h_v1}
CANONICAL_RUN=${CANONICAL_RUN:-${ROOT}/runs/tesla_se3_placement_ablation_scenario_balanced_3h_v1_20260830}
SENSOR_RUN=${SENSOR_RUN:-${ROOT}/runs/tesla_single_expert_trajectory_vehicle_sensor_only_3h_v1_20260903}
RUN_NAME=${RUN_NAME:-tesla_previous_sensor_state_intent_vehicle_3h_v2_gist_20260908}
RUN=${ROOT}/runs/${RUN_NAME}
GPU=${GPU:-0}
EPOCHS=${EPOCHS:-80}
MODELS_IN_ORDER=(model_0030_1 model_0030_0 model_0030_2)

for required in "${PY}" "${DATASET}/data"; do
  [[ -e "${required}" ]] || { echo "missing prerequisite: ${required}" >&2; exit 2; }
done
for model in "${MODELS_IN_ORDER[@]}"; do
  [[ -e "${SENSOR_RUN}/cache/${model}/CACHE_COMPLETE" ]] || {
    echo "incomplete sensor cache: ${model}" >&2
    exit 2
  }
  [[ -e "${CANONICAL_RUN}/cache/${model}/CACHE_COMPLETE" ]] || {
    echo "incomplete canonical cache: ${model}" >&2
    exit 2
  }
done

output=${RUN}/train/state_intent_vehicle
mkdir -p "${RUN}/logs" "${output}"
if [[ -e "${output}/TRAIN_COMPLETE" ]]; then
  echo "state-and-intent Vehicle Adapter already complete: ${output}"
  exit 0
fi

{
  printf 'created_at=%s\n' "$(date --iso-8601=seconds)"
  printf 'architecture=previous_sensor_then_single_state_intent_vehicle\n'
  printf 'upstream=%s\n' "${SENSOR_RUN}"
  printf 'teacher=tesla_expert_planned_route_and_target_speed\n'
  printf 'selection=route_geometry+spatial_route+target_speed+stop_context+temporal\n'
  printf 'selection_and_gate_target=separate\n'
  printf 'heading_deg=10\ncurvature_deg=6\ntarget_speed_error=2.0\nroute_error=1.5\n'
  printf 'minimum_consecutive_frames=5\ninteraction_threshold_scale=0.75\n'
  printf 'interaction_gate_scale=0.50\nmaximum_checkpoint_residual=1.0\n'
  printf 'maximum_speed_logit_residual=1.0\nvehicle_adapter=single_after_3member_ensemble\n'
  printf 'post_adapter=disabled\nepochs=%s\n' "${EPOCHS}"
} > "${RUN}/training_manifest.txt"

export PYTHONPATH="${CODE}:${PYTHONPATH:-}" PYTHONUNBUFFERED=1
echo $$ > "${RUN}/TRAIN.pid"
trap 'rm -f "${RUN}/TRAIN.pid"' EXIT

CUDA_VISIBLE_DEVICES="${GPU}" "${PY}" -u \
  -m teach2drive_adapter.train_state_intent_selective_vehicle_adapter \
  --member-cache "${SENSOR_RUN}/cache/model_0030_1" \
  --member-cache "${SENSOR_RUN}/cache/model_0030_0" \
  --member-cache "${SENSOR_RUN}/cache/model_0030_2" \
  --canonical-cache "${CANONICAL_RUN}/cache/model_0030_1/target" \
  --canonical-cache "${CANONICAL_RUN}/cache/model_0030_0/target" \
  --canonical-cache "${CANONICAL_RUN}/cache/model_0030_2/target" \
  --pdm-dual-root "${DATASET}/data" \
  --output "${output}" --upstream sensor_only \
  --maximum-heading-error-deg 10 \
  --maximum-curvature-error-deg 6 \
  --maximum-target-speed-error 2.0 \
  --maximum-state-route-error 1.5 \
  --stop-speed-threshold 0.5 \
  --minimum-consecutive-frames 5 \
  --gate-route-need-scale 1.0 \
  --gate-speed-need-scale 2.0 \
  --interaction-threshold-scale 0.75 \
  --interaction-gate-scale 0.50 \
  --maximum-checkpoint-residual 1.0 \
  --maximum-speed-logit-residual 1.0 \
  --identity-weight 0.75 \
  --matched-identity-weight 0.25 \
  --gate-weight 0.30 \
  --batch-size 1024 --num-workers 4 \
  --epochs "${EPOCHS}" --patience 1000000 \
  2>&1 | tee "${RUN}/logs/train_state_intent_vehicle.log"

[[ -s "${output}/best_model.pt" && -e "${output}/TRAIN_COMPLETE" ]]
sha256sum "${output}/best_model.pt" > "${RUN}/state_intent_vehicle_sha256.txt"
touch "${RUN}/ALL_TRAIN_COMPLETE"
echo "ALL_TRAIN_COMPLETE state_intent_vehicle"
