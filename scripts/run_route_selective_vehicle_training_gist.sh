#!/usr/bin/env bash
set -euo pipefail

# This is an explicit, foreground-only launcher. It can be called by a
# separate scheduler, but it never installs or backgrounds one itself.
ROOT=${ROOT:-/home/jovyan/dataset/byeongjae}
CODE=${CODE:-/home/jovyan/teach2drive/workspace/teach2drive_adapter_tesla_helper_20260826}
PY=${PY:-/home/jovyan_venv/.venv/torch2.3.0-py3.10-cuda11.8/bin/python}
DATASET=${DATASET:-${ROOT}/datasets/pdm_lite_tesla_scenario_balanced_paired_rgb_lidar_3h_v1}
CANONICAL_RUN=${CANONICAL_RUN:-${ROOT}/runs/tesla_se3_placement_ablation_scenario_balanced_3h_v1_20260830}
SENSOR_RUN=${SENSOR_RUN:-${ROOT}/runs/tesla_fixed25_sensor_selective_vehicle_3h_v1_gist_20260906}
RUN_NAME=${RUN_NAME:-tesla_fixed40_route_selective_vehicle_3h_v1_gist_20260907}
RUN=${ROOT}/runs/${RUN_NAME}
GPU=${GPU:-0}
MODELS_IN_ORDER=(model_0030_1 model_0030_0 model_0030_2)

HEADING_DEG=${HEADING_DEG:-20}
CURVATURE_DEG=${CURVATURE_DEG:-12}
STOP_SPEED=${STOP_SPEED:-0.5}
MIN_SEQUENCE=${MIN_SEQUENCE:-3}
EPOCHS=${EPOCHS:-80}

for required in "${PY}" "${DATASET}/data"; do
  [[ -e "${required}" ]] || { echo "missing prerequisite: ${required}" >&2; exit 2; }
done
for model in "${MODELS_IN_ORDER[@]}"; do
  [[ -e "${SENSOR_RUN}/cache/${model}/CACHE_COMPLETE" ]] || {
    echo "incomplete selected sensor cache: ${model}" >&2
    exit 2
  }
  [[ -e "${CANONICAL_RUN}/cache/${model}/CACHE_COMPLETE" ]] || {
    echo "incomplete canonical cache: ${model}" >&2
    exit 2
  }
done

python3 - "${SENSOR_RUN}" "${CANONICAL_RUN}" "${MODELS_IN_ORDER[@]}" <<'PY'
import json
import os
import sys
from pathlib import Path

sensor_run = Path(sys.argv[1])
canonical_run = Path(sys.argv[2])
models = sys.argv[3:]
sensor_dirs = []
canonical_dirs = []
sample_counts = []
for model in models:
    sensor = (sensor_run / "cache" / model).resolve()
    canonical = (canonical_run / "cache" / model / "target").resolve()
    metadata = json.loads((sensor / "metadata.json").read_text(encoding="utf-8"))
    checkpoint_name = Path(metadata["checkpoint"]).stem
    if checkpoint_name != model:
        raise SystemExit(
            f"sensor cache/model mismatch: directory={model} metadata={checkpoint_name}"
        )
    for key in ("camera_adapter_checkpoint", "lidar_adapter_checkpoint"):
        checkpoint = metadata.get(key, "")
        if model not in checkpoint:
            raise SystemExit(f"{key} does not belong to {model}: {checkpoint}")
    sensor_dirs.append(str(sensor))
    canonical_dirs.append(str(canonical))
    sample_counts.append(int(metadata.get("samples", 0)))

if len(set(sensor_dirs)) != len(models):
    raise SystemExit(f"sensor cache output collision: {sensor_dirs}")
if len(set(canonical_dirs)) != len(models):
    raise SystemExit(f"canonical cache output collision: {canonical_dirs}")
if not sample_counts[0] or len(set(sample_counts)) != 1:
    raise SystemExit(f"invalid/inconsistent cache sample counts: {sample_counts}")
print(
    "validated distinct read-only member caches: "
    + ", ".join(f"{model}={count}" for model, count in zip(models, sample_counts))
)
PY

output=${RUN}/train/route_selective_vehicle
mkdir -p "${RUN}/logs" "${output}"
if [[ -e "${output}/TRAIN_COMPLETE" ]]; then
  echo "route-selective Vehicle Adapter already complete: ${output}"
  exit 0
fi

{
  printf 'created_at=%s\n' "$(date --iso-8601=seconds)"
  printf 'architecture=selected_sensor_then_single_route_selective_vehicle\n'
  printf 'upstream=%s\n' "${SENSOR_RUN}"
  printf 'teacher=tesla_expert_planned_route_and_target_speed\n'
  printf 'selection=shared_route_geometry_stop_context_temporal_intent\n'
  printf 'selection_excludes=steer_distance,throttle_distance,absolute_route_l2,student_output_distance\n'
  printf 'maximum_heading_error_deg=%s\n' "${HEADING_DEG}"
  printf 'maximum_curvature_error_deg=%s\n' "${CURVATURE_DEG}"
  printf 'stop_speed_threshold=%s\n' "${STOP_SPEED}"
  printf 'minimum_consecutive_frames=%s\n' "${MIN_SEQUENCE}"
  printf 'vehicle_adapter=single_after_3member_ensemble\n'
  printf 'post_adapter=disabled\n'
  printf 'epochs=%s\n' "${EPOCHS}"
} > "${RUN}/training_manifest.txt"

export PYTHONPATH="${CODE}:${PYTHONPATH:-}" PYTHONUNBUFFERED=1
echo $$ > "${RUN}/TRAIN.pid"
trap 'rm -f "${RUN}/TRAIN.pid"' EXIT

CUDA_VISIBLE_DEVICES="${GPU}" "${PY}" -u \
  -m teach2drive_adapter.train_route_selective_vehicle_adapter \
  --member-cache "${SENSOR_RUN}/cache/model_0030_1" \
  --member-cache "${SENSOR_RUN}/cache/model_0030_0" \
  --member-cache "${SENSOR_RUN}/cache/model_0030_2" \
  --canonical-cache "${CANONICAL_RUN}/cache/model_0030_1/target" \
  --canonical-cache "${CANONICAL_RUN}/cache/model_0030_0/target" \
  --canonical-cache "${CANONICAL_RUN}/cache/model_0030_2/target" \
  --pdm-dual-root "${DATASET}/data" \
  --output "${output}" \
  --upstream sensor_only \
  --maximum-heading-error-deg "${HEADING_DEG}" \
  --maximum-curvature-error-deg "${CURVATURE_DEG}" \
  --stop-speed-threshold "${STOP_SPEED}" \
  --minimum-consecutive-frames "${MIN_SEQUENCE}" \
  --batch-size 1024 --num-workers 4 \
  --epochs "${EPOCHS}" --patience 1000000 \
  2>&1 | tee "${RUN}/logs/train_route_selective_vehicle.log"

[[ -s "${output}/best_model.pt" && -e "${output}/TRAIN_COMPLETE" ]]
sha256sum "${output}/best_model.pt" > "${RUN}/route_selective_vehicle_sha256.txt"
touch "${RUN}/ALL_TRAIN_COMPLETE"
echo "ALL_TRAIN_COMPLETE route_selective_vehicle"
