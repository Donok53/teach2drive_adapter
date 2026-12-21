#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-/home/jovyan/dataset/byeongjae}
CODE=${CODE:-/home/jovyan/teach2drive/workspace/teach2drive_adapter_tesla_helper_20260826}
PY=${PY:-/home/jovyan_venv/.venv/torch2.3.0-py3.10-cuda11.8/bin/python}
DATASET=${DATASET:-${ROOT}/datasets/pdm_lite_tesla_scenario_balanced_paired_rgb_lidar_3h_v1}
CANONICAL_RUN=${CANONICAL_RUN:-${ROOT}/runs/tesla_se3_placement_ablation_scenario_balanced_3h_v1_20260830}
MEMBER_CACHE_RUN=${MEMBER_CACHE_RUN:-${ROOT}/runs/tesla_single_filtered_expert_trajectory_vehicle_sensor_post_3h_v1_20260904}
RUN_NAME=${RUN_NAME:-tesla_sensor_post_route_selective_vehicle_e10_e80_3h_v1_gist_20260908}
RUN=${ROOT}/runs/${RUN_NAME}
OUTPUT=${RUN}/train/route_selective_vehicle
GPU=${GPU:-0}
MODELS=(model_0030_1 model_0030_0 model_0030_2)

for required in "${PY}" "${DATASET}/data"; do
  [[ -e "${required}" ]] || { echo "missing prerequisite: ${required}" >&2; exit 2; }
done
for model in "${MODELS[@]}"; do
  [[ -e "${MEMBER_CACHE_RUN}/cache/${model}/CACHE_COMPLETE" ]] || {
    echo "missing Sensor+Post member cache: ${model}" >&2
    exit 2
  }
  [[ -e "${CANONICAL_RUN}/cache/${model}/CACHE_COMPLETE" ]] || {
    echo "missing canonical cache: ${model}" >&2
    exit 2
  }
done

"${PY}" - "${MEMBER_CACHE_RUN}" "${MODELS[@]}" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1]) / "cache"
for model in sys.argv[2:]:
    metadata = json.loads((root / model / "metadata.json").read_text(encoding="utf-8"))
    checkpoint = str(metadata.get("post_adapter_checkpoint", ""))
    if model not in checkpoint or "/train/post/" not in checkpoint:
        raise SystemExit(f"not a Sensor+Post cache: model={model} post={checkpoint!r}")
    if int(metadata.get("samples", 0)) != 52075:
        raise SystemExit(f"unexpected sample count for {model}: {metadata.get('samples')}")
print("validated Sensor+Post caches: " + ",".join(sys.argv[2:]))
PY

mkdir -p "${RUN}/logs" "${OUTPUT}"
if [[ -e "${OUTPUT}/TRAIN_COMPLETE" && -s "${OUTPUT}/epoch_0010.pt" && -s "${OUTPUT}/epoch_0080.pt" ]]; then
  echo "training already complete: ${OUTPUT}"
  exit 0
fi

{
  printf 'created_at=%s\n' "$(date --iso-8601=seconds)"
  printf 'architecture=Sensor+Post_then_single_post_ensemble_route_selective_vehicle\n'
  printf 'dataset=%s\n' "${DATASET}/data"
  printf 'member_cache=%s\n' "${MEMBER_CACHE_RUN}"
  printf 'teacher=Tesla_expert_route_and_target_speed\n'
  printf 'selector=heading20_curvature12_same_stop_context_temporal3\n'
  printf 'selected_reference=41349/52075\n'
  printf 'epochs=80\n'
  printf 'saved_checkpoints=10,80\n'
} > "${RUN}/training_manifest.txt"

export PYTHONPATH="${CODE}:${PYTHONPATH:-}" PYTHONUNBUFFERED=1
echo $$ > "${RUN}/TRAIN.pid"
trap 'rm -f "${RUN}/TRAIN.pid"' EXIT

CUDA_VISIBLE_DEVICES="${GPU}" "${PY}" -u \
  -m teach2drive_adapter.train_route_selective_vehicle_adapter \
  --member-cache "${MEMBER_CACHE_RUN}/cache/model_0030_1" \
  --member-cache "${MEMBER_CACHE_RUN}/cache/model_0030_0" \
  --member-cache "${MEMBER_CACHE_RUN}/cache/model_0030_2" \
  --canonical-cache "${CANONICAL_RUN}/cache/model_0030_1/target" \
  --canonical-cache "${CANONICAL_RUN}/cache/model_0030_0/target" \
  --canonical-cache "${CANONICAL_RUN}/cache/model_0030_2/target" \
  --pdm-dual-root "${DATASET}/data" \
  --output "${OUTPUT}" \
  --upstream sensor_post \
  --teacher-mode route_selective \
  --maximum-heading-error-deg 20 \
  --maximum-curvature-error-deg 12 \
  --stop-speed-threshold 0.5 \
  --minimum-consecutive-frames 3 \
  --batch-size 1024 --num-workers 4 \
  --epochs 80 --patience 1000000 \
  --save-epoch 10 --save-epoch 80 \
  2>&1 | tee "${RUN}/logs/train_route_selective_vehicle.log"

for epoch in 0010 0080; do
  [[ -s "${OUTPUT}/epoch_${epoch}.pt" ]] || {
    echo "missing retained epoch: ${epoch}" >&2
    exit 3
  }
done
touch "${RUN}/ALL_TRAIN_COMPLETE"
sha256sum "${OUTPUT}/epoch_0010.pt" "${OUTPUT}/epoch_0080.pt" > "${RUN}/epoch_sha256.txt"
echo "ALL_TRAIN_COMPLETE e10/e80"
