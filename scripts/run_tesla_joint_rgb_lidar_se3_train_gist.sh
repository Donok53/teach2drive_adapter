#!/usr/bin/env bash
set -euo pipefail

# Train one checkpoint-specific adapter for each released TF++ ensemble member.
# Source: Tesla + shifted front RGB + shifted physical LiDAR.
# Target: same Tesla tick + canonical front RGB + canonical physical LiDAR.
# Evaluation is intentionally not part of this script.

ROOT=${ROOT:-/home/jovyan/dataset/byeongjae}
CODE=${CODE:-/home/jovyan/teach2drive/workspace/teach2drive_adapter_tesla_helper_20260826}
GARAGE=${GARAGE:-/home/jovyan/teach2drive/workspace/carla_garage}
PY=${PY:-/home/jovyan_venv/.venv/torch2.3.0-py3.10-cuda11.8/bin/python}
MODELS=${MODELS:-/home/jovyan/teach2drive/checkpoints/transfuserpp/pretrained_models/all_towns}
DATASET=${DATASET:-${ROOT}/datasets/pdm_lite_tesla_paired_rgb_dual_lidar_8town_3h}
COLLECTION_RUN=${COLLECTION_RUN:-${ROOT}/runs/pdm_lite_tesla_paired_rgb_dual_lidar_8town_3h_collect}
RUN_NAME=${RUN_NAME:-tesla_ensemble_joint_rgb_lidar_se3_policy_v1_20260829}
RUN=${ROOT}/runs/${RUN_NAME}
EXPECTED_ROUTES=${EXPECTED_ROUTES:-386}
MIN_FREE_GIB=${MIN_FREE_GIB:-70}

MODEL_1=model_0030_1
MODEL_0=model_0030_0
MODEL_2=model_0030_2
MODELS_IN_ORDER=(${MODEL_1} ${MODEL_0} ${MODEL_2})

mkdir -p "${RUN}/cache" "${RUN}/train" "${RUN}/smoke"
exec > >(tee -a "${RUN}/supervisor.log") 2>&1

status() {
  printf '[%s] %s\n' "$(date --iso-8601=seconds)" "$*"
}

for required in "${PY}" "${GARAGE}" "${DATASET}/data" \
  "${CODE}/scripts/validate_pdm_lite_dual_sensor_dataset.py"; do
  [[ -e "${required}" ]] || { echo "missing required input: ${required}" >&2; exit 2; }
done
for model in "${MODELS_IN_ORDER[@]}"; do
  [[ -s "${MODELS}/${model}.pth" ]] || { echo "missing TF++ checkpoint ${model}" >&2; exit 2; }
done

free_gib=$(df -BG --output=avail "${ROOT}" | tail -n 1 | tr -dc '0-9')
if (( free_gib < MIN_FREE_GIB )); then
  echo "insufficient free space: ${free_gib}GiB < ${MIN_FREE_GIB}GiB" >&2
  exit 3
fi

export PYTHONPATH="${CODE}:${PYTHONPATH:-}" PYTHONUNBUFFERED=1
"${PY}" "${CODE}/scripts/validate_pdm_lite_dual_sensor_dataset.py" \
  --dataset-root "${DATASET}" --queue-root "${COLLECTION_RUN}/queue" \
  --expected-routes "${EXPECTED_ROUTES}" --output "${RUN}/dataset_validation.json"

{
  printf 'created_at=%s\n' "$(date --iso-8601=seconds)"
  printf 'run_name=%s\n' "${RUN_NAME}"
  printf 'dataset=%s\n' "${DATASET}"
  printf 'source_camera=rgb\nsource_lidar=lidar_shifted\n'
  printf 'target_camera=rgb_canonical\ntarget_lidar=lidar\n'
  printf 'actual_camera_pose=1.25,0,1.95,0,0,0\n'
  printf 'canonical_camera_pose=-1.5,0,2.0,0,0,0\n'
  printf 'actual_lidar_pose=0.2,0,2.35,0,0,-90\n'
  printf 'canonical_lidar_pose=0,0,2.5,0,0,-90\n'
  printf 'models=%s,%s,%s\n' "${MODEL_1}" "${MODEL_0}" "${MODEL_2}"
  for model in "${MODELS_IN_ORDER[@]}"; do
    sha256sum "${MODELS}/${model}.pth"
  done
} > "${RUN}/pipeline_manifest.txt"

wait_for_gpu() {
  local gpu=$1 used
  while true; do
    used=$(nvidia-smi --id="${gpu}" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
    if (( used < 2048 )); then
      status "GPU${gpu} ready memory_used_mib=${used}"
      return
    fi
    status "waiting for GPU${gpu} memory_used_mib=${used}"
    sleep 30
  done
}

cache_args() {
  local output=$1 checkpoint=$2 max_samples=${3:-0}
  local args=(
    -u -m teach2drive_adapter.cache_tfpp_ensemble_calibration
    --pdm-dual-root "${DATASET}/data"
    --source-image-dir rgb --target-image-dir rgb_canonical
    --source-lidar-dir lidar_shifted --target-lidar-dir lidar
    --output-root "${output}" --garage-root "${GARAGE}" --team-config "${MODELS}"
    --checkpoint "${checkpoint}" --image-size 1024 512 --lidar-size 256
    --batch-size 16 --num-workers 6 --dtype float16 --log-every 20
  )
  if (( max_samples > 0 )); then args+=(--max-samples "${max_samples}"); fi
  printf '%s\0' "${args[@]}"
}

if [[ ! -e "${RUN}/smoke/SMOKE_COMPLETE" ]]; then
  wait_for_gpu 0
  status "joint RGB+LiDAR cache smoke start"
  mapfile -d '' -t args < <(cache_args "${RUN}/smoke/${MODEL_1}" "${MODELS}/${MODEL_1}.pth" 4)
  CUDA_VISIBLE_DEVICES=0 "${PY}" "${args[@]}" > "${RUN}/smoke.log" 2>&1
  [[ -s "${RUN}/smoke/${MODEL_1}/source/fused.npy" ]]
  [[ -s "${RUN}/smoke/${MODEL_1}/target/fused.npy" ]]
  touch "${RUN}/smoke/SMOKE_COMPLETE"
  status "joint RGB+LiDAR cache smoke complete"
fi

cache_and_train() {
  local gpu=$1 model=$2 cache=${RUN}/cache/${model} out=${RUN}/train/${model}
  wait_for_gpu "${gpu}"
  if [[ ! -e "${cache}/CACHE_COMPLETE" ]]; then
    mkdir -p "${cache}"
    status "cache start model=${model} gpu=${gpu}"
    mapfile -d '' -t args < <(cache_args "${cache}" "${MODELS}/${model}.pth")
    CUDA_VISIBLE_DEVICES="${gpu}" "${PY}" "${args[@]}" > "${RUN}/cache_${model}.log" 2>&1
    [[ -s "${cache}/source/metadata.json" && -s "${cache}/target/metadata.json" ]]
    touch "${cache}/CACHE_COMPLETE"
    status "cache complete model=${model} gpu=${gpu}"
  fi
  if [[ ! -e "${out}/TRAIN_COMPLETE" ]]; then
    mkdir -p "${out}"
    status "train start model=${model} gpu=${gpu}"
    CUDA_VISIBLE_DEVICES="${gpu}" "${PY}" -u -m teach2drive_adapter.train_ensemble_spatial_calibration \
      --source-cache "${cache}/source" --target-cache "${cache}/target" \
      --out-dir "${out}" --garage-root "${GARAGE}" --team-config "${MODELS}" \
      --checkpoint "${MODELS}/${model}.pth" \
      --actual-pose 1.25,0,1.95,0,0,0 --canonical-pose=-1.5,0,2.0,0,0,0 \
      --actual-lidar-pose=0.2,0,2.35,0,0,-90 \
      --canonical-lidar-pose=0,0,2.5,0,0,-90 \
      --actual-fov 110 --canonical-fov 110 --hidden-channels 64 \
      --feature-weight 1.0 --cosine-weight 0.1 --checkpoint-weight 0.5 \
      --speed-weight 0.2 --residual-weight 0.001 \
      --lr 2e-4 --weight-decay 1e-4 --batch-size 16 --num-workers 6 \
      --epochs 15 --early-stop-patience 3 --early-stop-min-delta 1e-6 \
      --grad-clip 5.0 --split-mode episode --val-ratio 0.15 --seed 2026 \
      --selection-metric loss --log-every-batches 100 \
      > "${RUN}/train_${model}.log" 2>&1
    [[ -s "${out}/best_model.pt" && -s "${out}/history.json" ]]
    touch "${out}/TRAIN_COMPLETE"
    status "train complete model=${model} gpu=${gpu}"
  fi
}

failed=0
cache_and_train 0 "${MODEL_1}" & p0=$!
cache_and_train 1 "${MODEL_0}" & p1=$!
cache_and_train 2 "${MODEL_2}" & p2=$!
wait "${p0}" || failed=1
wait "${p1}" || failed=1
wait "${p2}" || failed=1
if (( failed )); then
  status "TRAIN_FAILED; inspect cache_*.log and train_*.log"
  exit 4
fi

for model in "${MODELS_IN_ORDER[@]}"; do
  [[ -s "${RUN}/train/${model}/best_model.pt" ]]
  sha256sum "${RUN}/train/${model}/best_model.pt"
done > "${RUN}/adapter_sha256.txt"
touch "${RUN}/ALL_TRAIN_COMPLETE"
status "ALL_TRAIN_COMPLETE run=${RUN} (training only; no evaluation launched)"
