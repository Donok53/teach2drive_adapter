#!/usr/bin/env bash
set -euo pipefail

HOST_ROOT=/media/aimlab/HDD00/users/byeongjae/workspace/teach2drive
CODE_ROOT=${HOST_ROOT}/code
DATA_ROOT=${HOST_ROOT}/data
RUN_ROOT=${DATA_ROOT}/runs/se3_lincoln_camera_v1_20260823
PAIRED_ROOT=/data/dataset/byeongjae/datasets/lincoln_camera_se3_paired_v1_smoke
CACHE_ROOT=/data/dataset/byeongjae/runs/se3_lincoln_camera_v1_20260823/cache_lincoln_paired240_v2
TRAIN_ROOT=/data/dataset/byeongjae/runs/se3_lincoln_camera_v1_20260823/train_lincoln_paired240_smoke_v2
IMAGE=teach2drive-adapter:dl2

mkdir -p "${RUN_ROOT}"
if [[ -e "${DATA_ROOT}/runs/se3_lincoln_camera_v1_20260823/cache_lincoln_paired240_v2/source" || \
      -e "${DATA_ROOT}/runs/se3_lincoln_camera_v1_20260823/cache_lincoln_paired240_v2/target" ]]; then
  echo "cache output already exists; choose a new run name or remove the incomplete cache deliberately" >&2
  exit 2
fi

run_cache() {
  local gpu=$1
  local view=$2
  docker run --rm --gpus "device=${gpu}" \
    --shm-size=8g \
    -e CUDA_VISIBLE_DEVICES=0 \
    -e PYTHONPATH=/data/users/byeongjae/code/teach2drive_adapter \
    -v "${CODE_ROOT}:/data/users/byeongjae/code" \
    -v "${DATA_ROOT}:/data/dataset/byeongjae" \
    -w /data/users/byeongjae/code/teach2drive_adapter \
    "${IMAGE}" python -m teach2drive_adapter.cache_transfuserpp_se3_pair_features \
      --paired-root "${PAIRED_ROOT}" \
      --source-profile front_camera_shifted \
      --target-profile tfpp_ego \
      --view "${view}" \
      --output-root "${CACHE_ROOT}" \
      --garage-root /data/users/byeongjae/code/carla_garage \
      --team-config /data/dataset/byeongjae/checkpoints/transfuserpp/pretrained_models/all_towns \
      --batch-size 12 --num-workers 4 --log-every 5
}

run_cache 0 source 2>&1 | tee "${RUN_ROOT}/cache_lincoln_source_v2.log" &
SOURCE_PID=$!
run_cache 1 target 2>&1 | tee "${RUN_ROOT}/cache_lincoln_target_v2.log" &
TARGET_PID=$!
wait "${SOURCE_PID}"
wait "${TARGET_PID}"

docker run --rm --gpus device=0 \
  --shm-size=8g \
  -e CUDA_VISIBLE_DEVICES=0 \
  -e PYTHONPATH=/data/users/byeongjae/code/teach2drive_adapter \
  -v "${CODE_ROOT}:/data/users/byeongjae/code" \
  -v "${DATA_ROOT}:/data/dataset/byeongjae" \
  -w /data/users/byeongjae/code/teach2drive_adapter \
  "${IMAGE}" python -m teach2drive_adapter.train_calibration_conditioner \
    --source-cache "${CACHE_ROOT}/source" \
    --target-cache "${CACHE_ROOT}/target" \
    --out-dir "${TRAIN_ROOT}" \
    --garage-root /data/users/byeongjae/code/carla_garage \
    --team-config /data/dataset/byeongjae/checkpoints/transfuserpp/pretrained_models/all_towns \
    --actual-pose 1.25,0,1.95,0,0,0 \
    --canonical-pose=-1.5,0,2.0,0,0,0 \
    --actual-fov 110 --canonical-fov 110 \
    --split-mode temporal --val-ratio 0.15 \
    --batch-size 8 --num-workers 2 --epochs 30 --early-stop-patience 6 \
  2>&1 | tee "${RUN_ROOT}/train_lincoln_conditioning_v2.log"
