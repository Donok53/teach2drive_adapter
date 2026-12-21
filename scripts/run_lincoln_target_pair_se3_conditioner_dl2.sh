#!/usr/bin/env bash
set -euo pipefail

# Full Lincoln paired-calibration oracle/reference experiment.
#
# Both branches receive the same frame, route command, speed and canonical
# LiDAR. Only the camera token differs:
#   source  = tfpp_calib_pair_target/camera/shifted  (x=+1.25, z=1.95)
#   target  = tfpp_calib_pair_target/camera/front    (x=-1.50, z=2.00)
# The learned module consumes the known relative camera calibration as ray and
# origin deltas inside each frozen TF++ fusion transformer. It never warps RGB
# pixels and never changes the raw LiDAR representation or TF++ weights.

HOST_ROOT=${HOST_ROOT:-/media/aimlab/HDD00/users/byeongjae/workspace/teach2drive}
CODE_ROOT=${HOST_ROOT}/code
DATA_ROOT=${HOST_ROOT}/data
IMAGE=${IMAGE:-teach2drive-adapter:dl2}
RUN_NAME=${RUN_NAME:-se3_lincoln_target_pair_full_v1_20260824}
HOST_RUN_ROOT=${DATA_ROOT}/runs/${RUN_NAME}

PAIRED_ROOT=${PAIRED_ROOT:-/data/dataset/byeongjae/datasets/lincoln_target_pair_3h_6gpu_v2}
CACHE_ROOT=${CACHE_ROOT:-/data/dataset/byeongjae/runs/${RUN_NAME}/feature_cache}
TRAIN_ROOT=${TRAIN_ROOT:-/data/dataset/byeongjae/runs/${RUN_NAME}/train}
PROFILE=${PROFILE:-tfpp_calib_pair_target}
SOURCE_CAMERA=${SOURCE_CAMERA:-shifted}
TARGET_CAMERA=${TARGET_CAMERA:-front}

mkdir -p "${HOST_RUN_ROOT}"
if [[ -e "${HOST_RUN_ROOT}/feature_cache/source/metadata.json" || \
      -e "${HOST_RUN_ROOT}/feature_cache/target/metadata.json" ]]; then
  echo "cache already exists under ${HOST_RUN_ROOT}; use a new RUN_NAME to avoid mixing runs" >&2
  exit 2
fi

run_cache() {
  local gpu=$1
  local view=$2
  docker run --rm --gpus "device=${gpu}" \
    --shm-size=16g \
    -e CUDA_VISIBLE_DEVICES=0 \
    -e PYTHONPATH=/data/users/byeongjae/code/teach2drive_adapter \
    -v "${CODE_ROOT}:/data/users/byeongjae/code" \
    -v "${DATA_ROOT}:/data/dataset/byeongjae" \
    -w /data/users/byeongjae/code/teach2drive_adapter \
    "${IMAGE}" python -m teach2drive_adapter.cache_transfuserpp_se3_pair_features \
      --paired-root "${PAIRED_ROOT}" \
      --source-profile "${PROFILE}" \
      --target-profile "${PROFILE}" \
      --source-camera "${SOURCE_CAMERA}" \
      --target-camera "${TARGET_CAMERA}" \
      --view "${view}" \
      --output-root "${CACHE_ROOT}" \
      --garage-root /data/users/byeongjae/code/carla_garage \
      --team-config /data/dataset/byeongjae/checkpoints/transfuserpp/pretrained_models/all_towns \
      --image-size 1024 512 \
      --lidar-size 256 \
      --batch-size 16 \
      --num-workers 6 \
      --dtype float16 \
      --log-every 20
}

echo "=== paired TF++ cache start $(date '+%F %T') ===" | tee "${HOST_RUN_ROOT}/supervisor.log"
run_cache 0 source > "${HOST_RUN_ROOT}/cache_source.log" 2>&1 &
source_pid=$!
run_cache 1 target > "${HOST_RUN_ROOT}/cache_target.log" 2>&1 &
target_pid=$!

cache_status=0
wait "${source_pid}" || cache_status=1
wait "${target_pid}" || cache_status=1
if [[ "${cache_status}" != 0 ]]; then
  echo "CACHE_FAILED $(date '+%F %T')" | tee -a "${HOST_RUN_ROOT}/supervisor.log"
  exit 1
fi

docker run --rm \
  -e PYTHONPATH=/data/users/byeongjae/code/teach2drive_adapter \
  -v "${CODE_ROOT}:/data/users/byeongjae/code" \
  -v "${DATA_ROOT}:/data/dataset/byeongjae" \
  -w /data/users/byeongjae/code/teach2drive_adapter \
  "${IMAGE}" python - "${CACHE_ROOT}" <<'PY'
import json
import sys
from pathlib import Path
import numpy as np

root = Path(sys.argv[1])
source = np.load(root / "source" / "sample_index.npy", mmap_mode="r")
target = np.load(root / "target" / "sample_index.npy", mmap_mode="r")
source_episode = np.load(root / "source" / "sample_episode.npy", mmap_mode="r")
target_episode = np.load(root / "target" / "sample_episode.npy", mmap_mode="r")
if not np.array_equal(source, target) or not np.array_equal(source_episode, target_episode):
    raise SystemExit("source/target cache alignment failed")
print(json.dumps({"samples": len(source), "episodes": len(np.unique(source_episode)), "aligned": True}))
PY

echo "=== calibration conditioner train start $(date '+%F %T') ===" | tee -a "${HOST_RUN_ROOT}/supervisor.log"
docker run --rm --gpus device=0 \
  --shm-size=16g \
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
    --actual-fov 110 \
    --canonical-fov 110 \
    --split-mode episode \
    --val-ratio 0.15 \
    --hidden-dim 64 \
    --image-weight 1.0 \
    --lidar-weight 1.0 \
    --cosine-weight 0.1 \
    --bias-weight 0.01 \
    --lr 2e-4 \
    --weight-decay 1e-4 \
    --batch-size 16 \
    --num-workers 6 \
    --epochs 30 \
    --early-stop-patience 5 \
    --grad-clip 5.0 \
    --seed 2026 \
  > "${HOST_RUN_ROOT}/train.log" 2>&1

echo "COMPLETE $(date '+%F %T')" | tee -a "${HOST_RUN_ROOT}/supervisor.log"
