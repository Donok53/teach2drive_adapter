#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-/media/aimlab/HDD00/users/byeongjae/workspace/teach2drive}
REPO=${REPO:-${ROOT}/code/teach2drive_adapter}
DATA=${DATA:-${ROOT}/data}
SOURCE_RUN=${SOURCE_RUN:-train_paired_vehicle_pose_dynamics_v5_gpu0_20260820}
RUN_NAME=${RUN_NAME:-train_paired_vehicle_pose_dynamics_v6_multi_gpu1_20260820}
GPU=${GPU:-1}
TRAIN_IMAGE=${TRAIN_IMAGE:-teach2drive-adapter:dl2}
RUN_ROOT=${DATA}/runs/${RUN_NAME}

mkdir -p "${RUN_ROOT}"
source_data=/data/dataset/byeongjae/runs/${SOURCE_RUN}/lincoln_pose_prbs.npz
target_data=/data/dataset/byeongjae/runs/${SOURCE_RUN}/tesla_pose_prbs.npz
test -s "${DATA}/runs/${SOURCE_RUN}/lincoln_pose_prbs.npz"
test -s "${DATA}/runs/${SOURCE_RUN}/tesla_pose_prbs.npz"

docker run --rm --gpus "device=${GPU}" \
  -e CUDA_VISIBLE_DEVICES=0 -e PYTHONPATH=/workspace/teach2drive_adapter \
  -v "${REPO}:/workspace/teach2drive_adapter" -v "${DATA}:/data/dataset/byeongjae" \
  "${TRAIN_IMAGE}" bash -lc \
  "cd /workspace/teach2drive_adapter && python -m teach2drive_adapter.train_paired_vehicle_dynamics \
     --source ${source_data} --target ${target_data} \
     --output /data/dataset/byeongjae/runs/${RUN_NAME}/paired_pose_dynamics_multi_h4_8_12.pt \
     --history 12 --horizon 12 --horizons 4,8,12 --hidden-dim 384 \
     --epochs 140 --patience 14 --batch-size 1024 --device cuda" \
  > "${RUN_ROOT}/train.log" 2>&1

