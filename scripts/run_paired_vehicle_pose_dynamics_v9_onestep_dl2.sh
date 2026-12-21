#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-/media/aimlab/HDD00/users/byeongjae/workspace/teach2drive}
REPO=${REPO:-${ROOT}/code/teach2drive_adapter}
DATA=${DATA:-${ROOT}/data}
SOURCE_RUN=${SOURCE_RUN:-train_paired_vehicle_pose_dynamics_v8_onpolicy_gpu0_20260820}
RUN_NAME=${RUN_NAME:-train_paired_vehicle_pose_dynamics_v9_onestep_gpu0_20260820}
GPU=${GPU:-0}
TRAIN_IMAGE=${TRAIN_IMAGE:-teach2drive-adapter:dl2}
RUN_ROOT=${DATA}/runs/${RUN_NAME}
mkdir -p "${RUN_ROOT}"

docker run --rm --gpus "device=${GPU}" -e CUDA_VISIBLE_DEVICES=0 \
  -e PYTHONPATH=/workspace/teach2drive_adapter \
  -v "${REPO}:/workspace/teach2drive_adapter" -v "${DATA}:/data/dataset/byeongjae" \
  "${TRAIN_IMAGE}" bash -lc \
  "cd /workspace/teach2drive_adapter && python -m teach2drive_adapter.train_paired_vehicle_dynamics \
     --source /data/dataset/byeongjae/runs/${SOURCE_RUN}/lincoln_pose_onpolicy_autogear.npz \
     --target /data/dataset/byeongjae/runs/${SOURCE_RUN}/tesla_pose_onpolicy_autogear.npz \
     --output /data/dataset/byeongjae/runs/${RUN_NAME}/paired_pose_dynamics_onpolicy_h1.pt \
     --history 12 --horizon 1 --hidden-dim 320 --epochs 120 --patience 12 \
     --batch-size 1024 --device cuda" > "${RUN_ROOT}/train.log" 2>&1

