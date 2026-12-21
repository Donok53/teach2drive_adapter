#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-/media/aimlab/HDD00/users/byeongjae/workspace}
T2D=${T2D:-${ROOT}/teach2drive}
REPO=${REPO:-${T2D}/code/teach2drive_adapter}
DATA=${DATA:-${T2D}/data}
SOURCE_RUN=${SOURCE_RUN:-train_paired_vehicle_pose_dynamics_v11_longhold_gpu1_20260820}
RUN_NAME=${RUN_NAME:-train_paired_vehicle_pose_dynamics_v15_crossdomain_gpu0_20260820}
RUN_ROOT=${DATA}/runs/${RUN_NAME}
GPU=${GPU:-0}
STATE_HISTORY=${STATE_HISTORY:-12}
TRAIN_IMAGE=${TRAIN_IMAGE:-teach2drive-adapter:dl2}

mkdir -p "${RUN_ROOT}"
docker run --rm --gpus "device=${GPU}" \
  -e CUDA_VISIBLE_DEVICES=0 -e PYTHONPATH=/workspace/teach2drive_adapter \
  -v "${REPO}:/workspace/teach2drive_adapter" -v "${DATA}:/data/dataset/byeongjae" \
  "${TRAIN_IMAGE}" bash -lc \
  "cd /workspace/teach2drive_adapter && python -m teach2drive_adapter.train_paired_vehicle_dynamics \
     --source /data/dataset/byeongjae/runs/${SOURCE_RUN}/lincoln_pose_longhold_autogear.npz \
     --target /data/dataset/byeongjae/runs/${SOURCE_RUN}/tesla_pose_longhold_autogear.npz \
     --source-features-from-target \
     --output /data/dataset/byeongjae/runs/${RUN_NAME}/paired_pose_dynamics_crossdomain_multi_h4_8_12.pt \
     --history 12 --state-history ${STATE_HISTORY} --horizon 12 --horizons 4,8,12 --hidden-dim 512 \
     --epochs 160 --patience 16 --batch-size 1024 --device cuda" \
  > "${RUN_ROOT}/train.log" 2>&1
