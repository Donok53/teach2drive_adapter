#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-/media/aimlab/HDD00/users/byeongjae/workspace/teach2drive}
REPO=${REPO:-${ROOT}/code/teach2drive_adapter}
DATA=${DATA:-${ROOT}/data}
GPU=${GPU:-0}
RUN_NAME=${RUN_NAME:-train_causal_vehicle_adapter_v34_reg008_gpu0_20260820}
PRIOR_REGULARIZATION=${PRIOR_REGULARIZATION:-0.08}
RUN_ROOT=${DATA}/runs/${RUN_NAME}
TRAIN_IMAGE=${TRAIN_IMAGE:-teach2drive-adapter:dl2}

mkdir -p "${RUN_ROOT}"
docker run --rm --gpus "device=${GPU}" \
  -e CUDA_VISIBLE_DEVICES=0 -e PYTHONPATH=/workspace/teach2drive_adapter \
  -v "${REPO}:/workspace/teach2drive_adapter" \
  -v "${DATA}:/data/dataset/byeongjae" \
  "${TRAIN_IMAGE}" bash -lc \
  "cd /workspace/teach2drive_adapter && python -m teach2drive_adapter.train_causal_vehicle_adapter \
    --forward-checkpoint /data/dataset/byeongjae/runs/train_paired_vehicle_pose_dynamics_v15a_crossdomain_sh12_gpu0_20260820/paired_pose_dynamics_crossdomain_multi_h4_8_12.pt \
    --target-data /data/dataset/byeongjae/runs/train_paired_vehicle_pose_dynamics_v11_longhold_gpu1_20260820/tesla_pose_longhold_autogear.npz \
    --static-prior /data/dataset/byeongjae/runs/vehicle_response_calibration_v24_natural_auto_dense_20260820/adapter_v28_baseblend0p5.json \
    --output /data/dataset/byeongjae/runs/${RUN_NAME}/causal_vehicle_adapter.pt \
    --hidden-dim 192 --maximum-steer-residual 0.10 --maximum-throttle-residual 0.18 \
    --prior-regularization ${PRIOR_REGULARIZATION} \
    --epochs 80 --patience 10 --batch-size 2048 --lr 3e-4 --device cuda" \
  > "${RUN_ROOT}/train.log" 2>&1

