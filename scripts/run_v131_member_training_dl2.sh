#!/usr/bin/env bash
set -euo pipefail

GPU=${GPU:?GPU is required}
MEMBER=${MEMBER:?MEMBER is required}
SEED=${SEED:?SEED is required}
HOST_ROOT=/media/aimlab/HDD00/users/byeongjae/workspace/teach2drive
CONTAINER_CODE=/workspace/teach2drive_adapter
CONTAINER_DATA=/data/dataset/byeongjae
RUN=${CONTAINER_DATA}/runs/v131_tfpp3_joint_adapters_20260825
OUTPUT=${RUN}/vehicle_members/model_0030_${MEMBER}_vehicle.pt

mkdir -p "${HOST_ROOT}/data/runs/v131_tfpp3_joint_adapters_20260825/vehicle_members"

exec docker run --rm --gpus "device=${GPU}" \
  -v "${HOST_ROOT}/code/teach2drive_adapter:${CONTAINER_CODE}:ro" \
  -v "${HOST_ROOT}/data:${CONTAINER_DATA}" \
  -e PYTHONPATH=${CONTAINER_CODE} -e PYTHONUNBUFFERED=1 \
  teach2drive-adapter:dl2 python -m teach2drive_adapter.train_direct_vehicle_inverse_v124 \
  --onpolicy-source "${RUN}/data/lincoln_realcompat_native3.npz" \
  --onpolicy-target "${RUN}/data/tesla_realcompat_native3.npz" \
  --step-source "${RUN}/data/lincoln_step_response.npz" \
  --step-target "${RUN}/data/tesla_step_response.npz" \
  --output "${OUTPUT}" --horizons 4,8 --time-constants 0.1,0.25,0.5 \
  --maximum-steer-delta 0.12 --maximum-throttle-delta 0.30 \
  --inverse-regularization 0.08 --hidden-dim 64 --ensemble-size 1 \
  --epochs 240 --patience 24 --batch-size 256 --lr 0.0003 \
  --seed "${SEED}" --device cuda
