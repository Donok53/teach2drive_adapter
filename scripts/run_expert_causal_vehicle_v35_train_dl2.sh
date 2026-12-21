#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-/media/aimlab/HDD00/users/byeongjae/workspace/teach2drive}
REPO=${REPO:-${ROOT}/code/teach2drive_adapter}
DATA=${DATA:-${ROOT}/data}
GPU=${GPU:-0}
DEVICE=${DEVICE:-cuda}
RUN_NAME=${RUN_NAME:?Set RUN_NAME}
REG=${REG:-0.25}
STEER_BOUND=${STEER_BOUND:-0.06}
THROTTLE_BOUND=${THROTTLE_BOUND:-0.10}
RUN_ROOT=${DATA}/runs/${RUN_NAME}

mkdir -p "${RUN_ROOT}"
gpu_args=()
if [[ "${DEVICE}" == cpu ]]; then
  gpu_args=(--cpus "${CPU_CPUS:-2}")
else
  gpu_args=(--gpus "device=${GPU}")
fi
docker run --rm "${gpu_args[@]}" \
  -v "${REPO}:/workspace" -v "${DATA}:/data/dataset/byeongjae" \
  -e PYTHONPATH=/workspace -w /workspace teach2drive-adapter:dl2 \
  python -m teach2drive_adapter.train_expert_causal_vehicle_adapter \
    --cache /data/dataset/byeongjae/runs/train_exact_stage1_vehicle_control_e2e_v1_gpu0/canonical_tfpp_prior_with_control.npz \
    --static-prior /data/dataset/byeongjae/runs/vehicle_response_calibration_v24_natural_auto_dense_20260820/adapter_v28_baseblend0p5.json \
    --output "/data/dataset/byeongjae/runs/${RUN_NAME}/expert_causal_vehicle_adapter.pt" \
    --prior-regularization "${REG}" \
    --maximum-steer-residual "${STEER_BOUND}" \
    --maximum-throttle-residual "${THROTTLE_BOUND}" \
    --device "${DEVICE}" \
  |& tee "${RUN_ROOT}/train.log"
