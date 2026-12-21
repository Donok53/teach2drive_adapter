#!/usr/bin/env bash
set -euo pipefail

WORK_ROOT=${WORK_ROOT:-/media/aimlab/HDD00/users/byeongjae/workspace/teach2drive}
IMAGE=${IMAGE:-teach2drive-adapter:dl2}
GPUS=${GPUS:-all}

# Docker does not inherit host environment variables unless they are passed
# explicitly.  Keep experiment identity and common sweep knobs intact so two
# concurrent training jobs cannot silently write to the same default run.
FORWARD_ENV=(
  RUN_NAME
  TFPP_SPEED_CORRECTION_RUNTIME_THRESHOLD_MPS
  TFPP_SPEED_CORRECTION_RUNTIME_MAX_PRIOR_MPS
  TFPP_SPEED_CORRECTION_TARGET
  TFPP_SPEED_GATE_POSITIVE_WEIGHT
  TFPP_VEHICLE_HAZARD_SAMPLE_WEIGHT
  TFPP_VEHICLE_HAZARD_LEAD_FRAMES
  TFPP_RUNTIME_BRAKE_PROBABILITY_THRESHOLD
  TFPP_SPEED_GATE_LOSS_WEIGHT
  TFPP_SPEED_PRIOR_KL_LOSS_WEIGHT
  OUTPUT_RESIDUAL_SPEED_NORM_LOSS_WEIGHT
  OUTPUT_RESIDUAL_SPEED_LOGIT_SCALE
  OUTPUT_RESIDUAL_GATE_BIAS
  OUTPUT_RESIDUAL_CONTEXT
  LR
  EPOCHS
  EARLY_STOP_PATIENCE
  BATCH_SIZE
  MAX_TRAIN_SAMPLES
  MAX_VAL_SAMPLES
  MAX_SAMPLES_PER_EPISODE
)
DOCKER_ENV_ARGS=()
for name in "${FORWARD_ENV[@]}"; do
  if [[ -v "${name}" ]]; then
    DOCKER_ENV_ARGS+=(--env "${name}")
  fi
done

TTY_ARGS=()
if [[ -t 0 && -t 1 ]]; then
  TTY_ARGS=(-it)
fi

if [[ $# -eq 0 ]]; then
  set -- /bin/bash
fi

exec docker run --rm "${TTY_ARGS[@]}" \
  --gpus "${GPUS}" \
  "${DOCKER_ENV_ARGS[@]}" \
  --shm-size=32g \
  --ulimit memlock=-1 \
  --ulimit stack=67108864 \
  -v "${WORK_ROOT}/code:/data/users/byeongjae/code" \
  -v "${WORK_ROOT}/data:/data/dataset/byeongjae" \
  -w /data/users/byeongjae/code/teach2drive_adapter \
  "${IMAGE}" "$@"
