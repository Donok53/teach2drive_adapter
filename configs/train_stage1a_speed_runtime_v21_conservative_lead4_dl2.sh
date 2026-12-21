#!/usr/bin/env bash
set -euo pipefail

# V21 keeps V20's one-second anticipatory vehicle-hazard label, but restores
# the real class frequency.  V20 sampled lead-hazard frames 6x and weighted
# positive gate BCE 3x; closed-loop traces consequently changed 20--50% of
# ordinary frames.  This variant trains abundant preservation negatives and
# starts the gate closed, while leaving TF++ exactly frozen.

export RUN_NAME=${RUN_NAME:-train_stage1a_speed_runtime_v21_conservative_lead4_gpu0_20260819}
export TFPP_VEHICLE_HAZARD_LEAD_FRAMES=4
export TFPP_VEHICLE_HAZARD_SAMPLE_WEIGHT=1.0
export TFPP_SPEED_GATE_POSITIVE_WEIGHT=1.0
export OUTPUT_RESIDUAL_GATE_BIAS=-3.0

export TFPP_SPEED_PRIOR_KL_LOSS_WEIGHT=5.0
export OUTPUT_RESIDUAL_SPEED_NORM_LOSS_WEIGHT=0.50
export OUTPUT_RESIDUAL_SPEED_LOGIT_SCALE=1.5

export LR=${LR:-1.0e-4}
export BATCH_SIZE=${BATCH_SIZE:-32}
export EPOCHS=${EPOCHS:-10}
export EARLY_STOP_PATIENCE=${EARLY_STOP_PATIENCE:-3}
export MAX_SAMPLES_PER_EPISODE=${MAX_SAMPLES_PER_EPISODE:-200}

exec "$(dirname "$0")/train_stage1a_speed_runtime_v20_targetquery_vehiclelead4_dl2.sh"
