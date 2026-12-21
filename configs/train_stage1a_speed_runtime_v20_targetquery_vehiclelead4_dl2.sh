#!/usr/bin/env bash
set -euo pipefail

# V20 compensates for Tesla stopping distance in the label rather than adding
# a runtime heuristic.  The paired corpus is 4 Hz, so four lead frames move
# vehicle-hazard brake supervision one second earlier within the same episode.

export RUN_NAME=${RUN_NAME:-train_stage1a_speed_runtime_v20_targetquery_vehiclelead4_gpu0_20260819}
export TFPP_VEHICLE_HAZARD_LEAD_FRAMES=${TFPP_VEHICLE_HAZARD_LEAD_FRAMES:-4}

# Lead dilation raises the positive ratio.  Keep the gate conservative and
# rely on exact prior KL for every non-lead frame.
export TFPP_VEHICLE_HAZARD_SAMPLE_WEIGHT=${TFPP_VEHICLE_HAZARD_SAMPLE_WEIGHT:-6.0}
export TFPP_SPEED_GATE_POSITIVE_WEIGHT=${TFPP_SPEED_GATE_POSITIVE_WEIGHT:-3.0}
export TFPP_SPEED_PRIOR_KL_LOSS_WEIGHT=${TFPP_SPEED_PRIOR_KL_LOSS_WEIGHT:-2.5}
export OUTPUT_RESIDUAL_SPEED_NORM_LOSS_WEIGHT=${OUTPUT_RESIDUAL_SPEED_NORM_LOSS_WEIGHT:-0.25}

export LR=${LR:-1.5e-4}
export BATCH_SIZE=${BATCH_SIZE:-32}
export EPOCHS=${EPOCHS:-10}
export EARLY_STOP_PATIENCE=${EARLY_STOP_PATIENCE:-3}
export MAX_SAMPLES_PER_EPISODE=${MAX_SAMPLES_PER_EPISODE:-200}

exec "$(dirname "$0")/train_stage1a_speed_runtime_v15_targetquery_vehicleover_dl2.sh"
