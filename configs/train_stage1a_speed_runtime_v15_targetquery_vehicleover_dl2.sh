#!/usr/bin/env bash
set -euo pipefail

# V15 keeps the deployed TF++ ensemble bit-identical unless a learned hard
# gate fires.  Unlike the V13 low-speed ablation, positive labels cover the
# full vehicle-hazard approach: the oracle traces show that most preventable
# collisions begin while TF++ still requests more than 2 m/s.

export RUN_NAME=${RUN_NAME:-train_stage1a_speed_runtime_v15_targetquery_vehicleover_gpu1_20260819}
export OUTPUT_RESIDUAL_CONTEXT=target_speed_input
export TFPP_SPEED_CORRECTION_TARGET=runtime_vehicle_hazard_over
export TFPP_SPEED_CORRECTION_RUNTIME_THRESHOLD_MPS=${TFPP_SPEED_CORRECTION_RUNTIME_THRESHOLD_MPS:-0.5}
export TFPP_SPEED_CORRECTION_RUNTIME_MAX_PRIOR_MPS=${TFPP_SPEED_CORRECTION_RUNTIME_MAX_PRIOR_MPS:-2.0}
export TFPP_RUNTIME_BRAKE_PROBABILITY_THRESHOLD=${TFPP_RUNTIME_BRAKE_PROBABILITY_THRESHOLD:-0.9}
export TFPP_SPEED_EXACT_SAMPLE_WEIGHTING=1

# The expanded target is roughly five times less sparse than V13.  Reduce both
# hazard oversampling and positive BCE weight so the gate still learns abundant
# preservation negatives instead of firing throughout normal driving.
export TFPP_VEHICLE_HAZARD_SAMPLE_WEIGHT=${TFPP_VEHICLE_HAZARD_SAMPLE_WEIGHT:-10.0}
export TFPP_SPEED_GATE_POSITIVE_WEIGHT=${TFPP_SPEED_GATE_POSITIVE_WEIGHT:-4.0}
export TFPP_SPEED_GATE_LOSS_WEIGHT=${TFPP_SPEED_GATE_LOSS_WEIGHT:-1.0}
export TFPP_SPEED_PRIOR_KL_LOSS_WEIGHT=${TFPP_SPEED_PRIOR_KL_LOSS_WEIGHT:-2.0}
export OUTPUT_RESIDUAL_SPEED_NORM_LOSS_WEIGHT=${OUTPUT_RESIDUAL_SPEED_NORM_LOSS_WEIGHT:-0.20}
export OUTPUT_RESIDUAL_GATE_BIAS=${OUTPUT_RESIDUAL_GATE_BIAS:-0.0}
export OUTPUT_RESIDUAL_SPEED_LOGIT_SCALE=${OUTPUT_RESIDUAL_SPEED_LOGIT_SCALE:-1.5}

export LR=${LR:-2.0e-4}
export BATCH_SIZE=${BATCH_SIZE:-32}
export EPOCHS=${EPOCHS:-12}
export EARLY_STOP_PATIENCE=${EARLY_STOP_PATIENCE:-4}
export MAX_SAMPLES_PER_EPISODE=${MAX_SAMPLES_PER_EPISODE:-200}

exec "$(dirname "$0")/train_stage1_policy_preserving_speed_post_ensemble_v4_dl2.sh"
