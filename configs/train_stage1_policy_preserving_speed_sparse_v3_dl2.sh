#!/usr/bin/env bash
set -euo pipefail

# Stage 1-A v3 fixes the train/runtime input contract before changing the
# objective again: exact measurement target_point + command, one explicit TF++
# ensemble member, and a uniform cap on long stalled episodes.

export RUN_NAME=${RUN_NAME:-train_stage1a_speed_sparse_gate_v3_inputfix_gpu0_20260817}
export TFPP_CHECKPOINT=${TFPP_CHECKPOINT:-/data/dataset/byeongjae/checkpoints/transfuserpp/pretrained_models/all_towns/model_0030_0.pth}
export REQUIRE_TFPP_TARGET_POINT=1
export MAX_SAMPLES_PER_EPISODE=${MAX_SAMPLES_PER_EPISODE:-200}

export TFPP_SPEED_CORRECTION_ONLY=1
export TFPP_SPEED_CORRECTION_SUPPORT_THRESHOLD=${TFPP_SPEED_CORRECTION_SUPPORT_THRESHOLD:-0.05}
export TFPP_SPEED_GATE_LOSS_WEIGHT=${TFPP_SPEED_GATE_LOSS_WEIGHT:-1.0}
export TFPP_SPEED_GATE_POSITIVE_WEIGHT=${TFPP_SPEED_GATE_POSITIVE_WEIGHT:-1.5}

# Keep the correction small. Runtime deployment must apply this head only to
# model_0030_0; the other two ensemble members remain untouched.
export TFPP_SPEED_PRIOR_KL_LOSS_WEIGHT=${TFPP_SPEED_PRIOR_KL_LOSS_WEIGHT:-2.0}
export OUTPUT_RESIDUAL_SPEED_NORM_LOSS_WEIGHT=${OUTPUT_RESIDUAL_SPEED_NORM_LOSS_WEIGHT:-0.20}
export OUTPUT_RESIDUAL_GATE_BIAS=${OUTPUT_RESIDUAL_GATE_BIAS:--4.0}
export OUTPUT_RESIDUAL_SPEED_LOGIT_SCALE=${OUTPUT_RESIDUAL_SPEED_LOGIT_SCALE:-0.50}

export LR=${LR:-2.0e-5}
export EPOCHS=${EPOCHS:-12}
export EARLY_STOP_PATIENCE=${EARLY_STOP_PATIENCE:-4}

exec "$(dirname "$0")/train_stage1_policy_preserving_speed_dl2.sh"
