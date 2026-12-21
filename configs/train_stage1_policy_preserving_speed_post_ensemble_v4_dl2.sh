#!/usr/bin/env bash
set -euo pipefail

# Stage 1-A v4 trains and deploys the residual at the same location: after
# averaging all three released TF++ members' target-speed probabilities.

export RUN_NAME=${RUN_NAME:-train_stage1a_speed_post_ensemble_v4_gpu0_20260818}
_TFPP_DIR=${TFPP_DIR:-/data/dataset/byeongjae/checkpoints/transfuserpp/pretrained_models/all_towns}
export TFPP_CHECKPOINT=${TFPP_CHECKPOINT:-${_TFPP_DIR}/model_0030_0.pth}
export OUTPUT_RESIDUAL_SCOPE=post_ensemble
export ENSEMBLE_CHECKPOINTS=${ENSEMBLE_CHECKPOINTS:-${_TFPP_DIR}/model_0030_0.pth,${_TFPP_DIR}/model_0030_1.pth,${_TFPP_DIR}/model_0030_2.pth}
export REQUIRE_TFPP_TARGET_POINT=1
export MAX_SAMPLES_PER_EPISODE=${MAX_SAMPLES_PER_EPISODE:-200}

export TFPP_SPEED_CORRECTION_ONLY=1
export TFPP_SPEED_CORRECTION_SUPPORT_THRESHOLD=${TFPP_SPEED_CORRECTION_SUPPORT_THRESHOLD:-0.05}
export TFPP_SPEED_GATE_LOSS_WEIGHT=${TFPP_SPEED_GATE_LOSS_WEIGHT:-1.0}
export TFPP_SPEED_GATE_POSITIVE_WEIGHT=${TFPP_SPEED_GATE_POSITIVE_WEIGHT:-1.5}

# The residual is no longer diluted by the ensemble. Keep it bounded but allow
# a visible correction when the learned gate is active.
export TFPP_SPEED_PRIOR_KL_LOSS_WEIGHT=${TFPP_SPEED_PRIOR_KL_LOSS_WEIGHT:-1.5}
export OUTPUT_RESIDUAL_SPEED_NORM_LOSS_WEIGHT=${OUTPUT_RESIDUAL_SPEED_NORM_LOSS_WEIGHT:-0.15}
export OUTPUT_RESIDUAL_GATE_BIAS=${OUTPUT_RESIDUAL_GATE_BIAS:--3.0}
export OUTPUT_RESIDUAL_SPEED_LOGIT_SCALE=${OUTPUT_RESIDUAL_SPEED_LOGIT_SCALE:-0.75}

export LR=${LR:-2.0e-5}
export BATCH_SIZE=${BATCH_SIZE:-16}
export EPOCHS=${EPOCHS:-12}
export EARLY_STOP_PATIENCE=${EARLY_STOP_PATIENCE:-4}

exec "$(dirname "$0")/train_stage1_policy_preserving_speed_dl2.sh"
