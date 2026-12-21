#!/usr/bin/env bash
set -euo pipefail

# Preserve the released TF++ ensemble and correct only frames where the exact
# runtime target-speed scalar differs materially from the PDM-Lite decision.
# Unlike v4, this uses the deployed weighted-speed/brake contract rather than
# an argmax class proxy, and it does not mix temporal future-pose weights into
# the same-frame target-speed objective.

export RUN_NAME=${RUN_NAME:-train_stage1a_speed_runtime_v5_gpu1_20260818}
export TFPP_SPEED_CORRECTION_TARGET=${TFPP_SPEED_CORRECTION_TARGET:-runtime_scalar}
export TFPP_SPEED_CORRECTION_RUNTIME_THRESHOLD_MPS=${TFPP_SPEED_CORRECTION_RUNTIME_THRESHOLD_MPS:-1.5}
export TFPP_SPEED_CORRECTION_RUNTIME_MAX_PRIOR_MPS=${TFPP_SPEED_CORRECTION_RUNTIME_MAX_PRIOR_MPS:-2.0}
export TFPP_RUNTIME_BRAKE_PROBABILITY_THRESHOLD=${TFPP_RUNTIME_BRAKE_PROBABILITY_THRESHOLD:-0.9}
export TFPP_SPEED_EXACT_SAMPLE_WEIGHTING=1

# Balance sparse correction frames without changing preserved frames. The
# residual remains post-ensemble and bounded as in v4.
export TFPP_SPEED_GATE_POSITIVE_WEIGHT=${TFPP_SPEED_GATE_POSITIVE_WEIGHT:-4.0}
export TFPP_SPEED_GATE_LOSS_WEIGHT=${TFPP_SPEED_GATE_LOSS_WEIGHT:-1.0}
export TFPP_SPEED_PRIOR_KL_LOSS_WEIGHT=${TFPP_SPEED_PRIOR_KL_LOSS_WEIGHT:-2.0}
export OUTPUT_RESIDUAL_SPEED_NORM_LOSS_WEIGHT=${OUTPUT_RESIDUAL_SPEED_NORM_LOSS_WEIGHT:-0.20}
export OUTPUT_RESIDUAL_SPEED_LOGIT_SCALE=${OUTPUT_RESIDUAL_SPEED_LOGIT_SCALE:-1.5}
export LR=${LR:-2.0e-5}
export EPOCHS=${EPOCHS:-12}
export EARLY_STOP_PATIENCE=${EARLY_STOP_PATIENCE:-4}

exec "$(dirname "$0")/train_stage1_policy_preserving_speed_post_ensemble_v4_dl2.sh"
