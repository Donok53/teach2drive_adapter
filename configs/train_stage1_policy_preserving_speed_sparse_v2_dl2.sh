#!/usr/bin/env bash
set -euo pipefail

# Stage 1-A v2: learn a sparse correction gate. The frozen TF++ speed decision
# is preserved whenever its selected class belongs to the expert PDM two-hot
# support. Only true class mismatches receive correction CE supervision.

export RUN_NAME=${RUN_NAME:-train_stage1a_speed_sparse_gate_v2_gpu0_20260817}
export TFPP_SPEED_CORRECTION_ONLY=1
export TFPP_SPEED_CORRECTION_SUPPORT_THRESHOLD=${TFPP_SPEED_CORRECTION_SUPPORT_THRESHOLD:-0.05}
export TFPP_SPEED_GATE_LOSS_WEIGHT=${TFPP_SPEED_GATE_LOSS_WEIGHT:-1.0}
export TFPP_SPEED_GATE_POSITIVE_WEIGHT=${TFPP_SPEED_GATE_POSITIVE_WEIGHT:-1.5}

# Strong preservation on base-correct frames. The residual remains bounded to
# the v1 range, but its gate is initialized much closer to closed.
export TFPP_SPEED_PRIOR_KL_LOSS_WEIGHT=${TFPP_SPEED_PRIOR_KL_LOSS_WEIGHT:-2.0}
export OUTPUT_RESIDUAL_SPEED_NORM_LOSS_WEIGHT=${OUTPUT_RESIDUAL_SPEED_NORM_LOSS_WEIGHT:-0.20}
export OUTPUT_RESIDUAL_GATE_BIAS=${OUTPUT_RESIDUAL_GATE_BIAS:--4.0}
export OUTPUT_RESIDUAL_SPEED_LOGIT_SCALE=${OUTPUT_RESIDUAL_SPEED_LOGIT_SCALE:-0.50}

export LR=${LR:-2.0e-5}
export EPOCHS=${EPOCHS:-12}
export EARLY_STOP_PATIENCE=${EARLY_STOP_PATIENCE:-4}

exec "$(dirname "$0")/train_stage1_policy_preserving_speed_dl2.sh"
