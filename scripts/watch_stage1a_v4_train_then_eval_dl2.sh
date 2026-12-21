#!/usr/bin/env bash
set -euo pipefail

# DL2 host-side watcher: wait for post-ensemble Stage1-A v4, then evaluate the
# same 20 missions. The checkpoint metadata selects post-ensemble deployment;
# no individual model filename is selected here.

TRAIN_SESSION=${TRAIN_SESSION:-stage1a_v4_postensemble}
HOST_DATA_ROOT=${HOST_DATA_ROOT:-/media/aimlab/HDD00/users/byeongjae/workspace/teach2drive/data}
ADAPTER_ROOT=${ADAPTER_ROOT:-/media/aimlab/HDD00/users/byeongjae/workspace/teach2drive/code/teach2drive_adapter}
TRAIN_RUN_NAME=${TRAIN_RUN_NAME:-train_stage1a_speed_post_ensemble_v4_gpu0_20260818}
EVAL_RUN_NAME=${EVAL_RUN_NAME:-eval_stage1a_speed_post_ensemble_v4_20m_20260818}
GPU=${GPU:-0}
PORT=${PORT:-2064}
TM_PORT=${TM_PORT:-8064}

TRAIN_ROOT=${HOST_DATA_ROOT}/runs/${TRAIN_RUN_NAME}
TRAIN_OUT=${TRAIN_ROOT}/train
EVAL_ROOT=${HOST_DATA_ROOT}/runs/${EVAL_RUN_NAME}
CHECKPOINT=/data/dataset/byeongjae/runs/${TRAIN_RUN_NAME}/train/best_model.pt

mkdir -p "${EVAL_ROOT}"
echo "[$(date --iso-8601=seconds)] waiting for tmux=${TRAIN_SESSION}"
while tmux has-session -t "${TRAIN_SESSION}" 2>/dev/null; do
  sleep 30
done

if [[ ! -s "${TRAIN_OUT}/best_model.pt" || ! -s "${TRAIN_OUT}/summary.json" ]]; then
  echo "[$(date --iso-8601=seconds)] training did not finish with best_model.pt and summary.json" >&2
  exit 3
fi
echo "[$(date --iso-8601=seconds)] training complete; starting evaluation checkpoint=${CHECKPOINT}"

exec env \
  GPU="${GPU}" PORT="${PORT}" TM_PORT="${TM_PORT}" \
  RUN_NAME="${EVAL_RUN_NAME}" CHECKPOINT="${CHECKPOINT}" \
  VIDEO_RECORD_INDICES=0,1,2,3,4 \
  OUTPUT_RESIDUAL_BLEND=1.0 \
  OUTPUT_RESIDUAL_MODEL_NAMES= \
  OUTPUT_TRACE=1 \
  TOTAL=20 MAX_ATTEMPTS=12 \
  bash "${ADAPTER_ROOT}/scripts/supervise_policy_preserving_adapter_eval_dl2.sh"
