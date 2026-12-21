#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-/media/aimlab/HDD00/users/byeongjae/workspace/teach2drive}
REPO=${REPO:-${ROOT}/code/teach2drive_adapter}
WAIT_SESSION=${WAIT_SESSION:-v13_targetquery_e1_full20}
RUN_NAME=${RUN_NAME:-train_stage1a_speed_runtime_v15_targetquery_vehicleover_gpu1_20260819}
POLL_SECONDS=${POLL_SECONDS:-20}

while tmux has-session -t "${WAIT_SESSION}" 2>/dev/null; do
  sleep "${POLL_SECONDS}"
done

run_dir=${ROOT}/data/runs/${RUN_NAME}
mkdir -p "${run_dir}"
cd "${REPO}"
echo "=== ${WAIT_SESSION} finished; ${RUN_NAME} start $(date --iso-8601=seconds) ===" \
  > "${run_dir}/launcher.log"
env GPUS=device=1 RUN_NAME="${RUN_NAME}" \
  bash configs/run_dl2_train_container.sh \
  bash configs/train_stage1a_speed_runtime_v15_targetquery_vehicleover_dl2.sh \
  >> "${run_dir}/launcher.log" 2>&1
