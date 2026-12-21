#!/usr/bin/env bash
set -euo pipefail

ROOT=/home/jovyan/teach2drive/workspace/teach2drive_adapter_tesla_helper_20260826
WAIT_LOG=/home/jovyan/dataset/byeongjae/runs/pdm_lite_tesla_paired_rgb_dual_lidar_8town_3h_collect/gpu1_wait.log
mkdir -p "$(dirname "${WAIT_LOG}")"

tmux has-session -t =pdm_dual_lidar_gpu0 2>/dev/null || \
  tmux new-session -d -s pdm_dual_lidar_gpu0 \
  "bash '${ROOT}/scripts/run_pdm_lite_dual_lidar_queue_worker_gist.sh' 0 35100 55100"

if ! tmux has-session -t =pdm_dual_lidar_gpu1_wait 2>/dev/null && \
   ! tmux has-session -t =pdm_dual_lidar_gpu1 2>/dev/null; then
  tmux new-session -d -s pdm_dual_lidar_gpu1_wait \
    "bash '${ROOT}/scripts/wait_then_start_pdm_dual_lidar_gpu1_gist.sh'"
fi
