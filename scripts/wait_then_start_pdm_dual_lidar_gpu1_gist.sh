#!/usr/bin/env bash
set -euo pipefail

ROOT=/home/jovyan/teach2drive/workspace/teach2drive_adapter_tesla_helper_20260826
LOG=/home/jovyan/dataset/byeongjae/runs/pdm_lite_tesla_paired_rgb_dual_lidar_8town_3h_collect/gpu1_wait.log

while tmux has-session -t =b2d_tesla_rescue_gpu1 2>/dev/null || \
      pgrep -af leaderboard_evaluator | grep -Eq '34300|graphicsadapter=1'; do
  printf '[%s] waiting for current GPU1 evaluation\n' "$(date --iso-8601=seconds)" >> "${LOG}"
  sleep 30
done
while (( $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 1 | tr -d ' ') > 1000 )); do
  sleep 30
done
tmux new-session -d -s pdm_dual_lidar_gpu1 \
  "bash '${ROOT}/scripts/run_pdm_lite_dual_lidar_queue_worker_gist.sh' 1 35300 55300"
