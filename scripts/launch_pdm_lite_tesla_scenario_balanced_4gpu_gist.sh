#!/usr/bin/env bash
set -euo pipefail

ROOT=/home/jovyan/teach2drive/workspace/teach2drive_adapter_tesla_helper_20260826
RUN=/home/jovyan/dataset/byeongjae/runs/pdm_lite_tesla_scenario_balanced_paired_rgb_lidar_3h_v1_collect
mkdir -p "${RUN}"

for gpu in 0 1 2 3; do
  port=$((35100 + gpu * 100))
  tm_port=$((55100 + gpu * 100))
  session=pdm_balanced_dual_gpu${gpu}
  tmux has-session -t "=${session}" 2>/dev/null || \
    tmux new-session -d -s "${session}" \
      "bash '${ROOT}/scripts/run_pdm_lite_tesla_scenario_balanced_queue_worker_gist.sh' '${gpu}' '${port}' '${tm_port}'"
done

printf '%s\n' "started shared manifest queue on GPUs 0,1,2,3"
