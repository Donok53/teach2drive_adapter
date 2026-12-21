#!/usr/bin/env bash
set -euo pipefail
ROOT=/home/jovyan/teach2drive/workspace/teach2drive_adapter_tesla_helper_20260826
if ! tmux has-session -t =b2d_canonical_lidar_wait 2>/dev/null; then
  tmux new-session -d -s b2d_canonical_lidar_wait \
    "bash '${ROOT}/scripts/prepare_and_launch_tesla_canonical_lidar_b2d_gist.sh'"
fi
