#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-/media/aimlab/HDD00/users/byeongjae/workspace/teach2drive}
for session in vehicle_response_native_panel; do
  while tmux has-session -t "${session}" 2>/dev/null; do
    sleep 20
  done
done

cd "${ROOT}/code/teach2drive_adapter"
BASE_NAME=eval_vehicle_response_v2_joint \
BLENDS=b1:1.0 WAIT_SESSION= \
GPU=0 CARLA_GRAPHICS_ADAPTER=1 PORT=2090 TM_PORT=8090 \
RESPONSE_ADAPTER=/data/dataset/byeongjae/runs/vehicle_response_calibration_v2_20260819/adapter_class_preserving.json \
RESPONSE_LONGITUDINAL=1 \
bash scripts/run_vehicle_response_paired_eval_dl2.sh
