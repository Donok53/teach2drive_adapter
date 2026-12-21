#!/usr/bin/env bash
set -euo pipefail

CODE=${CODE:-/home/jovyan/teach2drive/workspace/teach2drive_adapter_tesla_helper_20260826}
ROOT=${ROOT:-/home/jovyan/dataset/byeongjae}

exec env \
  TRAIN="${ROOT}/runs/lincoln_camera10_lidar2_post_v1_20261014" \
  RUN="${ROOT}/runs/eval_lincoln_camera10_lidar2_post_b2d220_gist_20261014" \
  CAMERA_CONDITION_MODE=delta10 \
  CAMERA_CHECKPOINT_ROOT="${ROOT}/runs/lincoln_disentangled_sensor_post_3h_v1_20260914/train/camera" \
  LIDAR_CHECKPOINT_ROOT="${ROOT}/runs/lincoln_camera_plucker6_sensor_post_v1_20261013/train/lidar" \
  CAMERA_DESCRIPTION='legacy delta-ray 10D' \
  SESSION_PREFIX=lincoln_c10_l2_b2d220_g \
  bash "${CODE}/scripts/wait_then_eval_lincoln_camera_plucker6_b2d220_gist.sh"
