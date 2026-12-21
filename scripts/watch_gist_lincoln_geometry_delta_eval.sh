#!/usr/bin/env bash
set -euo pipefail

# This experiment wrapper emits one snapshot. GNU `watch` owns the refresh,
# which prevents a nested refresh loop and the resulting blank screen.
export ONCE=1

export RUN=/home/jovyan/dataset/byeongjae/runs/eval_lincoln_p6_lidar_signed_delta2_post_b2d220_gist_20261016
export TRAIN=/home/jovyan/dataset/byeongjae/runs/lincoln_p6_lidar_signed_delta2_post_v1_20261016
export DASH_TITLE='Lincoln Camera P6 + Signed D/O Delta2 LiDAR + Post — B2D220'
export ARCH_LABEL='Camera Plucker-6D + LiDAR predicted signed D/O delta2 (SE3 OFF) + Post | native PID'
exec "$(dirname "$0")/watch_gist_lincoln_camera_plucker6_b2d220.sh"
