#!/usr/bin/env bash
set -euo pipefail

# Paired A/B camera collection with every non-camera factor held fixed.
# CARLA must already be listening on HOST:PORT.

export HOST=${HOST:-127.0.0.1}
export PORT=${PORT:-2160}
export CARLA_ROOT=${CARLA_ROOT:-/carla}
export OUTPUT_ROOT=${OUTPUT_ROOT:-/data/dataset/byeongjae/datasets/lincoln_camera_se3_paired_v1}
export MAP=${MAP:-Town13}
export VEHICLE_FILTER=vehicle.lincoln.mkz_2020
export PROFILES=${PROFILES:-tfpp_ego,front_camera_shifted}
export PRIMARY_PROFILE=${PRIMARY_PROFILE:-front_camera_shifted}
export COLLECTION_MODE=paired
export EPISODES=${EPISODES:-2}
export START_EPISODE_INDEX=${START_EPISODE_INDEX:-0}
export EPISODE_SEC=${EPISODE_SEC:-120}
export DURATION_HOURS=${DURATION_HOURS:-0.0}
export TRAFFIC_SCHEDULE=${TRAFFIC_SCHEDULE:-vehicle_b_mixed}
export TRAFFIC_SCHEDULE_SEED=${TRAFFIC_SCHEDULE_SEED:-2026}
export TRAFFIC_VEHICLES=${TRAFFIC_VEHICLES:-40}
export FAIL_ON_INVALID_MOTION=${FAIL_ON_INVALID_MOTION:-1}
export MIN_MOVING_RATIO=${MIN_MOVING_RATIO:-0.20}
export MIN_PATH_LENGTH_M=${MIN_PATH_LENGTH_M:-50}
export LIDAR_FORMAT=${LIDAR_FORMAT:-npz}
export OVERWRITE=${OVERWRITE:-0}
export TIMEOUT=${TIMEOUT:-180}

exec bash configs/collect_transfuserpp_2h.sh
