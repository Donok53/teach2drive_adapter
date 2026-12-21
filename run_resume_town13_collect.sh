#!/usr/bin/env bash
set -euo pipefail
cd "$HOME/teach2drive/workspace/teach2drive_adapter"
export START_EPISODE_INDEX=17
export EPISODES=19
export TIMEOUT=240.0
export SENSOR_TIMEOUT=20.0
bash configs/collect_vehicle_b_town13_paired_tfpp_ego_front_triplet_3h_autocarla_server.sh >> "$HOME/teach2drive/logs/collect_town13_vehicle_b_paired_3h.log" 2>&1
