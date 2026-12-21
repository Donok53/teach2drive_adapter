#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
ADAPTER_ROOT=$(pwd)

export HOST=${HOST:-127.0.0.1}
export PORT=${PORT:-35100}
export TM_PORT=${TM_PORT:-55100}
export TM_SEED=42
export PY=${PY:-"${HOME}_venv/.venv/torch2.3.0-py3.10-cuda11.8/bin/python"}
export CARLA_ROOT=${CARLA_ROOT:-"$HOME/dataset/byeongjae/carla-simulator"}
export GARAGE_ROOT=${GARAGE_ROOT:-"$HOME/teach2drive/workspace/carla_garage"}
export OUTPUT_ROOT=${OUTPUT_ROOT:-"$HOME/dataset/byeongjae/datasets/pdm_lite_lincoln_scenario_balanced_paired_rgb_lidar_3h_v1"}
export WORK_ROOT=${WORK_ROOT:-"$HOME/dataset/byeongjae/runs/pdm_lite_lincoln_scenario_balanced_paired_rgb_lidar_3h_v1_collect"}
export DATASET_NAME=${DATASET_NAME:-pdm_lite_lincoln_scenario_balanced_paired_rgb_lidar_3h_v1}
export EGO_VEHICLE_MODEL=vehicle.lincoln.mkz_2020
export ROUTE_SUBSET_XML=${ROUTE_SUBSET_XML:?route pool XML is required}
export ROUTES_SUBSET=${ROUTES_SUBSET:?one route id is required}
export TOWN=${TOWN:-pdm_lite_lincoln_scenario_balanced}
export REPETITION=0
export TIMEOUT=${TIMEOUT:-600}
export RESUME=0
export PYTHONUNBUFFERED=1
export SAVE_PATH="$OUTPUT_ROOT/data"
export CHECKPOINT_ENDPOINT=${CHECKPOINT_ENDPOINT:?route checkpoint is required}
export DEBUG_CHECKPOINT=${DEBUG_CHECKPOINT:?debug checkpoint is required}

for required in "$ROUTE_SUBSET_XML" \
  "$ADAPTER_ROOT/scripts/pdm_lite_lincoln_scenario_balanced_dual_sensor_agent.py"; do
  [[ -s "$required" ]] || { echo "missing: $required" >&2; exit 2; }
done
mkdir -p "$OUTPUT_ROOT/data" "$OUTPUT_ROOT/results" "$WORK_ROOT"

cd "$GARAGE_ROOT"
export SCENARIO_RUNNER_ROOT="$GARAGE_ROOT/scenario_runner_autopilot"
export LEADERBOARD_ROOT="$GARAGE_ROOT/leaderboard_autopilot"
export CARLA_SERVER="$CARLA_ROOT/CarlaUE4.sh"
export PYTHONPATH="$ADAPTER_ROOT/scripts/dual_lidar_runtime:$HOME/dataset/byeongjae/runtime/carla_py310:$CARLA_ROOT/PythonAPI/carla:$GARAGE_ROOT/leaderboard_autopilot:$GARAGE_ROOT/scenario_runner_autopilot:$GARAGE_ROOT/team_code:$ADAPTER_ROOT/scripts:${PYTHONPATH:-}"
export REPETITIONS=1
export TEAM_AGENT="$ADAPTER_ROOT/scripts/pdm_lite_lincoln_scenario_balanced_dual_sensor_agent.py"
export CHALLENGE_TRACK_CODENAME=MAP
export ROUTES="$ROUTE_SUBSET_XML"
export TEAM_CONFIG="$ROUTE_SUBSET_XML"
export DATAGEN=1

"$PY" leaderboard_autopilot/leaderboard/leaderboard_evaluator_local.py \
  --host "$HOST" --port "$PORT" \
  --traffic-manager-port "$TM_PORT" --traffic-manager-seed 42 \
  --routes "$ROUTE_SUBSET_XML" --routes-subset "$ROUTES_SUBSET" \
  --repetitions 1 --track MAP --checkpoint "$CHECKPOINT_ENDPOINT" \
  --debug-checkpoint "$DEBUG_CHECKPOINT" --agent "$TEAM_AGENT" \
  --agent-config "$ROUTE_SUBSET_XML" --debug 0 --resume 0 --timeout "$TIMEOUT"
