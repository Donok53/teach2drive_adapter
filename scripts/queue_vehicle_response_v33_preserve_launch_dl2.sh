#!/usr/bin/env bash
set -euo pipefail

# Evaluate the naturally warmed longitudinal map while preserving the
# independently identified joint launch response.  This is a vehicle-state
# decomposition (standstill launch versus moving response), not a route gate.
ROOT=${ROOT:-/media/aimlab/HDD00/users/byeongjae/workspace/teach2drive}
REPO=${REPO:-${ROOT}/code/teach2drive_adapter}
DATA=${DATA:-${ROOT}/data}
GPU=${GPU:-0}
CARLA_GRAPHICS_ADAPTER=${CARLA_GRAPHICS_ADAPTER:-1}
PORT=${PORT:-2090}
TM_PORT=${TM_PORT:-8090}
WAIT_SESSION=${WAIT_SESSION:-vehicle_response_v31_b06_head10}
RUN_NAME=${RUN_NAME:-eval_vehicle_response_v33_preserve_launch_critical6_seed0_20260820}
PANEL=${PANEL:-0,4,13,14,17,18}

CALIBRATION_ROOT=${DATA}/runs/vehicle_response_calibration_v24_natural_auto_dense_20260820
MOVING_MAP=${CALIBRATION_ROOT}/adapter_v31_baseblend0p6.json
LAUNCH_MAP=${CALIBRATION_ROOT}/adapter_v28_baseblend0p5.json
OUTPUT_MAP=${CALIBRATION_ROOT}/adapter_v33_preserve_launch.json

while tmux has-session -t "${WAIT_SESSION}" 2>/dev/null; do
  sleep 20
done

python3 - "${MOVING_MAP}" "${LAUNCH_MAP}" "${OUTPUT_MAP}" <<'PY'
import json
import sys
from pathlib import Path

moving_path, launch_path, output_path = map(Path, sys.argv[1:])
payload = json.loads(moving_path.read_text(encoding="utf-8"))
launch = json.loads(launch_path.read_text(encoding="utf-8"))
keys = (
    "launch_steer_actions",
    "launch_longitudinal_actions",
    "launch_steer_map",
    "launch_longitudinal_map",
)
for key in keys:
    if key not in launch:
        raise KeyError(f"Launch adapter is missing {key}")
    payload[key] = launch[key]
for key, value in launch.get("metadata", {}).items():
    if key.startswith("joint_launch_"):
        payload.setdefault("metadata", {})[key] = value
payload.setdefault("metadata", {}).update({
    "launch_map_source": str(launch_path),
    "moving_map_source": str(moving_path),
    "composition": "moving natural-auto response plus independently identified joint launch response",
})
output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
print(output_path)
PY

RUN_ROOT=${DATA}/runs/${RUN_NAME}
mkdir -p "${RUN_ROOT}"
env GPU="${GPU}" CARLA_GRAPHICS_ADAPTER="${CARLA_GRAPHICS_ADAPTER}" \
  PORT="${PORT}" TM_PORT="${TM_PORT}" SEED=0 RUN_NAME="${RUN_NAME}" \
  CHECKPOINT=/dev/null \
  AGENT_PATH=/data/users/byeongjae/code/teach2drive_adapter/scripts/tfpp_vehicle_response_adapter_sensor_rig_agent.py \
  EGO_VEHICLE_MODEL=vehicle.tesla.model3 \
  TFPP_MODEL_ORDER=model_0030_1.pth,model_0030_0.pth,model_0030_2.pth \
  TFPP_VEHICLE_RESPONSE_ADAPTER=/data/dataset/byeongjae/runs/vehicle_response_calibration_v24_natural_auto_dense_20260820/adapter_v33_preserve_launch.json \
  TFPP_VEHICLE_RESPONSE_BLEND=1 TFPP_VEHICLE_RESPONSE_LONGITUDINAL=1 \
  TFPP_VEHICLE_RESPONSE_TRACE=/data/dataset/byeongjae/runs/${RUN_NAME}/traces/vehicle_response.jsonl \
  TOTAL=6 MAX_ATTEMPTS=12 MISSION_INDICES="${PANEL}" \
  RECORD_VIDEO=0 VIDEO_RECORD_INDICES= DEBUG=0 MISSION_TIMEOUT_SEC=900 \
  bash "${REPO}/scripts/supervise_policy_preserving_adapter_eval_dl2.sh" \
  >> "${RUN_ROOT}/supervisor.log" 2>&1
