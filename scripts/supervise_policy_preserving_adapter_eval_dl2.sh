#!/usr/bin/env bash
set -u

GPU=${GPU:?Set GPU}
CARLA_GRAPHICS_ADAPTER=${CARLA_GRAPHICS_ADAPTER:-0}
PORT=${PORT:?Set PORT}
TM_PORT=${TM_PORT:?Set TM_PORT}
RUN_NAME=${RUN_NAME:?Set RUN_NAME}
CHECKPOINT=${CHECKPOINT:?Set CHECKPOINT}
HOST_DATA_ROOT=${HOST_DATA_ROOT:-/media/aimlab/HDD00/users/byeongjae/workspace/teach2drive/data}
ADAPTER_ROOT=${ADAPTER_ROOT:-/media/aimlab/HDD00/users/byeongjae/workspace/teach2drive/code/teach2drive_adapter}
TOTAL=${TOTAL:-20}
START_INDEX_FLOOR=${START_INDEX_FLOOR:-0}
MAX_ATTEMPTS=${MAX_ATTEMPTS:-12}
INITIAL_PID=${INITIAL_PID:-}
SEED=${SEED:-0}
AGENT_PATH=${AGENT_PATH:-}
EGO_VEHICLE_MODEL=${EGO_VEHICLE_MODEL:-vehicle.tesla.model3}
TFPP_MODEL_ORDER=${TFPP_MODEL_ORDER:-}
TFPP_SENSOR_RIG=${TFPP_SENSOR_RIG:-tfpp_ego}
TFPP_SENSOR_RIG_JSON=${TFPP_SENSOR_RIG_JSON:-}
TFPP_SENSOR_CAMERA=${TFPP_SENSOR_CAMERA:-front}
TFPP_SENSOR_LIDAR=${TFPP_SENSOR_LIDAR:-top}
TFPP_ENSEMBLE_SPATIAL_CALIBRATION_CHECKPOINTS=${TFPP_ENSEMBLE_SPATIAL_CALIBRATION_CHECKPOINTS:-}
RECORD_VIDEO=${RECORD_VIDEO:-1}
DEBUG=${DEBUG:-1}
MISSION_TIMEOUT_SEC=${MISSION_TIMEOUT_SEC:-500}
MISSION_INDICES=${MISSION_INDICES:-}
VIDEO_RECORD_INDICES=${VIDEO_RECORD_INDICES:-0,1,2,3,4}
SUMMARY=${HOST_DATA_ROOT}/runs/${RUN_NAME}/summary.tsv

if [[ -n "${INITIAL_PID}" ]]; then
  while kill -0 "${INITIAL_PID}" 2>/dev/null; do sleep 15; done
fi

for attempt in $(seq 1 "${MAX_ATTEMPTS}"); do
  next_index=$(python3 - "${SUMMARY}" <<'PY'
import csv, sys
from pathlib import Path
path = Path(sys.argv[1])
best = -1
if path.exists():
    with path.open("r", encoding="utf-8") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            try: best = max(best, int(row["index"]))
            except (KeyError, TypeError, ValueError): pass
print(best + 1)
PY
  )
  if (( next_index < START_INDEX_FLOOR )); then
    next_index=${START_INDEX_FLOOR}
  fi
  if (( next_index >= TOTAL )); then
    echo "[$(date --iso-8601=seconds)] evaluation complete rows=${next_index}/${TOTAL}"
    exit 0
  fi
  echo "[$(date --iso-8601=seconds)] resume=${attempt} start=${next_index} remaining=$((TOTAL-next_index))"
  set +e
  (cd "${ADAPTER_ROOT}" && env GPU="${GPU}" CARLA_GRAPHICS_ADAPTER="${CARLA_GRAPHICS_ADAPTER}" \
    PORT="${PORT}" TM_PORT="${TM_PORT}" SEED="${SEED}" \
    AGENT_PATH="${AGENT_PATH}" EGO_VEHICLE_MODEL="${EGO_VEHICLE_MODEL}" \
    TFPP_MODEL_ORDER="${TFPP_MODEL_ORDER}" \
    TFPP_SENSOR_RIG="${TFPP_SENSOR_RIG}" TFPP_SENSOR_RIG_JSON="${TFPP_SENSOR_RIG_JSON}" \
    TFPP_SENSOR_CAMERA="${TFPP_SENSOR_CAMERA}" TFPP_SENSOR_LIDAR="${TFPP_SENSOR_LIDAR}" \
    TFPP_ENSEMBLE_SPATIAL_CALIBRATION_CHECKPOINTS="${TFPP_ENSEMBLE_SPATIAL_CALIBRATION_CHECKPOINTS}" \
    DEBUG="${DEBUG}" MISSION_TIMEOUT_SEC="${MISSION_TIMEOUT_SEC}" \
    RUN_NAME="${RUN_NAME}" CHECKPOINT="${CHECKPOINT}" START_INDEX="${next_index}" \
    LIMIT="$((TOTAL-next_index))" RECORD_VIDEO="${RECORD_VIDEO}" VIDEO_RECORD_INDICES="${VIDEO_RECORD_INDICES}" \
    MISSION_INDICES="${MISSION_INDICES}" \
    bash scripts/run_policy_preserving_adapter_eval_dl2.sh)
  status=$?
  set -e
  echo "[$(date --iso-8601=seconds)] attempt=${attempt} exit=${status}"
  sleep 10
done
exit 2
