#!/usr/bin/env bash
set -euo pipefail

MODE=${1:?vehicle-adapter mode required: tesla_only or lincoln_tesla}
PART=${2:?selected-route part required: 0 or 1}
GPU=${3:?GPU index required}
PORT=${4:?CARLA port required}
TM_PORT=${5:?traffic-manager port required}

[[ "${MODE}" == "tesla_only" || "${MODE}" == "lincoln_tesla" ]] || {
  echo "MODE must be tesla_only or lincoln_tesla" >&2
  exit 2
}
[[ "${PART}" =~ ^[01]$ ]] || { echo "PART must be 0 or 1" >&2; exit 2; }
[[ "${GPU}" =~ ^[0-3]$ ]] || { echo "GPU must be 0..3" >&2; exit 2; }

HOME_ROOT=/home/jovyan
DATA_ROOT=${HOME_ROOT}/dataset/byeongjae
ADAPTER_ROOT=${HOME_ROOT}/teach2drive/workspace/teach2drive_adapter_tesla_helper_20260826
GARAGE_ROOT=${HOME_ROOT}/teach2drive/workspace/carla_garage_vehicle_20260824
B2D_ROOT=${GARAGE_ROOT}/Bench2Drive
CARLA_ROOT=${DATA_ROOT}/carla-simulator
RUNTIME_ROOT=${HOME_ROOT}/nvidia-runtime-575
SE3_TRAIN=${DATA_ROOT}/runs/tesla_ensemble_spatial_se3_policy_v3_20260826
RUN_ROOT=${DATA_ROOT}/runs/vehicle_adapter_after_b2d_tesla_20260827
ROUTES=${RUN_ROOT}/selection/selected_part${PART}.xml
RESULT=${RUN_ROOT}/eval_${MODE}/results/part${PART}.json
METRIC_DIR=${RUN_ROOT}/eval_${MODE}/metric_data/part${PART}
TRACE_DIR=${RUN_ROOT}/eval_${MODE}/traces/part${PART}
LOG=${RUN_ROOT}/eval_${MODE}/logs/part${PART}_gpu${GPU}.log
STATUS_DIR=${RUN_ROOT}/eval_${MODE}/status
TEAM_AGENT=${ADAPTER_ROOT}/scripts/tfpp_ensemble_spatial_vehicle_bench2drive_agent.py
TEAM_CONFIG=${HOME_ROOT}/teach2drive/checkpoints/transfuserpp/pretrained_models/all_towns
RIG_JSON=${ADAPTER_ROOT}/configs/tesla_shifted_camera_shifted_lidar.json
SE3_CHECKPOINTS=${SE3_TRAIN}/train/model_0030_1/best_model.pt:${SE3_TRAIN}/train/model_0030_0/best_model.pt:${SE3_TRAIN}/train/model_0030_2/best_model.pt
MAX_RESTARTS=${MAX_RESTARTS:-12}

if [[ "${MODE}" == "tesla_only" ]]; then
  VEHICLE_CHECKPOINT=${RUN_ROOT}/train_tesla_only/tesla_only_control_adapter.pt
else
  VEHICLE_CHECKPOINT=${RUN_ROOT}/train_lincoln_tesla/lincoln_tesla_dynamics.pt
fi

mkdir -p "$(dirname "${RESULT}")" "${METRIC_DIR}" "${TRACE_DIR}" \
  "$(dirname "${LOG}")" "${STATUS_DIR}" /tmp/runtime-jovyan
for required in "${CARLA_ROOT}/CarlaUE4.sh" "${TEAM_AGENT}" "${TEAM_CONFIG}/config.json" \
  "${RIG_JSON}" "${ROUTES}" "${VEHICLE_CHECKPOINT}" \
  "${B2D_ROOT}/leaderboard/scripts/run_evaluation.sh"; do
  [[ -s "${required}" ]] || { echo "missing required file: ${required}" >&2; exit 3; }
done
IFS=: read -r -a se3_array <<< "${SE3_CHECKPOINTS}"
for checkpoint in "${se3_array[@]}"; do
  [[ -s "${checkpoint}" ]] || { echo "missing SE(3) checkpoint: ${checkpoint}" >&2; exit 3; }
done

expected=$(python3 - "${ROUTES}" <<'PY'
import sys
import xml.etree.ElementTree as ET
print(len(ET.parse(sys.argv[1]).getroot().findall("route")))
PY
)
if (( expected == 0 )); then
  date --iso-8601=seconds > "${STATUS_DIR}/PART${PART}_COMPLETE"
  echo "no selected routes assigned to part ${PART}"
  exit 0
fi

source "${HOME_ROOT}_venv/.venv/torch2.3.0-py3.10-cuda11.8/bin/activate"
export DISPLAY=:1 SDL_VIDEODRIVER=x11 XDG_RUNTIME_DIR=/tmp/runtime-jovyan
export LD_LIBRARY_PATH="${RUNTIME_ROOT}/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
export VK_ICD_FILENAMES="${RUNTIME_ROOT}/usr/share/vulkan/icd.d/nvidia_icd.json"
export VK_LAYER_PATH="${RUNTIME_ROOT}/usr/share/vulkan/implicit_layer.d"
export PYTHON_EGG_CACHE="${HOME_ROOT}/.cache/python-eggs-vehicle-${MODE}-part${PART}"
export PYTHONUNBUFFERED=1 CARLA_ROOT GARAGE_ROOT ADAPTER_ROOT
export WORK_DIR="${B2D_ROOT}" SCENARIO_RUNNER_ROOT="${B2D_ROOT}/scenario_runner"
export PYTHONPATH="${ADAPTER_ROOT}/scripts/bench2drive_overrides:${DATA_ROOT}/runtime/carla_py310:${CARLA_ROOT}/PythonAPI/carla:${ADAPTER_ROOT}:${ADAPTER_ROOT}/scripts:${GARAGE_ROOT}:${GARAGE_ROOT}/team_code:${B2D_ROOT}/leaderboard:${B2D_ROOT}/scenario_runner:${PYTHONPATH:-}"
export IS_BENCH2DRIVE=True SAVE_PATH="${METRIC_DIR}" DEBUG_CHALLENGE=0 RECORD_PATH=""
export EGO_VEHICLE_MODEL=vehicle.tesla.model3
export TFPP_MODEL_ORDER=model_0030_1.pth,model_0030_0.pth,model_0030_2.pth
export TFPP_SENSOR_RIG_JSON="${RIG_JSON}" TFPP_SENSOR_CAMERA=front TFPP_SENSOR_LIDAR=top
export TFPP_ENSEMBLE_SPATIAL_CALIBRATION_CHECKPOINTS="${SE3_CHECKPOINTS}"
export TFPP_VEHICLE_ADAPTER_MODE="${MODE}" TFPP_VEHICLE_ADAPTER_BLEND=1.0
export TFPP_VEHICLE_ADAPTER_TRACE_ROOT="${TRACE_DIR}"
export TFPP_VEHICLE_ADAPTER_CADENCE=5
if [[ "${MODE}" == "tesla_only" ]]; then
  export TFPP_TESLA_ONLY_CONTROL_CHECKPOINT="${VEHICLE_CHECKPOINT}"
  unset TFPP_LINCOLN_TESLA_DYNAMICS_CHECKPOINT || true
else
  export TFPP_LINCOLN_TESLA_DYNAMICS_CHECKPOINT="${VEHICLE_CHECKPOINT}"
  unset TFPP_TESLA_ONLY_CONTROL_CHECKPOINT || true
fi
unset TFPP_ADAPTER_CHECKPOINT TFPP_FEATURE_THEN_FUSION_ADAPTER_CHECKPOINT \
  TFPP_CALIBRATION_CONDITIONER_CHECKPOINT TFPP_VEHICLE_RESPONSE_ADAPTER \
  TFPP_PAIRED_DYNAMICS_CHECKPOINT TFPP_VEHICLE_DYNAMICS_CHECKPOINT \
  TFPP_OUTPUT_RESIDUAL_CHECKPOINT B2D_EXTERNAL_CARLA B2D_EXTERNAL_CARLA_PORT || true

record_count() {
  python3 - "${RESULT}" <<'PY'
import json, sys
try:
    print(len(json.load(open(sys.argv[1], encoding="utf-8"))["_checkpoint"]["records"]))
except Exception:
    print(0)
PY
}

attempt=0
previous=-1
stagnant=0
while (( $(record_count) < expected )); do
  current=$(record_count)
  if (( attempt >= MAX_RESTARTS )); then
    echo "[$(date --iso-8601=seconds)] exhausted restarts records=${current}/${expected}" | tee -a "${LOG}"
    exit 5
  fi
  if (( current == previous )); then stagnant=$((stagnant + 1)); else stagnant=0; fi
  if (( stagnant >= 3 )); then
    echo "[$(date --iso-8601=seconds)] no progress for 3 restarts records=${current}/${expected}" | tee -a "${LOG}"
    exit 6
  fi
  previous=${current}
  attempt=$((attempt + 1))
  echo "[$(date --iso-8601=seconds)] mode=${MODE} part=${PART} attempt=${attempt} records=${current}/${expected} gpu=${GPU}" | tee -a "${LOG}"
  set +e
  bash "${B2D_ROOT}/leaderboard/scripts/run_evaluation.sh" \
    "${PORT}" "${TM_PORT}" True "${ROUTES}" "${TEAM_AGENT}" "${TEAM_CONFIG}" \
    "${RESULT}" "${METRIC_DIR}" traj "${GPU}" >> "${LOG}" 2>&1
  evaluator_status=$?
  set -e
  echo "[$(date --iso-8601=seconds)] evaluator_exit=${evaluator_status} records=$(record_count)/${expected}" | tee -a "${LOG}"
  sleep 10
done

if grep -q "Skipping scenario" "${LOG}"; then
  echo "unexpected scenario skip detected; result requires manual validation" > "${STATUS_DIR}/PART${PART}_INVALID"
  exit 7
fi
date --iso-8601=seconds > "${STATUS_DIR}/PART${PART}_COMPLETE"
echo "[$(date --iso-8601=seconds)] mode=${MODE} part=${PART} complete records=${expected}/${expected}" | tee -a "${LOG}"
