#!/usr/bin/env bash
set -euo pipefail

GPU=${1:?gpu index required}
PORT=${2:?CARLA port required}
TM_PORT=${3:?traffic-manager port required}
shift 3
(( $# > 0 )) || { echo "at least one route id is required" >&2; exit 2; }
ROUTE_IDS=("$@")

HOME_ROOT=/home/jovyan
DATA_ROOT=${HOME_ROOT}/dataset/byeongjae
ADAPTER_ROOT=${HOME_ROOT}/teach2drive/workspace/teach2drive_adapter_tesla_helper_20260826
GARAGE_ROOT=${HOME_ROOT}/teach2drive/workspace/carla_garage_vehicle_20260824
B2D_ROOT=${GARAGE_ROOT}/Bench2Drive
CARLA_ROOT=${DATA_ROOT}/carla-simulator
RUNTIME_ROOT=${HOME_ROOT}/nvidia-runtime-575
TRAIN_RUN=${DATA_ROOT}/runs/tesla_ensemble_spatial_se3_policy_v3_20260826
SOURCE_ROUTES=${B2D_ROOT}/leaderboard/data/bench2drive220_2_tfpp_traj.xml
RETRY_ROOT=${DATA_ROOT}/runs/eval_bench2drive_tesla_shifted_se3_skipped7_retry_gist_20260826
TEAM_AGENT=${ADAPTER_ROOT}/scripts/tfpp_ensemble_spatial_calibration_bench2drive_agent.py
TEAM_CONFIG=${HOME_ROOT}/teach2drive/checkpoints/transfuserpp/pretrained_models/all_towns
RIG_JSON=${ADAPTER_ROOT}/configs/tesla_shifted_camera_shifted_lidar.json
ADAPTER_PATHS=${TRAIN_RUN}/train/model_0030_1/best_model.pt:${TRAIN_RUN}/train/model_0030_0/best_model.pt:${TRAIN_RUN}/train/model_0030_2/best_model.pt
WORKER_LOG=${RETRY_ROOT}/worker_gpu${GPU}.log

mkdir -p "${RETRY_ROOT}/routes" "${RETRY_ROOT}/results" "${RETRY_ROOT}/metric_data" \
  "${RETRY_ROOT}/logs" "${RETRY_ROOT}/status" /tmp/runtime-jovyan

source "${HOME_ROOT}_venv/.venv/torch2.3.0-py3.10-cuda11.8/bin/activate"
export DISPLAY=:1 SDL_VIDEODRIVER=x11 XDG_RUNTIME_DIR=/tmp/runtime-jovyan
export LD_LIBRARY_PATH="${RUNTIME_ROOT}/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
export VK_ICD_FILENAMES="${RUNTIME_ROOT}/usr/share/vulkan/icd.d/nvidia_icd.json"
export VK_LAYER_PATH="${RUNTIME_ROOT}/usr/share/vulkan/implicit_layer.d"
export PYTHON_EGG_CACHE="${HOME_ROOT}/.cache/python-eggs-tesla-skipped7-gpu${GPU}"
export PYTHONUNBUFFERED=1 CARLA_ROOT GARAGE_ROOT ADAPTER_ROOT
export WORK_DIR="${B2D_ROOT}"
export SCENARIO_RUNNER_ROOT="${B2D_ROOT}/scenario_runner"
export PYTHONPATH="${ADAPTER_ROOT}/scripts/bench2drive_overrides:${DATA_ROOT}/runtime/carla_py310:${CARLA_ROOT}/PythonAPI/carla:${ADAPTER_ROOT}:${ADAPTER_ROOT}/scripts:${GARAGE_ROOT}:${GARAGE_ROOT}/team_code:${B2D_ROOT}/leaderboard:${B2D_ROOT}/scenario_runner:${PYTHONPATH:-}"
export IS_BENCH2DRIVE=True DEBUG_CHALLENGE=0 RECORD_PATH=""
export EGO_VEHICLE_MODEL=vehicle.tesla.model3
export TFPP_MODEL_ORDER=model_0030_1.pth,model_0030_0.pth,model_0030_2.pth
export TFPP_SENSOR_RIG_JSON="${RIG_JSON}" TFPP_SENSOR_CAMERA=front TFPP_SENSOR_LIDAR=top
export TFPP_ENSEMBLE_SPATIAL_CALIBRATION_CHECKPOINTS="${ADAPTER_PATHS}"
unset TFPP_ADAPTER_CHECKPOINT TFPP_FEATURE_THEN_FUSION_ADAPTER_CHECKPOINT \
  TFPP_CALIBRATION_CONDITIONER_CHECKPOINT TFPP_VEHICLE_RESPONSE_ADAPTER \
  TFPP_PAIRED_DYNAMICS_CHECKPOINT TFPP_VEHICLE_DYNAMICS_CHECKPOINT \
  TFPP_OUTPUT_RESIDUAL_CHECKPOINT B2D_EXTERNAL_CARLA B2D_EXTERNAL_CARLA_PORT || true

for route_id in "${ROUTE_IDS[@]}"; do
  route_xml=${RETRY_ROOT}/routes/route_${route_id}.xml
  result=${RETRY_ROOT}/results/route_${route_id}.json
  metric_dir=${RETRY_ROOT}/metric_data/route_${route_id}
  route_log=${RETRY_ROOT}/logs/route_${route_id}.log
  mkdir -p "${metric_dir}"

  python3 - "${SOURCE_ROUTES}" "${route_xml}" "${route_id}" <<'PY'
import copy
import sys
import xml.etree.ElementTree as ET

source, target, route_id = sys.argv[1:]
root = ET.parse(source).getroot()
matches = [route for route in root.findall("route") if route.get("id") == route_id]
if len(matches) != 1:
    raise SystemExit(f"expected one route id={route_id}, found {len(matches)}")
target_root = ET.Element(root.tag, root.attrib)
target_root.append(copy.deepcopy(matches[0]))
ET.ElementTree(target_root).write(target, encoding="utf-8", xml_declaration=True)
PY

  export SAVE_PATH="${metric_dir}"
  printf '[%s] route=%s gpu=%s starting\n' "$(date --iso-8601=seconds)" "${route_id}" "${GPU}" | tee -a "${WORKER_LOG}"
  set +e
  bash "${B2D_ROOT}/leaderboard/scripts/run_evaluation.sh" \
    "${PORT}" "${TM_PORT}" True "${route_xml}" "${TEAM_AGENT}" "${TEAM_CONFIG}" \
    "${result}" "${metric_dir}" traj "${GPU}" >> "${route_log}" 2>&1
  evaluator_status=$?
  set -e

  validation=$(python3 - "${result}" "${route_log}" <<'PY'
import json
import sys

result_path, log_path = sys.argv[1:]
try:
    records = json.load(open(result_path, "r", encoding="utf-8"))["_checkpoint"]["records"]
except Exception:
    records = []
try:
    log = open(log_path, "r", encoding="utf-8", errors="replace").read()
except OSError:
    log = ""
if "Skipping scenario" in log:
    print("INVALID_SCENARIO_SKIP")
elif len(records) != 1:
    print("INVALID_MISSING_RECORD")
elif records[0].get("status") == "Failed - Simulation crashed":
    print("INVALID_SIMULATION_CRASH")
else:
    print("VALID")
PY
  )
  printf '%s\n' "${validation}" > "${RETRY_ROOT}/status/route_${route_id}.status"
  printf '[%s] route=%s evaluator_exit=%s validation=%s\n' \
    "$(date --iso-8601=seconds)" "${route_id}" "${evaluator_status}" "${validation}" | tee -a "${WORKER_LOG}"
  sleep 10
done

date --iso-8601=seconds > "${RETRY_ROOT}/status/GPU${GPU}_COMPLETE"

