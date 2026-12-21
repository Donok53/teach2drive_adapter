#!/usr/bin/env bash
set -euo pipefail

GPU=1
PORT=30600
TM_PORT=50600
ROUTE_ID=28330
MAX_ATTEMPTS=5

HOME_ROOT=/home/jovyan
DATA_ROOT=${HOME_ROOT}/dataset/byeongjae
ADAPTER_ROOT=${HOME_ROOT}/teach2drive/workspace/teach2drive_adapter_tesla_helper_20260826
GARAGE_ROOT=${HOME_ROOT}/teach2drive/workspace/carla_garage_vehicle_20260824
B2D_ROOT=${GARAGE_ROOT}/Bench2Drive
CARLA_ROOT=${DATA_ROOT}/carla-simulator
RUNTIME_ROOT=${HOME_ROOT}/nvidia-runtime-575
TRAIN_RUN=${DATA_ROOT}/runs/tesla_ensemble_spatial_se3_policy_v3_20260826
SOURCE_ROUTES=${B2D_ROOT}/leaderboard/data/bench2drive220_3_tfpp_traj.xml
RETRY_ROOT=${DATA_ROOT}/runs/eval_bench2drive_tesla_shifted_se3_route28330_retry_gist_gpu1_20260826
ROUTES=${RETRY_ROOT}/route_${ROUTE_ID}.xml
LOG=${RETRY_ROOT}/retry.log
TEAM_AGENT=${ADAPTER_ROOT}/scripts/tfpp_ensemble_spatial_calibration_bench2drive_agent.py
TEAM_CONFIG=${HOME_ROOT}/teach2drive/checkpoints/transfuserpp/pretrained_models/all_towns
RIG_JSON=${ADAPTER_ROOT}/configs/tesla_shifted_camera_shifted_lidar.json
ADAPTER_PATHS=${TRAIN_RUN}/train/model_0030_1/best_model.pt:${TRAIN_RUN}/train/model_0030_0/best_model.pt:${TRAIN_RUN}/train/model_0030_2/best_model.pt

mkdir -p "${RETRY_ROOT}/attempts" "${RETRY_ROOT}/logs" /tmp/runtime-jovyan

python3 - "${SOURCE_ROUTES}" "${ROUTES}" "${ROUTE_ID}" <<'PY'
import copy
import sys
import xml.etree.ElementTree as ET

source, target, route_id = sys.argv[1:]
tree = ET.parse(source)
root = tree.getroot()
matches = [route for route in root.findall("route") if route.get("id") == route_id]
if len(matches) != 1:
    raise SystemExit(f"expected exactly one route id={route_id}, found {len(matches)}")
target_root = ET.Element(root.tag, root.attrib)
target_root.append(copy.deepcopy(matches[0]))
ET.ElementTree(target_root).write(target, encoding="utf-8", xml_declaration=True)
PY

source "${HOME_ROOT}_venv/.venv/torch2.3.0-py3.10-cuda11.8/bin/activate"
export DISPLAY=:1 SDL_VIDEODRIVER=x11 XDG_RUNTIME_DIR=/tmp/runtime-jovyan
export LD_LIBRARY_PATH="${RUNTIME_ROOT}/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
export VK_ICD_FILENAMES="${RUNTIME_ROOT}/usr/share/vulkan/icd.d/nvidia_icd.json"
export VK_LAYER_PATH="${RUNTIME_ROOT}/usr/share/vulkan/implicit_layer.d"
export PYTHON_EGG_CACHE="${HOME_ROOT}/.cache/python-eggs-tesla-route-${ROUTE_ID}"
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

status_of() {
  python3 - "$1" <<'PY'
import json
import sys
try:
    records = json.load(open(sys.argv[1], "r", encoding="utf-8"))["_checkpoint"]["records"]
    print(records[0].get("status", "") if len(records) == 1 else "")
except Exception:
    print("")
PY
}

for attempt in $(seq 1 "${MAX_ATTEMPTS}"); do
  attempt_name=$(printf 'attempt_%02d' "${attempt}")
  attempt_root=${RETRY_ROOT}/attempts/${attempt_name}
  result=${attempt_root}/route_${ROUTE_ID}.json
  metric_dir=${attempt_root}/metric_data
  attempt_log=${RETRY_ROOT}/logs/${attempt_name}.log
  mkdir -p "${attempt_root}" "${metric_dir}"
  export SAVE_PATH="${metric_dir}"

  echo "[$(date --iso-8601=seconds)] route=${ROUTE_ID} attempt=${attempt}/${MAX_ATTEMPTS} gpu=${GPU}" | tee -a "${LOG}"
  set +e
  bash "${B2D_ROOT}/leaderboard/scripts/run_evaluation.sh" \
    "${PORT}" "${TM_PORT}" True "${ROUTES}" "${TEAM_AGENT}" "${TEAM_CONFIG}" \
    "${result}" "${metric_dir}" traj "${GPU}" >> "${attempt_log}" 2>&1
  evaluator_status=$?
  set -e
  route_status=$(status_of "${result}")
  echo "[$(date --iso-8601=seconds)] evaluator_exit=${evaluator_status} status=${route_status:-missing}" | tee -a "${LOG}"

  case "${route_status}" in
    Completed|"Failed - TickRuntime")
      cp "${result}" "${RETRY_ROOT}/validated_result.json"
      printf '%s\n' "${attempt_name}" > "${RETRY_ROOT}/VALIDATED_ATTEMPT"
      date --iso-8601=seconds > "${RETRY_ROOT}/COMPLETE"
      echo "[$(date --iso-8601=seconds)] valid policy result captured from ${attempt_name}: ${route_status}" | tee -a "${LOG}"
      exit 0
      ;;
  esac
  sleep 10
done

echo "[$(date --iso-8601=seconds)] no valid policy result after ${MAX_ATTEMPTS} attempts" | tee -a "${LOG}"
exit 7
