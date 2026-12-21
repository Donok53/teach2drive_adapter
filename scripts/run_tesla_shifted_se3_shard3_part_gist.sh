#!/usr/bin/env bash
set -euo pipefail

PART=${1:?part name required}
GPU=${2:?gpu index required}
SLICE_START=${3:?slice start required}
SLICE_END=${4:?slice end required}
PORT=${5:?CARLA port required}
TM_PORT=${6:?traffic-manager port required}

case "${PART}" in
  head|tail) ;;
  *) echo "part must be head or tail" >&2; exit 2 ;;
esac
EXPECTED=$((SLICE_END - SLICE_START))
(( EXPECTED > 0 )) || { echo "empty route slice" >&2; exit 2; }

HOME_ROOT=/home/jovyan
DATA_ROOT=${HOME_ROOT}/dataset/byeongjae
ADAPTER_ROOT=${HOME_ROOT}/teach2drive/workspace/teach2drive_adapter_tesla_helper_20260826
GARAGE_ROOT=${HOME_ROOT}/teach2drive/workspace/carla_garage_vehicle_20260824
B2D_ROOT=${GARAGE_ROOT}/Bench2Drive
CARLA_ROOT=${DATA_ROOT}/carla-simulator
RUNTIME_ROOT=${HOME_ROOT}/nvidia-runtime-575
TRAIN_RUN=${DATA_ROOT}/runs/tesla_ensemble_spatial_se3_policy_v3_20260826
RUN_DIR=${DATA_ROOT}/runs/eval_bench2drive_tesla_shifted_se3_shard3_gist_helpers_20260826
SOURCE_ROUTES=${B2D_ROOT}/leaderboard/data/bench2drive220_3_tfpp_traj.xml
ROUTES=${RUN_DIR}/routes/bench2drive_3_${PART}.xml
RESULT=${RUN_DIR}/results/bench2drive_3_${PART}.json
METRIC_DIR=${RUN_DIR}/metric_data/${PART}
LOG=${RUN_DIR}/logs/${PART}.log
MARKER=${RUN_DIR}/${PART^^}_COMPLETE
TEAM_AGENT=${ADAPTER_ROOT}/scripts/tfpp_ensemble_spatial_calibration_bench2drive_agent.py
TEAM_CONFIG=${HOME_ROOT}/teach2drive/checkpoints/transfuserpp/pretrained_models/all_towns
RIG_JSON=${ADAPTER_ROOT}/configs/tesla_shifted_camera_shifted_lidar.json
ADAPTER_PATHS=${TRAIN_RUN}/train/model_0030_1/best_model.pt:${TRAIN_RUN}/train/model_0030_0/best_model.pt:${TRAIN_RUN}/train/model_0030_2/best_model.pt
MAX_RESTARTS=20

mkdir -p "${RUN_DIR}/routes" "${RUN_DIR}/results" "${METRIC_DIR}" "${RUN_DIR}/logs" /tmp/runtime-jovyan
for required in "${CARLA_ROOT}/CarlaUE4.sh" "${TEAM_AGENT}" "${TEAM_CONFIG}/config.json" \
  "${RIG_JSON}" "${SOURCE_ROUTES}" "${B2D_ROOT}/leaderboard/scripts/run_evaluation.sh"; do
  [[ -s "${required}" ]] || { echo "missing: ${required}" >&2; exit 2; }
done
IFS=: read -r -a checkpoint_array <<< "${ADAPTER_PATHS}"
for checkpoint in "${checkpoint_array[@]}"; do
  [[ -s "${checkpoint}" ]] || { echo "missing: ${checkpoint}" >&2; exit 2; }
done

python3 - "${SOURCE_ROUTES}" "${ROUTES}" "${SLICE_START}" "${SLICE_END}" <<'PY'
import copy
import sys
import xml.etree.ElementTree as ET

source, target, start_text, end_text = sys.argv[1:]
start, end = int(start_text), int(end_text)
tree = ET.parse(source)
source_root = tree.getroot()
routes = source_root.findall("route")
if len(routes) != 55:
    raise SystemExit(f"expected 55 source routes, found {len(routes)}")
selected = routes[start:end]
if len(selected) != end - start:
    raise SystemExit(f"invalid slice [{start}:{end}], selected {len(selected)}")
target_root = ET.Element(source_root.tag, source_root.attrib)
for route in selected:
    target_root.append(copy.deepcopy(route))
ET.ElementTree(target_root).write(target, encoding="utf-8", xml_declaration=True)
print(f"wrote {len(selected)} routes to {target}")
PY

source "${HOME_ROOT}_venv/.venv/torch2.3.0-py3.10-cuda11.8/bin/activate"
export DISPLAY=:1 SDL_VIDEODRIVER=x11 XDG_RUNTIME_DIR=/tmp/runtime-jovyan
export LD_LIBRARY_PATH="${RUNTIME_ROOT}/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
export VK_ICD_FILENAMES="${RUNTIME_ROOT}/usr/share/vulkan/icd.d/nvidia_icd.json"
export VK_LAYER_PATH="${RUNTIME_ROOT}/usr/share/vulkan/implicit_layer.d"
export PYTHON_EGG_CACHE="${HOME_ROOT}/.cache/python-eggs-tesla-shard3-${PART}"
export PYTHONUNBUFFERED=1 CARLA_ROOT GARAGE_ROOT ADAPTER_ROOT
export WORK_DIR="${B2D_ROOT}"
export SCENARIO_RUNNER_ROOT="${B2D_ROOT}/scenario_runner"
export PYTHONPATH="${ADAPTER_ROOT}/scripts/bench2drive_overrides:${DATA_ROOT}/runtime/carla_py310:${CARLA_ROOT}/PythonAPI/carla:${ADAPTER_ROOT}:${ADAPTER_ROOT}/scripts:${GARAGE_ROOT}:${GARAGE_ROOT}/team_code:${B2D_ROOT}/leaderboard:${B2D_ROOT}/scenario_runner:${PYTHONPATH:-}"
export IS_BENCH2DRIVE=True SAVE_PATH="${METRIC_DIR}" DEBUG_CHALLENGE=0 RECORD_PATH=""
export EGO_VEHICLE_MODEL=vehicle.tesla.model3
export TFPP_MODEL_ORDER=model_0030_1.pth,model_0030_0.pth,model_0030_2.pth
export TFPP_SENSOR_RIG_JSON="${RIG_JSON}" TFPP_SENSOR_CAMERA=front TFPP_SENSOR_LIDAR=top
export TFPP_ENSEMBLE_SPATIAL_CALIBRATION_CHECKPOINTS="${ADAPTER_PATHS}"
unset TFPP_ADAPTER_CHECKPOINT TFPP_FEATURE_THEN_FUSION_ADAPTER_CHECKPOINT \
  TFPP_CALIBRATION_CONDITIONER_CHECKPOINT TFPP_VEHICLE_RESPONSE_ADAPTER \
  TFPP_PAIRED_DYNAMICS_CHECKPOINT TFPP_VEHICLE_DYNAMICS_CHECKPOINT \
  TFPP_OUTPUT_RESIDUAL_CHECKPOINT B2D_EXTERNAL_CARLA B2D_EXTERNAL_CARLA_PORT || true

cat > "${RUN_DIR}/MANIFEST_${PART}.txt" <<EOF
condition=Tesla Model 3 + shifted front camera + shifted roof LiDAR + checkpoint-specific SE(3) adapters
source_run=DL2 eval_bench2drive_tesla_shifted_se3_220_2gpu_seed0_v5_20260826
helper_server=GIST GPU${GPU}
routes=Bench2Drive220 shard3 slice [${SLICE_START}:${SLICE_END}], ${EXPECTED} routes
ego_vehicle=vehicle.tesla.model3
sensor_rig=${RIG_JSON}
adapter_checkpoints=${ADAPTER_PATHS}
started=$(date --iso-8601=seconds)
EOF

record_count() {
  python3 - "${RESULT}" <<'PY'
import json, sys
try:
    print(len(json.load(open(sys.argv[1]))["_checkpoint"]["records"]))
except Exception:
    print(0)
PY
}

attempt=0
previous=-1
stagnant=0
while (( $(record_count) < EXPECTED )); do
  current=$(record_count)
  if (( attempt >= MAX_RESTARTS )); then
    echo "[$(date --iso-8601=seconds)] exhausted restarts records=${current}/${EXPECTED}" | tee -a "${LOG}"
    exit 5
  fi
  if (( current == previous )); then stagnant=$((stagnant + 1)); else stagnant=0; fi
  if (( stagnant >= 3 )); then
    echo "[$(date --iso-8601=seconds)] no progress for 3 restarts records=${current}/${EXPECTED}" | tee -a "${LOG}"
    exit 6
  fi
  previous=${current}
  attempt=$((attempt + 1))
  echo "[$(date --iso-8601=seconds)] part=${PART} attempt=${attempt} records=${current}/${EXPECTED} gpu=${GPU}" | tee -a "${LOG}"
  set +e
  bash "${B2D_ROOT}/leaderboard/scripts/run_evaluation.sh" \
    "${PORT}" "${TM_PORT}" True "${ROUTES}" "${TEAM_AGENT}" "${TEAM_CONFIG}" \
    "${RESULT}" "${METRIC_DIR}" traj "${GPU}" >> "${LOG}" 2>&1
  status=$?
  set -e
  echo "[$(date --iso-8601=seconds)] evaluator_exit=${status} records=$(record_count)/${EXPECTED}" | tee -a "${LOG}"
  sleep 10
done

date --iso-8601=seconds > "${MARKER}"
echo "[$(date --iso-8601=seconds)] shard3 ${PART} complete records=${EXPECTED}/${EXPECTED}" | tee -a "${LOG}"
