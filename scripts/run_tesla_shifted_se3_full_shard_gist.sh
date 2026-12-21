#!/usr/bin/env bash
set -euo pipefail

SHARD=${1:?shard index required}
GPU=${2:?gpu index required}
PORT=${3:?CARLA port required}
TM_PORT=${4:?traffic-manager port required}

[[ "${SHARD}" =~ ^[0-3]$ ]] || { echo "shard must be 0..3" >&2; exit 2; }
[[ "${GPU}" =~ ^[0-3]$ ]] || { echo "gpu must be 0..3" >&2; exit 2; }

HOME_ROOT=/home/jovyan
DATA_ROOT=${HOME_ROOT}/dataset/byeongjae
ADAPTER_ROOT=${HOME_ROOT}/teach2drive/workspace/teach2drive_adapter_tesla_helper_20260826
GARAGE_ROOT=${HOME_ROOT}/teach2drive/workspace/carla_garage_vehicle_20260824
B2D_ROOT=${GARAGE_ROOT}/Bench2Drive
CARLA_ROOT=${DATA_ROOT}/carla-simulator
RUNTIME_ROOT=${HOME_ROOT}/nvidia-runtime-575
TRAIN_RUN=${DATA_ROOT}/runs/tesla_ensemble_spatial_se3_policy_v3_20260826
RUN_DIR=${DATA_ROOT}/runs/eval_bench2drive_tesla_shifted_se3_220_gist_valid_v1_20260826
RESULT=${RUN_DIR}/results/bench2drive_${SHARD}.json
METRIC_DIR=${RUN_DIR}/metric_data
LOG=${RUN_DIR}/logs/shard${SHARD}_gpu${GPU}.log
ROUTES=${B2D_ROOT}/leaderboard/data/bench2drive220_${SHARD}_tfpp_traj.xml
TEAM_AGENT=${ADAPTER_ROOT}/scripts/tfpp_ensemble_spatial_calibration_bench2drive_agent.py
TEAM_CONFIG=${HOME_ROOT}/teach2drive/checkpoints/transfuserpp/pretrained_models/all_towns
RIG_JSON=${ADAPTER_ROOT}/configs/tesla_shifted_camera_shifted_lidar.json
ADAPTER_PATHS=${TRAIN_RUN}/train/model_0030_1/best_model.pt:${TRAIN_RUN}/train/model_0030_0/best_model.pt:${TRAIN_RUN}/train/model_0030_2/best_model.pt
MAX_RESTARTS=${MAX_RESTARTS:-20}

mkdir -p "${RUN_DIR}/results" "${METRIC_DIR}" "${RUN_DIR}/logs" /tmp/runtime-jovyan
for required in "${CARLA_ROOT}/CarlaUE4.sh" "${TEAM_AGENT}" "${TEAM_CONFIG}/config.json" \
  "${RIG_JSON}" "${ROUTES}" "${B2D_ROOT}/leaderboard/scripts/run_evaluation.sh"; do
  [[ -s "${required}" ]] || { echo "missing: ${required}" >&2; exit 2; }
done
IFS=: read -r -a checkpoint_array <<< "${ADAPTER_PATHS}"
for checkpoint in "${checkpoint_array[@]}"; do
  [[ -s "${checkpoint}" ]] || { echo "missing: ${checkpoint}" >&2; exit 2; }
done

source "${HOME_ROOT}_venv/.venv/torch2.3.0-py3.10-cuda11.8/bin/activate"
export DISPLAY=:1 SDL_VIDEODRIVER=x11 XDG_RUNTIME_DIR=/tmp/runtime-jovyan
export LD_LIBRARY_PATH="${RUNTIME_ROOT}/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
export VK_ICD_FILENAMES="${RUNTIME_ROOT}/usr/share/vulkan/icd.d/nvidia_icd.json"
export VK_LAYER_PATH="${RUNTIME_ROOT}/usr/share/vulkan/implicit_layer.d"
export PYTHON_EGG_CACHE="${HOME_ROOT}/.cache/python-eggs-tesla-gist-shard${SHARD}"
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

scenario_count=$(find "${SCENARIO_RUNNER_ROOT}/srunner/scenarios" -maxdepth 1 -name '*.py' | wc -l)
(( scenario_count >= 30 )) || {
  echo "invalid SCENARIO_RUNNER_ROOT=${SCENARIO_RUNNER_ROOT}: only ${scenario_count} Python files" >&2
  exit 3
}

cat > "${RUN_DIR}/MANIFEST_SHARD${SHARD}.txt" <<EOF
condition=Tesla Model 3 + shifted front camera + shifted roof LiDAR + checkpoint-specific SE(3) adapters
execution=GIST GPU${GPU}
routes=Bench2Drive220 shard${SHARD}, 55 routes
ego_vehicle=vehicle.tesla.model3
sensor_rig=${RIG_JSON}
adapter_checkpoints=${ADAPTER_PATHS}
scenario_runner_root=${SCENARIO_RUNNER_ROOT}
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
while (( $(record_count) < 55 )); do
  current=$(record_count)
  if (( attempt >= MAX_RESTARTS )); then
    echo "[$(date --iso-8601=seconds)] exhausted restarts records=${current}/55" | tee -a "${LOG}"
    exit 5
  fi
  if (( current == previous )); then stagnant=$((stagnant + 1)); else stagnant=0; fi
  if (( stagnant >= 3 )); then
    echo "[$(date --iso-8601=seconds)] no progress for 3 restarts records=${current}/55" | tee -a "${LOG}"
    exit 6
  fi
  previous=${current}
  attempt=$((attempt + 1))
  echo "[$(date --iso-8601=seconds)] shard=${SHARD} attempt=${attempt} records=${current}/55 gpu=${GPU}" | tee -a "${LOG}"
  set +e
  bash "${B2D_ROOT}/leaderboard/scripts/run_evaluation.sh" \
    "${PORT}" "${TM_PORT}" True "${ROUTES}" "${TEAM_AGENT}" "${TEAM_CONFIG}" \
    "${RESULT}" "${METRIC_DIR}" traj "${GPU}" >> "${LOG}" 2>&1
  status=$?
  set -e
  echo "[$(date --iso-8601=seconds)] evaluator_exit=${status} records=$(record_count)/55" | tee -a "${LOG}"
  sleep 10
done

date --iso-8601=seconds > "${RUN_DIR}/SHARD${SHARD}_COMPLETE"
echo "[$(date --iso-8601=seconds)] GIST shard${SHARD} complete records=55/55" | tee -a "${LOG}"
