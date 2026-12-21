#!/usr/bin/env bash
set -euo pipefail

HOST_ROOT=${HOST_ROOT:-/media/aimlab/HDD00/users/byeongjae/workspace/teach2drive}
WORKSPACE_ROOT=${WORKSPACE_ROOT:-/media/aimlab/HDD00/users/byeongjae/workspace}
CODE_ROOT=${HOST_ROOT}/code
DATA_ROOT=${HOST_ROOT}/data
ADAPTER_ROOT=${CODE_ROOT}/teach2drive_adapter
GARAGE_ROOT=${CODE_ROOT}/carla_garage
B2D_ROOT=${GARAGE_ROOT}/Bench2Drive
CARLA_ROOT=${WORKSPACE_ROOT}/carla/carla_0.9.15
RUNTIME_CARLA=${DATA_ROOT}/runtime/carla_py310
IMAGE=${IMAGE:-teach2drive-eval-py310:dl2}

TRAIN_RUN=${TRAIN_RUN:-tesla_ensemble_spatial_se3_policy_v3_20260826}
RUN_NAME=${RUN_NAME:-eval_bench2drive_tesla_shifted_se3_220_2gpu_seed0_v5_20260826}
RUN_DIR=${DATA_ROOT}/runs/${RUN_NAME}
RESULT_DIR=${RUN_DIR}/results
METRIC_DIR=${RUN_DIR}/metric_data
LOG_DIR=${RUN_DIR}/logs
HF_CACHE=${DATA_ROOT}/runtime/huggingface
MAX_WORKER_RESTARTS=${MAX_WORKER_RESTARTS:-20}

CONTAINER_CODE=/data/users/byeongjae/code
CONTAINER_DATA=/data/dataset/byeongjae
CONTAINER_ADAPTER=${CONTAINER_CODE}/teach2drive_adapter
CONTAINER_GARAGE=${CONTAINER_CODE}/carla_garage
CONTAINER_B2D=${CONTAINER_GARAGE}/Bench2Drive
CONTAINER_RUN=${CONTAINER_DATA}/runs/${RUN_NAME}
CONTAINER_TEAM_CONFIG=${CONTAINER_DATA}/checkpoints/transfuserpp/pretrained_models/all_towns
CONTAINER_AGENT=${CONTAINER_ADAPTER}/scripts/tfpp_ensemble_spatial_calibration_bench2drive_agent.py
CONTAINER_RIG=${CONTAINER_ADAPTER}/configs/tesla_shifted_camera_shifted_lidar.json
CONTAINER_OVERRIDES=${CONTAINER_ADAPTER}/scripts/bench2drive_overrides
CONTAINER_CHECKPOINTS=${CONTAINER_DATA}/runs/${TRAIN_RUN}/train/model_0030_1/best_model.pt:${CONTAINER_DATA}/runs/${TRAIN_RUN}/train/model_0030_0/best_model.pt:${CONTAINER_DATA}/runs/${TRAIN_RUN}/train/model_0030_2/best_model.pt

mkdir -p "${RESULT_DIR}" "${METRIC_DIR}" "${LOG_DIR}" "${HF_CACHE}"

for required in \
  "${CARLA_ROOT}/CarlaUE4.sh" \
  "${ADAPTER_ROOT}/scripts/tfpp_ensemble_spatial_calibration_bench2drive_agent.py" \
  "${ADAPTER_ROOT}/scripts/bench2drive_overrides/sitecustomize.py" \
  "${ADAPTER_ROOT}/configs/tesla_shifted_camera_shifted_lidar.json" \
  "${DATA_ROOT}/checkpoints/transfuserpp/pretrained_models/all_towns/config.json" \
  "${DATA_ROOT}/checkpoints/transfuserpp/pretrained_models/all_towns/model_0030_0.pth" \
  "${DATA_ROOT}/checkpoints/transfuserpp/pretrained_models/all_towns/model_0030_1.pth" \
  "${DATA_ROOT}/checkpoints/transfuserpp/pretrained_models/all_towns/model_0030_2.pth" \
  "${DATA_ROOT}/runs/${TRAIN_RUN}/train/model_0030_0/best_model.pt" \
  "${DATA_ROOT}/runs/${TRAIN_RUN}/train/model_0030_1/best_model.pt" \
  "${DATA_ROOT}/runs/${TRAIN_RUN}/train/model_0030_2/best_model.pt" \
  "${B2D_ROOT}/leaderboard/leaderboard/leaderboard_evaluator.py" \
  "${B2D_ROOT}/tools/merge_route_json.py"; do
  [[ -s "${required}" ]] || { echo "missing required file: ${required}" >&2; exit 2; }
done

python3 - "${B2D_ROOT}/leaderboard/data" <<'PY'
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

root = Path(sys.argv[1])
for shard in range(4):
    path = root / f"bench2drive220_{shard}_tfpp_traj.xml"
    count = len(ET.parse(path).getroot().findall("route"))
    if count != 55:
        raise SystemExit(f"{path}: expected 55 routes, found {count}")
print("validated 4 Bench2Drive shards x 55 routes = 220")
PY

cat > "${RUN_DIR}/MANIFEST.txt" <<EOF
condition=Tesla Model 3 + shifted front camera + shifted roof LiDAR + checkpoint-specific SE(3) adapters
ego_vehicle=vehicle.tesla.model3 (process-local Bench2Drive hero override)
team_agent=${CONTAINER_AGENT}
team_config=${CONTAINER_TEAM_CONFIG}
ensemble=model_0030_1.pth,model_0030_0.pth,model_0030_2.pth
adapter_checkpoints=${CONTAINER_CHECKPOINTS}
camera_pos=1.25,0.0,1.95 camera_rot=0,0,0 camera_fov=110
lidar_pos=0.2,0,2.35 lidar_rot=0,0,-90 (TF++ deterministically transforms points to ego frame)
routes=Bench2Drive220 tfpp_traj, 4 shards x 55
gpu0=physical CUDA GPU0, Vulkan graphicsadapter1, shards 0 then 2
gpu1=physical CUDA GPU1, Vulkan graphicsadapter0, shards 1 then 3
seed=0
vehicle_adapter=none (original TF++ controller; vehicle change is evaluated, not explicitly compensated)
started=$(date --iso-8601=seconds)
EOF

record_count() {
  local checkpoint=$1
  python3 - "${checkpoint}" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
try:
    print(len(json.loads(path.read_text(encoding="utf-8"))["_checkpoint"]["records"]))
except Exception:
    print(0)
PY
}

run_evaluator_container() {
  local physical_gpu=$1
  local graphics_adapter=$2
  local port=$3
  local tm_port=$4
  local shard=$5
  local container_name="b2d_tesla_se3_gpu${physical_gpu}_shard${shard}"
  local routes=${CONTAINER_B2D}/leaderboard/data/bench2drive220_${shard}_tfpp_traj.xml
  local checkpoint=${CONTAINER_RUN}/results/bench2drive_${shard}.json
  local carla_log=${LOG_DIR}/carla_shard${shard}.log
  local server_pid

  if timeout 1 bash -c "</dev/tcp/127.0.0.1/${port}" 2>/dev/null; then
    echo "port ${port} is occupied; refusing to stop an unrelated process" >&2
    return 8
  fi

  (
    cd "${CARLA_ROOT}"
    exec setsid env DISPLAY= ./CarlaUE4.sh \
      -RenderOffScreen -nosound -quality-level=Low \
      -carla-rpc-port="${port}" -graphicsadapter="${graphics_adapter}"
  ) > "${carla_log}" 2>&1 &
  server_pid=$!

  local ready=0
  local startup_tick
  for startup_tick in $(seq 1 90); do
    if ! kill -0 "${server_pid}" 2>/dev/null; then
      echo "host CARLA exited during startup; see ${carla_log}" >&2
      wait "${server_pid}" 2>/dev/null || true
      return 9
    fi
    if timeout 1 bash -c "</dev/tcp/127.0.0.1/${port}" 2>/dev/null; then
      ready=1
      sleep 8
      break
    fi
    sleep 1
  done
  if (( ready == 0 )); then
    echo "host CARLA did not open port ${port}; see ${carla_log}" >&2
    kill -TERM -- -"${server_pid}" 2>/dev/null || true
    wait "${server_pid}" 2>/dev/null || true
    return 10
  fi

  docker rm -f "${container_name}" >/dev/null 2>&1 || true
  set +e
  docker run --rm --name "${container_name}" --network host --gpus all \
    --user "$(id -u):$(id -g)" \
    --shm-size=32g --ulimit core=0 \
    -e NVIDIA_DRIVER_CAPABILITIES=all \
    -e CUDA_VISIBLE_DEVICES="${physical_gpu}" \
    -e DISPLAY= -e HOME=/tmp/b2d-home -e XDG_RUNTIME_DIR=/tmp/runtime-b2d \
    -e PYTHONUNBUFFERED=1 -e HF_HOME=/cache/huggingface \
    -e B2D_EXTERNAL_CARLA=1 -e B2D_EXTERNAL_CARLA_PORT="${port}" \
    -e CARLA_ROOT=/carla -e GARAGE_ROOT="${CONTAINER_GARAGE}" \
    -e ADAPTER_ROOT="${CONTAINER_ADAPTER}" -e WORK_DIR="${CONTAINER_B2D}" \
    -e IS_BENCH2DRIVE=True -e SAVE_PATH="${CONTAINER_RUN}/metric_data" \
    -e RECORD_PATH= -e PLANNER_TYPE=traj \
    -e EGO_VEHICLE_MODEL=vehicle.tesla.model3 \
    -e TFPP_MODEL_ORDER=model_0030_1.pth,model_0030_0.pth,model_0030_2.pth \
    -e TFPP_SENSOR_RIG_JSON="${CONTAINER_RIG}" \
    -e TFPP_SENSOR_CAMERA=front -e TFPP_SENSOR_LIDAR=top \
    -e TFPP_ENSEMBLE_SPATIAL_CALIBRATION_CHECKPOINTS="${CONTAINER_CHECKPOINTS}" \
    -e PYTHONPATH="${CONTAINER_OVERRIDES}:/opt/carla_py310:/carla/PythonAPI/carla:${CONTAINER_ADAPTER}:${CONTAINER_ADAPTER}/scripts:${CONTAINER_GARAGE}:${CONTAINER_GARAGE}/team_code:${CONTAINER_B2D}/leaderboard:${CONTAINER_B2D}/scenario_runner" \
    -v "${CODE_ROOT}:${CONTAINER_CODE}" \
    -v "${DATA_ROOT}:${CONTAINER_DATA}" \
    -v "${CARLA_ROOT}:/carla" \
    -v "${RUNTIME_CARLA}:/opt/carla_py310:ro" \
    -v "${HF_CACHE}:/cache/huggingface" \
    -w "${CONTAINER_B2D}" \
    "${IMAGE}" bash -lc "mkdir -p /tmp/b2d-home /tmp/runtime-b2d && exec python \
      leaderboard/leaderboard/leaderboard_evaluator.py \
      --routes='${routes}' --repetitions=1 --track=SENSORS \
      --checkpoint='${checkpoint}' --agent='${CONTAINER_AGENT}' \
      --agent-config='${CONTAINER_TEAM_CONFIG}' --debug=0 --record='' \
      --resume=True --port='${port}' --traffic-manager-port='${tm_port}' \
      --traffic-manager-seed=0 --gpu-rank='${graphics_adapter}'"
  local evaluator_status=$?

  kill -TERM -- -"${server_pid}" 2>/dev/null || true
  sleep 2
  kill -KILL -- -"${server_pid}" 2>/dev/null || true
  wait "${server_pid}" 2>/dev/null || true
  return "${evaluator_status}"
}

run_shard() {
  local physical_gpu=$1
  local graphics_adapter=$2
  local port=$3
  local tm_port=$4
  local shard=$5
  local checkpoint=${RESULT_DIR}/bench2drive_${shard}.json
  local log=${LOG_DIR}/shard${shard}.log
  local attempts=0
  local previous=-1
  local stagnant=0

  while true; do
    local current
    current=$(record_count "${checkpoint}")
    if (( current >= 55 )); then
      echo "[$(date --iso-8601=seconds)] shard=${shard} complete records=${current}/55" >> "${log}"
      return 0
    fi
    if (( attempts >= MAX_WORKER_RESTARTS )); then
      echo "[$(date --iso-8601=seconds)] shard=${shard} exhausted restarts records=${current}/55" >> "${log}"
      return 5
    fi
    if (( current == previous )); then
      stagnant=$((stagnant + 1))
    else
      stagnant=0
    fi
    if (( stagnant >= 3 )); then
      echo "[$(date --iso-8601=seconds)] shard=${shard} made no progress for 3 restarts" >> "${log}"
      return 6
    fi
    previous=${current}
    attempts=$((attempts + 1))
    echo "[$(date --iso-8601=seconds)] shard=${shard} gpu=${physical_gpu} graphics=${graphics_adapter} attempt=${attempts} records=${current}/55 port=${port} tm_port=${tm_port}" >> "${log}"
    set +e
    run_evaluator_container "${physical_gpu}" "${graphics_adapter}" \
      "${port}" "${tm_port}" "${shard}" >> "${log}" 2>&1
    local status=$?
    set -e
    echo "[$(date --iso-8601=seconds)] shard=${shard} evaluator_exit=${status} records=$(record_count "${checkpoint}")/55" >> "${log}"
    sleep 10
  done
}

run_gpu_chain() {
  local physical_gpu=$1
  local graphics_adapter=$2
  local port=$3
  local tm_port=$4
  shift 4
  local shard
  for shard in "$@"; do
    run_shard "${physical_gpu}" "${graphics_adapter}" "${port}" "${tm_port}" "${shard}"
  done
}

if [[ "${GPU_CHAIN_ONLY:-}" == "gpu1" ]]; then
  echo "[$(date --iso-8601=seconds)] resuming GPU1 shards 1,3 only" \
    | tee -a "${RUN_DIR}/supervisor.log"
  run_gpu_chain 1 0 30150 50150 1 3
  exit $?
fi

echo "[$(date --iso-8601=seconds)] starting GPU0 shards 0,2 and GPU1 shards 1,3" \
  | tee -a "${RUN_DIR}/supervisor.log"
run_gpu_chain 0 1 30000 50000 0 2 &
pid0=$!
run_gpu_chain 1 0 30150 50150 1 3 &
pid1=$!
printf '%s\n' "${pid0}" > "${RUN_DIR}/gpu0.pid"
printf '%s\n' "${pid1}" > "${RUN_DIR}/gpu1.pid"

worker_status=0
wait "${pid0}" || worker_status=1
wait "${pid1}" || worker_status=1
if (( worker_status != 0 )); then
  echo "one or more Bench2Drive workers failed; inspect ${LOG_DIR}" \
    | tee -a "${RUN_DIR}/supervisor.log" >&2
  exit 7
fi

docker run --rm \
  -v "${CODE_ROOT}:${CONTAINER_CODE}:ro" \
  -v "${DATA_ROOT}:${CONTAINER_DATA}" \
  -w "${CONTAINER_B2D}" "${IMAGE}" \
  python tools/merge_route_json.py -f "${CONTAINER_RUN}/results" \
  > "${RUN_DIR}/official_merge.log" 2>&1

docker run --rm \
  -v "${CODE_ROOT}:${CONTAINER_CODE}:ro" \
  -v "${DATA_ROOT}:${CONTAINER_DATA}" \
  -w "${CONTAINER_B2D}" "${IMAGE}" \
  python tools/ability_benchmark.py \
  -f leaderboard/data/bench2drive220.xml \
  -r "${CONTAINER_RUN}/results/merged.json" \
  > "${RUN_DIR}/official_ability.log" 2>&1 || true

docker run --rm \
  -v "${CODE_ROOT}:${CONTAINER_CODE}:ro" \
  -v "${DATA_ROOT}:${CONTAINER_DATA}" \
  -w "${CONTAINER_B2D}" "${IMAGE}" \
  python tools/efficiency_smoothness_benchmark.py \
  -f "${CONTAINER_RUN}/results/merged.json" -m "${CONTAINER_RUN}/metric_data" \
  > "${RUN_DIR}/official_efficiency_smoothness.log" 2>&1 || true

date --iso-8601=seconds > "${RUN_DIR}/ALL_COMPLETE"
echo "[$(date --iso-8601=seconds)] evaluation complete run=${RUN_NAME}" \
  | tee -a "${RUN_DIR}/supervisor.log"
