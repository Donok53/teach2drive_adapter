#!/usr/bin/env bash
set -euo pipefail

# Collect one seed of Tesla/TF++ on-policy states on both A6000s.  The shadow
# PDM expert labels each state but never changes the applied control.

HOST_WORK_ROOT=${HOST_WORK_ROOT:-/media/aimlab/HDD00/users/byeongjae/workspace}
HOST_T2D_ROOT=${HOST_T2D_ROOT:-${HOST_WORK_ROOT}/teach2drive}
HOST_ADAPTER_ROOT=${HOST_ADAPTER_ROOT:-${HOST_T2D_ROOT}/code/teach2drive_adapter}
HOST_DATA_ROOT=${HOST_DATA_ROOT:-${HOST_T2D_ROOT}/data}
HOST_CARLA_ROOT=${HOST_CARLA_ROOT:-${HOST_WORK_ROOT}/carla/carla_0.9.15}
IMAGE=${IMAGE:-teach2drive-eval-py310:dl2}
SEED=${SEED:-0}
RUN_PREFIX=${RUN_PREFIX:-collect_v119_onpolicy_shadow_seed${SEED}_20260823}
PARTITION=${PARTITION:-both}
PART0_START_INDEX=${PART0_START_INDEX:-0}
PART0_LIMIT=${PART0_LIMIT:-10}
PART1_START_INDEX=${PART1_START_INDEX:-10}
PART1_LIMIT=${PART1_LIMIT:-10}

CONTAINER_ADAPTER_ROOT=/data/users/byeongjae/code/teach2drive_adapter
CONTAINER_GARAGE_ROOT=/data/users/byeongjae/code/carla_garage
CONTAINER_DATA_ROOT=/data/dataset/byeongjae
CONTAINER_CARLA_ROOT=/carla
TEAM_CONFIG=${TEAM_CONFIG:-${CONTAINER_DATA_ROOT}/checkpoints/transfuserpp/pretrained_models/all_towns}
MISSION_DIR=${CONTAINER_ADAPTER_ROOT}/runs/leaderboard_tfpp_missions/routes_validation_01
HOST_HF_CACHE=${HOST_DATA_ROOT}/runtime/huggingface

collect_partition() (
  set -euo pipefail
  local gpu=$1
  local graphics_adapter=$2
  local port=$3
  local tm_port=$4
  local start_index=$5
  local limit=$6
  local suffix=$7
  local run_name=${RUN_PREFIX}_${suffix}
  local host_run_root=${HOST_DATA_ROOT}/runs/${run_name}
  local container_run_dir=${CONTAINER_DATA_ROOT}/runs/${run_name}
  local mission_list=${container_run_dir}/mission_routes_container.txt
  local server_pid=""

  cleanup() {
    if [[ -n "${server_pid}" ]]; then
      kill -TERM -- -"${server_pid}" 2>/dev/null || true
      sleep 3
      kill -KILL -- -"${server_pid}" 2>/dev/null || true
      wait "${server_pid}" 2>/dev/null || true
    fi
  }
  trap cleanup EXIT INT TERM

  mkdir -p "${host_run_root}/carla_logs" "${host_run_root}/traces" "${HOST_HF_CACHE}"
  : > "${host_run_root}/mission_routes_container.txt"
  for route in "${HOST_ADAPTER_ROOT}"/runs/leaderboard_tfpp_missions/routes_validation_01/mission_*.xml; do
    printf '%s/%s\n' "${MISSION_DIR}" "$(basename "${route}")" \
      >> "${host_run_root}/mission_routes_container.txt"
  done
  {
    printf 'created_at=%s\n' "$(date --iso-8601=seconds)"
    printf 'purpose=v119_tesla_onpolicy_high_level_shadow_collection\n'
    printf 'acting_policy=released_tfpp\nshadow_teacher=pdm_lite\n'
    printf 'gpu=%s\ngraphics_adapter=%s\nseed=%s\nstart_index=%s\nlimit=%s\n' \
      "${gpu}" "${graphics_adapter}" "${SEED}" "${start_index}" "${limit}"
    printf 'adapter_git_head=%s\n' "$(git -C "${HOST_ADAPTER_ROOT}" rev-parse HEAD 2>/dev/null || true)"
  } > "${host_run_root}/run_manifest.txt"

  if timeout 1 bash -c "</dev/tcp/127.0.0.1/${port}" 2>/dev/null; then
    echo "Port ${port} is occupied" >&2
    exit 1
  fi
  (
    cd "${HOST_CARLA_ROOT}"
    exec setsid env DISPLAY= ./CarlaUE4.sh \
      -RenderOffScreen -nosound -quality-level=Low \
      -carla-rpc-port="${port}" -graphicsadapter="${graphics_adapter}"
  ) > "${host_run_root}/carla_logs/carla.log" 2>&1 &
  server_pid=$!
  for _ in $(seq 1 75); do
    kill -0 "${server_pid}" 2>/dev/null || { echo "CARLA exited during startup" >&2; exit 1; }
    if timeout 1 bash -c "</dev/tcp/127.0.0.1/${port}" 2>/dev/null; then
      sleep 12
      break
    fi
    sleep 1
  done

  docker run --rm --network host --gpus "device=${gpu}" \
    -e CUDA_VISIBLE_DEVICES=0 \
    -e ADAPTER_ROOT="${CONTAINER_ADAPTER_ROOT}" \
    -e CARLA_ROOT="${CONTAINER_CARLA_ROOT}" \
    -e GARAGE_ROOT="${CONTAINER_GARAGE_ROOT}" \
    -e TEAM_CONFIG="${TEAM_CONFIG}" \
    -e MISSION_DIR="${MISSION_DIR}" \
    -e MISSION_LIST="${mission_list}" \
    -e RUN_DIR="${container_run_dir}" \
    -e START_INDEX="${start_index}" -e LIMIT="${limit}" \
    -e PORT="${port}" -e TM_PORT="${tm_port}" -e SEED="${SEED}" \
    -e MISSION_TIMEOUT_SEC=700 -e STOP_ON_TIMEOUT=0 -e STOP_ON_INVALID=0 \
    -e INVALID_RETRY_LIMIT=3 -e CARLA_WATCHDOG=1 -e CLEANUP_AFTER_MISSION=1 \
    -e RECORD_VIDEO=0 -e EGO_VEHICLE_MODEL=vehicle.tesla.model3 \
    -e AGENT_PATH="${CONTAINER_ADAPTER_ROOT}/scripts/tfpp_v119_onpolicy_oracle_shadow_sensor_rig_agent.py" \
    -e TFPP_SENSOR_RIG=tfpp_ego -e TFPP_SENSOR_CAMERA=front -e TFPP_SENSOR_LIDAR=top \
    -e TFPP_V119_SHADOW_TRACE_PATH="${container_run_dir}/traces/onpolicy_oracle.jsonl" \
    -e HF_HOME=/cache/huggingface \
    -e PYTHONPATH="/opt/carla_py310:${CONTAINER_ADAPTER_ROOT}:${CONTAINER_GARAGE_ROOT}/team_code" \
    -v "${HOST_T2D_ROOT}/code:/data/users/byeongjae/code" \
    -v "${HOST_DATA_ROOT}:${CONTAINER_DATA_ROOT}" \
    -v "${HOST_CARLA_ROOT}:${CONTAINER_CARLA_ROOT}:ro" \
    -v "${HOST_DATA_ROOT}/runtime/carla_py310:/opt/carla_py310:ro" \
    -v "${HOST_HF_CACHE}:/cache/huggingface" \
    "${IMAGE}" bash "${CONTAINER_ADAPTER_ROOT}/scripts/run_tfpp_mission_batch.sh"
)

# CARLA also occupies RPC+1 and RPC+2, so keep the two base ports separated.
# Unreal/Vulkan device order on dl2 is reversed relative to NVIDIA indices.
status=0
pids=()
if [[ "${PARTITION}" == "both" || "${PARTITION}" == "part0" ]]; then
  collect_partition 0 1 2130 8130 "${PART0_START_INDEX}" "${PART0_LIMIT}" part0 &
  pids+=("$!")
fi
if [[ "${PARTITION}" == "both" || "${PARTITION}" == "part1" ]]; then
  collect_partition 1 0 2120 8120 "${PART1_START_INDEX}" "${PART1_LIMIT}" part1 &
  pids+=("$!")
fi
if [[ ${#pids[@]} -eq 0 ]]; then
  echo "PARTITION must be both, part0, or part1" >&2
  exit 2
fi
for pid in "${pids[@]}"; do
  wait "${pid}" || status=1
done
exit "${status}"
