#!/usr/bin/env bash
set -u -o pipefail

GPU=${GPU:?Set physical GPU index}
CARLA_GRAPHICS_ADAPTER=${CARLA_GRAPHICS_ADAPTER:?Set Vulkan graphics adapter}
PORT=${PORT:?Set CARLA RPC port}
TRAFFIC_MANAGER_PORT=${TRAFFIC_MANAGER_PORT:?Set Traffic Manager port}
SHARD=${SHARD:?Set global shard 0 or 1}
START_INDEX=${START_INDEX:-${SHARD}}
EPISODE_COUNT=${EPISODE_COUNT:-6}
EPISODE_STRIDE=${EPISODE_STRIDE:-6}
EPISODE_SEC=${EPISODE_SEC:-308.571428571}
MAX_ATTEMPTS=${MAX_ATTEMPTS:-5}
MAP=${MAP:-Town13}

HOST_T2D_ROOT=/media/aimlab/HDD00/users/byeongjae/workspace/teach2drive
ADAPTER_ROOT=${HOST_T2D_ROOT}/code/teach2drive_adapter
DATA_ROOT=${HOST_T2D_ROOT}/data
RUN_ROOT=${DATA_ROOT}/runs/lincoln_target_pair_3h_6gpu_v2_20260824/shard${SHARD}

POSE_PROFILES=(
  tfpp_calib_pair_mid
  tfpp_calib_pair_target
  tfpp_calib_pair_low
  tfpp_calib_pair_high
  tfpp_calib_pair_pitch_down
  tfpp_calib_pair_yaw_left
  tfpp_calib_pair_yaw_right
)

stop_carla() {
  local pids
  pids=$(pgrep -f "carla-rpc-port=${PORT}" 2>/dev/null || true)
  if [[ -n "${pids}" ]]; then
    kill -TERM ${pids} 2>/dev/null || true
  fi
  if timeout 1 bash -c "</dev/tcp/127.0.0.1/${PORT}" 2>/dev/null; then
    fuser -k "${PORT}/tcp" >/dev/null 2>&1 || true
  fi
  for _ in $(seq 1 15); do
    if ! timeout 1 bash -c "</dev/tcp/127.0.0.1/${PORT}" 2>/dev/null; then
      return 0
    fi
    sleep 1
  done
  echo "port ${PORT} remained occupied after cleanup" >&2
  return 1
}
trap stop_carla EXIT INT TERM

mkdir -p "${RUN_ROOT}/failed_attempts"
printf 'started_at=%s\nserver=DL2\ngpu=%s\nmap=%s\nport=%s\ntm_port=%s\nshard=%s\n' \
  "$(date --iso-8601=seconds)" "${GPU}" "${MAP}" "${PORT}" "${TRAFFIC_MANAGER_PORT}" "${SHARD}" > "${RUN_ROOT}/STATUS"

for offset in $(seq 0 $((EPISODE_COUNT - 1))); do
  episode_index=$((START_INDEX + offset * EPISODE_STRIDE))
  episode_name=$(printf 'episode_%06d' "${episode_index}")
  profile=tfpp_calib_pair_target
  output_name=lincoln_target_pair_3h_6gpu_v2
  episode_dir=${DATA_ROOT}/datasets/${output_name}/${episode_name}
  mkdir -p "$(dirname "${episode_dir}")"

  if [[ -f "${episode_dir}/episode_summary.json" ]]; then
    echo "[$(date --iso-8601=seconds)] ${episode_name} already complete"
    continue
  fi

  completed=0
  for attempt in $(seq 1 "${MAX_ATTEMPTS}"); do
    if ! stop_carla; then
      echo "[$(date --iso-8601=seconds)] cleanup failed before ${episode_name} attempt=${attempt}"
      sleep 5
      continue
    fi
    if [[ -d "${episode_dir}" ]]; then
      quarantine=${RUN_ROOT}/failed_attempts/${episode_name}_attempt${attempt}_$(date +%Y%m%d_%H%M%S)
      mv "${episode_dir}" "${quarantine}"
      echo "[$(date --iso-8601=seconds)] quarantined ${quarantine}"
    fi

    echo "[$(date --iso-8601=seconds)] start ${episode_name} map=${MAP} profile=${profile} attempt=${attempt}"
    set +e
    GPU="${GPU}" CARLA_GRAPHICS_ADAPTER="${CARLA_GRAPHICS_ADAPTER}" \
      PORT="${PORT}" TRAFFIC_MANAGER_PORT="${TRAFFIC_MANAGER_PORT}" MAP="${MAP}" \
      OUTPUT_NAME="${output_name}" EPISODES=1 START_EPISODE_INDEX="${episode_index}" \
      EPISODE_SEC="${EPISODE_SEC}" TRAFFIC_VEHICLES=40 TRAFFIC_SCHEDULE=fixed \
      PROFILES="${profile}" PRIMARY_PROFILE="${profile}" \
      bash "${ADAPTER_ROOT}/scripts/run_lincoln_camera_se3_collection_dl2.sh" \
      2>&1 | tee "${RUN_ROOT}/${episode_name}_attempt${attempt}.log"
    status=${PIPESTATUS[0]}
    set -e

    summary_valid=0
    if [[ -f "${episode_dir}/episode_summary.json" ]]; then
      python3 - "${episode_dir}/episode_summary.json" "${EPISODE_SEC}" <<'PY' && summary_valid=1 || true
import json, sys
s = json.load(open(sys.argv[1], "r", encoding="utf-8"))
expected = int(round(float(sys.argv[2]) * 4.0))
if int(s.get("saved_frames", 0)) < expected - 1 or not bool(s.get("motion", {}).get("motion_valid", False)):
    raise SystemExit(1)
PY
    fi
    if [[ "${summary_valid}" -eq 1 ]]; then
      completed=1
      echo "[$(date --iso-8601=seconds)] complete ${episode_name} collector_status=${status}"
      break
    fi
    echo "[$(date --iso-8601=seconds)] failed ${episode_name} attempt=${attempt} status=${status}"
  done

  if [[ "${completed}" -ne 1 ]]; then
    printf 'failed_episode=%s\nfailed_at=%s\n' "${episode_index}" "$(date --iso-8601=seconds)" >> "${RUN_ROOT}/STATUS"
    exit 3
  fi
done

printf 'finished_at=%s\ncomplete=1\n' "$(date --iso-8601=seconds)" >> "${RUN_ROOT}/STATUS"
touch "${RUN_ROOT}/ALL_COMPLETE"
