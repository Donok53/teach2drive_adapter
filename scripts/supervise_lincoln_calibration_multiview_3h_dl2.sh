#!/usr/bin/env bash
set -u -o pipefail

GPU=${GPU:?Set physical GPU index}
CARLA_GRAPHICS_ADAPTER=${CARLA_GRAPHICS_ADAPTER:?Set Vulkan graphics adapter index}
PORT=${PORT:?Set CARLA port}
SHARD=${SHARD:?Set shard number}
START_INDEX=${START_INDEX:?Set first global episode index}
EPISODE_COUNT=${EPISODE_COUNT:-18}
EPISODE_STRIDE=${EPISODE_STRIDE:-2}
EPISODE_SEC=${EPISODE_SEC:-308.571428571}
MAX_ATTEMPTS=${MAX_ATTEMPTS:-5}

HOST_T2D_ROOT=/media/aimlab/HDD00/users/byeongjae/workspace/teach2drive
ADAPTER_ROOT=${HOST_T2D_ROOT}/code/teach2drive_adapter
DATA_ROOT=${HOST_T2D_ROOT}/data
RUN_ROOT=${DATA_ROOT}/runs/lincoln_calibration_multiview_3h_v1_20260824/shard${SHARD}

POSE_PROFILES=(
  tfpp_calib_pair_mid
  tfpp_calib_pair_target
  tfpp_calib_pair_low
  tfpp_calib_pair_high
  tfpp_calib_pair_pitch_down
  tfpp_calib_pair_yaw_left
  tfpp_calib_pair_yaw_right
)

mkdir -p "${RUN_ROOT}/failed_attempts"
printf 'started_at=%s\ngpu=%s\nport=%s\nshard=%s\n' \
  "$(date --iso-8601=seconds)" "${GPU}" "${PORT}" "${SHARD}" > "${RUN_ROOT}/STATUS"

for offset in $(seq 0 $((EPISODE_COUNT - 1))); do
  episode_index=$((START_INDEX + offset * EPISODE_STRIDE))
  episode_name=$(printf 'episode_%06d' "${episode_index}")
  profile=${POSE_PROFILES[$((episode_index % ${#POSE_PROFILES[@]}))]}
  OUTPUT_NAME=lincoln_calibration_multiview_3h_v1_${profile}_shard${SHARD}
  OUTPUT_ROOT=${DATA_ROOT}/datasets/${OUTPUT_NAME}
  episode_dir=${OUTPUT_ROOT}/${episode_name}
  mkdir -p "${OUTPUT_ROOT}"
  if [[ -f "${episode_dir}/episode_summary.json" ]]; then
    echo "[$(date --iso-8601=seconds)] ${episode_name} already complete"
    continue
  fi

  completed=0
  for attempt in $(seq 1 "${MAX_ATTEMPTS}"); do
    if [[ -d "${episode_dir}" ]]; then
      quarantine=${RUN_ROOT}/failed_attempts/${episode_name}_attempt${attempt}_$(date +%Y%m%d_%H%M%S)
      mv "${episode_dir}" "${quarantine}"
      echo "[$(date --iso-8601=seconds)] quarantined incomplete episode at ${quarantine}"
    fi
    echo "[$(date --iso-8601=seconds)] start ${episode_name} profile=${profile} attempt=${attempt}"
    set +e
    GPU="${GPU}" CARLA_GRAPHICS_ADAPTER="${CARLA_GRAPHICS_ADAPTER}" PORT="${PORT}" \
      OUTPUT_NAME="${OUTPUT_NAME}" EPISODES=1 START_EPISODE_INDEX="${episode_index}" \
      EPISODE_SEC="${EPISODE_SEC}" TRAFFIC_VEHICLES=40 \
      PROFILES="${profile}" PRIMARY_PROFILE="${profile}" \
      bash "${ADAPTER_ROOT}/scripts/run_lincoln_camera_se3_collection_dl2.sh" \
      2>&1 | tee "${RUN_ROOT}/${episode_name}_attempt${attempt}.log"
    status=${PIPESTATUS[0]}
    set -e
    summary_valid=0
    if [[ -f "${episode_dir}/episode_summary.json" ]]; then
      python3 - "${episode_dir}/episode_summary.json" "${EPISODE_SEC}" <<'PY' && summary_valid=1 || true
import json
import math
import sys

summary = json.load(open(sys.argv[1], "r", encoding="utf-8"))
expected = int(round(float(sys.argv[2]) * 4.0))
saved = int(summary.get("saved_frames", 0))
motion_valid = bool(summary.get("motion", {}).get("motion_valid", False))
if saved < expected - 1 or not motion_valid:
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
