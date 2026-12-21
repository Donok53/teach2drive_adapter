#!/usr/bin/env bash
set -euo pipefail

HOME_ROOT=${HOME_ROOT:-/home/jovyan}
DATA_ROOT=${DATA_ROOT:-${HOME_ROOT}/dataset/byeongjae}
GARAGE_ROOT=${GARAGE_ROOT:-${HOME_ROOT}/teach2drive/workspace/carla_garage}
ADAPTER_ROOT=${ADAPTER_ROOT:-${HOME_ROOT}/teach2drive/workspace/teach2drive_adapter_tesla_helper_20260826}
MAIN_RUN=${MAIN_RUN:-${DATA_ROOT}/runs/eval_longest6_v2_tfv5_native_lincoln_canonical_gist_4gpu_20260909}
SIDE_RUN=${SIDE_RUN:-${DATA_ROOT}/runs/recovery_longest6_town03_epic_serial_gist_20260909}
WORKER_SCRIPT=${WORKER_SCRIPT:-${ADAPTER_ROOT}/scripts/run_tesla_shifted_se3_longest6_gist_worker.sh}
TEAM_CONFIG=${TEAM_CONFIG:-${HOME_ROOT}/teach2drive/checkpoints/transfuserpp/pretrained_models/all_towns}
AGENT_PATH=${AGENT_PATH:-${GARAGE_ROOT}/team_code/sensor_agent.py}
ROUTE_ROOT=${ROUTE_ROOT:-${GARAGE_ROOT}/leaderboard/data/longest6_split}
ROUTE_IDS=(12 13 14 15 16 17)
CHILD_PID=

mkdir -p "${MAIN_RUN}/state" "${MAIN_RUN}/results" \
  "${SIDE_RUN}/state" "${SIDE_RUN}/results" "${SIDE_RUN}/logs"

valid_result() {
  python3 - "$1" <<'PY'
import json
import sys
try:
    records = json.load(open(sys.argv[1], encoding="utf-8"))["_checkpoint"]["records"]
    raise SystemExit(0 if records else 1)
except Exception:
    raise SystemExit(1)
PY
}

relay_results() {
  local id tag source target temporary claim owner_pid
  for id in "${ROUTE_IDS[@]}"; do
    printf -v tag '%02d' "${id}"
    source=${SIDE_RUN}/results/longest6_${tag}.json
    target=${MAIN_RUN}/results/longest6_${tag}.json
    if [[ -s "${source}" ]] && valid_result "${source}"; then
      temporary=${target}.town03_relay.$$
      cp "${source}" "${temporary}"
      mv "${temporary}" "${target}"
      claim=${MAIN_RUN}/state/route${tag}.claim
      owner_pid=$(cat "${claim}/pid" 2>/dev/null || true)
      [[ "${owner_pid}" != "$$" ]] || rm -rf -- "${claim}"
    fi
  done
}

all_complete() {
  local id tag target
  for id in "${ROUTE_IDS[@]}"; do
    printf -v tag '%02d' "${id}"
    target=${MAIN_RUN}/results/longest6_${tag}.json
    [[ -s "${target}" ]] && valid_result "${target}" || return 1
  done
}

claim_main_routes() {
  local id tag claim
  for id in "${ROUTE_IDS[@]}"; do
    printf -v tag '%02d' "${id}"
    claim=${MAIN_RUN}/state/route${tag}.claim
    mkdir -p "${claim}"
    printf 'town03-epic-recovery\n' > "${claim}/owner"
    printf '%s\n' "$$" > "${claim}/pid"
  done
}

cleanup() {
  local id tag claim owner_pid
  trap - EXIT INT TERM
  if [[ "${CHILD_PID:-}" =~ ^[1-9][0-9]*$ ]]; then
    kill -TERM -- "-${CHILD_PID}" 2>/dev/null || true
    sleep 2
    kill -KILL -- "-${CHILD_PID}" 2>/dev/null || true
  fi
  relay_results || true
  for id in "${ROUTE_IDS[@]}"; do
    printf -v tag '%02d' "${id}"
    claim=${MAIN_RUN}/state/route${tag}.claim
    owner_pid=$(cat "${claim}/pid" 2>/dev/null || true)
    [[ "${owner_pid}" != "$$" ]] || rm -rf -- "${claim}"
  done
}
trap cleanup EXIT INT TERM

claim_main_routes
relay_results
while ! all_complete; do
  setsid env \
    GARAGE_ROOT="${GARAGE_ROOT}" ROUTE_ROOT="${ROUTE_ROOT}" \
    RUN_DIR="${SIDE_RUN}" TEAM_CONFIG="${TEAM_CONFIG}" AGENT_PATH="${AGENT_PATH}" \
    RIG_JSON= ADAPTER_PATHS= DISENTANGLED_PATHS= SINGLE_VEHICLE_CHECKPOINT= \
    EGO_VEHICLE_MODEL_NAME=vehicle.lincoln.mkz_2020 \
    CONDITION_LABEL="Native Lincoln Town03 recovery: Epic serial renderer" \
    EXPECTED_ROUTES=6 ROUTE_IDS_TEXT="12 13 14 15 16 17" \
    BENCHMARK_LABEL=CARLA-0.9.15-Leaderboard-2.0-Longest6-v2-native \
    CARLA_USE_OPT_MAPS=0 CARLA_QUALITY_LEVEL=Epic CARLA_STARTUP_SETTLE_SEC=25 \
    CARLA_SERIAL_RENDER=1 MAX_TOTAL_ATTEMPTS=1000 ROUTE_RETRY_COOLDOWN_SEC=120 \
    bash "${WORKER_SCRIPT}" 1 2 32300 52300 \
    >> "${SIDE_RUN}/logs/recovery_wrapper_worker.log" 2>&1 &
  CHILD_PID=$!
  while kill -0 "${CHILD_PID}" 2>/dev/null; do
    relay_results
    all_complete && break
    sleep 30
  done
  if kill -0 "${CHILD_PID}" 2>/dev/null; then
    kill -TERM -- "-${CHILD_PID}" 2>/dev/null || true
  fi
  wait "${CHILD_PID}" 2>/dev/null || true
  CHILD_PID=
  relay_results
  all_complete || sleep 10
done

date --iso-8601=seconds > "${SIDE_RUN}/ALL_COMPLETE"
