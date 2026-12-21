#!/usr/bin/env bash
set -euo pipefail

RUN=/home/jovyan/dataset/byeongjae/runs/tesla_fixed25_sensor_selective_vehicle_3h_v1_gist_20260906
PIPELINE=/home/jovyan/teach2drive/workspace/teach2drive_adapter_tesla_helper_20260826/scripts/run_fixed25_sensor_selective_vehicle_gist.sh
MAX_RESTARTS=${MAX_RESTARTS:-20}
POLL_SEC=${POLL_SEC:-20}

mkdir -p "${RUN}/logs"
echo $$ > "${RUN}/SUPERVISOR.pid"
trap 'rm -f "${RUN}/SUPERVISOR.pid"' EXIT
exec >> "${RUN}/logs/auto_restart_supervisor.log" 2>&1

status() { printf '[%s] %s\n' "$(date --iso-8601=seconds)" "$*"; }

pipeline_is_alive() {
  local pid
  [[ -s "${RUN}/PIPELINE.pid" ]] || return 1
  read -r pid < "${RUN}/PIPELINE.pid"
  [[ "${pid}" =~ ^[0-9]+$ ]] && kill -0 "${pid}" 2>/dev/null
}

restarts=0
status "supervisor start max_restarts=${MAX_RESTARTS}"
while [[ ! -e "${RUN}/ALL_TRAIN_COMPLETE" ]]; do
  if pipeline_is_alive; then
    sleep "${POLL_SEC}"
    continue
  fi
  if (( restarts >= MAX_RESTARTS )); then
    status "supervisor exhausted restarts=${restarts}"
    exit 20
  fi
  restarts=$((restarts + 1))
  status "pipeline restart attempt=${restarts}"
  if "${PIPELINE}"; then
    status "pipeline returned success"
  else
    rc=$?
    status "pipeline returned failure rc=${rc}"
  fi
  sleep "${POLL_SEC}"
done
status "supervisor complete"
