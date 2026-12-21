#!/usr/bin/env bash
set -euo pipefail

HOME_ROOT=${HOME_ROOT:-/home/jovyan}
DATA_ROOT=${DATA_ROOT:-${HOME_ROOT}/dataset/byeongjae}
ADAPTER_ROOT=${ADAPTER_ROOT:-${HOME_ROOT}/teach2drive/workspace/teach2drive_adapter_tesla_helper_20260826}
RUN_DIR=${RUN_DIR:-${DATA_ROOT}/runs/eval_longest6_tesla_shifted_se3_gist_v1_20260827}
QUEUE_LOG=${RUN_DIR}/queue.log
WORKER_SCRIPT=${WORKER_SCRIPT:-${ADAPTER_ROOT}/scripts/run_tesla_shifted_se3_longest6_gist_worker.sh}
MAX_WORKER_RESTARTS=${MAX_WORKER_RESTARTS:-1000}
EXPECTED_ROUTES=${EXPECTED_ROUTES:-36}

mkdir -p "${RUN_DIR}/logs" "${RUN_DIR}/results" "${RUN_DIR}/state"
if [[ -e "${RUN_DIR}/PAUSED_BY_USER" ]]; then
  echo "Longest6 is paused by user request: ${RUN_DIR}/PAUSED_BY_USER" >&2
  exit 0
fi

log() {
  printf '[%(%F %T)T] %s\n' -1 "$*" | tee -a "${QUEUE_LOG}"
}

record_count() {
  python3 - "${RUN_DIR}/results" <<'PY'
import glob, json, os, sys
count = 0
for path in glob.glob(os.path.join(sys.argv[1], "longest6_*.json")):
    try:
        if json.load(open(path, encoding="utf-8"))["_checkpoint"]["records"]:
            count += 1
    except Exception:
        pass
print(count)
PY
}

# Recovery logs contain CARLA render-thread timeouts and Signal 11 crashes.
# Their underlying cause is not yet established; this is a conservative workaround.
# Use one recovery worker; completed route JSONs are retained and every
# unfinished route is retried by the shared dynamic queue.
specs=(
  '0 0 32000 52000'
)
declare -a pids restarts

cleanup() {
  local pid_file evaluator_pid spec worker gpu port tm_port pid
  trap - EXIT INT TERM
  for pid in "${pids[@]:-}"; do
    [[ "${pid}" =~ ^[0-9]+$ ]] && kill -TERM "${pid}" 2>/dev/null || true
  done
  sleep 2
  for pid_file in "${RUN_DIR}"/state/worker*.evaluator_pid; do
    [[ -f "${pid_file}" ]] || continue
    evaluator_pid=$(cat "${pid_file}" 2>/dev/null || true)
    [[ "${evaluator_pid}" =~ ^[0-9]+$ ]] && \
      kill -TERM -- "-${evaluator_pid}" 2>/dev/null || true
  done
  for spec in "${specs[@]}"; do
    read -r worker gpu port tm_port <<< "${spec}"
    fuser -k "${port}/tcp" >/dev/null 2>&1 || true
  done
  wait 2>/dev/null || true
}

launch_worker() {
  local worker=$1 gpu=$2 port=$3 tm_port=$4
  bash "${WORKER_SCRIPT}" "${worker}" "${gpu}" "${port}" "${tm_port}" \
    >> "${RUN_DIR}/logs/launcher_worker${worker}.log" 2>&1 &
  pids[worker]=$!
  log "started worker=${worker} gpu=${gpu} pid=${pids[worker]} port=${port} restart=${restarts[worker]}"
}

rm -f -- "${RUN_DIR}/ALL_COMPLETE" "${RUN_DIR}/SUPERVISOR_FAILED"
log "Longest6 v2 recovery with single render-safe worker and stall watchdog"
trap cleanup EXIT
trap 'cleanup; exit 130' INT
trap 'cleanup; exit 143' TERM

for spec in "${specs[@]}"; do
  read -r worker gpu port tm_port <<< "${spec}"
  restarts[worker]=0
  launch_worker "${worker}" "${gpu}" "${port}" "${tm_port}"
done

while true; do
  done_count=$(record_count)
  if (( done_count >= EXPECTED_ROUTES )); then
    date --iso-8601=seconds > "${RUN_DIR}/ALL_COMPLETE"
    log "Longest6 evaluation complete records=${done_count}/${EXPECTED_ROUTES}"
    break
  fi
  hard_failed_count=$(find "${RUN_DIR}/state" -maxdepth 1 -type f \
    -name 'route*.hard_failed' -printf '.' | wc -c)
  if (( done_count + hard_failed_count >= EXPECTED_ROUTES )); then
    date --iso-8601=seconds > "${RUN_DIR}/SUPERVISOR_FAILED"
    log "Longest6 ended with failures records=${done_count}/${EXPECTED_ROUTES} hard_failed=${hard_failed_count}"
    break
  fi

  for spec in "${specs[@]}"; do
    read -r worker gpu port tm_port <<< "${spec}"
    pid=${pids[worker]}
    if kill -0 "${pid}" 2>/dev/null; then
      continue
    fi
    if wait "${pid}"; then
      status=0
    else
      status=$?
    fi
    done_count=$(record_count)
    if (( done_count >= EXPECTED_ROUTES )); then
      continue
    fi
    restarts[worker]=$((restarts[worker] + 1))
    if (( restarts[worker] > MAX_WORKER_RESTARTS )); then
      log "worker=${worker} restart counter reset after ${restarts[worker]} exits last_status=${status}"
      restarts[worker]=0
    fi
    log "worker=${worker} exited status=${status}; restarting"
    launch_worker "${worker}" "${gpu}" "${port}" "${tm_port}"
  done
  sleep 30
done
