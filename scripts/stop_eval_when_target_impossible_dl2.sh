#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-/media/aimlab/HDD00/users/byeongjae/workspace/teach2drive}
DATA=${DATA:-${ROOT}/data}
RUN_NAME=${RUN_NAME:?RUN_NAME is required}
EVAL_SESSION=${EVAL_SESSION:?EVAL_SESSION is required}
TARGET_PASSES=${TARGET_PASSES:-14}
TOTAL_MISSIONS=${TOTAL_MISSIONS:-20}
MIN_MEAN_COMPOSED=${MIN_MEAN_COMPOSED:-}
MIN_MEAN_ROUTE=${MIN_MEAN_ROUTE:-}
POLL_SECONDS=${POLL_SECONDS:-20}
PORT=${PORT:-2080}

run_dir=${DATA}/runs/${RUN_NAME}
summary=${run_dir}/summary.tsv
log=${run_dir}/early_reject.log
max_failures=$((TOTAL_MISSIONS - TARGET_PASSES))

write_log() {
  printf '[%s] %s\n' "$(date --iso-8601=seconds)" "$*" | tee -a "${log}"
}

while tmux has-session -t "${EVAL_SESSION}" 2>/dev/null; do
  completed=0
  passes=0
  failures=0
  composed_sum=0
  route_sum=0
  if [[ -s "${summary}" ]]; then
    completed=$(awk 'NR>1 {n++} END {print n+0}' "${summary}")
    passes=$(awk -F '\t' 'NR>1 && $3=="PASS" {n++} END {print n+0}' "${summary}")
    failures=$(awk -F '\t' 'NR>1 && $3=="FAIL" {n++} END {print n+0}' "${summary}")
    composed_sum=$(awk -F '\t' 'NR>1 {s+=$8} END {print s+0}' "${summary}")
    route_sum=$(awk -F '\t' 'NR>1 {s+=$6} END {print s+0}' "${summary}")
  fi

  reason=""
  if (( failures > max_failures )); then
    reason="pass target impossible"
  fi
  remaining=$((TOTAL_MISSIONS - completed))
  optimistic_composed=$(awk -v s="${composed_sum}" -v r="${remaining}" -v n="${TOTAL_MISSIONS}" \
    'BEGIN {printf "%.6f", (s + 100*r) / n}')
  optimistic_route=$(awk -v s="${route_sum}" -v r="${remaining}" -v n="${TOTAL_MISSIONS}" \
    'BEGIN {printf "%.6f", (s + 100*r) / n}')
  if [[ -n "${MIN_MEAN_COMPOSED}" ]] \
    && ! awk -v actual="${optimistic_composed}" -v minimum="${MIN_MEAN_COMPOSED}" \
      'BEGIN {exit !(actual >= minimum)}'; then
    reason="composed mean target impossible"
  fi
  if [[ -n "${MIN_MEAN_ROUTE}" ]] \
    && ! awk -v actual="${optimistic_route}" -v minimum="${MIN_MEAN_ROUTE}" \
      'BEGIN {exit !(actual >= minimum)}'; then
    reason="route mean target impossible"
  fi

  if [[ -n "${reason}" ]]; then
    write_log "${reason}: completed=${completed} pass=${passes} fail=${failures} optimistic_composed=${optimistic_composed} optimistic_route=${optimistic_route}; stopping ${EVAL_SESSION}"
    for container in $(docker ps -q); do
      container_run=$(docker inspect "${container}" --format '{{range .Config.Env}}{{println .}}{{end}}' \
        | sed -n 's/^RUN_NAME=//p' | head -n 1)
      container_processes=$(docker top "${container}" -eo pid,cmd 2>/dev/null || true)
      if [[ "${container_run}" == "${RUN_NAME}" ]] \
        || grep -Fq "/runs/${RUN_NAME}" <<< "${container_processes}"; then
        write_log "stopping exact evaluation container ${container}"
        docker stop --time 30 "${container}" >/dev/null || true
      fi
    done
    tmux kill-session -t "${EVAL_SESSION}" 2>/dev/null || true

    # The CARLA server is a host process.  Terminate only the server bound to
    # this evaluation's explicit RPC port; never touch unrelated CARLA jobs.
    mapfile -t carla_pids < <(pgrep -f "CarlaUE4-Linux-Shipping.*-carla-rpc-port=${PORT}" || true)
    if (( ${#carla_pids[@]} > 0 )); then
      write_log "terminating CARLA port ${PORT}: ${carla_pids[*]}"
      kill "${carla_pids[@]}" 2>/dev/null || true
      sleep 5
      for pid in "${carla_pids[@]}"; do
        if kill -0 "${pid}" 2>/dev/null; then
          kill -KILL "${pid}" 2>/dev/null || true
        fi
      done
    fi
    exit 0
  fi
  sleep "${POLL_SECONDS}"
done

write_log "evaluation session ended without early rejection"
