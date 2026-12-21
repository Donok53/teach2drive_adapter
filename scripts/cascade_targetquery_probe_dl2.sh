#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-/media/aimlab/HDD00/users/byeongjae/workspace/teach2drive}
REPO=${REPO:-${ROOT}/code/teach2drive_adapter}
DATA=${DATA:-${ROOT}/data}
: "${TRAIN_RUN:?TRAIN_RUN is required}"
: "${TRAIN_SESSION:?TRAIN_SESSION is required}"
: "${PRIMARY_RUN:?PRIMARY_RUN is required}"
PREFIX=${PREFIX:-targetquery}
CHECKPOINT_EPOCH=${CHECKPOINT_EPOCH:-001}

summary_for() {
  printf '%s/runs/%s/summary.tsv' "${DATA}" "$1"
}

wait_for_rows() {
  local path rows expected
  path=$(summary_for "$1")
  expected=$2
  while true; do
    rows=0
    if [[ -s "${path}" ]]; then
      rows=$(awk 'NR>1 {n++} END {print n+0}' "${path}")
    fi
    [[ "${rows}" -ge "${expected}" ]] && break
    sleep 20
  done
}

pass_count() {
  awk -F '\t' 'NR>1 && $3=="PASS" {n++} END {print n+0}' "$(summary_for "$1")"
}

wait_for_rows "${PRIMARY_RUN}" 1
threshold=0.5
active_run=${PRIMARY_RUN}

if [[ "$(pass_count "${PRIMARY_RUN}")" -lt 1 ]]; then
  threshold=0.3
  active_run="probe_${PREFIX}_e1_m11_hardgate03_20260819"
  env TRAIN_RUN="${TRAIN_RUN}" TRAIN_SESSION="${TRAIN_SESSION}" \
    PROBE_EPOCH="${CHECKPOINT_EPOCH}" RUN_NAME="${active_run}" \
    PROBE_TOTAL=1 PROBE_INDICES=10 PAUSE_RUNS="${TRAIN_RUN}" \
    OUTPUT_RESIDUAL_HARD_GATE_THRESHOLD="${threshold}" \
    bash "${REPO}/scripts/probe_v5_t20_epoch4_dl2.sh"
fi

if [[ "$(pass_count "${active_run}")" -ge 1 ]]; then
  preserve_run="probe_${PREFIX}_e1_m1_m5_hardgate${threshold/./}_20260819"
  env TRAIN_RUN="${TRAIN_RUN}" TRAIN_SESSION="${TRAIN_SESSION}" \
    PROBE_EPOCH="${CHECKPOINT_EPOCH}" RUN_NAME="${preserve_run}" \
    PROBE_TOTAL=2 PROBE_INDICES=0,4 PAUSE_RUNS="${TRAIN_RUN}" \
    OUTPUT_RESIDUAL_HARD_GATE_THRESHOLD="${threshold}" \
    bash "${REPO}/scripts/probe_v5_t20_epoch4_dl2.sh"
fi
