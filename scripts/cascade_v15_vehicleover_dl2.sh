#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-/media/aimlab/HDD00/users/byeongjae/workspace/teach2drive}
REPO=${REPO:-${ROOT}/code/teach2drive_adapter}
DATA=${DATA:-${ROOT}/data}
TRAIN_RUN=${TRAIN_RUN:-train_stage1a_speed_runtime_v15_targetquery_vehicleover_gpu1_20260819}
TRAIN_SESSION=${TRAIN_SESSION:-v15_vehicleover_after_v13}
PROBE_EPOCH=${PROBE_EPOCH:-001}
THRESHOLD=${THRESHOLD:-0.5}

critical_run=${CRITICAL_RUN:-probe_v15_vehicleover_e1_critical4_hardgate05_20260819}
env TRAIN_RUN="${TRAIN_RUN}" TRAIN_SESSION="${TRAIN_SESSION}" \
  PROBE_EPOCH="${PROBE_EPOCH}" RUN_NAME="${critical_run}" \
  PROBE_TOTAL=4 PROBE_INDICES=3,7,10,13 PAUSE_RUNS="${TRAIN_RUN}" \
  OUTPUT_RESIDUAL_HARD_GATE_THRESHOLD="${THRESHOLD}" \
  bash "${REPO}/scripts/probe_v5_t20_epoch4_dl2.sh"

critical_summary=${DATA}/runs/${critical_run}/summary.tsv
critical_passes=$(awk -F '\t' 'NR>1 && $3=="PASS" {n++} END {print n+0}' "${critical_summary}")
if [[ "${critical_passes}" -lt 3 ]]; then
  printf '[%s] critical probe rejected: %s/4 PASS\n' \
    "$(date --iso-8601=seconds)" "${critical_passes}"
  exit 0
fi

preserve_run=${PRESERVE_RUN:-probe_v15_vehicleover_e1_preserve5_hardgate05_20260819}
env TRAIN_RUN="${TRAIN_RUN}" TRAIN_SESSION="${TRAIN_SESSION}" \
  PROBE_EPOCH="${PROBE_EPOCH}" RUN_NAME="${preserve_run}" \
  PROBE_TOTAL=5 PROBE_INDICES=1,2,5,9,12 PAUSE_RUNS="${TRAIN_RUN}" \
  OUTPUT_RESIDUAL_HARD_GATE_THRESHOLD="${THRESHOLD}" \
  bash "${REPO}/scripts/probe_v5_t20_epoch4_dl2.sh"

preserve_summary=${DATA}/runs/${preserve_run}/summary.tsv
preserve_passes=$(awk -F '\t' 'NR>1 && $3=="PASS" {n++} END {print n+0}' "${preserve_summary}")
if [[ "${preserve_passes}" -lt 4 ]]; then
  printf '[%s] preservation probe rejected: %s/5 PASS\n' \
    "$(date --iso-8601=seconds)" "${preserve_passes}"
  exit 0
fi

full_run=${FULL_RUN:-eval_v15_vehicleover_e1_full20_hardgate05_5video_20260819}
env TRAIN_RUN="${TRAIN_RUN}" TRAIN_SESSION="${TRAIN_SESSION}" \
  PROBE_EPOCH="${PROBE_EPOCH}" RUN_NAME="${full_run}" \
  PROBE_TOTAL=20 PROBE_INDICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19 \
  PAUSE_RUNS="${TRAIN_RUN}" OUTPUT_RESIDUAL_HARD_GATE_THRESHOLD="${THRESHOLD}" \
  RECORD_VIDEO=1 VIDEO_RECORD_INDICES=0,1,2,3,4 \
  bash "${REPO}/scripts/probe_v5_t20_epoch4_dl2.sh"
