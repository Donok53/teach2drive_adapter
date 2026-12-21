#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-/media/aimlab/HDD00/users/byeongjae/workspace/teach2drive}
REPO=${REPO:-${ROOT}/code/teach2drive_adapter}
DATA=${DATA:-${ROOT}/data}
TRAIN_RUN=${TRAIN_RUN:-train_stage1a_speed_runtime_v15_targetquery_vehicleover_gpu1_20260819}
TRAIN_SESSION=${TRAIN_SESSION:-v15_vehicleover_after_v13}
PROBE_EPOCH=${PROBE_EPOCH:-002}
THRESHOLD=${THRESHOLD:-0.5}

run_probe() {
  local run_name=$1
  local total=$2
  local indices=$3
  env TRAIN_RUN="${TRAIN_RUN}" TRAIN_SESSION="${TRAIN_SESSION}" \
    PROBE_EPOCH="${PROBE_EPOCH}" RUN_NAME="${run_name}" \
    PROBE_TOTAL="${total}" PROBE_INDICES="${indices}" \
    PAUSE_RUNS="${TRAIN_RUN}" \
    OUTPUT_RESIDUAL_HARD_GATE_THRESHOLD="${THRESHOLD}" \
    bash "${REPO}/scripts/probe_v5_t20_epoch4_dl2.sh"
}

# Mission 3 (zero-based) is the shortest direct test of the failure v15 is
# intended to fix: the route completes, but a vehicle collision remains.
sentinel_run=${SENTINEL_RUN:-probe_v15_vehicleover_e2_m3_hardgate05_20260819}
run_probe "${sentinel_run}" 1 3
sentinel_passes=$(awk -F '\t' 'NR>1 && $3=="PASS" {n++} END {print n+0}' \
  "${DATA}/runs/${sentinel_run}/summary.tsv")
if [[ "${sentinel_passes}" -ne 1 ]]; then
  printf '[%s] epoch 2 sentinel rejected: %s/1 PASS\n' \
    "$(date --iso-8601=seconds)" "${sentinel_passes}"
  exit 0
fi

# These are the other two vehicle-collision routes that the high-speed hazard
# target should fix. Mission 7 is deliberately excluded: its observed failure
# is a lateral/layout blockage rather than a speed-decision failure.
collision_run=${COLLISION_RUN:-probe_v15_vehicleover_e2_collision2_hardgate05_20260819}
run_probe "${collision_run}" 2 10,13
collision_passes=$(awk -F '\t' 'NR>1 && $3=="PASS" {n++} END {print n+0}' \
  "${DATA}/runs/${collision_run}/summary.tsv")
if [[ "${collision_passes}" -lt 2 ]]; then
  printf '[%s] epoch 2 collision probe rejected: %s/2 PASS\n' \
    "$(date --iso-8601=seconds)" "${collision_passes}"
  exit 0
fi

preserve_run=${PRESERVE_RUN:-probe_v15_vehicleover_e2_preserve5_hardgate05_20260819}
run_probe "${preserve_run}" 5 1,2,5,9,12
preserve_passes=$(awk -F '\t' 'NR>1 && $3=="PASS" {n++} END {print n+0}' \
  "${DATA}/runs/${preserve_run}/summary.tsv")
if [[ "${preserve_passes}" -lt 4 ]]; then
  printf '[%s] epoch 2 preservation probe rejected: %s/5 PASS\n' \
    "$(date --iso-8601=seconds)" "${preserve_passes}"
  exit 0
fi

full_run=${FULL_RUN:-eval_v15_vehicleover_e2_full20_hardgate05_5video_20260819}
env TRAIN_RUN="${TRAIN_RUN}" TRAIN_SESSION="${TRAIN_SESSION}" \
  PROBE_EPOCH="${PROBE_EPOCH}" RUN_NAME="${full_run}" \
  PROBE_TOTAL=20 PROBE_INDICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19 \
  PAUSE_RUNS="${TRAIN_RUN}" OUTPUT_RESIDUAL_HARD_GATE_THRESHOLD="${THRESHOLD}" \
  RECORD_VIDEO=1 VIDEO_RECORD_INDICES=0,1,2,3,4 \
  bash "${REPO}/scripts/probe_v5_t20_epoch4_dl2.sh"
