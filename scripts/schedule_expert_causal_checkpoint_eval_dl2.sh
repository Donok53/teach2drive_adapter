#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-/media/aimlab/HDD00/users/byeongjae/workspace/teach2drive}
REPO=${REPO:-${ROOT}/code/teach2drive_adapter}
DATA=${DATA:-${ROOT}/data}
WAIT_SESSION=${WAIT_SESSION:?Set WAIT_SESSION}
TRAIN_RUN=${TRAIN_RUN:?Set TRAIN_RUN}
SELECTED_RUN=${SELECTED_RUN:?Set SELECTED_RUN}
FULL_PREFIX=${FULL_PREFIX:?Set FULL_PREFIX}
SKIP_IF_SUCCESS_PREFIX=${SKIP_IF_SUCCESS_PREFIX:-}
GPU=${GPU:-1}
CARLA_GRAPHICS_ADAPTER=${CARLA_GRAPHICS_ADAPTER:-0}
PORT=${PORT:-2080}
TM_PORT=${TM_PORT:-8080}
PANEL=${PANEL:-0,3,5,7,10,13,16,17}
TARGET_PASSES=${TARGET_PASSES:-5}
BLEND=${BLEND:-0.25}

score() {
  awk -F'\t' 'NR>1 {n++; if ($3=="PASS") p++; c+=$8; r+=$6} END {printf "%d %d %.6f %.6f\n",n+0,p+0,n?c/n:0,n?r/n:0}' "$1"
}

reached_target() {
  local prefix=$1 seed summary rows passes mean route
  for seed in 0 1 2; do
    summary="${DATA}/runs/${prefix}_seed${seed}_20260821/summary.tsv"
    [[ -s "${summary}" ]] || return 1
    read -r rows passes mean route < <(score "${summary}")
    (( rows == 20 && passes >= 14 )) || return 1
  done
}

while tmux has-session -t "${WAIT_SESSION}" 2>/dev/null; do sleep 15; done
if [[ -n "${SKIP_IF_SUCCESS_PREFIX}" ]] && reached_target "${SKIP_IF_SUCCESS_PREFIX}"; then
  echo "skip: previous candidate already reached 14/20 on all seeds"
  exit 0
fi
test -s "${DATA}/runs/${TRAIN_RUN}/expert_causal_vehicle_adapter.pt"
while timeout 1 bash -c "</dev/tcp/127.0.0.1/${PORT}" 2>/dev/null; do sleep 3; done

run_eval() {
  local run_name=$1 seed=$2 total=$3 panel=$4
  cd "${REPO}"
  env GPU="${GPU}" CARLA_GRAPHICS_ADAPTER="${CARLA_GRAPHICS_ADAPTER}" \
    PORT="${PORT}" TM_PORT="${TM_PORT}" SEED="${seed}" RUN_NAME="${run_name}" \
    TRAIN_RUN="${TRAIN_RUN}" PANEL="${panel}" BLEND="${BLEND}" TOTAL="${total}" \
    MAX_ATTEMPTS=24 MISSION_TIMEOUT_SEC=1200 \
    TFPP_EXPERT_CAUSAL_ACCELERATION_SOURCE=speed_derivative \
    bash scripts/run_expert_causal_vehicle_v35_selected_eval_dl2.sh
  grep -qx 'expert_causal_acceleration_source=speed_derivative' \
    "${DATA}/runs/${run_name}/run_manifest.txt"
}

run_eval "${SELECTED_RUN}" 0 8 "${PANEL}"
read -r rows passes mean route < <(score "${DATA}/runs/${SELECTED_RUN}/summary.tsv")
echo "selected rows=${rows} pass=${passes} composed=${mean} route=${route}"
if (( rows != 8 || passes < TARGET_PASSES )); then exit 20; fi

for seed in 0 1 2; do
  run_name=${FULL_PREFIX}_seed${seed}_20260821
  run_eval "${run_name}" "${seed}" 20 ""
  read -r rows passes mean route < <(score "${DATA}/runs/${run_name}/summary.tsv")
  echo "full20 seed=${seed} rows=${rows} pass=${passes} composed=${mean} route=${route}"
  if (( rows != 20 || passes < 14 )); then exit 21; fi
done

echo "candidate reached 14/20 on seeds 0, 1, and 2"
