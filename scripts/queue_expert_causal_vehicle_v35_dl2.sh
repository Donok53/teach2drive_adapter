#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-/media/aimlab/HDD00/users/byeongjae/workspace/teach2drive}
REPO=${REPO:-${ROOT}/code/teach2drive_adapter}
DATA=${DATA:-${ROOT}/data}
CONTROL_RUN=eval_causal_vehicle_v34_reg020_blend000_selected8_seed0_20260820
BLEND_RUN=eval_causal_vehicle_v34_reg020_blend025_selected8_seed0_20260820
TRAIN_A=train_expert_causal_vehicle_v35_reg025_gpu0_20260820
TRAIN_B=train_expert_causal_vehicle_v35_reg050_gpu1_20260820
EVAL_A=eval_expert_causal_vehicle_v35_reg025_selected8_seed0_20260820
EVAL_B=eval_expert_causal_vehicle_v35_reg050_selected8_seed0_20260820

rows() {
  local summary=${DATA}/runs/$1/summary.tsv
  [[ -f "${summary}" ]] || { echo 0; return; }
  local lines
  lines=$(wc -l < "${summary}")
  echo $(( lines > 0 ? lines - 1 : 0 ))
}

echo "[$(date --iso-8601=seconds)] waiting for v34 blend controls"
while [[ $(rows "${CONTROL_RUN}") -lt 8 || $(rows "${BLEND_RUN}") -lt 8 ]]; do
  sleep 30
done

echo "[$(date --iso-8601=seconds)] launching v35 expert-causal training"
tmux new-session -d -s expert_causal_v35_reg025_train \
  "cd '${REPO}' && env GPU=0 RUN_NAME='${TRAIN_A}' REG=0.25 STEER_BOUND=0.06 THROTTLE_BOUND=0.0 bash scripts/run_expert_causal_vehicle_v35_train_dl2.sh"
tmux new-session -d -s expert_causal_v35_reg050_train \
  "cd '${REPO}' && env GPU=1 RUN_NAME='${TRAIN_B}' REG=0.50 STEER_BOUND=0.06 THROTTLE_BOUND=0.06 bash scripts/run_expert_causal_vehicle_v35_train_dl2.sh"

while [[ ! -s ${DATA}/runs/${TRAIN_A}/expert_causal_vehicle_adapter.pt || ! -s ${DATA}/runs/${TRAIN_B}/expert_causal_vehicle_adapter.pt ]]; do
  if ! tmux has-session -t expert_causal_v35_reg025_train 2>/dev/null \
      && [[ ! -s ${DATA}/runs/${TRAIN_A}/expert_causal_vehicle_adapter.pt ]]; then
    echo "reg025 training ended without checkpoint" >&2; exit 1
  fi
  if ! tmux has-session -t expert_causal_v35_reg050_train 2>/dev/null \
      && [[ ! -s ${DATA}/runs/${TRAIN_B}/expert_causal_vehicle_adapter.pt ]]; then
    echo "reg050 training ended without checkpoint" >&2; exit 1
  fi
  sleep 10
done

echo "[$(date --iso-8601=seconds)] launching v35 selected evaluations"
tmux new-session -d -s expert_causal_v35_reg025_eval \
  "cd '${REPO}' && env GPU=0 CARLA_GRAPHICS_ADAPTER=1 PORT=2090 TM_PORT=8090 RUN_NAME='${EVAL_A}' TRAIN_RUN='${TRAIN_A}' bash scripts/run_expert_causal_vehicle_v35_selected_eval_dl2.sh"
tmux new-session -d -s expert_causal_v35_reg050_eval \
  "cd '${REPO}' && env GPU=1 CARLA_GRAPHICS_ADAPTER=0 PORT=2080 TM_PORT=8080 RUN_NAME='${EVAL_B}' TRAIN_RUN='${TRAIN_B}' bash scripts/run_expert_causal_vehicle_v35_selected_eval_dl2.sh"
echo "[$(date --iso-8601=seconds)] v35 evaluations launched"
