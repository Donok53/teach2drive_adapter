#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-/media/aimlab/HDD00/users/byeongjae/workspace/teach2drive}
REPO=${REPO:-${ROOT}/code/teach2drive_adapter}
DATA=${DATA:-${ROOT}/data}
WAIT_SESSION=${WAIT_SESSION:-v61b_tight_scheduler}
TRAIN_SESSION=${TRAIN_SESSION:-v62b_lateral_train}
GPU=${GPU:-1}
CARLA_GRAPHICS_ADAPTER=${CARLA_GRAPHICS_ADAPTER:-0}
PORT=${PORT:-2080}
TM_PORT=${TM_PORT:-8080}
TRAIN_RUN=${TRAIN_RUN:-train_causal_vehicle_v62b_lateralonly_sh0_reg025_cpu_20260821}
SELECTED_RUN=${SELECTED_RUN:-eval_causal_vehicle_v62b_lateralonly_selected8_seed0_20260821}
FULL_PREFIX=${FULL_PREFIX:-eval_causal_vehicle_v62b_lateralonly_full20}
PANEL=${PANEL:-0,3,5,7,10,13,16,17}
TARGET_PASSES=${TARGET_PASSES:-6}
BLEND=${BLEND:-1.0}

while tmux has-session -t "${WAIT_SESSION}" 2>/dev/null; do sleep 15; done
while tmux has-session -t "${TRAIN_SESSION}" 2>/dev/null; do sleep 15; done
test -s "${DATA}/runs/${TRAIN_RUN}/causal_vehicle_adapter.pt"
while timeout 1 bash -c "</dev/tcp/127.0.0.1/${PORT}" 2>/dev/null; do sleep 3; done

run_eval() {
  local run_name=$1 seed=$2 total=$3 mission_indices=$4
  cd "${REPO}"
  env GPU="${GPU}" CARLA_GRAPHICS_ADAPTER="${CARLA_GRAPHICS_ADAPTER}" \
    PORT="${PORT}" TM_PORT="${TM_PORT}" SEED="${seed}" RUN_NAME="${run_name}" \
    CHECKPOINT=/dev/null \
    AGENT_PATH=/data/users/byeongjae/code/teach2drive_adapter/scripts/tfpp_causal_vehicle_adapter_sensor_rig_agent.py \
    EGO_VEHICLE_MODEL=vehicle.tesla.model3 \
    TFPP_MODEL_ORDER=model_0030_1.pth,model_0030_0.pth,model_0030_2.pth \
    TFPP_VEHICLE_RESPONSE_ADAPTER=/data/dataset/byeongjae/runs/vehicle_response_calibration_v24_natural_auto_dense_20260820/adapter_v28_baseblend0p5.json \
    TFPP_CAUSAL_VEHICLE_ADAPTER="/data/dataset/byeongjae/runs/${TRAIN_RUN}/causal_vehicle_adapter.pt" \
    TFPP_CAUSAL_VEHICLE_BLEND="${BLEND}" \
    TFPP_CAUSAL_VEHICLE_TRACE="/data/dataset/byeongjae/runs/${run_name}/traces/causal_vehicle.jsonl" \
    TFPP_PAIRED_DYNAMICS_CHECKPOINT="/data/dataset/byeongjae/runs/${TRAIN_RUN}/causal_vehicle_adapter.pt" \
    TFPP_PAIRED_DYNAMICS_BLEND="${BLEND}" \
    TFPP_PAIRED_DYNAMICS_TRACE="/data/dataset/byeongjae/runs/${run_name}/traces/causal_vehicle.jsonl" \
    TOTAL="${total}" MAX_ATTEMPTS=12 MISSION_INDICES="${mission_indices}" \
    RECORD_VIDEO=0 VIDEO_RECORD_INDICES= DEBUG=0 MISSION_TIMEOUT_SEC=900 \
    bash scripts/supervise_policy_preserving_adapter_eval_dl2.sh
}

score() {
  awk -F'\t' 'NR>1 {n++; if ($3=="PASS") p++; s+=$8; r+=$6} END {printf "%d %d %.6f %.6f\n",n+0,p+0,n?s/n:0,n?r/n:0}' "$1"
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

echo "v62b reached 14/20 on seeds 0, 1, and 2"
