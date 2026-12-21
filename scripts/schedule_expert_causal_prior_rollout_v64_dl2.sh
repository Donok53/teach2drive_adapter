#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-/media/aimlab/HDD00/users/byeongjae/workspace/teach2drive}
REPO=${REPO:-${ROOT}/code/teach2drive_adapter}
DATA=${DATA:-${ROOT}/data}
WAIT_TRAIN_SESSION=${WAIT_TRAIN_SESSION:-v64_prior_rollout_smoke}
WAIT_EVAL_SESSION=${WAIT_EVAL_SESSION:-v63_speedderiv_scheduler}
GPU=${GPU:-1}
CARLA_GRAPHICS_ADAPTER=${CARLA_GRAPHICS_ADAPTER:-0}
PORT=${PORT:-2080}
TM_PORT=${TM_PORT:-8080}
TRAIN_RUN=${TRAIN_RUN:-train_expert_causal_prior_rollout_v64_reg025_blend025_cpu_20260821}
SELECTED_RUN=${SELECTED_RUN:-eval_expert_causal_prior_rollout_v64_selected8_seed0_20260821}
FULL_PREFIX=${FULL_PREFIX:-eval_expert_causal_prior_rollout_v64_full20}
PANEL=${PANEL:-0,3,5,7,10,13,16,17}
TARGET_PASSES=${TARGET_PASSES:-5}
BLEND=${BLEND:-0.25}
CACHE=/data/dataset/byeongjae/runs/train_exact_stage1_vehicle_control_e2e_v1_gpu0/canonical_tfpp_prior_with_control.npz
STATIC_PRIOR=/data/dataset/byeongjae/runs/vehicle_response_calibration_v24_natural_auto_dense_20260820/adapter_v28_baseblend0p5.json
CHECKPOINT=/data/dataset/byeongjae/runs/${TRAIN_RUN}/expert_causal_vehicle_adapter.pt

while tmux has-session -t "${WAIT_TRAIN_SESSION}" 2>/dev/null; do sleep 15; done
mkdir -p "${DATA}/runs/${TRAIN_RUN}"
cd "${REPO}"
docker run --rm --cpus "${TRAIN_CPUS:-4}" \
  -e PYTHONPATH=/workspace \
  -v "${REPO}:/workspace" -v "${DATA}:/data/dataset/byeongjae" \
  -w /workspace teach2drive-adapter:dl2 \
  python -m teach2drive_adapter.train_expert_causal_rollout_adapter \
    --cache "${CACHE}" --static-prior "${STATIC_PRIOR}" \
    --output "${CHECKPOINT}" \
    --maximum-steer-residual 0.06 --maximum-throttle-residual 0.0 \
    --prior-regularization 0.25 --deployment-blend "${BLEND}" \
    --epochs 80 --patience 10 --batch-size 4096 --lr 3e-4 \
    --seed 6401 --device cpu \
  2>&1 | tee "${DATA}/runs/${TRAIN_RUN}/train.log"
test -s "${DATA}/runs/${TRAIN_RUN}/expert_causal_vehicle_adapter.pt"

while tmux has-session -t "${WAIT_EVAL_SESSION}" 2>/dev/null; do sleep 15; done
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

score() {
  awk -F'\t' 'NR>1 {n++; if ($3=="PASS") p++; c+=$8; r+=$6} END {printf "%d %d %.6f %.6f\n",n+0,p+0,n?c/n:0,n?r/n:0}' "$1"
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

echo "v64 reached 14/20 on seeds 0, 1, and 2"
