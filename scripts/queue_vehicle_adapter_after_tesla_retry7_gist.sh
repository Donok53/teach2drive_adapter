#!/usr/bin/env bash
set -euo pipefail

HOME_ROOT=/home/jovyan
DATA_ROOT=${HOME_ROOT}/dataset/byeongjae
ADAPTER_ROOT=${HOME_ROOT}/teach2drive/workspace/teach2drive_adapter_tesla_helper_20260826
GARAGE_ROOT=${HOME_ROOT}/teach2drive/workspace/carla_garage_vehicle_20260824
B2D_ROOT=${GARAGE_ROOT}/Bench2Drive
RETRY_ROOT=${DATA_ROOT}/runs/eval_bench2drive_tesla_shifted_se3_skipped7_retry_gist_20260826
RUN_ROOT=${DATA_ROOT}/runs/vehicle_adapter_after_b2d_tesla_20260827
TESLA_EPISODES=${DATA_ROOT}/runs/tfpp_tesla_benchmix8_front_triplet_target_3h_prepared/profile_views/front_triplet_shifted
LINCOLN_EPISODES=${DATA_ROOT}/datasets/lincoln_target_pair_3h_6gpu_v2
TESLA_DATA=${RUN_ROOT}/data/tesla_3h_dynamics.npz
LINCOLN_DATA=${RUN_ROOT}/data/lincoln_3h_dynamics.npz
LOG=${RUN_ROOT}/pipeline.log

mkdir -p "${RUN_ROOT}/data" "${RUN_ROOT}/selection" \
  "${RUN_ROOT}/train_tesla_only" "${RUN_ROOT}/train_lincoln_tesla"
exec > >(tee -a "${LOG}") 2>&1

echo "[$(date --iso-8601=seconds)] queued; waiting for all seven isolated route retries"
while true; do
  complete=1
  for gpu in 0 1 2 3; do
    [[ -s "${RETRY_ROOT}/status/GPU${gpu}_COMPLETE" ]] || complete=0
  done
  (( complete == 1 )) && break
  sleep 30
done
echo "[$(date --iso-8601=seconds)] retry7 complete; starting post-evaluation pipeline"
date --iso-8601=seconds > "${RUN_ROOT}/RETRY7_COMPLETE_SEEN"
sleep 20

source "${HOME_ROOT}_venv/.venv/torch2.3.0-py3.10-cuda11.8/bin/activate"
export PYTHONPATH="${ADAPTER_ROOT}:${PYTHONPATH:-}" PYTHONUNBUFFERED=1

if [[ ! -s "${TESLA_DATA}" ]]; then
  python -m teach2drive_adapter.prepare_vehicle_dynamics_from_frames \
    --episode-root "${TESLA_EPISODES}" --output "${TESLA_DATA}"
fi
if [[ ! -s "${LINCOLN_DATA}" ]]; then
  python -m teach2drive_adapter.prepare_vehicle_dynamics_from_frames \
    --episode-root "${LINCOLN_EPISODES}" --output "${LINCOLN_DATA}"
fi
date --iso-8601=seconds > "${RUN_ROOT}/DATA_PREPARED"

TESLA_MODEL=${RUN_ROOT}/train_tesla_only/tesla_only_control_adapter.pt
PAIRED_MODEL=${RUN_ROOT}/train_lincoln_tesla/lincoln_tesla_dynamics.pt
train_pids=()
if [[ ! -s "${TESLA_MODEL}" ]]; then
  (
    CUDA_VISIBLE_DEVICES=0 python -m teach2drive_adapter.train_tesla_only_control_adapter \
      --dynamics "${TESLA_DATA}" --output "${TESLA_MODEL}" \
      --epochs 100 --patience 12 --batch-size 1024 --device cuda \
      > "${RUN_ROOT}/train_tesla_only/train.log" 2>&1
  ) &
  train_pids+=("$!")
fi
if [[ ! -s "${PAIRED_MODEL}" ]]; then
  (
    CUDA_VISIBLE_DEVICES=1 python -m teach2drive_adapter.train_paired_vehicle_dynamics \
      --source "${LINCOLN_DATA}" --target "${TESLA_DATA}" --output "${PAIRED_MODEL}" \
      --history 8 --state-history 8 --horizon 8 --horizons 2,4,8 \
      --hidden-dim 256 --epochs 100 --patience 12 --batch-size 1024 --device cuda \
      > "${RUN_ROOT}/train_lincoln_tesla/train.log" 2>&1
  ) &
  train_pids+=("$!")
fi
training_failed=0
for pid in "${train_pids[@]}"; do
  wait "${pid}" || training_failed=1
done
(( training_failed == 0 )) || { echo "one or more training jobs failed" >&2; exit 10; }
[[ -s "${TESLA_MODEL}" && -s "${PAIRED_MODEL}" ]] || {
  echo "training finished without both checkpoints" >&2
  exit 11
}
date --iso-8601=seconds > "${RUN_ROOT}/TRAINING_COMPLETE"
echo "[$(date --iso-8601=seconds)] both vehicle adapters trained"

python "${ADAPTER_ROOT}/scripts/select_native_success_tesla_failure_routes.py" \
  --native-results \
    "${DATA_ROOT}/runs/eval_bench2drive_native_lincoln_tfpp_canonical_220_4gpu_seed0_20260826/results/bench2drive_0.json" \
    "${DATA_ROOT}/runs/eval_bench2drive_native_lincoln_tfpp_canonical_220_4gpu_seed0_20260826/results/bench2drive_1.json" \
    "${DATA_ROOT}/runs/eval_bench2drive_native_lincoln_tfpp_canonical_220_4gpu_seed0_20260826/results/bench2drive_2.json" \
    "${DATA_ROOT}/runs/eval_bench2drive_native_lincoln_tfpp_canonical_220_4gpu_seed0_20260826/results/bench2drive_3.json" \
  --tesla-results \
    "${DATA_ROOT}/runs/eval_bench2drive_tesla_shifted_se3_220_gist_valid_v1_20260826/results/bench2drive_0.json" \
    "${DATA_ROOT}/runs/eval_bench2drive_tesla_shifted_se3_220_gist_valid_v1_20260826/results/bench2drive_1.json" \
    "${DATA_ROOT}/runs/eval_bench2drive_tesla_shifted_se3_shard2_gist_helper_20260826/results/bench2drive_2.json" \
    "${DATA_ROOT}/runs/eval_bench2drive_tesla_shifted_se3_shard3_gist_helpers_20260826/results/bench2drive_3_head.json" \
    "${DATA_ROOT}/runs/eval_bench2drive_tesla_shifted_se3_shard3_gist_helpers_20260826/results/bench2drive_3_tail.json" \
  --tesla-retry-root "${RETRY_ROOT}" \
  --route-xmls \
    "${B2D_ROOT}/leaderboard/data/bench2drive220_0_tfpp_traj.xml" \
    "${B2D_ROOT}/leaderboard/data/bench2drive220_1_tfpp_traj.xml" \
    "${B2D_ROOT}/leaderboard/data/bench2drive220_2_tfpp_traj.xml" \
    "${B2D_ROOT}/leaderboard/data/bench2drive220_3_tfpp_traj.xml" \
  --output-root "${RUN_ROOT}/selection"

selected_count=$(python - "${RUN_ROOT}/selection/selection.json" <<'PY'
import json, sys
print(json.load(open(sys.argv[1], encoding="utf-8"))["selected_count"])
PY
)
(( selected_count > 0 )) || { echo "no qualifying routes were selected" >&2; exit 12; }
echo "[$(date --iso-8601=seconds)] selected ${selected_count} native-pass/Tesla-fail routes"

pids=()
"${ADAPTER_ROOT}/scripts/run_selected_vehicle_adapter_b2d_gist.sh" tesla_only 0 0 32000 52000 & pids+=("$!")
sleep 3
"${ADAPTER_ROOT}/scripts/run_selected_vehicle_adapter_b2d_gist.sh" tesla_only 1 1 32150 52150 & pids+=("$!")
sleep 3
"${ADAPTER_ROOT}/scripts/run_selected_vehicle_adapter_b2d_gist.sh" lincoln_tesla 0 2 32300 52300 & pids+=("$!")
sleep 3
"${ADAPTER_ROOT}/scripts/run_selected_vehicle_adapter_b2d_gist.sh" lincoln_tesla 1 3 32450 52450 & pids+=("$!")

evaluation_failed=0
for pid in "${pids[@]}"; do
  wait "${pid}" || evaluation_failed=1
done
(( evaluation_failed == 0 )) || { echo "one or more selected-route evaluations failed" >&2; exit 13; }

python "${ADAPTER_ROOT}/scripts/summarize_selected_vehicle_adapter_eval.py" \
  --run-root "${RUN_ROOT}" | tee "${RUN_ROOT}/comparison_summary.log"
date --iso-8601=seconds > "${RUN_ROOT}/ALL_COMPLETE"
echo "[$(date --iso-8601=seconds)] post-evaluation vehicle-adapter experiment complete"
