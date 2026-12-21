#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-/media/aimlab/HDD00/users/byeongjae/workspace/teach2drive}
REPO=${REPO:-${ROOT}/code/teach2drive_adapter}
DATA=${DATA:-${ROOT}/data}
WAIT_SESSION=${WAIT_SESSION:-native_lincoln_reference_scheduler}
GPU=${GPU:-0}
PORT=${PORT:-2070}
TM_PORT=${TM_PORT:-8070}
TRAIN_RUN=train_expert_causal_rollout_v46_reg010_gpu0_20260821
SELECTED_RUN=eval_expert_causal_rollout_v46_reg010_speedderiv_selected8_seed0_20260821
FULL_PREFIX=eval_expert_causal_rollout_v46_reg010_speedderiv_full20
CONTROL_RUN=eval_paired_response_gap_v38_fixed_blend000_selected8_seed0_20260821
HOST_CHECKPOINT=${DATA}/runs/${TRAIN_RUN}/expert_causal_rollout.pt
CONTAINER_CHECKPOINT=/data/dataset/byeongjae/runs/${TRAIN_RUN}/expert_causal_rollout.pt
CACHE=/data/dataset/byeongjae/runs/train_exact_stage1_vehicle_control_e2e_v1_gpu0/canonical_tfpp_prior_with_control.npz

while tmux has-session -t "${WAIT_SESSION}" 2>/dev/null; do
  sleep 15
done
while timeout 1 bash -c "</dev/tcp/127.0.0.1/${PORT}" 2>/dev/null; do
  sleep 3
done

mkdir -p "${DATA}/runs/${TRAIN_RUN}"
docker run --rm --gpus "device=${GPU}" \
  -e CUDA_VISIBLE_DEVICES=0 \
  -e PYTHONPATH=/workspace \
  -v "${REPO}:/workspace" \
  -v "${DATA}:/data/dataset/byeongjae" \
  teach2drive-adapter:dl2 \
  python -m teach2drive_adapter.train_expert_causal_rollout_adapter \
    --cache "${CACHE}" \
    --output "${CONTAINER_CHECKPOINT}" \
    --maximum-steer-residual 0.10 \
    --maximum-throttle-residual 0.0 \
    --prior-regularization 0.1 \
    --epochs 60 \
    --patience 8 \
    --batch-size 2048 \
    --lr 3e-4 \
    --seed 4601 \
  2>&1 | tee "${DATA}/runs/${TRAIN_RUN}/train.log"

test -s "${HOST_CHECKPOINT}"

run_eval() {
  local run_name=$1
  local seed=$2
  local total=$3
  local mission_indices=$4
  cd "${REPO}"
  env \
    GPU="${GPU}" CARLA_GRAPHICS_ADAPTER=1 PORT="${PORT}" TM_PORT="${TM_PORT}" \
    SEED="${seed}" RUN_NAME="${run_name}" TOTAL="${total}" \
    MISSION_INDICES="${mission_indices}" MAX_ATTEMPTS=12 \
    CHECKPOINT=/dev/null \
    AGENT_PATH=/data/users/byeongjae/code/teach2drive_adapter/scripts/tfpp_expert_causal_vehicle_adapter_sensor_rig_agent.py \
    EGO_VEHICLE_MODEL=vehicle.tesla.model3 \
    TFPP_MODEL_ORDER=model_0030_1.pth,model_0030_0.pth,model_0030_2.pth \
    TFPP_VEHICLE_RESPONSE_ADAPTER= \
    TFPP_PAIRED_DYNAMICS_CHECKPOINT="${CONTAINER_CHECKPOINT}" \
    TFPP_PAIRED_DYNAMICS_BLEND=1.0 \
    TFPP_EXPERT_CAUSAL_ACCELERATION_SOURCE=speed_derivative \
    TFPP_PAIRED_DYNAMICS_TRACE="/data/dataset/byeongjae/runs/${run_name}/traces/expert_causal_rollout.jsonl" \
    RECORD_VIDEO=0 VIDEO_RECORD_INDICES= DEBUG=0 MISSION_TIMEOUT_SEC=600 \
    bash scripts/supervise_policy_preserving_adapter_eval_dl2.sh
}

score_summary() {
  python3 - "$1" <<'PY_SCORE'
import csv
import statistics
import sys
with open(sys.argv[1], encoding="utf-8") as handle:
    rows = list(csv.DictReader(handle, delimiter="\t"))
passes = sum(row["outcome"] == "PASS" for row in rows)
composed = [float(row["score_composed"]) for row in rows]
route = [float(row["score_route"]) for row in rows]
print(len(rows), passes, statistics.fmean(composed), statistics.fmean(route))
PY_SCORE
}

run_eval "${SELECTED_RUN}" 0 8 0,3,5,7,10,13,16,17
manifest=${DATA}/runs/${SELECTED_RUN}/run_manifest.txt
grep -qx "paired_dynamics_checkpoint=${CONTAINER_CHECKPOINT}" "${manifest}"
grep -qx 'vehicle_response_adapter=' "${manifest}"
grep -qx 'expert_causal_acceleration_source=speed_derivative' "${manifest}"

read -r control_rows control_pass control_mean control_route < <(
  score_summary "${DATA}/runs/${CONTROL_RUN}/summary.tsv"
)
read -r candidate_rows candidate_pass candidate_mean candidate_route < <(
  score_summary "${DATA}/runs/${SELECTED_RUN}/summary.tsv"
)
echo "control rows=${control_rows} pass=${control_pass} composed=${control_mean} route=${control_route}"
echo "candidate rows=${candidate_rows} pass=${candidate_pass} composed=${candidate_mean} route=${candidate_route}"

python3 - "${candidate_rows}" "${candidate_pass}" "${candidate_mean}" "${candidate_route}" \
  "${control_pass}" "${control_mean}" "${control_route}" <<'PY_GATE'
import sys
candidate_rows, candidate_pass = map(int, sys.argv[1:3])
candidate_mean, candidate_route = map(float, sys.argv[3:5])
control_pass = int(sys.argv[5])
control_mean, control_route = map(float, sys.argv[6:8])
ok = (
    candidate_rows == 8
    and candidate_pass >= control_pass
    and candidate_mean >= control_mean - 2.0
    and candidate_route >= control_route - 2.0
)
raise SystemExit(0 if ok else 1)
PY_GATE

for seed in 0 1 2; do
  run_name=${FULL_PREFIX}_seed${seed}_20260821
  run_eval "${run_name}" "${seed}" 20 ""
  read -r rows passes mean route < <(
    score_summary "${DATA}/runs/${run_name}/summary.tsv"
  )
  echo "full20 seed=${seed} rows=${rows} pass=${passes} composed=${mean} route=${route}"
  if (( rows != 20 || passes < 14 )); then
    exit 20
  fi
done
echo "v46 reached 14/20 on seeds 0, 1, and 2"
