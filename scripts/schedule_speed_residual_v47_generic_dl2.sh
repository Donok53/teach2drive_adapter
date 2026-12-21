#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-/media/aimlab/HDD00/users/byeongjae/workspace/teach2drive}
REPO=${REPO:-${ROOT}/code/teach2drive_adapter}
DATA=${DATA:-${ROOT}/data}
WAIT_SESSION=${WAIT_SESSION:-v46_reg010_scheduler}
GPU=${GPU:-0}
PORT=${PORT:-2070}
TM_PORT=${TM_PORT:-8070}
TRAIN_RUN=train_stage1a_speed_post_ensemble_v47_generic_gpu0_20260821
SELECTED_RUN=eval_speed_residual_v47_generic_selected8_seed0_20260821
FULL_PREFIX=eval_speed_residual_v47_generic_full20
CONTROL_RUN=eval_native_lincoln_current_selected8_seed0_20260821
HOST_CHECKPOINT=${DATA}/runs/${TRAIN_RUN}/train/best_model.pt
CONTAINER_CHECKPOINT=/data/dataset/byeongjae/runs/${TRAIN_RUN}/train/best_model.pt

while tmux has-session -t "${WAIT_SESSION}" 2>/dev/null; do
  sleep 15
done
while timeout 1 bash -c "</dev/tcp/127.0.0.1/${PORT}" 2>/dev/null; do
  sleep 3
done

mkdir -p "${DATA}/runs/${TRAIN_RUN}"
env RUN_NAME="${TRAIN_RUN}" GPUS="device=${GPU}" \
  bash configs/run_dl2_train_container.sh \
    bash configs/train_stage1_policy_preserving_speed_post_ensemble_v47_generic_dl2.sh \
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
    CHECKPOINT="${CONTAINER_CHECKPOINT}" \
    AGENT_PATH=/data/users/byeongjae/code/teach2drive_adapter/scripts/tfpp_feature_then_fusion_peft_adapter_sensor_rig_agent.py \
    EGO_VEHICLE_MODEL=vehicle.tesla.model3 \
    OUTPUT_RESIDUAL_BLEND=1.0 OUTPUT_TRACE=1 \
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

run_eval "${SELECTED_RUN}" 0 8 3,13,16,17,7,10,0,5
manifest=${DATA}/runs/${SELECTED_RUN}/run_manifest.txt
grep -qx "checkpoint=${CONTAINER_CHECKPOINT}" "${manifest}"
grep -qx 'output_residual_blend=1.0' "${manifest}"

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
echo "v47 reached 14/20 on seeds 0, 1, and 2"
