#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-/media/aimlab/HDD00/users/byeongjae/workspace/teach2drive}
ADAPTER_ROOT=${ADAPTER_ROOT:-${ROOT}/code/teach2drive_adapter}
DATA_ROOT=${DATA_ROOT:-${ROOT}/data}
WAIT_SESSION=${WAIT_SESSION:-v39_blend050_resume}
GPU=${GPU:-1}
PORT=${PORT:-2080}
TM_PORT=${TM_PORT:-8080}

CONTROL_RUN=eval_paired_response_gap_v38_fixed_blend000_selected8_seed0_20260821
SELECTED_RUN=eval_paired_response_gap_v41_h12_cap005_blend050_selected8_seed0_20260821
FULL_PREFIX=eval_paired_response_gap_v41_h12_cap005_blend050_full20
CHECKPOINT_PATH=/data/dataset/byeongjae/runs/train_paired_response_gap_v39_sharedprefix_cpu_20260821/paired_response_gap_sharedprefix.pt
STATIC_ADAPTER_PATH=/data/dataset/byeongjae/runs/vehicle_response_calibration_v24_natural_auto_dense_20260820/adapter_v28_baseblend0p5.json

while tmux has-session -t "${WAIT_SESSION}" 2>/dev/null; do
  sleep 15
done
while timeout 1 bash -c "</dev/tcp/127.0.0.1/${PORT}" 2>/dev/null; do
  sleep 3
done

run_eval() {
  local run_name=$1
  local seed=$2
  local total=$3
  local mission_indices=$4

  cd "${ADAPTER_ROOT}"
  env \
    GPU="${GPU}" CARLA_GRAPHICS_ADAPTER=1 PORT="${PORT}" TM_PORT="${TM_PORT}" \
    SEED="${seed}" RUN_NAME="${run_name}" TOTAL="${total}" \
    MISSION_INDICES="${mission_indices}" MAX_ATTEMPTS=12 \
    CHECKPOINT=/dev/null \
    AGENT_PATH=/data/users/byeongjae/code/teach2drive_adapter/scripts/tfpp_paired_vehicle_dynamics_sensor_rig_agent.py \
    EGO_VEHICLE_MODEL=vehicle.tesla.model3 \
    TFPP_MODEL_ORDER=model_0030_1.pth,model_0030_0.pth,model_0030_2.pth \
    TFPP_PAIRED_DYNAMICS_CHECKPOINT="${CHECKPOINT_PATH}" \
    TFPP_PAIRED_DYNAMICS_BLEND=0.5 \
    TFPP_PAIRED_DYNAMICS_GRID_SIZE=25 \
    TFPP_PAIRED_DYNAMICS_REGULARIZATION=0.02 \
    TFPP_PAIRED_DYNAMICS_LONGITUDINAL_TRACKING_ONLY=1 \
    TFPP_PAIRED_DYNAMICS_STATIC_LONGITUDINAL_PRIOR=0 \
    TFPP_PAIRED_DYNAMICS_ALLOW_BRAKE_INVERSE=0 \
    TFPP_PAIRED_DYNAMICS_MAX_THROTTLE_DELTA=0.05 \
    TFPP_PAIRED_DYNAMICS_TRACKING_HORIZON=12 \
    TFPP_PAIRED_DYNAMICS_TRACE="/data/dataset/byeongjae/runs/${run_name}/traces/paired_response_gap.jsonl" \
    TFPP_VEHICLE_RESPONSE_ADAPTER="${STATIC_ADAPTER_PATH}" \
    RECORD_VIDEO=0 VIDEO_RECORD_INDICES= DEBUG=0 MISSION_TIMEOUT_SEC=900 \
    bash scripts/supervise_policy_preserving_adapter_eval_dl2.sh
}

score_summary() {
  python3 - "$1" <<'PY'
import csv
import statistics
import sys

with open(sys.argv[1], encoding="utf-8") as handle:
    rows = list(csv.DictReader(handle, delimiter="\t"))
passes = sum(row["outcome"] == "PASS" for row in rows)
composed = [float(row["score_composed"]) for row in rows]
route = [float(row["score_route"]) for row in rows]
print(len(rows), passes, statistics.fmean(composed), statistics.fmean(route))
PY
}

run_eval "${SELECTED_RUN}" 0 8 0,3,5,7,10,13,16,17
selected_manifest=${DATA_ROOT}/runs/${SELECTED_RUN}/run_manifest.txt
if ! grep -qx 'paired_dynamics_max_throttle_delta=0.05' "${selected_manifest}" \
    || ! grep -qx 'paired_dynamics_tracking_horizon=12' "${selected_manifest}"; then
  echo "runtime configuration invariant failed; refusing to score or promote v41"
  exit 9
fi


control_summary=${DATA_ROOT}/runs/${CONTROL_RUN}/summary.tsv
candidate_summary=${DATA_ROOT}/runs/${SELECTED_RUN}/summary.tsv
read -r control_rows control_pass control_mean control_route < <(score_summary "${control_summary}")
read -r candidate_rows candidate_pass candidate_mean candidate_route < <(score_summary "${candidate_summary}")

echo "control rows=${control_rows} pass=${control_pass} composed=${control_mean} route=${control_route}"
echo "candidate rows=${candidate_rows} pass=${candidate_pass} composed=${candidate_mean} route=${candidate_route}"

if ! python3 - "${candidate_rows}" "${candidate_pass}" "${candidate_mean}" "${candidate_route}" \
    "${control_pass}" "${control_mean}" "${control_route}" <<'PY'
import sys

candidate_rows, candidate_pass = map(int, sys.argv[1:3])
candidate_mean, candidate_route = map(float, sys.argv[3:5])
control_pass = int(sys.argv[5])
control_mean, control_route = map(float, sys.argv[6:8])

# Global preservation gate: all selected missions completed, no pass-count
# regression, and no material mean score/route-completion regression.
ok = (
    candidate_rows == 8
    and candidate_pass >= control_pass
    and candidate_mean >= control_mean - 2.0
    and candidate_route >= control_route - 2.0
)
raise SystemExit(0 if ok else 1)
PY
then
  echo "selected-panel preservation gate failed; full20 was not launched"
  exit 10
fi

for seed in 0 1 2; do
  run_name=${FULL_PREFIX}_seed${seed}_20260821
  run_eval "${run_name}" "${seed}" 20 ""
  read -r rows passes mean route < <(score_summary "${DATA_ROOT}/runs/${run_name}/summary.tsv")
  echo "full20 seed=${seed} rows=${rows} pass=${passes} composed=${mean} route=${route}"
  if (( rows != 20 || passes < 14 )); then
    echo "14/20 reproducibility gate failed at seed=${seed}; remaining seeds were not launched"
    exit 20
  fi
done

echo "v41 reached the 14/20 target on seeds 0, 1, and 2"
