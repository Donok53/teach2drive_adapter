#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-/media/aimlab/HDD00/users/byeongjae/workspace/teach2drive}
ADAPTER_ROOT=${ADAPTER_ROOT:-${ROOT}/code/teach2drive_adapter}
DATA_ROOT=${DATA_ROOT:-${ROOT}/data}
WAIT_SESSION=${WAIT_SESSION:-v49_support_scheduler}
TRAIN_SESSION=${TRAIN_SESSION:-v51_crossdomain_h1_cpu_train}
GPU=${GPU:-1}
PORT=${PORT:-2080}
TM_PORT=${TM_PORT:-8080}
RESPONSE_TRACKING_ONLY=${RESPONSE_TRACKING_ONLY:-0}
LONGITUDINAL_TRACKING_ONLY=${LONGITUDINAL_TRACKING_ONLY:-0}
TRACKING_HORIZON=${TRACKING_HORIZON:-}
CANDIDATE_HOLD_STEPS=${CANDIDATE_HOLD_STEPS:-}
CANDIDATE_BLEND=${CANDIDATE_BLEND:-0.25}

CONTROL_RUN=eval_virtual_source_dynamics_v50_control_v28_selected8_seed0_20260821
SELECTED_RUN=eval_crossdomain_dynamics_v51_blend025_selected8_seed0_20260821
FULL_PREFIX=eval_crossdomain_dynamics_v51_blend025_full20
CHECKPOINT_PATH=/data/dataset/byeongjae/runs/train_paired_vehicle_pose_dynamics_v51_crossdomain_h1_cpu_20260821/paired_pose_dynamics_crossdomain_h1.pt
STATIC_ADAPTER_PATH=/data/dataset/byeongjae/runs/vehicle_response_calibration_v24_natural_auto_dense_20260820/adapter_v28_baseblend0p5.json
MISSION_PANEL=3,13,16,17,7,10,0,5

while tmux has-session -t "${WAIT_SESSION}" 2>/dev/null; do sleep 15; done
while tmux has-session -t "${TRAIN_SESSION}" 2>/dev/null; do sleep 15; done
while timeout 1 bash -c "</dev/tcp/127.0.0.1/${PORT}" 2>/dev/null; do sleep 3; done

run_eval() {
  local run_name=$1
  local blend=$2
  local anchor=$3
  local seed=$4
  local total=$5
  local mission_indices=$6

  cd "${ADAPTER_ROOT}"
  env \
    GPU="${GPU}" CARLA_GRAPHICS_ADAPTER=0 PORT="${PORT}" TM_PORT="${TM_PORT}" \
    SEED="${seed}" RUN_NAME="${run_name}" TOTAL="${total}" \
    MISSION_INDICES="${mission_indices}" MAX_ATTEMPTS=12 CHECKPOINT=/dev/null \
    AGENT_PATH=/data/users/byeongjae/code/teach2drive_adapter/scripts/tfpp_paired_vehicle_dynamics_sensor_rig_agent.py \
    EGO_VEHICLE_MODEL=vehicle.tesla.model3 \
    TFPP_MODEL_ORDER=model_0030_1.pth,model_0030_0.pth,model_0030_2.pth \
    TFPP_PAIRED_DYNAMICS_CHECKPOINT="${CHECKPOINT_PATH}" \
    TFPP_PAIRED_DYNAMICS_BLEND="${blend}" \
    TFPP_PAIRED_DYNAMICS_GRID_SIZE=9 \
    TFPP_PAIRED_DYNAMICS_REGULARIZATION=0.1 \
    TFPP_PAIRED_DYNAMICS_ALLOW_BRAKE_INVERSE=0 \
    TFPP_PAIRED_DYNAMICS_STATIC_LONGITUDINAL_PRIOR=1 \
    TFPP_PAIRED_DYNAMICS_LONGITUDINAL_TRACKING_ONLY="${LONGITUDINAL_TRACKING_ONLY}" \
    TFPP_PAIRED_DYNAMICS_RESPONSE_TRACKING_ONLY="${RESPONSE_TRACKING_ONLY}" \
    TFPP_PAIRED_DYNAMICS_TRACKING_HORIZON="${TRACKING_HORIZON}" \
    TFPP_PAIRED_DYNAMICS_CANDIDATE_HOLD_STEPS="${CANDIDATE_HOLD_STEPS}" \
    TFPP_PAIRED_DYNAMICS_VIRTUAL_SOURCE=0 \
    TFPP_PAIRED_DYNAMICS_HINT_AS_CENTER=1 \
    TFPP_PAIRED_DYNAMICS_MAX_STEER_DELTA=0.03 \
    TFPP_PAIRED_DYNAMICS_MAX_THROTTLE_DELTA=0.08 \
    TFPP_PAIRED_DYNAMICS_VIRTUAL_SOURCE_ANCHOR="${anchor}" \
    TFPP_PAIRED_DYNAMICS_FIXED_DELTA_SECONDS=0.05 \
    TFPP_PAIRED_DYNAMICS_TRACE="/data/dataset/byeongjae/runs/${run_name}/traces/crossdomain.jsonl" \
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

control_summary=${DATA_ROOT}/runs/${CONTROL_RUN}/summary.tsv
control_rows=0
if [[ -f "${control_summary}" ]]; then
  read -r control_rows _ < <(score_summary "${control_summary}")
fi
if (( control_rows != 8 )); then
  run_eval "${CONTROL_RUN}" 0.0 0.02 0 8 "${MISSION_PANEL}"
fi
run_eval "${SELECTED_RUN}" "${CANDIDATE_BLEND}" 0.02 0 8 "${MISSION_PANEL}"

manifest=${DATA_ROOT}/runs/${SELECTED_RUN}/run_manifest.txt
for invariant in \
  paired_dynamics_blend=${CANDIDATE_BLEND} \
  paired_dynamics_virtual_source=0 \
  paired_dynamics_hint_as_center=1 \
  paired_dynamics_response_tracking_only=${RESPONSE_TRACKING_ONLY} \
  paired_dynamics_longitudinal_tracking_only=${LONGITUDINAL_TRACKING_ONLY} \
  paired_dynamics_tracking_horizon=${TRACKING_HORIZON} \
  paired_dynamics_candidate_hold_steps=${CANDIDATE_HOLD_STEPS} \
  paired_dynamics_max_steer_delta=0.03 \
  paired_dynamics_max_throttle_delta=0.08; do
  grep -qx "${invariant}" "${manifest}" || { echo "missing invariant: ${invariant}"; exit 9; }
done

read -r control_rows control_pass control_mean control_route < <(score_summary "${DATA_ROOT}/runs/${CONTROL_RUN}/summary.tsv")
read -r candidate_rows candidate_pass candidate_mean candidate_route < <(score_summary "${DATA_ROOT}/runs/${SELECTED_RUN}/summary.tsv")
echo "control rows=${control_rows} pass=${control_pass} composed=${control_mean} route=${control_route}"
echo "candidate rows=${candidate_rows} pass=${candidate_pass} composed=${candidate_mean} route=${candidate_route}"

if ! python3 - "${candidate_rows}" "${candidate_pass}" "${candidate_mean}" "${candidate_route}" "${control_pass}" "${control_mean}" "${control_route}" <<'PY'
import sys
rows, passed = map(int, sys.argv[1:3])
mean, route = map(float, sys.argv[3:5])
control_pass = int(sys.argv[5])
control_mean, control_route = map(float, sys.argv[6:8])
ok = rows == 8 and passed >= max(6, control_pass) and mean >= control_mean - 2.0 and route >= control_route - 2.0
raise SystemExit(0 if ok else 1)
PY
then
  echo "v51 selected-panel preservation/reference gate failed; full20 was not launched"
  exit 10
fi

for seed in 0 1 2; do
  run_name=${FULL_PREFIX}_seed${seed}_20260821
  run_eval "${run_name}" "${CANDIDATE_BLEND}" 0.02 "${seed}" 20 ""
  read -r rows passes mean route < <(score_summary "${DATA_ROOT}/runs/${run_name}/summary.tsv")
  echo "full20 seed=${seed} rows=${rows} pass=${passes} composed=${mean} route=${route}"
  if (( rows != 20 || passes < 14 )); then
    echo "14/20 reproducibility gate failed at seed=${seed}; remaining seeds were not launched"
    exit 20
  fi
done

echo "v51 reached the 14/20 target on seeds 0, 1, and 2"
