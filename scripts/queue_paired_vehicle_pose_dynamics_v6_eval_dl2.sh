#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-/media/aimlab/HDD00/users/byeongjae/workspace/teach2drive}
REPO=${REPO:-${ROOT}/code/teach2drive_adapter}
DATA=${DATA:-${ROOT}/data}
TRAIN_SESSION=${TRAIN_SESSION:-paired_vehicle_pose_dynamics_v6_train}
TRAIN_RUN=${TRAIN_RUN:-train_paired_vehicle_pose_dynamics_v6_multi_gpu1_20260820}
AGENT=/data/users/byeongjae/code/teach2drive_adapter/scripts/tfpp_paired_vehicle_dynamics_sensor_rig_agent.py
CHECKPOINT=/data/dataset/byeongjae/runs/${TRAIN_RUN}/paired_pose_dynamics_multi_h4_8_12.pt
STATIC_STEER=/data/dataset/byeongjae/runs/vehicle_response_calibration_v2_20260819/adapter_class_preserving.json

while tmux has-session -t "${TRAIN_SESSION}" 2>/dev/null; do sleep 20; done
test -s "${DATA}/runs/${TRAIN_RUN}/paired_pose_dynamics_multi_h4_8_12.pt"

rows_in() { [[ -s "$1" ]] && awk 'NR>1 {n++} END {print n+0}' "$1" || printf '0\n'; }
run_eval() {
  local name=$1 blend=$2 total=$3 missions=$4 static_steer=${5:-} root=${DATA}/runs/$1
  if (( $(rows_in "${root}/summary.tsv") >= total )); then return; fi
  mkdir -p "${root}"
  env GPU=1 CARLA_GRAPHICS_ADAPTER=0 PORT=2080 TM_PORT=8080 SEED=0 \
    RUN_NAME="${name}" CHECKPOINT=/dev/null AGENT_PATH="${AGENT}" \
    EGO_VEHICLE_MODEL=vehicle.tesla.model3 \
    TFPP_MODEL_ORDER=model_0030_1.pth,model_0030_0.pth,model_0030_2.pth \
    TFPP_PAIRED_DYNAMICS_CHECKPOINT="${CHECKPOINT}" TFPP_PAIRED_DYNAMICS_BLEND="${blend}" \
    TFPP_PAIRED_DYNAMICS_GRID_SIZE=25 TFPP_PAIRED_DYNAMICS_REGULARIZATION=0.01 \
    TFPP_VEHICLE_RESPONSE_ADAPTER="${static_steer}" \
    TOTAL="${total}" MAX_ATTEMPTS=12 MISSION_INDICES="${missions}" \
    RECORD_VIDEO=0 VIDEO_RECORD_INDICES= DEBUG=0 MISSION_TIMEOUT_SEC=900 \
    bash "${REPO}/scripts/supervise_policy_preserving_adapter_eval_dl2.sh" \
    >> "${root}/supervisor.log" 2>&1
}

# Mission 3 is a native pass and exposes the Tesla/Lincoln transient mismatch.
# Compare the purely temporal inverse with the learned static-steer + temporal-
# longitudinal hybrid.  Neither variant uses route IDs or scenario rules.
run_eval eval_paired_vehicle_pose_v6_multi_free_smoke_m3_20260820 1.0 1 3 ""
run_eval eval_paired_vehicle_pose_v6_multi_hybrid_smoke_m3_20260820 1.0 1 3 "${STATIC_STEER}"

best_mode=$(
  for mode in free hybrid; do
    summary=${DATA}/runs/eval_paired_vehicle_pose_v6_multi_${mode}_smoke_m3_20260820/summary.tsv
    awk -F '\t' -v mode="${mode}" 'NR==2 {print ($3=="PASS" ? 1 : 0), $8+0, mode}' "${summary}"
  done | sort -k1,1nr -k2,2nr | head -1 | awk '{print $3}'
)
echo "selected_mode=${best_mode}" | tee "${DATA}/runs/${TRAIN_RUN}/selection.log"
static_steer=""
[[ "${best_mode}" == hybrid ]] && static_steer=${STATIC_STEER}

for spec in b05:0.5 b075:0.75 b1:1.0; do
  label=${spec%%:*}; blend=${spec#*:}
  run_eval "eval_paired_vehicle_pose_v6_multi_${best_mode}_${label}_pair6_20260820" \
    "${blend}" 6 0,3,4,7,12,17 "${static_steer}"
done

