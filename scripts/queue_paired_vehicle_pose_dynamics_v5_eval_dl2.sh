#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-/media/aimlab/HDD00/users/byeongjae/workspace/teach2drive}
REPO=${REPO:-${ROOT}/code/teach2drive_adapter}
DATA=${DATA:-${ROOT}/data}
TRAIN_SESSION=${TRAIN_SESSION:-paired_vehicle_pose_dynamics_v5}
TRAIN_RUN=${TRAIN_RUN:-train_paired_vehicle_pose_dynamics_v5_gpu0_20260820}
AGENT=/data/users/byeongjae/code/teach2drive_adapter/scripts/tfpp_paired_vehicle_dynamics_sensor_rig_agent.py
while tmux has-session -t "${TRAIN_SESSION}" 2>/dev/null; do sleep 20; done

rows_in() { [[ -s "$1" ]] && awk 'NR>1 {n++} END {print n+0}' "$1" || printf '0\n'; }
run_eval() {
  local name=$1 checkpoint=$2 blend=$3 total=$4 missions=$5 root=${DATA}/runs/$1
  if (( $(rows_in "${root}/summary.tsv") >= total )); then return; fi
  mkdir -p "${root}"
  env GPU=0 CARLA_GRAPHICS_ADAPTER=1 PORT=2090 TM_PORT=8090 SEED=0 \
    RUN_NAME="${name}" CHECKPOINT=/dev/null AGENT_PATH="${AGENT}" \
    EGO_VEHICLE_MODEL=vehicle.tesla.model3 \
    TFPP_MODEL_ORDER=model_0030_1.pth,model_0030_0.pth,model_0030_2.pth \
    TFPP_PAIRED_DYNAMICS_CHECKPOINT="${checkpoint}" TFPP_PAIRED_DYNAMICS_BLEND="${blend}" \
    TFPP_PAIRED_DYNAMICS_GRID_SIZE=25 TFPP_PAIRED_DYNAMICS_REGULARIZATION=0.01 \
    TOTAL="${total}" MAX_ATTEMPTS=8 MISSION_INDICES="${missions}" \
    RECORD_VIDEO=0 VIDEO_RECORD_INDICES= DEBUG=0 MISSION_TIMEOUT_SEC=900 \
    bash "${REPO}/scripts/supervise_policy_preserving_adapter_eval_dl2.sh" \
    >> "${root}/supervisor.log" 2>&1
}

for horizon in 4 8 12; do
  checkpoint=/data/dataset/byeongjae/runs/${TRAIN_RUN}/paired_pose_dynamics_h${horizon}.pt
  test -s "${DATA}/runs/${TRAIN_RUN}/paired_pose_dynamics_h${horizon}.pt"
  run_eval "eval_paired_vehicle_pose_v5_h${horizon}_smoke_m3_20260820" "${checkpoint}" 1.0 1 3
done
best_horizon=$(
  for horizon in 4 8 12; do
    summary=${DATA}/runs/eval_paired_vehicle_pose_v5_h${horizon}_smoke_m3_20260820/summary.tsv
    awk -F '\t' -v h="${horizon}" 'NR==2 {print ($3=="PASS" ? 1 : 0), $8+0, h}' "${summary}"
  done | sort -k1,1nr -k2,2nr | head -1 | awk '{print $3}'
)
echo "selected_horizon=${best_horizon}" | tee "${DATA}/runs/${TRAIN_RUN}/selection.log"
checkpoint=/data/dataset/byeongjae/runs/${TRAIN_RUN}/paired_pose_dynamics_h${best_horizon}.pt
for spec in b025:0.25 b05:0.5 b075:0.75 b1:1.0; do
  label=${spec%%:*}; blend=${spec#*:}
  run_eval "eval_paired_vehicle_pose_v5_h${best_horizon}_${label}_pair6_20260820" \
    "${checkpoint}" "${blend}" 6 0,3,4,7,12,17
done

