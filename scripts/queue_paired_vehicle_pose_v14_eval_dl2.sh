#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-/media/aimlab/HDD00/users/byeongjae/workspace}
T2D=${T2D:-${ROOT}/teach2drive}
REPO=${REPO:-${T2D}/code/teach2drive_adapter}
DATA=${DATA:-${T2D}/data}
TRAIN_RUN=${TRAIN_RUN:-train_paired_vehicle_pose_dynamics_v14_statehistory_gpu1_20260820}
HOST_CHECKPOINT=${DATA}/runs/${TRAIN_RUN}/paired_pose_dynamics_statehistory_multi_h4_8_12.pt
CONTAINER_CHECKPOINT=/data/dataset/byeongjae/runs/${TRAIN_RUN}/paired_pose_dynamics_statehistory_multi_h4_8_12.pt

until [[ -s "${HOST_CHECKPOINT}" ]]; do sleep 15; done
while tmux has-session -t vehicle_response_v2_lateral 2>/dev/null; do sleep 15; done
while timeout 1 bash -c "</dev/tcp/127.0.0.1/2080" 2>/dev/null; do sleep 3; done

run_eval() {
  local run_name=$1 total=$2 indices=$3
  env GPU=1 CARLA_GRAPHICS_ADAPTER=0 PORT=2080 TM_PORT=8080 SEED=0 \
    RUN_NAME="${run_name}" CHECKPOINT=/dev/null \
    AGENT_PATH=/data/users/byeongjae/code/teach2drive_adapter/scripts/tfpp_paired_vehicle_dynamics_sensor_rig_agent.py \
    EGO_VEHICLE_MODEL=vehicle.tesla.model3 \
    TFPP_MODEL_ORDER=model_0030_1.pth,model_0030_0.pth,model_0030_2.pth \
    TFPP_PAIRED_DYNAMICS_CHECKPOINT="${CONTAINER_CHECKPOINT}" \
    TFPP_PAIRED_DYNAMICS_BLEND=1 TFPP_PAIRED_DYNAMICS_GRID_SIZE=25 \
    TFPP_PAIRED_DYNAMICS_REGULARIZATION=0.01 \
    TFPP_PAIRED_DYNAMICS_LONGITUDINAL_TRACKING_ONLY=1 \
    TFPP_VEHICLE_RESPONSE_ADAPTER=/data/dataset/byeongjae/runs/vehicle_response_calibration_v2_20260819/adapter_class_preserving.json \
    TOTAL="${total}" MAX_ATTEMPTS=8 MISSION_INDICES="${indices}" \
    RECORD_VIDEO=0 VIDEO_RECORD_INDICES= DEBUG=0 MISSION_TIMEOUT_SEC=900 \
    bash "${REPO}/scripts/supervise_policy_preserving_adapter_eval_dl2.sh"
}

smoke=eval_paired_vehicle_pose_v14_statehistory_smoke_m3_20260820
run_eval "${smoke}" 1 3
[[ $(awk -F '\t' 'NR==2 {print $3}' "${DATA}/runs/${smoke}/summary.tsv") == PASS ]] || exit 3

critical=eval_paired_vehicle_pose_v14_statehistory_critical3_20260820
run_eval "${critical}" 3 0,12,17
passes=$(awk -F '\t' 'NR>1 && $3=="PASS" {n++} END {print n+0}' "${DATA}/runs/${critical}/summary.tsv")
(( passes >= 2 )) || exit 4

panel=eval_paired_vehicle_pose_v14_statehistory_pair6_20260820
run_eval "${panel}" 6 0,3,4,7,12,17
passes=$(awk -F '\t' 'NR>1 && $3=="PASS" {n++} END {print n+0}' "${DATA}/runs/${panel}/summary.tsv")
(( passes >= 4 )) || exit 5

full=eval_paired_vehicle_pose_v14_statehistory_full20_s0_20260820
run_eval "${full}" 20 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19

