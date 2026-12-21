#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-/media/aimlab/HDD00/users/byeongjae/workspace}
T2D=${T2D:-${ROOT}/teach2drive}
REPO=${REPO:-${T2D}/code/teach2drive_adapter}
DATA=${DATA:-${T2D}/data}
TRAIN_RUN=train_real_vehicle_dynamics_v114_native3_gpu0_20260822
MODEL=/data/dataset/byeongjae/runs/${TRAIN_RUN}/paired_realcompat_crossdomain_h2_4_8.pt
AGENT=/data/users/byeongjae/code/teach2drive_adapter/scripts/tfpp_v114_causal_ablation_sensor_rig_agent.py

run_one() {
  local mode=$1 seed=$2 gpu=$3 graphics=$4 port=$5 tm_port=$6
  local name=eval_v114_ablation_${mode}_m17_seed${seed}_20260822
  local host_root=${DATA}/runs/${name}
  mkdir -p "${host_root}/traces"
  env GPU="${gpu}" CARLA_GRAPHICS_ADAPTER="${graphics}" PORT="${port}" TM_PORT="${tm_port}" SEED="${seed}" \
    RUN_NAME="${name}" CHECKPOINT=/dev/null AGENT_PATH="${AGENT}" \
    EGO_VEHICLE_MODEL=vehicle.tesla.model3 \
    TFPP_MODEL_ORDER=model_0030_1.pth,model_0030_0.pth,model_0030_2.pth \
    TFPP_PAIRED_DYNAMICS_CHECKPOINT="${MODEL}" \
    TFPP_PAIRED_DYNAMICS_BLEND=1 TFPP_PAIRED_DYNAMICS_GRID_SIZE=17 \
    TFPP_PAIRED_DYNAMICS_REGULARIZATION=0.05 \
    TFPP_PAIRED_DYNAMICS_MAX_STEER_DELTA=0.04 \
    TFPP_PAIRED_DYNAMICS_MAX_THROTTLE_DELTA=0.08 \
    TFPP_PAIRED_DYNAMICS_RESPONSE_TRACKING_ONLY=1 \
    TFPP_PAIRED_DYNAMICS_TRACKING_HORIZON=4 \
    TFPP_PAIRED_DYNAMICS_CANDIDATE_HOLD_STEPS=4 \
    TFPP_V114_ABLATION_MODE="${mode}" TFPP_V114_HISTORY_WARMUP_TICKS=12 \
    TFPP_PAIRED_DYNAMICS_TRACE=/data/dataset/byeongjae/runs/${name}/traces/paired_dynamics.jsonl \
    TOTAL=1 MAX_ATTEMPTS=10 MISSION_INDICES=17 RECORD_VIDEO=0 VIDEO_RECORD_INDICES= \
    DEBUG=0 MISSION_TIMEOUT_SEC=900 \
    bash "${REPO}/scripts/supervise_policy_preserving_adapter_eval_dl2.sh" \
    >> "${host_root}/supervisor.log" 2>&1
}

worker0() {
  for mode in none both; do
    for seed in 0 1 2; do run_one "${mode}" "${seed}" 0 1 2090 8090; done
  done
}

worker1() {
  for mode in steer_only throttle_only; do
    for seed in 0 1 2; do run_one "${mode}" "${seed}" 1 0 2080 8080; done
  done
}

worker0 > "${DATA}/runs/${TRAIN_RUN}/ablation_gpu0.log" 2>&1 &
PID0=$!
worker1 > "${DATA}/runs/${TRAIN_RUN}/ablation_gpu1.log" 2>&1 &
PID1=$!
wait "${PID0}"
wait "${PID1}"

PYTHONPATH="${REPO}" python3 "${REPO}/scripts/summarize_v114_causal_ablation.py" \
  --runs-root "${DATA}/runs" \
  --output "${DATA}/runs/${TRAIN_RUN}/causal_ablation_summary.json" \
  > "${DATA}/runs/${TRAIN_RUN}/causal_ablation_summary.log" 2>&1
