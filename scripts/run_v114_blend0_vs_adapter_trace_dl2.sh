#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-/media/aimlab/HDD00/users/byeongjae/workspace}
T2D=${T2D:-${ROOT}/teach2drive}
REPO=${REPO:-${T2D}/code/teach2drive_adapter}
DATA=${DATA:-${T2D}/data}
TRAIN_RUN=${TRAIN_RUN:-train_real_vehicle_dynamics_v114_native3_gpu0_20260822}
MODEL=/data/dataset/byeongjae/runs/${TRAIN_RUN}/paired_realcompat_crossdomain_h2_4_8.pt
PORT=${PORT:-2090}
TM_PORT=${TM_PORT:-8090}

run_eval() {
  local run_name=$1 blend=$2
  local host_root=${DATA}/runs/${run_name}
  mkdir -p "${host_root}/traces"
  env GPU=0 CARLA_GRAPHICS_ADAPTER=1 PORT="${PORT}" TM_PORT="${TM_PORT}" SEED=0 \
    RUN_NAME="${run_name}" CHECKPOINT=/dev/null \
    AGENT_PATH=/data/users/byeongjae/code/teach2drive_adapter/scripts/tfpp_paired_vehicle_dynamics_sensor_rig_agent.py \
    EGO_VEHICLE_MODEL=vehicle.tesla.model3 \
    TFPP_MODEL_ORDER=model_0030_1.pth,model_0030_0.pth,model_0030_2.pth \
    TFPP_PAIRED_DYNAMICS_CHECKPOINT="${MODEL}" \
    TFPP_PAIRED_DYNAMICS_BLEND="${blend}" TFPP_PAIRED_DYNAMICS_GRID_SIZE=17 \
    TFPP_PAIRED_DYNAMICS_REGULARIZATION=0.05 \
    TFPP_PAIRED_DYNAMICS_MAX_STEER_DELTA=0.04 \
    TFPP_PAIRED_DYNAMICS_MAX_THROTTLE_DELTA=0.08 \
    TFPP_PAIRED_DYNAMICS_RESPONSE_TRACKING_ONLY=1 \
    TFPP_PAIRED_DYNAMICS_TRACKING_HORIZON=4 \
    TFPP_PAIRED_DYNAMICS_CANDIDATE_HOLD_STEPS=4 \
    TFPP_PAIRED_DYNAMICS_TRACE=/data/dataset/byeongjae/runs/${run_name}/traces/paired_dynamics.jsonl \
    TOTAL=2 MAX_ATTEMPTS=10 MISSION_INDICES=3,17 \
    RECORD_VIDEO=0 VIDEO_RECORD_INDICES= DEBUG=0 MISSION_TIMEOUT_SEC=900 \
    bash "${REPO}/scripts/supervise_policy_preserving_adapter_eval_dl2.sh" \
    >> "${host_root}/supervisor.log" 2>&1
}

run_eval eval_v114_blend0_trace_m3_m17_seed0_20260822 0
run_eval eval_v114_blend1_trace_m3_m17_seed0_20260822 1

docker run --rm \
  -e PYTHONPATH=/workspace/teach2drive_adapter \
  -v "${REPO}:/workspace/teach2drive_adapter" \
  -v "${DATA}:/data/dataset/byeongjae" \
  teach2drive-adapter:dl2 bash -lc \
  "python /workspace/teach2drive_adapter/scripts/analyze_v114_paired_traces.py \
     --baseline /data/dataset/byeongjae/runs/eval_v114_blend0_trace_m3_m17_seed0_20260822 \
     --candidate /data/dataset/byeongjae/runs/eval_v114_blend1_trace_m3_m17_seed0_20260822 \
     --output /data/dataset/byeongjae/runs/${TRAIN_RUN}/blend0_vs_blend1_trace_analysis.json" \
  > "${DATA}/runs/${TRAIN_RUN}/blend0_vs_blend1_analysis.log" 2>&1
