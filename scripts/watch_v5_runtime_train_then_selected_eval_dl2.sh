#!/usr/bin/env bash
set -euo pipefail

# Host-side controller for the v5 runtime-speed sweep.  Training may use both
# GPUs concurrently, but closed-loop evaluations are deliberately serialized:
# one TF++ evaluation uses a GPU for the policy and the other for CARLA.

ROOT=${ROOT:-/media/aimlab/HDD00/users/byeongjae/workspace/teach2drive}
REPO=${REPO:-${ROOT}/code/teach2drive_adapter}
DATA=${DATA:-${ROOT}/data}
STAMP=${STAMP:-20260818}
LOG_ROOT=${DATA}/runs/v5_runtime_eval_controller_${STAMP}
LOG=${LOG_ROOT}/controller.log

T10_SESSION=${T10_SESSION:-stage1a_v5_t10_gpu0}
T20_SESSION=${T20_SESSION:-stage1a_v5_t20_gpu1}
T10_TRAIN=${T10_TRAIN:-train_stage1a_speed_runtime_v5_t10_gpu0_${STAMP}}
T20_TRAIN=${T20_TRAIN:-train_stage1a_speed_runtime_v5_t20_gpu1_${STAMP}}
T10_CP=/data/dataset/byeongjae/runs/${T10_TRAIN}/train/best_model.pt
T20_CP=/data/dataset/byeongjae/runs/${T20_TRAIN}/train/best_model.pt
HOST_T10_CP=${DATA}/runs/${T10_TRAIN}/train/best_model.pt
HOST_T20_CP=${DATA}/runs/${T20_TRAIN}/train/best_model.pt

PEFT_AGENT=/data/users/byeongjae/code/teach2drive_adapter/scripts/tfpp_feature_then_fusion_peft_adapter_sensor_rig_agent.py
COMBINED_AGENT=/data/users/byeongjae/code/teach2drive_adapter/scripts/tfpp_speed_and_vehicle_dynamics_sensor_rig_agent.py
DYNAMICS_CP=${DYNAMICS_CP:-/data/dataset/byeongjae/runs/train_exact_vehicle_dynamics_tesla_v1_gpu0/train/best_model.pt}
MODEL_ORDER=${MODEL_ORDER:-model_0030_1.pth,model_0030_0.pth,model_0030_2.pth}
SELECTED_INDICES=${SELECTED_INDICES:-0,1,2,9,12,14,16,17}
OUTPUT_RESIDUAL_HARD_GATE_THRESHOLD=${OUTPUT_RESIDUAL_HARD_GATE_THRESHOLD:-}

mkdir -p "${LOG_ROOT}"
touch "${LOG}"

log() {
  printf '[%s] %s\n' "$(date --iso-8601=seconds)" "$*" | tee -a "${LOG}"
}

wait_for_training() {
  local session=$1
  local checkpoint=$2
  local run=$3
  while tmux has-session -t "${session}" 2>/dev/null; do
    local epoch='waiting'
    local train_log=${DATA}/runs/${run}/train.log
    [[ -f "${train_log}" ]] || train_log=${DATA}/runs/${run}/launcher.log
    if [[ -f "${train_log}" ]]; then
      epoch=$(grep -E '^epoch=' "${train_log}" | tail -n 1 || true)
      [[ -n "${epoch}" ]] || epoch='loading/epoch1'
    fi
    log "training ${run}: ${epoch}"
    sleep 60
  done
  if [[ ! -s "${checkpoint}" ]]; then
    log "ERROR training ${run} ended without ${checkpoint}"
    return 3
  fi
  log "training ${run}: checkpoint ready"
}

wait_for_port() {
  local port=$1
  for _ in $(seq 1 60); do
    if ! timeout 1 bash -c "</dev/tcp/127.0.0.1/${port}" 2>/dev/null; then
      return 0
    fi
    sleep 2
  done
  log "ERROR port ${port} remained occupied"
  return 4
}

run_eval() {
  local run=$1
  local checkpoint=$2
  local agent=$3
  local total=$4
  local indices=$5
  local dynamics_checkpoint=${6:-}
  local dynamics_blend=${7:-0.5}

  wait_for_port 2080
  log "evaluation ${run}: start agent=$(basename "${agent}") indices=${indices:-all}"
  set +e
  env GPU=0 PORT=2080 TM_PORT=8080 SEED=0 \
    RUN_NAME="${run}" CHECKPOINT="${checkpoint}" AGENT_PATH="${agent}" \
    EGO_VEHICLE_MODEL=vehicle.tesla.model3 TFPP_MODEL_ORDER="${MODEL_ORDER}" \
    TFPP_VEHICLE_DYNAMICS_CHECKPOINT="${dynamics_checkpoint}" \
    TFPP_DYNAMICS_BLEND="${dynamics_blend}" \
    TOTAL="${total}" MAX_ATTEMPTS=12 MISSION_INDICES="${indices}" \
    RECORD_VIDEO=0 VIDEO_RECORD_INDICES= DEBUG=0 MISSION_TIMEOUT_SEC=900 \
    OUTPUT_RESIDUAL_BLEND=1.0 \
    OUTPUT_RESIDUAL_HARD_GATE_THRESHOLD="${OUTPUT_RESIDUAL_HARD_GATE_THRESHOLD}" \
    OUTPUT_TRACE=1 \
    bash "${REPO}/scripts/supervise_policy_preserving_adapter_eval_dl2.sh" \
    >> "${LOG_ROOT}/${run}.log" 2>&1
  local status=$?
  set -e
  local rows=0
  local passes=0
  local summary=${DATA}/runs/${run}/summary.tsv
  if [[ -f "${summary}" ]]; then
    rows=$(awk 'NR>1 {n++} END {print n+0}' "${summary}")
    passes=$(awk -F '\t' 'NR>1 && $3=="PASS" {n++} END {print n+0}' "${summary}")
  fi
  log "evaluation ${run}: exit=${status} pass=${passes}/${rows}"
  [[ "${rows}" -ge "${total}" ]]
}

pass_count() {
  local run=$1
  awk -F '\t' 'NR>1 && $3=="PASS" {n++} END {print n+0}' "${DATA}/runs/${run}/summary.tsv"
}

wait_for_training "${T10_SESSION}" "${HOST_T10_CP}" "${T10_TRAIN}" &
wait_t10=$!
wait_for_training "${T20_SESSION}" "${HOST_T20_CP}" "${T20_TRAIN}" &
wait_t20=$!
wait "${wait_t10}"
wait "${wait_t20}"

T10_EVAL=eval_v5_t10_selected8_${STAMP}
T20_EVAL=eval_v5_t20_selected8_${STAMP}
run_eval "${T10_EVAL}" "${T10_CP}" "${PEFT_AGENT}" 8 "${SELECTED_INDICES}"
run_eval "${T20_EVAL}" "${T20_CP}" "${PEFT_AGENT}" 8 "${SELECTED_INDICES}"

t10_pass=$(pass_count "${T10_EVAL}")
t20_pass=$(pass_count "${T20_EVAL}")
if (( t20_pass > t10_pass )); then
  best_tag=t20
  best_cp=${T20_CP}
  best_speed_pass=${t20_pass}
else
  best_tag=t10
  best_cp=${T10_CP}
  best_speed_pass=${t10_pass}
fi
log "selected speed winner=${best_tag} t10=${t10_pass}/8 t20=${t20_pass}/8"

COMBINED_EVAL=eval_v5_${best_tag}_dynamics050_selected8_${STAMP}
run_eval "${COMBINED_EVAL}" "${best_cp}" "${COMBINED_AGENT}" 8 "${SELECTED_INDICES}" "${DYNAMICS_CP}" 0.5
combined_pass=$(pass_count "${COMBINED_EVAL}")

if (( combined_pass > best_speed_pass )); then
  final_agent=${COMBINED_AGENT}
  final_dynamics=${DYNAMICS_CP}
  final_tag=${best_tag}_dynamics050
else
  final_agent=${PEFT_AGENT}
  final_dynamics=
  final_tag=${best_tag}
fi
log "full20 candidate=${final_tag} combined=${combined_pass}/8"

FULL_EVAL=eval_v5_${final_tag}_full20_${STAMP}
run_eval "${FULL_EVAL}" "${best_cp}" "${final_agent}" 20 '' "${final_dynamics}" 0.5
full_pass=$(pass_count "${FULL_EVAL}")
log "FINAL ${FULL_EVAL}: ${full_pass}/20"

if (( full_pass >= 14 )); then
  touch "${LOG_ROOT}/GOAL_ACHIEVED_${full_pass}_of_20"
  exit 0
fi
touch "${LOG_ROOT}/NEEDS_NEXT_ITERATION_${full_pass}_of_20"
exit 14
