#!/usr/bin/env bash
set -u -o pipefail

HOST_T2D_ROOT=/media/aimlab/HDD00/users/byeongjae/workspace/teach2drive
ADAPTER_ROOT=${HOST_T2D_ROOT}/code/teach2drive_adapter
DATA_RUNS=${HOST_T2D_ROOT}/data/runs
RESULT_HOME=/home/aimlab/tfpp_calibration_20mission_eval_20260823
SUPERVISOR_LOG=${RESULT_HOME}/supervisor.log

mkdir -p "${RESULT_HOME}"
printf 'started_at=%s\npid=%s\nhost=%s\n' "$(date --iso-8601=seconds)" "$$" "$(hostname)" > "${RESULT_HOME}/STATUS"

run_condition() {
  local condition=$1
  local gpu=$2
  local graphics=$3
  local port=$4
  local tm_port=$5
  local run_name=tfpp_calib20_${condition}
  echo "[$(date --iso-8601=seconds)] starting ${condition} gpu=${gpu} port=${port}"
  CONDITION="${condition}" GPU="${gpu}" CARLA_GRAPHICS_ADAPTER="${graphics}" \
    PORT="${port}" TM_PORT="${tm_port}" RUN_NAME="${run_name}" \
    bash "${ADAPTER_ROOT}/scripts/run_tfpp_calibration_ablation_condition_dl2.sh" \
    2>&1 | tee "${DATA_RUNS}/${run_name}_launcher.log"
  local status=${PIPESTATUS[0]}
  printf '%s\n' "${status}" > "${DATA_RUNS}/${run_name}/LAUNCHER_EXIT_CODE"
  echo "[$(date --iso-8601=seconds)] finished ${condition} status=${status}"
  return "${status}"
}

lane0() {
  run_condition a_base 0 1 2170 8170 || true
  run_condition b_base 0 1 2170 8170 || true
}

lane1() {
  run_condition a_conditioned 1 0 2190 8190 || true
  run_condition b_conditioned 1 0 2190 8190 || true
}

lane0 &
LANE0_PID=$!
lane1 &
LANE1_PID=$!
wait "${LANE0_PID}"
LANE0_STATUS=$?
wait "${LANE1_PID}"
LANE1_STATUS=$?

python3 "${ADAPTER_ROOT}/scripts/summarize_tfpp_calibration_ablation.py" \
  --runs-root "${DATA_RUNS}" \
  --output-dir "${RESULT_HOME}" \
  > "${RESULT_HOME}/summary_stdout.json" 2>&1
SUMMARY_STATUS=$?

{
  printf 'finished_at=%s\n' "$(date --iso-8601=seconds)"
  printf 'lane0_status=%s\nlane1_status=%s\nsummary_status=%s\n' \
    "${LANE0_STATUS}" "${LANE1_STATUS}" "${SUMMARY_STATUS}"
} >> "${RESULT_HOME}/STATUS"
conditions_complete=1
for condition in a_base a_conditioned b_base b_conditioned; do
  run_dir=${DATA_RUNS}/tfpp_calib20_${condition}
  rows=$(awk 'NR > 1 {count += 1} END {print count + 0}' "${run_dir}/summary.tsv" 2>/dev/null || true)
  if [[ ! -f "${run_dir}/CONDITION_COMPLETE" || "${rows}" -ne 20 ]]; then
    conditions_complete=0
  fi
done
printf 'conditions_complete=%s\n' "${conditions_complete}" >> "${RESULT_HOME}/STATUS"
if [[ "${conditions_complete}" -eq 1 && "${SUMMARY_STATUS}" -eq 0 ]]; then
  touch "${RESULT_HOME}/ALL_COMPLETE"
fi
echo "[$(date --iso-8601=seconds)] all lanes finished; results=${RESULT_HOME}"
