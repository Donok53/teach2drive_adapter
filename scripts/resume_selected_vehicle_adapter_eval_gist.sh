#!/usr/bin/env bash
set -euo pipefail

HOME_ROOT=/home/jovyan
DATA_ROOT=${HOME_ROOT}/dataset/byeongjae
ADAPTER_ROOT=${HOME_ROOT}/teach2drive/workspace/teach2drive_adapter_tesla_helper_20260826
RUN_ROOT=${DATA_ROOT}/runs/vehicle_adapter_after_b2d_tesla_20260827
LOG=${RUN_ROOT}/selected_eval_resume.log

exec > >(tee -a "${LOG}") 2>&1
for required in \
  "${RUN_ROOT}/train_tesla_only/tesla_only_control_adapter.pt" \
  "${RUN_ROOT}/train_lincoln_tesla/lincoln_tesla_dynamics.pt" \
  "${RUN_ROOT}/selection/selection.json"; do
  [[ -s "${required}" ]] || { echo "missing required artifact: ${required}" >&2; exit 2; }
done

echo "[$(date --iso-8601=seconds)] resuming four selected-route evaluations with isolated CARLA ports"
pids=()
"${ADAPTER_ROOT}/scripts/run_selected_vehicle_adapter_b2d_gist.sh" tesla_only 0 0 32000 52000 & pids+=("$!")
sleep 3
"${ADAPTER_ROOT}/scripts/run_selected_vehicle_adapter_b2d_gist.sh" tesla_only 1 1 32150 52150 & pids+=("$!")
sleep 3
"${ADAPTER_ROOT}/scripts/run_selected_vehicle_adapter_b2d_gist.sh" lincoln_tesla 0 2 32300 52300 & pids+=("$!")
sleep 3
"${ADAPTER_ROOT}/scripts/run_selected_vehicle_adapter_b2d_gist.sh" lincoln_tesla 1 3 32450 52450 & pids+=("$!")

failed=0
for pid in "${pids[@]}"; do
  wait "${pid}" || failed=1
done
(( failed == 0 )) || { echo "one or more selected-route evaluations failed" >&2; exit 3; }

source "${HOME_ROOT}_venv/.venv/torch2.3.0-py3.10-cuda11.8/bin/activate"
python "${ADAPTER_ROOT}/scripts/summarize_selected_vehicle_adapter_eval.py" \
  --run-root "${RUN_ROOT}" | tee "${RUN_ROOT}/comparison_summary.log"
date --iso-8601=seconds > "${RUN_ROOT}/ALL_COMPLETE"
echo "[$(date --iso-8601=seconds)] selected-route vehicle-adapter comparison complete"
