#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-/home/jovyan/dataset/byeongjae}
CODE=${CODE:-/home/jovyan/teach2drive/workspace/teach2drive_adapter_tesla_helper_20260826}
EVAL_RUN=${EVAL_RUN:-${ROOT}/runs/eval_bench2drive_tfv5_tesla_fixed40_sensor_selective_vehicle_220_gist_4gpu_20260907}
FIXED40_SENSOR_RUN=${FIXED40_SENSOR_RUN:-${ROOT}/runs/tesla_fixed25_sensor_selective_vehicle_3h_v1_gist_20260906}
PREVIOUS_SENSOR_RUN=${PREVIOUS_SENSOR_RUN:-${ROOT}/runs/tesla_single_expert_trajectory_vehicle_sensor_only_3h_v1_20260903}
PREVIOUS_SENSOR_CHECKPOINT_RUN=${PREVIOUS_SENSOR_CHECKPOINT_RUN:-${ROOT}/runs/tesla_disentangled_sensor_feature_3h_v1_20260831}
TRAINER=${TRAINER:-${CODE}/scripts/run_route_selective_vehicle_training_gist.sh}
EVALUATOR=${EVALUATOR:-${CODE}/scripts/schedule_single_expert_vehicle_b2d_workers_gist.sh}
PANEL_DIR=${PANEL_DIR:-${ROOT}/runs/eval_bench2drive_tfv5_tesla_shifted_se3_pre_post_220_gist_4gpu_20260831/panel}
REFERENCE_DS=${REFERENCE_DS:-81.78139012272727}
GPU=${GPU:-0}
POLL_SEC=${POLL_SEC:-60}
FORCE_DECISION=${FORCE_DECISION:-}

STATE_DIR=${ROOT}/runs/route_selective_vehicle_conditional_scheduler_20260908
mkdir -p "${STATE_DIR}"
exec 9>"${STATE_DIR}/scheduler.lock"
flock -n 9 || { echo 'conditional Route-selective Vehicle scheduler already active'; exit 0; }
echo $$ > "${STATE_DIR}/scheduler.pid"
trap 'rm -f "${STATE_DIR}/scheduler.pid"' EXIT

status() {
  printf '[%s] %s\n' "$(date --iso-8601=seconds)" "$*" | tee -a "${STATE_DIR}/scheduler.log"
}

score_eval() {
  python3 - "${EVAL_RUN}" <<'PY'
import csv
import statistics
import sys
from pathlib import Path

run = Path(sys.argv[1])
rows = {}
for summary in run.glob("summary_gpu*.tsv"):
    with summary.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            mission = row.get("mission", "")
            if mission:
                rows[mission] = row

if len(rows) != 220:
    raise SystemExit(f"expected 220 unique routes, found {len(rows)}")
print(f"{statistics.fmean(float(row['score_composed']) for row in rows.values()):.12f}")
PY
}

case "${FORCE_DECISION}" in
  "")
    status "WAIT fixed40 evaluation=${EVAL_RUN} threshold_ds=${REFERENCE_DS}"
    while [[ ! -e "${EVAL_RUN}/ALL_EVAL_COMPLETE" ]]; do
      sleep "${POLL_SEC}"
    done
    final_ds=$(score_eval)
    ;;
  previous_81p78_sensor)
    final_ds=aborted_before_220
    ;;
  fixed40)
    final_ds=forced_without_final_220_score
    ;;
  *)
    echo "invalid FORCE_DECISION=${FORCE_DECISION}" >&2
    exit 2
    ;;
esac

if [[ "${FORCE_DECISION}" == fixed40 ]] || { [[ -z "${FORCE_DECISION}" ]] && python3 - "${final_ds}" "${REFERENCE_DS}" <<'PY'
import sys
raise SystemExit(0 if float(sys.argv[1]) > float(sys.argv[2]) else 1)
PY
}
then
  decision=fixed40
  sensor_run=${FIXED40_SENSOR_RUN}
  sensor_checkpoint_run=${FIXED40_SENSOR_RUN}
  train_run_name=tesla_fixed40_route_selective_vehicle_3h_v1_gist_20260908
  eval_run_name=eval_bench2drive_tfv5_tesla_fixed40_sensor_route_selective_vehicle_220_gist_4gpu_20260908
  reason="${FORCE_DECISION:+forced_}fixed40_ds_exceeds_reference"
else
  decision=previous_81p78_sensor
  sensor_run=${PREVIOUS_SENSOR_RUN}
  sensor_checkpoint_run=${PREVIOUS_SENSOR_CHECKPOINT_RUN}
  train_run_name=tesla_previous_sensor_route_selective_vehicle_3h_v1_gist_20260908
  eval_run_name=eval_bench2drive_tfv5_tesla_previous_sensor_route_selective_vehicle_220_gist_4gpu_20260908
  if [[ "${FORCE_DECISION}" == previous_81p78_sensor ]]; then
    reason="evaluation_aborted_use_previous_81p78_sensor"
  else
    reason="fixed40_ds_does_not_exceed_reference"
  fi
fi

for model in model_0030_1 model_0030_0 model_0030_2; do
  [[ -e "${sensor_run}/cache/${model}/CACHE_COMPLETE" ]] || {
    status "ERROR missing selected sensor cache ${sensor_run}/cache/${model}/CACHE_COMPLETE"
    exit 2
  }
done
for model in model_0030_1 model_0030_0 model_0030_2; do
  [[ -s "${sensor_checkpoint_run}/train/sensor_only/${model}/best_model.pt" ]] || {
    status "ERROR missing selected composed sensor checkpoint ${sensor_checkpoint_run}/train/sensor_only/${model}/best_model.pt"
    exit 2
  }
done

{
  printf 'decided_at=%s\n' "$(date --iso-8601=seconds)"
  printf 'evaluation=%s\n' "${EVAL_RUN}"
  printf 'evaluation_ds=%s\n' "${final_ds}"
  printf 'reference_ds=%s\n' "${REFERENCE_DS}"
  printf 'comparison=strictly_greater\n'
  printf 'decision=%s\n' "${decision}"
  printf 'reason=%s\n' "${reason}"
  printf 'selected_sensor_run=%s\n' "${sensor_run}"
  printf 'selected_sensor_checkpoint_run=%s\n' "${sensor_checkpoint_run}"
  printf 'selected_vehicle_checkpoint=retrain_new_route_selective\n'
  printf 'post_adapter=disabled\n'
  printf 'gpu=%s\n' "${GPU}"
  printf 'train_run_name=%s\n' "${train_run_name}"
  printf 'eval_run_name=%s\n' "${eval_run_name}"
} > "${STATE_DIR}/DECISION.txt"

status "DECIDE ds=${final_ds} decision=${decision} sensor_run=${sensor_run}"
status "LAUNCH new Route-selective Vehicle Adapter gpu=${GPU} run=${train_run_name} post=off"

SENSOR_RUN="${sensor_run}" RUN_NAME="${train_run_name}" GPU="${GPU}" \
  "${TRAINER}" >> "${STATE_DIR}/training.log" 2>&1

status "COMPLETE Route-selective Vehicle Adapter run=${ROOT}/runs/${train_run_name}"

vehicle_run=${ROOT}/runs/${train_run_name}
vehicle_checkpoint=${vehicle_run}/train/route_selective_vehicle/best_model.pt
eval_run=${ROOT}/runs/${eval_run_name}
[[ -s "${vehicle_checkpoint}" ]] || {
  status "ERROR missing trained Vehicle checkpoint ${vehicle_checkpoint}"
  exit 3
}
[[ -e "${vehicle_run}/train/route_selective_vehicle/TRAIN_COMPLETE" ]] || {
  status "ERROR missing Vehicle TRAIN_COMPLETE marker"
  exit 3
}

python3 - "${vehicle_run}/train/route_selective_vehicle/metadata.json" <<'PY'
import json
import sys

metadata = json.load(open(sys.argv[1], encoding="utf-8"))
assert metadata.get("mode") == "tfv5_single_post_ensemble_expert_trajectory_vehicle_adapter"
assert metadata.get("upstream") == "sensor_only"
assert metadata.get("single_after_ensemble") is True
assert metadata.get("args", {}).get("teacher_mode") == "route_selective"
PY

mkdir -p "${eval_run}"
{
  printf 'created_at=%s\n' "$(date --iso-8601=seconds)"
  printf 'condition=selected Sensor Adapter + Route-selective Vehicle Adapter\n'
  printf 'decision=%s\n' "${decision}"
  printf 'selection_evaluation_ds=%s\n' "${final_ds}"
  printf 'sensor_checkpoint_run=%s\n' "${sensor_checkpoint_run}"
  printf 'vehicle_checkpoint=%s\n' "${vehicle_checkpoint}"
  printf 'vehicle_adapter=single_after_3member_ensemble\n'
  printf 'post_adapter=disabled\n'
  printf 'ego_vehicle=vehicle.tesla.model3\n'
  printf 'sensor_rig=shifted_camera_shifted_lidar\n'
  printf 'gpus=0,1,2,3\n'
  printf 'routes=220\n'
} > "${eval_run}/PROTOCOL.txt"

status "LAUNCH Bench2Drive220 GPUs=0,1,2,3 eval=${eval_run}"
export SINGLE_VEHICLE_CHECKPOINT="${vehicle_checkpoint}"
TRAIN_RUN="${sensor_checkpoint_run}" \
SINGLE_VEHICLE_RUN="${vehicle_run}" \
RUN_DIR="${eval_run}" PANEL_DIR="${PANEL_DIR}" \
GPU_ORDER_TEXT="0 1 2 3" EVAL_VARIANT=disentangled \
EVAL_STAGE=single_vehicle EXPECTED_TASKS=220 \
"${EVALUATOR}" >> "${STATE_DIR}/evaluation.log" 2>&1

status "COMPLETE Bench2Drive220 eval=${eval_run}"
touch "${STATE_DIR}/ALL_COMPLETE"
