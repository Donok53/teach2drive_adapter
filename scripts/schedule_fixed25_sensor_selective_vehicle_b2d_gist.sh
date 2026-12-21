#!/usr/bin/env bash
set -euo pipefail

ROOT=/home/jovyan/dataset/byeongjae
CODE=/home/jovyan/teach2drive/workspace/teach2drive_adapter_tesla_helper_20260826
TRAIN_RUN=${ROOT}/runs/tesla_fixed25_sensor_selective_vehicle_3h_v1_gist_20260906
EVAL_RUN=${ROOT}/runs/eval_bench2drive_tfv5_tesla_fixed40_sensor_selective_vehicle_220_gist_4gpu_20260907
PANEL_DIR=${ROOT}/runs/eval_bench2drive_tfv5_tesla_shifted_se3_pre_post_220_gist_4gpu_20260831/panel
LAUNCHER=${CODE}/scripts/schedule_single_expert_vehicle_b2d_workers_gist.sh
PY=/home/jovyan_venv/.venv/torch2.3.0-py3.10-cuda11.8/bin/python

mkdir -p "${EVAL_RUN}"
echo $$ > "${EVAL_RUN}/WAIT_SCHEDULER.pid"
trap 'rm -f "${EVAL_RUN}/WAIT_SCHEDULER.pid"' EXIT
exec >> "${EVAL_RUN}/wait_scheduler.log" 2>&1

status() { printf '[%s] %s\n' "$(date --iso-8601=seconds)" "$*"; }

status "waiting for fixed40 sensor + selective vehicle training"
while [[ ! -e "${TRAIN_RUN}/ALL_TRAIN_COMPLETE" ]]; do
  if [[ -s "${TRAIN_RUN}/SUPERVISOR.pid" ]]; then
    supervisor_pid=$(<"${TRAIN_RUN}/SUPERVISOR.pid")
    if [[ ! "${supervisor_pid}" =~ ^[0-9]+$ ]] || ! kill -0 "${supervisor_pid}" 2>/dev/null; then
      status "training supervisor is not alive"
      exit 10
    fi
  fi
  sleep 30
done

"${PY}" - "${TRAIN_RUN}" <<'PY'
import json, os, sys
run=sys.argv[1]
for stage in ("camera", "lidar"):
    for model in ("model_0030_1", "model_0030_0", "model_0030_2"):
        path=os.path.join(run,"train",stage,model,"history.json")
        epochs=len(json.load(open(path)))
        assert epochs == 40, (path, epochs)
path=os.path.join(run,"train","selective_vehicle","history.json")
assert len(json.load(open(path))) == 80, path
for path in [
    os.path.join(run,"train","sensor_only",m,"best_model.pt")
    for m in ("model_0030_1","model_0030_0","model_0030_2")
] + [os.path.join(run,"train","selective_vehicle","best_model.pt")]:
    assert os.path.getsize(path) > 0, path
print("training artifacts validated")
PY

status "launching Bench2Drive220 on GIST GPUs 0,1,2,3"
export SINGLE_VEHICLE_CHECKPOINT="${TRAIN_RUN}/train/selective_vehicle/best_model.pt"
exec env \
  TRAIN_RUN="${TRAIN_RUN}" \
  SINGLE_VEHICLE_RUN="${TRAIN_RUN}" \
  RUN_DIR="${EVAL_RUN}" \
  PANEL_DIR="${PANEL_DIR}" \
  GPU_ORDER_TEXT="0 1 2 3" \
  EVAL_VARIANT=disentangled \
  EVAL_STAGE=single_vehicle \
  EXPECTED_TASKS=220 \
  "${LAUNCHER}"
