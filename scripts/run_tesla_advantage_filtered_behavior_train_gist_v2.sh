#!/usr/bin/env bash
set -euo pipefail

ROOT=/home/jovyan/dataset/byeongjae
CODE=/home/jovyan/teach2drive/workspace/teach2drive_adapter_tesla_helper_20260826
PY=/home/jovyan_venv/.venv/torch2.3.0-py3.10-cuda11.8/bin/python
RUN=${ROOT}/runs/tesla_advantage_filtered_behavior_sensor_only_3h_v2_20260904
BUNDLE=${ROOT}/runs/tesla_dnh_expert_trajectory_vehicle_sensor_only_3h_v2_20260904/bundle/training_bundle.npz

mkdir -p "${RUN}/train" "${RUN}/logs"
echo $$ > "${RUN}/TRAIN.pid"
trap 'rm -f "${RUN}/TRAIN.pid"' EXIT
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-1}
export PYTHONPATH="${CODE}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
"${PY}" -u -m teach2drive_adapter.train_advantage_filtered_behavior_adapter \
  --bundle "${BUNDLE}" \
  --output "${RUN}/train" \
  --epochs 120 --patience 18 --batch-size 1024 --num-workers 4 \
  --intent-route-scale 2.5 \
  --intent-steer-scale 0.25 \
  --intent-throttle-scale 0.4 \
  --intent-heading-scale 0.7 \
  --seed 20260904 \
  2>&1 | tee "${RUN}/logs/train.log"
touch "${RUN}/ALL_TRAIN_COMPLETE"
