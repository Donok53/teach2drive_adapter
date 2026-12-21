#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-/home/jovyan/dataset/byeongjae}
CODE=${CODE:-/home/jovyan/teach2drive/workspace/teach2drive_adapter_tesla_helper_20260826}
TRAIN=${TRAIN:-${ROOT}/runs/lincoln_camera_plucker6_sensor_post_v1_20261013}
SOURCE_PANEL=${SOURCE_PANEL:-${ROOT}/runs/eval_tesla_se3_placement_ablation_b2d_diagnostic20_seed0_20260830/panel}
RUN=${RUN:-${ROOT}/runs/eval_lincoln_camera_plucker6_sensor_post_dev20_gist_20261013}
WORKER=${WORKER:-${CODE}/scripts/run_lincoln_camera_plucker6_dev20_worker.sh}
PY=${PY:-/home/jovyan_venv/.venv/torch2.3.0-py3.10-cuda11.8/bin/python}
models=(model_0030_1 model_0030_0 model_0030_2)

mkdir -p "${RUN}/logs"
exec 9>"${RUN}/scheduler.lock"
flock -n 9 || exit 0
echo $$ > "${RUN}/SCHEDULER.pid"
trap 'rm -f "${RUN}/SCHEDULER.pid"' EXIT
exec > >(tee -a "${RUN}/logs/scheduler.log") 2>&1
status() { printf '[%s] %s\n' "$(date --iso-8601=seconds)" "$*"; }

status "waiting for ${TRAIN}/ALL_TRAIN_COMPLETE"
mkdir -p "${TRAIN}/train/camera" "${TRAIN}/train/post"
while [[ ! -s "${TRAIN}/ALL_TRAIN_COMPLETE" ]]; do
  camera=$(find "${TRAIN}/train/camera" -name TRAIN_COMPLETE 2>/dev/null | wc -l)
  post=$(find "${TRAIN}/train/post" -name TRAIN_COMPLETE 2>/dev/null | wc -l)
  failed=$(find "${TRAIN}/train" -name TRAIN_FAILED 2>/dev/null | wc -l)
  status "training camera=${camera}/3 post=${post}/3 failed=${failed}"
  (( failed == 0 )) || exit 3
  sleep 60
done

mkdir -p "${RUN}/panel" "${RUN}/queue/claims" "${RUN}/queue/done" \
  "${RUN}/queue/attempts" "${RUN}/results" "${RUN}/metric_data" "${RUN}/attempts"
cp -a "${SOURCE_PANEL}/tasks.tsv" "${SOURCE_PANEL}/PANEL_SHA256.txt" "${RUN}/panel/"
test "$(awk 'NF {n++} END {print n+0}' "${RUN}/panel/tasks.tsv")" -eq 20

"${PY}" - "${TRAIN}" <<'PY'
import sys
from pathlib import Path
import torch

run = Path(sys.argv[1])
for model in ('model_0030_1', 'model_0030_0', 'model_0030_2'):
    path = run / 'train' / 'post' / model / 'best_model.pt'
    checkpoint = torch.load(path, map_location='cpu')
    metadata = checkpoint.get('metadata', {})
    assert metadata.get('camera_condition_mode') == 'plucker_delta6', (path, metadata.get('camera_condition_mode'))
    assert metadata.get('use_lidar_pose_condition') is False, (path, metadata.get('use_lidar_pose_condition'))
    assert metadata.get('lidar_adapter_checkpoint') == str(run / 'train' / 'lidar' / model / 'best_model.pt'), (path, metadata.get('lidar_adapter_checkpoint'))
    assert checkpoint.get('stage') == 'post', path
print('checkpoint contract PASS: 3 post members, camera=plucker6, lidar=density+occupancy')
PY

cat > "${RUN}/PROTOCOL.txt" <<EOF
benchmark=Bench2Drive diagnostic20
vehicle=vehicle.lincoln.mkz_2020
sensors=shifted front camera + shifted roof LiDAR
base_model=official TFv5 x3 frozen
camera_adapter=relative Plucker delta 6D
lidar_adapter=retrained density+occupancy only 2D; pose condition OFF
post_adapter=retrained
vehicle_adapter=off
environment=CARLA 0.9.15 Epic 10FPS seed0 timeout7200s
panel_sha256=$(cat "${RUN}/panel/PANEL_SHA256.txt")
EOF

for gpu in 0 1 2 3; do
  session=lincoln_p6_dev20_g${gpu}
  tmux kill-session -t "${session}" 2>/dev/null || true
  printf -v command \
    'sleep %q; exec env TRAIN_RUN=%q PANEL_DIR=%q RUN_DIR=%q EXPECTED_TASKS=20 MAX_INFRA_RETRIES=2 ROUTE_TIMEOUT_SEC=7200 PAPER_EVAL_MODE=1 CARLA_SERVER_ARGS=%q CARLA_STARTUP_SLEEP=60 EGO_VEHICLE_MODEL=vehicle.lincoln.mkz_2020 DISENTANGLED_STAGE=post bash %q disentangled %q %q %q' \
    "$((gpu * 20))" "${TRAIN}" "${RUN}/panel" "${RUN}" '-fps=10 -quality-level=Epic' \
    "${WORKER}" "${gpu}" "$((55000 + gpu * 100))" "$((65000 + gpu * 100))"
  tmux new-session -d -s "${session}" "${command}"
done
date --iso-8601=seconds > "${RUN}/EVAL_STARTED"
status 'Dev20 launched on GIST GPU0-3'

while true; do
  valid=$(grep -l '^result=valid$' "${RUN}"/queue/done/*.done 2>/dev/null | wc -l)
  unresolved=$(grep -lE '^result=(infra_exhausted|outer_timeout)$' "${RUN}"/queue/done/*.done 2>/dev/null | wc -l)
  status "evaluation valid=${valid}/20 unresolved=${unresolved}"
  (( unresolved == 0 )) || exit 4
  (( valid == 20 )) && break
  sleep 30
done
date --iso-8601=seconds > "${RUN}/ALL_EVAL_COMPLETE"
status 'Dev20 complete'
