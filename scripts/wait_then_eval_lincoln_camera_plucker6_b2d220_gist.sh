#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-/home/jovyan/dataset/byeongjae}
CODE=${CODE:-/home/jovyan/teach2drive/workspace/teach2drive_adapter_tesla_helper_20260826}
TRAIN=${TRAIN:-${ROOT}/runs/lincoln_camera_plucker6_sensor_post_v1_20261013}
SOURCE_PANEL=${SOURCE_PANEL:-${ROOT}/runs/eval_bench2drive_tfv5_tesla_shifted_se3_pre_post_220_gist_4gpu_20260831/panel}
RUN=${RUN:-${ROOT}/runs/eval_lincoln_camera_plucker6_sensor_post_b2d220_gist_20261014}
WORKER=${WORKER:-${CODE}/scripts/run_lincoln_camera_plucker6_dev20_worker.sh}
PY=${PY:-/home/jovyan_venv/.venv/torch2.3.0-py3.10-cuda11.8/bin/python}
EXPECTED_PANEL_SHA=770eaccf18a7428e082f102d4f4fb4a64b03b9b3d07abcbdb44bcfc1d92ea2e2
SESSION_PREFIX=${SESSION_PREFIX:-lincoln_p6_b2d220_g}
CAMERA_CONDITION_MODE=${CAMERA_CONDITION_MODE:-plucker_delta6}
CAMERA_CHECKPOINT_ROOT=${CAMERA_CHECKPOINT_ROOT:-${TRAIN}/train/camera}
LIDAR_CHECKPOINT_ROOT=${LIDAR_CHECKPOINT_ROOT:-${TRAIN}/train/lidar}
CAMERA_DESCRIPTION=${CAMERA_DESCRIPTION:-relative Plucker delta 6D}
LIDAR_CONDITION_MODE=${LIDAR_CONDITION_MODE:-distribution}
LIDAR_POSE_CONDITION=${LIDAR_POSE_CONDITION:-0}
LIDAR_DESCRIPTION=${LIDAR_DESCRIPTION:-density+occupancy only 2D; pose condition OFF}
models=(model_0030_1 model_0030_0 model_0030_2)

case "${LIDAR_CONDITION_MODE}" in
  distribution|geometry_delta|signed_delta2) ;;
  *) echo "bad LIDAR_CONDITION_MODE=${LIDAR_CONDITION_MODE}" >&2; exit 2 ;;
esac
case "${LIDAR_POSE_CONDITION}" in
  0|1) ;;
  *) echo "bad LIDAR_POSE_CONDITION=${LIDAR_POSE_CONDITION}" >&2; exit 2 ;;
esac

mkdir -p "${RUN}/logs"
exec 9>"${RUN}/scheduler.lock"
flock -n 9 || exit 0
echo $$ > "${RUN}/SCHEDULER.pid"
trap 'rm -f "${RUN}/SCHEDULER.pid"' EXIT
exec > >(tee -a "${RUN}/logs/scheduler.log") 2>&1
status() { printf '[%s] %s\n' "$(date --iso-8601=seconds)" "$*"; }

status "waiting for ${TRAIN}/ALL_TRAIN_COMPLETE"
mkdir -p "${TRAIN}/train/camera" "${TRAIN}/train/lidar" "${TRAIN}/train/post"
while [[ ! -s "${TRAIN}/ALL_TRAIN_COMPLETE" ]]; do
  camera=$(find "${TRAIN}/train/camera" -name TRAIN_COMPLETE 2>/dev/null | wc -l)
  lidar=$(find "${TRAIN}/train/lidar" -name TRAIN_COMPLETE 2>/dev/null | wc -l)
  post=$(find "${TRAIN}/train/post" -name TRAIN_COMPLETE 2>/dev/null | wc -l)
  failed=$(find "${TRAIN}/train" -name TRAIN_FAILED 2>/dev/null | wc -l)
  status "training camera=${camera}/3 lidar=${lidar}/3 post=${post}/3 failed=${failed}"
  (( failed == 0 )) || exit 3
  sleep 60
done

test "$(awk 'NF {n++} END {print n+0}' "${SOURCE_PANEL}/tasks.tsv")" -eq 220
test "$(cat "${SOURCE_PANEL}/PANEL_SHA256.txt")" = "${EXPECTED_PANEL_SHA}"
test -x "${WORKER}"
mkdir -p "${RUN}/panel" "${RUN}/queue/claims" "${RUN}/queue/done" \
  "${RUN}/queue/attempts" "${RUN}/results" "${RUN}/metric_data" \
  "${RUN}/attempts"
cp -a "${SOURCE_PANEL}/tasks.tsv" "${SOURCE_PANEL}/PANEL_SHA256.txt" "${RUN}/panel/"

"${PY}" - "${TRAIN}" "${CAMERA_CONDITION_MODE}" \
  "${CAMERA_CHECKPOINT_ROOT}" "${LIDAR_CHECKPOINT_ROOT}" \
  "${LIDAR_CONDITION_MODE}" "${LIDAR_POSE_CONDITION}" <<'PY'
import sys
from pathlib import Path
import torch

run = Path(sys.argv[1])
camera_mode = sys.argv[2]
camera_root = Path(sys.argv[3])
lidar_root = Path(sys.argv[4])
lidar_mode = sys.argv[5]
lidar_pose = sys.argv[6] == '1'
for model in ('model_0030_1', 'model_0030_0', 'model_0030_2'):
    path = run / 'train' / 'post' / model / 'best_model.pt'
    checkpoint = torch.load(path, map_location='cpu')
    metadata = checkpoint.get('metadata', {})
    assert metadata.get('camera_condition_mode', 'delta10') == camera_mode, (
        path, metadata.get('camera_condition_mode'))
    assert metadata.get('lidar_condition_mode', 'distribution') == lidar_mode, (
        path, metadata.get('lidar_condition_mode'))
    assert metadata.get('use_lidar_pose_condition') is lidar_pose, (
        path, metadata.get('use_lidar_pose_condition'))
    assert metadata.get('camera_adapter_checkpoint') == str(
        camera_root / model / 'best_model.pt'), (
        path, metadata.get('camera_adapter_checkpoint'))
    assert metadata.get('lidar_adapter_checkpoint') == str(
        lidar_root / model / 'best_model.pt'), (
        path, metadata.get('lidar_adapter_checkpoint'))
    assert checkpoint.get('stage') == 'post', path
print(
    'checkpoint contract PASS: 3 post members, '
    f'camera={camera_mode}, lidar={lidar_mode}, pose={lidar_pose}'
)
PY

cat > "${RUN}/PROTOCOL.txt" <<EOF
benchmark=Bench2Drive220 official v0.0.3 panel
vehicle=vehicle.lincoln.mkz_2020
sensors=shifted front camera + shifted roof LiDAR
base_model=official TFv5 x3 frozen
ensemble_order=model_0030_1.pth,model_0030_0.pth,model_0030_2.pth
camera_adapter=${CAMERA_DESCRIPTION}
lidar_adapter=${LIDAR_DESCRIPTION}
post_adapter=retrained
vehicle_adapter=off
controller=native TFv5 PID
environment=CARLA 0.9.15 Epic 10FPS seed0 timeout7200s
tasks=220
panel_sha256=${EXPECTED_PANEL_SHA}
train_run=${TRAIN}
EOF
date --iso-8601=seconds > "${RUN}/SCHEDULER_READY"
status 'preflight PASS: official 220 panel and three post checkpoints verified'

valid_count() {
  (grep -l '^result=valid$' "${RUN}"/queue/done/*.done 2>/dev/null || true) | wc -l
}

active_count() {
  tmux list-sessions -F '#{session_name}' 2>/dev/null | \
    grep -c "^${SESSION_PREFIX}" || true
}

clear_retryable() {
  "${PY}" - "${RUN}/queue" <<'PY'
from pathlib import Path
import sys

queue = Path(sys.argv[1])
for done in (queue / 'done').glob('*.done'):
    fields = dict(line.split('=', 1) for line in done.read_text().splitlines() if '=' in line)
    if fields.get('result') != 'valid':
        (queue / 'claims' / f'{done.stem}.claim').unlink(missing_ok=True)
        done.unlink(missing_ok=True)
for claim in (queue / 'claims').glob('*.claim'):
    try:
        fields = dict(line.split('=', 1) for line in claim.read_text().splitlines() if '=' in line)
        pid = int(fields.get('pid', '-1'))
        alive = pid > 0 and Path(f'/proc/{pid}').exists()
    except Exception:
        alive = False
    if not alive:
        claim.unlink(missing_ok=True)
PY
}

launch_all() {
  clear_retryable
  for gpu in 0 1 2 3; do
    session=${SESSION_PREFIX}${gpu}
    tmux kill-session -t "${session}" 2>/dev/null || true
    printf -v command \
      'sleep %q; exec env TRAIN_RUN=%q PANEL_DIR=%q RUN_DIR=%q EXPECTED_TASKS=220 MAX_INFRA_RETRIES=2 ROUTE_TIMEOUT_SEC=7200 PAPER_EVAL_MODE=1 CARLA_SERVER_ARGS=%q CARLA_STARTUP_SLEEP=60 EGO_VEHICLE_MODEL=vehicle.lincoln.mkz_2020 DISENTANGLED_STAGE=post bash %q disentangled %q %q %q' \
      "$((gpu * 20))" "${TRAIN}" "${RUN}/panel" "${RUN}" \
      '-fps=10 -quality-level=Epic' "${WORKER}" "${gpu}" \
      "$((56000 + gpu * 100))" "$((61000 + gpu * 100))"
    tmux new-session -d -s "${session}" "${command}"
  done
  date --iso-8601=seconds > "${RUN}/EVAL_STARTED"
  status 'B2D220 launched on GIST GPU0-3'
}

if [[ -s "${RUN}/EVAL_STARTED" ]] && (( $(active_count) > 0 )); then
  status "resuming monitor for existing B2D220 workers active=$(active_count)/4"
else
  launch_all
fi
while true; do
  valid=$(valid_count)
  unresolved=$( (grep -lE '^result=(infra_exhausted|outer_timeout)$' \
    "${RUN}"/queue/done/*.done 2>/dev/null || true) | wc -l)
  active=$(active_count)
  status "evaluation valid=${valid}/220 unresolved=${unresolved} active=${active}/4"
  (( valid >= 220 )) && break
  if (( active == 0 )); then
    status 'rescue: retrying unresolved routes after workers stopped'
    launch_all
  fi
  sleep 30
done
date --iso-8601=seconds > "${RUN}/ALL_EVAL_COMPLETE"
status 'B2D220 complete: valid=220/220'
