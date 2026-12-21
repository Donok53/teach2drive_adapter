#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-/home/jovyan/dataset/byeongjae}
CODE=${CODE:-/home/jovyan/teach2drive/workspace/teach2drive_adapter_tesla_helper_20260826}
TRAIN_RUN=${TRAIN_RUN:-${ROOT}/runs/tesla_disentangled_sensor_feature_3h_v1_20260831}
PANEL_DIR=${PANEL_DIR:-${ROOT}/runs/eval_bench2drive_tfv5_tesla_shifted_se3_pre_post_220_gist_4gpu_20260831/panel}
RUN_NAME=${RUN_NAME:-eval_bench2drive_tfv5_tesla_disentangled_sensor_feature_post_220_gist_4gpu_20260831}
RUN_DIR=${ROOT}/runs/${RUN_NAME}
WORKER=${CODE}/scripts/run_tesla_se3_placement_b2d220_worker_gist_paper.sh

[[ -e "${TRAIN_RUN}/ALL_TRAIN_COMPLETE" ]] || {
  echo "training is not complete: ${TRAIN_RUN}" >&2
  exit 3
}
if pgrep -f 'leaderboard_evaluator.py' >/dev/null; then
  echo 'another Bench2Drive evaluator is active; refusing to overlap runs' >&2
  exit 4
fi
for port in 42000 42100 42200 42300 62000 62100 62200 62300; do
  if ss -ltn | awk '{print $4}' | grep -qE ":${port}$"; then
    echo "required port is busy: ${port}" >&2
    exit 4
  fi
done
[[ -s "${PANEL_DIR}/tasks.tsv" && -s "${PANEL_DIR}/PANEL_SHA256.txt" ]]
[[ -x "${WORKER}" ]]

mkdir -p "${RUN_DIR}/queue/claims" "${RUN_DIR}/queue/done" \
  "${RUN_DIR}/queue/attempts" "${RUN_DIR}/results" \
  "${RUN_DIR}/metric_data" "${RUN_DIR}/attempts"
printf '%s\n' "$(date --iso-8601=seconds)" > "${RUN_DIR}/STARTED"
printf '%s\n' \
  'benchmark=Bench2Drive220_v0.0.3' \
  'carla=0.9.15' \
  'tasks=220' \
  'repetitions=1' \
  'traffic_manager_seed=0' \
  'ego_vehicle=vehicle.tesla.model3' \
  'sensor_rig=tesla_shifted_camera_shifted_lidar' \
  'adapter=disentangled_camera_lidar_feature_plus_feature_only_post' \
  'ensemble_members=model_0030_1,model_0030_0,model_0030_2' \
  'quality=default_epic' \
  'forced_fps=none' \
  'outer_route_timeout_sec=7200' \
  > "${RUN_DIR}/PROTOCOL.txt"

for gpu in 0 1 2 3; do
  port=$((42000 + gpu * 100))
  tm_port=$((62000 + gpu * 100))
  delay=$((gpu * 30))
  (
    sleep "${delay}"
    exec env \
      TRAIN_RUN="${TRAIN_RUN}" \
      PANEL_DIR="${PANEL_DIR}" \
      RUN_DIR="${RUN_DIR}" \
      EXPECTED_TASKS=220 \
      MAX_INFRA_RETRIES=2 \
      ROUTE_TIMEOUT_SEC=7200 \
      PAPER_EVAL_MODE=1 \
      CARLA_SERVER_ARGS=' ' \
      CARLA_STARTUP_SLEEP=60 \
      bash "${WORKER}" disentangled "${gpu}" "${port}" "${tm_port}"
  ) > "${RUN_DIR}/launcher_gpu${gpu}.log" 2>&1 &
  echo $! > "${RUN_DIR}/launcher_gpu${gpu}.pid"
done

printf '[%s] launched disentangled 3-member ensemble on four B2D workers: %s\n' \
  "$(date --iso-8601=seconds)" "${RUN_DIR}"
