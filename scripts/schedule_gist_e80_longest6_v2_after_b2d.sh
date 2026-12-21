#!/usr/bin/env bash
set -euo pipefail

ROOT=/home/jovyan/dataset/byeongjae
CODE=/home/jovyan/teach2drive/workspace/teach2drive_adapter_tesla_helper_20260826
GARAGE=/home/jovyan/teach2drive/workspace/carla_garage
B2D_RUN=${ROOT}/runs/eval_bench2drive_tfv5_tesla_sensor_post_route_selective_e80_220_6gpu_20260908
SENSOR_RUN=${ROOT}/runs/tesla_disentangled_sensor_feature_3h_v1_20260831
VEHICLE_CHECKPOINT=${ROOT}/runs/tesla_sensor_post_route_selective_vehicle_e10_e80_3h_v1_gist_20260908/train/route_selective_vehicle/epoch_0080.pt
RUN_DIR=${ROOT}/runs/eval_longest6_v2_tfv5_tesla_sensor_post_route_selective_e80_gist_4gpu_20260909
WORKER=${CODE}/scripts/run_tesla_shifted_se3_longest6_gist_worker.sh
QUEUE=${CODE}/scripts/queue_tesla_shifted_se3_longest6_gist.sh
POLL_SEC=${POLL_SEC:-30}

log() { printf '[%(%F %T)T] %s\n' -1 "$*"; }

valid_count() {
  find "${B2D_RUN}/queue/done" -maxdepth 1 -type f -name '*.done' 2>/dev/null | wc -l
}

mkdir -p "${RUN_DIR}"
exec >> "${RUN_DIR}/scheduler.log" 2>&1
log "waiting for the GIST share of distributed e80 Bench2Drive valid=147/147"
while true; do
  gist_count=$(valid_count)
  log "B2D GIST valid=${gist_count}/147"
  (( gist_count >= 147 )) && break
  sleep "${POLL_SEC}"
done
while pgrep -f "leaderboard_evaluator.py.*$(basename "${B2D_RUN}")" >/dev/null 2>&1; do
  log "waiting for final B2D evaluator cleanup"
  sleep 10
done
sleep 20

for required in \
  "${GARAGE}/leaderboard/data/longest6.xml" \
  "${GARAGE}/leaderboard/data/longest6_split/longest6_35.xml" \
  "${VEHICLE_CHECKPOINT}" \
  "${CODE}/scripts/tfpp_ensemble_single_expert_vehicle_bench2drive_agent.py"; do
  [[ -s "${required}" ]] || { log "ERROR missing ${required}"; exit 2; }
done

DISENTANGLED_PATHS=
for model in model_0030_1 model_0030_0 model_0030_2; do
  checkpoint=${SENSOR_RUN}/train/post/${model}/best_model.pt
  [[ -s "${checkpoint}" ]] || { log "ERROR missing ${checkpoint}"; exit 2; }
  [[ -z "${DISENTANGLED_PATHS}" ]] || DISENTANGLED_PATHS+=:
  DISENTANGLED_PATHS+=${checkpoint}
done

if [[ -s "${RUN_DIR}/ALL_COMPLETE" ]]; then
  log "Longest6 v2 already complete"
  exit 0
fi
if pid=$(cat "${RUN_DIR}/queue.pid" 2>/dev/null) && kill -0 "${pid}" 2>/dev/null; then
  log "Longest6 v2 already running pid=${pid}"
  exit 0
fi

printf '%s\n' \
  'benchmark=Longest6 v2' \
  'carla=0.9.15' \
  'leaderboard_branch=leaderboard_2' \
  "routes=${GARAGE}/leaderboard/data/longest6_split" \
  'vehicle=vehicle.tesla.model3' \
  'sensors=shifted camera + shifted LiDAR' \
  'policy=TFv5 all_towns x3 + Sensor adapters + Post adapters + route-selective Vehicle e80' \
  > "${RUN_DIR}/PROTOCOL.txt"

log "launching official Longest6 v2 on GIST GPUs 0,1,2,3"
nohup env \
  GARAGE_ROOT="${GARAGE}" ROUTE_ROOT="${GARAGE}/leaderboard/data/longest6_split" \
  RUN_DIR="${RUN_DIR}" WORKER_SCRIPT="${WORKER}" AGENT_PATH="${CODE}/scripts/tfpp_ensemble_single_expert_vehicle_bench2drive_agent.py" \
  ADAPTER_PATHS= DISENTANGLED_PATHS="${DISENTANGLED_PATHS}" \
  SINGLE_VEHICLE_CHECKPOINT="${VEHICLE_CHECKPOINT}" SINGLE_VEHICLE_EXPECTED_UPSTREAM=sensor_post \
  BENCHMARK_LABEL=CARLA-0.9.15-Leaderboard-2.0-Longest6-v2 \
  bash "${QUEUE}" > "${RUN_DIR}/launcher.log" 2>&1 < /dev/null &
printf '%s\n' "$!" > "${RUN_DIR}/queue.pid"
log "launched pid=$(cat "${RUN_DIR}/queue.pid")"
