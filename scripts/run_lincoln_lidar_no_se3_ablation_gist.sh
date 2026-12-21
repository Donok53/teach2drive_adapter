#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-/home/jovyan/dataset/byeongjae}
CODE=${CODE:-/home/jovyan/teach2drive/workspace/teach2drive_adapter_tesla_helper_20260826}
GARAGE=${GARAGE:-/home/jovyan/teach2drive/workspace/carla_garage}
PY=${PY:-/home/jovyan_venv/.venv/torch2.3.0-py3.10-cuda11.8/bin/python}
MODELS=${MODELS:-/home/jovyan/teach2drive/checkpoints/transfuserpp/pretrained_models/all_towns}
DATASET=${DATASET:-${ROOT}/datasets/pdm_lite_lincoln_scenario_balanced_paired_rgb_lidar_3h_v1}
BASE_RUN=${BASE_RUN:-${ROOT}/runs/lincoln_disentangled_sensor_post_3h_v1_20260914}
RUN=${RUN:-${ROOT}/runs/lincoln_lidar_no_se3_ablation_3h_v1_20261005}
EVAL=${EVAL:-${ROOT}/runs/eval_bench2drive_tfv5_lincoln_lidar_no_se3_sensor_post_220_gist_20261005}
PANEL_SOURCE=${PANEL_SOURCE:-${ROOT}/runs/eval_bench2drive_tfv5_tesla_shifted_se3_pre_post_220_gist_4gpu_20260831/panel}
WORKER=${WORKER:-${CODE}/scripts/run_tesla_se3_placement_b2d220_worker_gist_paper.sh}
SELF=$(readlink -f "$0")

models=(model_0030_1 model_0030_0 model_0030_2)

train_member() {
  local member=${1:?member required} gpu=${2:?gpu required} model=${models[$1]}
  local out=${RUN}/train/lidar/${model}
  mkdir -p "${RUN}/logs" "${out}"
  exec 9>"${RUN}/member_${member}.lock"
  flock -n 9 || exit 0
  exec > >(tee -a "${RUN}/logs/train_${model}.log") 2>&1
  export PYTHONPATH="${CODE}:${PYTHONPATH:-}" PYTHONUNBUFFERED=1
  for required in \
    "${DATASET}/MERGE_COMPLETE" "${DATASET}/data" \
    "${BASE_RUN}/cache/${model}/target/metadata.json" \
    "${BASE_RUN}/train/camera/${model}/best_model.pt" \
    "${MODELS}/${model}.pth"; do
    [[ -e "${required}" ]] || { echo "missing: ${required}" >&2; exit 3; }
  done
  if [[ ! -e "${out}/TRAIN_COMPLETE" ]]; then
    CUDA_VISIBLE_DEVICES="${gpu}" "${PY}" -u \
      -m teach2drive_adapter.train_disentangled_sensor_feature_adapter \
      --stage lidar --pdm-dual-root "${DATASET}/data" \
      --target-cache "${BASE_RUN}/cache/${model}/target" --out-dir "${out}" \
      --garage-root "${GARAGE}" --team-config "${MODELS}" \
      --checkpoint "${MODELS}/${model}.pth" \
      --source-image-dir rgb_canonical --source-lidar-dir lidar \
      --target-image-dir rgb_canonical --target-lidar-dir lidar_canonical \
      --actual-pose 1.25,0,1.95,0,0,0 --canonical-pose=-1.5,0,2.0,0,0,0 \
      --actual-lidar-pose=0.2,0,2.35,0,0,-90 \
      --canonical-lidar-pose=0,0,2.5,0,0,-90 \
      --no-lidar-pose-condition \
      --sensor-hidden-channels 64 --post-hidden-channels 64 \
      --feature-weight 1.0 --cosine-weight 0.1 --checkpoint-weight 0.5 \
      --speed-weight 0.2 --residual-weight 0.001 \
      --lr 2e-4 --weight-decay 1e-4 --batch-size 4 --num-workers 4 \
      --epochs 15 --early-stop-patience 3 --early-stop-min-delta 1e-6 \
      --grad-clip 5.0 --split-mode episode --val-ratio 0.15 --seed 2026 \
      --selection-metric policy --selection-checkpoint-weight 1.0 \
      --selection-speed-weight 1.0 --log-every-batches 100
    test -s "${out}/best_model.pt"
    test -s "${out}/history.json"
    date --iso-8601=seconds > "${out}/TRAIN_COMPLETE"
  fi
}

train_post_member() {
  local member=${1:?member required} gpu=${2:?gpu required} model=${models[$1]}
  local out=${RUN}/train/post/${model}
  mkdir -p "${RUN}/logs" "${out}"
  exec 9>"${RUN}/post_member_${member}.lock"
  flock -n 9 || exit 0
  exec > >(tee -a "${RUN}/logs/post_${model}.log") 2>&1
  export PYTHONPATH="${CODE}:${PYTHONPATH:-}" PYTHONUNBUFFERED=1
  for required in \
    "${BASE_RUN}/cache/${model}/target/metadata.json" \
    "${BASE_RUN}/train/camera/${model}/best_model.pt" \
    "${RUN}/train/lidar/${model}/best_model.pt"; do
    [[ -s "${required}" ]] || { echo "missing: ${required}" >&2; exit 3; }
  done
  if [[ ! -e "${out}/TRAIN_COMPLETE" ]]; then
    CUDA_VISIBLE_DEVICES="${gpu}" "${PY}" -u \
      -m teach2drive_adapter.train_disentangled_sensor_feature_adapter \
      --stage post --pdm-dual-root "${DATASET}/data" \
      --target-cache "${BASE_RUN}/cache/${model}/target" --out-dir "${out}" \
      --garage-root "${GARAGE}" --team-config "${MODELS}" \
      --checkpoint "${MODELS}/${model}.pth" \
      --source-image-dir rgb --source-lidar-dir lidar \
      --target-image-dir rgb_canonical --target-lidar-dir lidar_canonical \
      --actual-pose 1.25,0,1.95,0,0,0 --canonical-pose=-1.5,0,2.0,0,0,0 \
      --actual-lidar-pose=0.2,0,2.35,0,0,-90 \
      --canonical-lidar-pose=0,0,2.5,0,0,-90 \
      --no-lidar-pose-condition \
      --camera-adapter-checkpoint "${BASE_RUN}/train/camera/${model}/best_model.pt" \
      --lidar-adapter-checkpoint "${RUN}/train/lidar/${model}/best_model.pt" \
      --sensor-hidden-channels 64 --post-hidden-channels 64 \
      --feature-weight 1.0 --cosine-weight 0.1 --checkpoint-weight 0.5 \
      --speed-weight 0.2 --residual-weight 0.001 \
      --lr 2e-4 --weight-decay 1e-4 --batch-size 4 --num-workers 4 \
      --epochs 15 --early-stop-patience 3 --early-stop-min-delta 1e-6 \
      --grad-clip 5.0 --split-mode episode --val-ratio 0.15 --seed 2026 \
      --selection-metric policy --selection-checkpoint-weight 1.0 \
      --selection-speed-weight 1.0 --log-every-batches 100
    test -s "${out}/best_model.pt"
    test -s "${out}/history.json"
    date --iso-8601=seconds > "${out}/TRAIN_COMPLETE"
  fi
}

if [[ ${1:-} == train-member ]]; then
  train_member "${2:?member required}" "${3:?gpu required}"
  exit 0
fi
if [[ ${1:-} == post-member ]]; then
  train_post_member "${2:?member required}" "${3:?gpu required}"
  exit 0
fi

mkdir -p "${RUN}/logs"
exec 8>"${RUN}/pipeline.lock"
flock -n 8 || { echo "Lincoln no-SE3 ablation pipeline already active"; exit 0; }
exec >> >(tee -a "${RUN}/logs/pipeline.log") 2>&1
echo $$ > "${RUN}/PIPELINE.pid"
trap 'rm -f "${RUN}/PIPELINE.pid"' EXIT
export PYTHONPATH="${CODE}:${PYTHONPATH:-}" PYTHONUNBUFFERED=1
status() { printf '%s\n' "$1" > "${RUN}/STATUS"; printf '[%s] %s\n' "$(date --iso-8601=seconds)" "$1"; }

cat > "${RUN}/PROTOCOL.txt" <<EOF
experiment=Lincoln paired LiDAR SE3-condition ablation
training_data=Lincoln simultaneous shifted+canonical RGB/LiDAR, 4 Hz, 421 episodes
camera_adapter=reuse existing Lincoln paired Camera Adapter
lidar_adapter=retrained with pose/SE3 condition disabled
post_adapter=retrained after no-SE3 LiDAR Adapter
vehicle_adapter=off
base_model=official TFv5 x3 frozen
split=episode, val_ratio=0.15, seed=2026
all_other_hyperparameters=identical to Lincoln paired Sensor+Post
EOF

status LIDAR_TRAINING
for member in 0 1 2; do
  session=lincoln_no_se3_lidar_m${member}
  if [[ ! -s "${RUN}/train/lidar/${models[$member]}/TRAIN_COMPLETE" ]] && \
      ! tmux has-session -t "${session}" 2>/dev/null; then
    tmux new-session -d -s "${session}" \
      "bash '${SELF}' train-member '${member}' '${member}'"
  fi
done

while true; do
  complete=0
  for model in "${models[@]}"; do
    [[ -s "${RUN}/train/lidar/${model}/TRAIN_COMPLETE" ]] && complete=$((complete + 1))
  done
  printf '[%s] LiDAR no-SE3 complete=%d/3\n' "$(date --iso-8601=seconds)" "${complete}"
  (( complete == 3 )) && break
  sleep 30
done

status POST_TRAINING
for member in 0 1 2; do
  session=lincoln_no_se3_post_m${member}
  if [[ ! -s "${RUN}/train/post/${models[$member]}/TRAIN_COMPLETE" ]] && \
      ! tmux has-session -t "${session}" 2>/dev/null; then
    tmux new-session -d -s "${session}" \
      "bash '${SELF}' post-member '${member}' '${member}'"
  fi
done

while true; do
  complete=0
  for model in "${models[@]}"; do
    [[ -s "${RUN}/train/post/${model}/TRAIN_COMPLETE" ]] && complete=$((complete + 1))
  done
  printf '[%s] Post complete=%d/3\n' "$(date --iso-8601=seconds)" "${complete}"
  (( complete == 3 )) && break
  sleep 30
done

status EVALUATION_PREPARING
mkdir -p "${EVAL}/panel" "${EVAL}/queue/claims" "${EVAL}/queue/done" \
  "${EVAL}/queue/attempts" "${EVAL}/logs" "${EVAL}/results" "${EVAL}/metric_data"
cp -a "${PANEL_SOURCE}/tasks.tsv" "${PANEL_SOURCE}/PANEL_SHA256.txt" "${EVAL}/panel/"
test "$(awk 'NF {n++} END {print n+0}' "${EVAL}/panel/tasks.tsv")" -eq 220
cat > "${EVAL}/PROTOCOL.txt" <<EOF
benchmark=official Bench2Drive220
vehicle=vehicle.lincoln.mkz_2020
sensors=shifted camera + shifted LiDAR
policy=TFv5 x3 + existing Camera Adapter + LiDAR Adapter without SE3 pose condition + retrained Post Adapter
post_adapter=on
vehicle_adapter=off
controller=native TFv5 PID
carla=0.9.15
quality=Epic
fps=10
traffic_manager_seed=0
timeout_sec=7200
reference_se3_on_sensor_post=85.7066/98.0783/67.273
reference_native=85.73/98.07/68.18
EOF

status B2D220_EVALUATION
for gpu in 0 1 2 3; do
  session=lincoln_no_se3_eval_g${gpu}
  port=$((31000 + gpu * 100)); tm_port=$((port + 50))
  tmux kill-session -t "${session}" 2>/dev/null || true
  printf -v command \
    'env TRAIN_RUN=%q PANEL_DIR=%q RUN_DIR=%q EXPECTED_TASKS=220 MAX_INFRA_RETRIES=2 ROUTE_TIMEOUT_SEC=7200 PAPER_EVAL_MODE=1 CARLA_SERVER_ARGS=%q EGO_VEHICLE_MODEL=vehicle.lincoln.mkz_2020 DISENTANGLED_STAGE=post bash %q disentangled %q %q %q' \
    "${RUN}" "${EVAL}/panel" "${EVAL}" '-fps=10 -quality-level=Epic' \
    "${WORKER}" "${gpu}" "${port}" "${tm_port}"
  tmux new-session -d -s "${session}" \
    "${command} > '${EVAL}/logs/launcher_gpu${gpu}.log' 2>&1"
done
date --iso-8601=seconds > "${EVAL}/EVAL_STARTED"

while true; do
  valid=$(find "${EVAL}/queue/done" -maxdepth 1 -type f -name '*.done' \
    -exec grep -l '^result=valid$' {} + 2>/dev/null | wc -l)
  unresolved=$(find "${EVAL}/queue/done" -maxdepth 1 -type f -name '*.done' \
    -exec grep -lE '^result=(infra_exhausted|outer_timeout)$' {} + 2>/dev/null | wc -l)
  printf '[%s] evaluation valid=%d/220 unresolved=%d\n' \
    "$(date --iso-8601=seconds)" "${valid}" "${unresolved}"
  (( valid >= 220 )) && break
  if (( valid + unresolved >= 220 )); then
    touch "${EVAL}/HAS_UNRESOLVED"
    exit 5
  fi
  sleep 60
done
date --iso-8601=seconds > "${EVAL}/ALL_EVAL_COMPLETE"
status PIPELINE_COMPLETE
