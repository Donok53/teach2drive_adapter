#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-/home/jovyan/dataset/byeongjae}
CODE=${CODE:-/home/jovyan/teach2drive/workspace/teach2drive_adapter_tesla_helper_20260826}
PY=${PY:-/home/jovyan_venv/.venv/torch2.3.0-py3.10-cuda11.8/bin/python}
RUN_NAME=${RUN_NAME:-tesla_disentangled_sensor_feature_3h_v1_20260831}
RUN=${ROOT}/runs/${RUN_NAME}
COMPOSE=${CODE}/scripts/compose_disentangled_sensor_only_checkpoint.py
PAIR_LAUNCHER=${CODE}/scripts/launch_disentangled_sensor_only_b2d220_pair_gist.sh
TRAINER=${CODE}/scripts/run_tesla_disentangled_sensor_feature_train_gist.sh
LINCOLN_RUN_NAME=${LINCOLN_RUN_NAME:-eval_bench2drive_tfv5_lincoln_shifted_disentangled_sensor_only_220_gist_2gpu_20260901}
TESLA_RUN_NAME=${TESLA_RUN_NAME:-eval_bench2drive_tfv5_tesla_shifted_disentangled_sensor_only_220_gist_2gpu_20260901}

status() {
  printf '[%s] %s\n' "$(date --iso-8601=seconds)" "$*"
}

mkdir -p "${RUN}/logs"
date --iso-8601=seconds > "${RUN}/PRE_POST_EVAL_PIPELINE_STARTED"

status 'waiting for all active camera/LiDAR trainer processes to finish; legacy stage-transition parents remain stopped'
while pgrep -f 'train_disentangled_sensor_feature_adapter.*--stage (camera|lidar)' >/dev/null; do
  sleep 30
done

for stage in camera lidar; do
  for model in model_0030_1 model_0030_0 model_0030_2; do
    out=${RUN}/train/${stage}/${model}
    log=${RUN}/logs/${stage}_${model}.log
    [[ -s "${out}/best_model.pt" && -s "${out}/history.json" ]] || {
      status "missing completed artifacts stage=${stage} model=${model}"
      exit 5
    }
    grep -q '"elapsed_sec"' "${log}" || {
      status "training log lacks normal completion stage=${stage} model=${model}"
      exit 5
    }
    touch "${out}/TRAIN_COMPLETE"
  done
done
touch "${RUN}/SENSOR_TRAIN_COMPLETE"
status 'camera/LiDAR training artifacts validated'

# Retire only the obsolete schedulers whose in-memory stage list still includes Post.
for pattern in \
  "${CODE}/scripts/run_tesla_disentangled_sensor_feature_train_gist.sh" \
  "${CODE}/scripts/pipeline_active_tesla_disentangled_gist.sh" \
  "${CODE}/scripts/run_tesla_disentangled_model2_lidar_gpu3_gist.sh"; do
  while read -r pid; do
    [[ -n "${pid}" && "${pid}" != "$$" ]] || continue
    kill -TERM "${pid}" 2>/dev/null || true
    kill -CONT "${pid}" 2>/dev/null || true
  done < <(pgrep -f "${pattern}" || true)
done
sleep 3
if pgrep -f 'train_disentangled_sensor_feature_adapter.*--stage post' >/dev/null; then
  status 'unexpected Post trainer detected; refusing to start evaluation'
  exit 6
fi
status 'legacy automatic Post transition retired'

for model in model_0030_1 model_0030_0 model_0030_2; do
  output=${RUN}/train/sensor_only/${model}/best_model.pt
  "${PY}" "${COMPOSE}" \
    --camera "${RUN}/train/camera/${model}/best_model.pt" \
    --lidar "${RUN}/train/lidar/${model}/best_model.pt" \
    --output "${output}"
done
touch "${RUN}/SENSOR_ONLY_CHECKPOINTS_COMPLETE"

status 'launching Lincoln on GPUs 0,1 and Tesla on GPUs 2,3 with both sensors shifted'
bash "${PAIR_LAUNCHER}" vehicle.lincoln.mkz_2020 0 1 42000 42100 62000 62100 "${LINCOLN_RUN_NAME}" \
  > "${RUN}/logs/pre_post_eval_lincoln.log" 2>&1 &
lincoln_pid=$!
bash "${PAIR_LAUNCHER}" vehicle.tesla.model3 2 3 42200 42300 62200 62300 "${TESLA_RUN_NAME}" \
  > "${RUN}/logs/pre_post_eval_tesla.log" 2>&1 &
tesla_pid=$!

failed=0
wait "${lincoln_pid}" || failed=1
wait "${tesla_pid}" || failed=1
if (( failed )); then
  status 'one or both pre-Post evaluations are incomplete; Post remains blocked'
  exit 8
fi
touch "${RUN}/PRE_POST_B2D_EVAL_COMPLETE"
status 'both 220-route pre-Post evaluations complete; starting Post training on GPUs 0,1,2'

STAGES=post MEMBER_INDEXES='0 1 2' REQUIRE_NO_EVALUATORS=1 \
  bash "${TRAINER}"
status 'Post training complete'
