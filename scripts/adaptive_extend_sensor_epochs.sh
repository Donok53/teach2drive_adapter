#!/usr/bin/env bash
set -euo pipefail

: "${RUN:?RUN is required}"
: "${CODE:?CODE is required}"
: "${GARAGE:?GARAGE is required}"
: "${PY:?PY is required}"
: "${MODELS:?MODELS is required}"
: "${DATASET:?DATASET is required}"
: "${CANONICAL_RUN:?CANONICAL_RUN is required}"
: "${PIPELINE_PID:?PIPELINE_PID is required}"
: "${ORIGINAL_QUEUE_PIDS:?ORIGINAL_QUEUE_PIDS is required}"
: "${SERVER_LAYOUT:?SERVER_LAYOUT is required (gist or dl2)}"

SENSOR_BATCH_SIZE=${SENSOR_BATCH_SIZE:-4}
INITIAL_EPOCHS=${INITIAL_EPOCHS:-25}
MAX_EPOCHS=${MAX_EPOCHS:-50}
FIXED_SENSOR_EPOCHS=${FIXED_SENSOR_EPOCHS:-40}
LATE_WINDOW=${LATE_WINDOW:-6}
MIN_REL_GAIN=${MIN_REL_GAIN:-0.002}
MODELS_IN_ORDER=(model_0030_1 model_0030_0 model_0030_2)

mkdir -p "${RUN}/logs"
echo $$ > "${RUN}/ADAPTIVE_EPOCH_MONITOR.pid"
trap 'rm -f "${RUN}/ADAPTIVE_EPOCH_MONITOR.pid"' EXIT
exec >> "${RUN}/logs/adaptive_epoch_monitor.log" 2>&1
export PYTHONPATH="${CODE}:${PYTHONPATH:-}" PYTHONUNBUFFERED=1

status() { printf '[%s] %s\n' "$(date --iso-8601=seconds)" "$*"; }

history_length() {
  "${PY}" - "$1" <<'PY'
import json, sys
try: print(len(json.load(open(sys.argv[1], encoding="utf-8"))))
except Exception: print(0)
PY
}

trainer_running() {
  local output=$1 p cmd
  for p in /proc/[0-9]*/cmdline; do
    [[ -r "${p}" ]] || continue
    cmd=$(tr '\0' ' ' < "${p}" 2>/dev/null || true)
    [[ "${cmd}" == *"train_disentangled_sensor_feature_adapter"* && "${cmd}" == *"${output}"* ]] && return 0
  done
  return 1
}

wait_for_initial() {
  local stage=$1 model=$2 output
  output=${RUN}/train/${stage}/${model}
  status "waiting for scout stage=${stage} model=${model} to finish epoch=${INITIAL_EPOCHS}"
  while (( $(history_length "${output}/history.json") < INITIAL_EPOCHS )) || trainer_running "${output}"; do
    sleep 20
  done
  [[ -s "${output}/best_model.pt" ]]
  touch "${output}/TRAIN_COMPLETE"
  status "scout complete stage=${stage} model=${model} epochs=$(history_length "${output}/history.json")"
}

suggest_target() {
  "${PY}" - "$1" "${INITIAL_EPOCHS}" "${LATE_WINDOW}" "${MIN_REL_GAIN}" <<'PY'
import json, sys
path, boundary, window, threshold = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4])
h=json.load(open(path, encoding="utf-8"))
vals=[(int(x["epoch"]), float(x["selection_value"])) for x in h if int(x["epoch"]) <= boundary]
if not vals or max(e for e,_ in vals) < boundary:
    raise SystemExit("incomplete scout history: "+path)
best_epoch,best_value=min(vals,key=lambda x:x[1])
cutoff=boundary-window
prior=[v for e,v in vals if e <= cutoff]
prior_best=min(prior) if prior else vals[0][1]
gain=(prior_best-best_value)/max(abs(prior_best),1e-12)
if best_epoch <= cutoff or gain < threshold:
    target=boundary
elif best_epoch >= boundary-1 or gain >= 0.01:
    target=min(boundary+15, 50)
else:
    target=min(boundary+10, 50)
print(target)
print(f"best_epoch={best_epoch} best={best_value:.8f} prior_best={prior_best:.8f} relative_gain={100*gain:.4f}%", file=sys.stderr)
PY
}

run_to_target() {
  local stage=$1 model=$2 gpu=$3 target=$4
  local output
  output=${RUN}/train/${stage}/${model}
  local source_image source_lidar current=0 resume=()
  mkdir -p "${output}"
  while trainer_running "${output}"; do
    status "waiting for existing trainer stage=${stage} model=${model} before adaptive takeover"
    sleep 20
  done
  current=$(history_length "${output}/history.json")
  if (( current >= target )); then
    touch "${output}/TRAIN_COMPLETE"
    status "ready stage=${stage} model=${model} epochs=${current} target=${target}"
    return
  fi
  case "${stage}" in
    camera) source_image=rgb; source_lidar=lidar_canonical ;;
    lidar) source_image=rgb_canonical; source_lidar=lidar ;;
    *) return 2 ;;
  esac
  if (( current > 0 )); then
    [[ -s "${output}/best_model.pt" ]]
    resume=(--resume-adapter-checkpoint "${output}/best_model.pt")
    status "warm-resume stage=${stage} model=${model} gpu=${gpu} ${current}->${target}"
  else
    status "start stage=${stage} model=${model} gpu=${gpu} directly_to=${target}"
  fi
  rm -f "${output}/TRAIN_COMPLETE"
  until CUDA_VISIBLE_DEVICES="${gpu}" "${PY}" -u \
    -m teach2drive_adapter.train_disentangled_sensor_feature_adapter \
    --stage "${stage}" --pdm-dual-root "${DATASET}/data" \
    --target-cache "${CANONICAL_RUN}/cache/${model}/target" \
    --out-dir "${output}" --garage-root "${GARAGE}" --team-config "${MODELS}" \
    --checkpoint "${MODELS}/${model}.pth" \
    --source-image-dir "${source_image}" --source-lidar-dir "${source_lidar}" \
    --target-image-dir rgb_canonical --target-lidar-dir lidar_canonical \
    --actual-pose 1.25,0,1.95,0,0,0 --canonical-pose=-1.5,0,2.0,0,0,0 \
    --actual-lidar-pose=0.2,0,2.35,0,0,-90 --canonical-lidar-pose=0,0,2.5,0,0,-90 \
    --sensor-hidden-channels 64 --post-hidden-channels 64 \
    --feature-weight 1.0 --cosine-weight 0.1 --checkpoint-weight 0.5 \
    --speed-weight 0.2 --residual-weight 0.001 --lr 2e-4 --weight-decay 1e-4 \
    --batch-size "${SENSOR_BATCH_SIZE}" --num-workers 4 --epochs "${target}" \
    --early-stop-patience 1000000 --early-stop-min-delta 1e-6 --grad-clip 5.0 \
    --split-mode episode --val-ratio 0.15 --seed 2026 --selection-metric policy \
    --selection-checkpoint-weight 1.0 --selection-speed-weight 1.0 \
    --log-every-batches 100 "${resume[@]}" \
    >> "${RUN}/logs/${stage}_${model}.log" 2>&1; do
      status "trainer failed stage=${stage} model=${model}; retry in 30s"
      sleep 30
  done
  [[ $(history_length "${output}/history.json") -eq ${target} ]]
  touch "${output}/TRAIN_COMPLETE"
  status "complete stage=${stage} model=${model} epochs=${target}"
}

needs_more() {
  local history=$1 boundary=$2
  "${PY}" - "${history}" "${boundary}" "${LATE_WINDOW}" "${MIN_REL_GAIN}" <<'PY'
import json, sys
h=json.load(open(sys.argv[1], encoding="utf-8")); boundary=int(sys.argv[2]); window=int(sys.argv[3]); threshold=float(sys.argv[4])
v=[(int(x["epoch"]),float(x["selection_value"])) for x in h if int(x["epoch"])<=boundary]
best_epoch,best=min(v,key=lambda x:x[1]); old=[x for e,x in v if e<=boundary-window]
gain=(min(old)-best)/max(abs(min(old)),1e-12) if old else 0.0
raise SystemExit(0 if best_epoch>boundary-window and gain>=threshold else 1)
PY
}

run_layout_to_target() {
  local target=$1 failed=0
  if [[ "${SERVER_LAYOUT}" == gist ]]; then
    (run_to_target camera model_0030_1 0 "${target}"; run_to_target camera model_0030_2 0 "${target}") & p0=$!
    (run_to_target lidar model_0030_1 1 "${target}"; run_to_target lidar model_0030_2 1 "${target}") & p1=$!
    run_to_target camera model_0030_0 2 "${target}" & p2=$!
    run_to_target lidar model_0030_0 3 "${target}" & p3=$!
    for p in "$p0" "$p1" "$p2" "$p3"; do wait "$p" || failed=1; done
  else
    (run_to_target camera model_0030_1 0 "${target}"; run_to_target lidar model_0030_0 0 "${target}"; run_to_target camera model_0030_2 0 "${target}") & p0=$!
    (run_to_target lidar model_0030_1 1 "${target}"; run_to_target camera model_0030_0 1 "${target}"; run_to_target lidar model_0030_2 1 "${target}") & p1=$!
    for p in "$p0" "$p1"; do wait "$p" || failed=1; done
  fi
  (( failed == 0 ))
}

status "adaptive sensor queue start layout=${SERVER_LAYOUT}; Camera/LiDAR share one epoch target"
wait_for_initial camera model_0030_1 & scout_camera=$!
wait_for_initial lidar model_0030_1 & scout_lidar=$!
wait "${scout_camera}"; wait "${scout_lidar}"

camera_target=$(suggest_target "${RUN}/train/camera/model_0030_1/history.json" 2>>"${RUN}/logs/adaptive_epoch_monitor.log")
lidar_target=$(suggest_target "${RUN}/train/lidar/model_0030_1/history.json" 2>>"${RUN}/logs/adaptive_epoch_monitor.log")
target=${FIXED_SENSOR_EPOCHS}
printf '%s\n' "${target}" > "${RUN}/ADAPTIVE_SENSOR_TARGET_EPOCHS"
status "diagnostic suggestion camera=${camera_target} lidar=${lidar_target}; user-fixed common_target=${target}"

run_layout_to_target "${target}"

{
  printf 'adaptive_sensor_epoch_monitor=complete\n'
  printf 'sensor_epochs=%s_fixed_for_all_camera_and_lidar_members\n' "${target}"
  printf 'adaptive_extension=disabled_by_user\n'
} >> "${RUN}/pipeline_manifest.txt"

status "all six sensor adapters complete at common target=${target}; replacing stopped original pipeline"
for p in ${ORIGINAL_QUEUE_PIDS} "${PIPELINE_PID}"; do kill -KILL "${p}" 2>/dev/null || true; done
status "original pipeline terminated; external supervisor will restart cache/vehicle stages"
