#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-/home/jovyan/dataset/byeongjae}
CODE=${CODE:-/home/jovyan/teach2drive/workspace/teach2drive_adapter_tesla_helper_20260826}
PY=${PY:-/home/jovyan_venv/.venv/torch2.3.0-py3.10-cuda11.8/bin/python}
SOURCE_RUN=${SOURCE_RUN:-${ROOT}/runs/eval_lincoln_camera10_lidar2_post_b2d220_gist_20261014}
TRAIN_RUN=${TRAIN_RUN:-${ROOT}/runs/lincoln_camera10_lidar2_post_v1_20261014}
RUN_DIR=${RUN_DIR:-${ROOT}/runs/eval_lincoln_camera10_lidar2_post_tickruntime13_rescue_gist_20261015}
WORKER=${WORKER:-${CODE}/scripts/run_lincoln_camera_plucker6_dev20_worker.sh}
GPU=${GPU:-0}
PORT=${PORT:-57000}
TM_PORT=${TM_PORT:-62000}

mkdir -p "${RUN_DIR}/panel" "${RUN_DIR}/logs"
exec 9>"${RUN_DIR}/launcher.lock"
flock -n 9 || { echo "TickRuntime rescue already active"; exit 0; }
exec > >(tee -a "${RUN_DIR}/logs/launcher.log") 2>&1

"${PY}" - "${SOURCE_RUN}" "${RUN_DIR}/panel/tasks.tsv" <<'PY'
import csv
import sys
from pathlib import Path

source = Path(sys.argv[1])
output = Path(sys.argv[2])
tickruntime = set()
for summary in source.glob("summary_gpu*.tsv"):
    with summary.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            if row.get("status") == "Failed - TickRuntime":
                tickruntime.add(row["mission"])

if len(tickruntime) != 13:
    raise SystemExit(f"expected 13 TickRuntime routes, found {len(tickruntime)}")

selected = []
for line in (source / "panel/tasks.tsv").read_text(encoding="utf-8").splitlines():
    if not line.strip():
        continue
    key = line.split("\t", 1)[0]
    if key in tickruntime:
        selected.append(line)

if len(selected) != 13 or {line.split("\t", 1)[0] for line in selected} != tickruntime:
    raise SystemExit("source panel and TickRuntime summary do not match")
output.write_text("\n".join(selected) + "\n", encoding="utf-8")
print("TickRuntime rescue panel:")
for line in selected:
    print("  " + line.split("\t", 1)[0])
PY

sha256sum "${RUN_DIR}/panel/tasks.tsv" | awk '{print $1}' > "${RUN_DIR}/panel/PANEL_SHA256.txt"
test "$(awk 'NF {n++} END {print n+0}' "${RUN_DIR}/panel/tasks.tsv")" -eq 13
test -x "${WORKER}"
for model in model_0030_1 model_0030_0 model_0030_2; do
  test -s "${TRAIN_RUN}/train/post/${model}/best_model.pt"
done

cat > "${RUN_DIR}/PROTOCOL.txt" <<EOF
purpose=sequential rerun of the 13 Failed - TickRuntime routes from the completed Camera10D+LiDAR2D+Post B2D220 run
source_run=${SOURCE_RUN}
train_run=${TRAIN_RUN}
replacement_policy=keep source 220 immutable; use rescue results only for a separately reported corrected aggregate
vehicle=vehicle.lincoln.mkz_2020
sensors=shifted front camera + shifted roof LiDAR
policy=Camera delta10 + LiDAR density/occupancy + retrained Post, official TFv5 x3, native PID
environment=CARLA 0.9.15 Epic 10FPS seed0 timeout7200s
execution=single GPU, sequential routes
tasks=13
EOF

printf 'RUNNING\n' > "${RUN_DIR}/STATUS"
date --iso-8601=seconds > "${RUN_DIR}/STARTED"
set +e
env TRAIN_RUN="${TRAIN_RUN}" PANEL_DIR="${RUN_DIR}/panel" RUN_DIR="${RUN_DIR}" \
  EXPECTED_TASKS=13 MAX_INFRA_RETRIES=2 ROUTE_TIMEOUT_SEC=7200 PAPER_EVAL_MODE=1 \
  CARLA_SERVER_ARGS='-fps=10 -quality-level=Epic' CARLA_STARTUP_SLEEP=60 \
  EGO_VEHICLE_MODEL=vehicle.lincoln.mkz_2020 DISENTANGLED_STAGE=post \
  bash "${WORKER}" disentangled "${GPU}" "${PORT}" "${TM_PORT}"
rc=$?
set -e

valid=$(grep -l '^result=valid$' "${RUN_DIR}"/queue/done/*.done 2>/dev/null | wc -l)
if [[ "${valid}" -eq 13 ]]; then
  printf 'DONE\n' > "${RUN_DIR}/STATUS"
  date --iso-8601=seconds > "${RUN_DIR}/ALL_EVAL_COMPLETE"
  echo "[$(date --iso-8601=seconds)] TickRuntime rescue complete valid=13/13"
  exit 0
fi
printf 'INCOMPLETE valid=%s/13 worker_rc=%s\n' "${valid}" "${rc}" > "${RUN_DIR}/STATUS"
echo "TickRuntime rescue incomplete valid=${valid}/13 worker_rc=${rc}" >&2
exit 8
