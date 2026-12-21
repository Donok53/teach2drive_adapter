#!/usr/bin/env bash
set -euo pipefail

HOME_ROOT=/home/jovyan
DATA_ROOT=${HOME_ROOT}/dataset/byeongjae
ADAPTER_ROOT=${HOME_ROOT}/teach2drive/workspace/teach2drive_adapter_tesla_helper_20260826
B2D_ROOT=${HOME_ROOT}/teach2drive/workspace/carla_garage/Bench2Drive
RUN_DIR=${DATA_ROOT}/runs/eval_bench2drive_tfv5_tesla_shifted_camera_canonical_lidar_se3_220_gist_2gpu_20260828
QUEUE=${RUN_DIR}/queue
CURRENT=${DATA_ROOT}/runs/eval_bench2drive_tfv5_tesla_shifted_se3_rescue102_gist_4gpu_20260828
WAIT_LOG=${RUN_DIR}/wait_for_shifted_lidar_eval.log

mkdir -p "${QUEUE}/routes" "${QUEUE}/claims" "${QUEUE}/done" "${QUEUE}/attempts" "${RUN_DIR}/logs"
python3 - "${B2D_ROOT}" "${QUEUE}" <<'PY'
import sys
from pathlib import Path
import xml.etree.ElementTree as ET
b2d, queue = Path(sys.argv[1]), Path(sys.argv[2])
rows = []
for shard in range(4):
    source = b2d / "leaderboard" / "data" / f"bench2drive220_{shard}_tfpp_traj.xml"
    tree = ET.parse(source)
    root = tree.getroot()
    for ordinal, route in enumerate(root.findall("route")):
        route_id = route.attrib["id"]
        key = f"s{shard}_n{ordinal:02d}_r{route_id}"
        out = queue / "routes" / f"{key}.xml"
        new_root = ET.Element(root.tag, root.attrib)
        new_root.append(route)
        ET.ElementTree(new_root).write(out, encoding="utf-8", xml_declaration=True)
        rows.append((key, str(out)))
if len(rows) != 220:
    raise SystemExit(f"expected 220 routes, got {len(rows)}")
(queue / "tasks.tsv").write_text("".join(f"{k}\t{p}\n" for k, p in rows))
PY

cat > "${RUN_DIR}/MANIFEST.txt" <<EOF
condition=TFv5 official all_towns ensemble + Tesla Model 3 + shifted front camera + canonical roof LiDAR + v3 checkpoint-specific SE(3) adapters
routes=Bench2Drive220, exactly 220 routes
scheduling=shared dynamic one-route queue on GIST GPU2/GPU3
valid_policy_failure=count exactly once; do not rerun
infrastructure_failure_without_record=retry
sensor_rig=${ADAPTER_ROOT}/configs/tesla_shifted_camera_canonical_lidar.json
queued=$(date --iso-8601=seconds)
EOF

until [[ -f "${CURRENT}/SHARD0_COMPLETE" && -f "${CURRENT}/SHARD1_COMPLETE" && \
         -f "${CURRENT}/SHARD2_COMPLETE" && -f "${CURRENT}/SHARD3_COMPLETE" ]]; do
  printf '[%s] waiting: current shifted-LiDAR evaluation must complete first\n' \
    "$(date --iso-8601=seconds)" >> "${WAIT_LOG}"
  sleep 30
done
while tmux has-session -t =b2d_tesla_rescue_gpu2 2>/dev/null || \
      tmux has-session -t =b2d_tesla_rescue_gpu3 2>/dev/null; do sleep 15; done
while (( $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 2 | tr -d ' ') > 1000 || \
         $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 3 | tr -d ' ') > 1000 )); do sleep 20; done

tmux has-session -t =b2d_canonical_lidar_gpu2 2>/dev/null || \
  tmux new-session -d -s b2d_canonical_lidar_gpu2 \
  "bash '${ADAPTER_ROOT}/scripts/run_tesla_canonical_lidar_b2d_queue_worker_gist.sh' 2 36500 56500"
tmux has-session -t =b2d_canonical_lidar_gpu3 2>/dev/null || \
  tmux new-session -d -s b2d_canonical_lidar_gpu3 \
  "bash '${ADAPTER_ROOT}/scripts/run_tesla_canonical_lidar_b2d_queue_worker_gist.sh' 3 36700 56700"
date --iso-8601=seconds > "${RUN_DIR}/STARTED"
