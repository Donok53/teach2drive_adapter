#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-/home/jovyan/dataset/byeongjae}
CODE=${CODE:-/home/jovyan/teach2drive/workspace/teach2drive_adapter_tesla_helper_20260826}
QUEUE=${ROOT}/runs/pdm_lite_tesla_paired_rgb_dual_lidar_8town_3h_collect/queue
TARGET_FRAMES=${TARGET_FRAMES:-43200}
POLL_SEC=${POLL_SEC:-30}
WAIT_LOG=${ROOT}/runs/tesla_ensemble_joint_rgb_lidar_se3_policy_v1_20260829/wait.log

mkdir -p "$(dirname "${WAIT_LOG}")"
while true; do
  done_count=$(find "${QUEUE}/done" -maxdepth 1 -name 'route_*.done' 2>/dev/null | wc -l)
  frame_count=$(python3 - "${QUEUE}" <<'PY'
import sys
from pathlib import Path
queue = Path(sys.argv[1])
frames = 0
for marker in (queue / "done").glob("route_*.done"):
    try:
        fields = dict(x.split("=", 1) for x in marker.read_text().splitlines() if "=" in x)
        if "frames" in fields:
            frames += int(fields["frames"])
        else:
            frames += len(list((Path(fields["data"]) / "measurements").glob("*.json.gz")))
    except Exception:
        pass
print(frames)
PY
  )
  active_count=$(find "${QUEUE}/claims" -maxdepth 1 -name 'route_*.claim' 2>/dev/null | wc -l)
  printf '[%s] waiting for paired collection routes=%s frames=%s/%s active=%s\n' \
    "$(date --iso-8601=seconds)" "${done_count}" "${frame_count}" "${TARGET_FRAMES}" \
    "${active_count}" >> "${WAIT_LOG}"
  if (( frame_count >= TARGET_FRAMES && active_count == 0 )); then break; fi
  sleep "${POLL_SEC}"
done

exec bash "${CODE}/scripts/run_tesla_joint_rgb_lidar_se3_train_gist.sh"
