#!/usr/bin/env bash
set -u

RUN=/home/jovyan/dataset/byeongjae/runs/pdm_lite_tesla_paired_rgb_dual_lidar_8town_3h_collect
LOG=${RUN}/carla_watchdog.log

mkdir -p "${RUN}"
exec >> "${LOG}" 2>&1
echo "[$(date --iso-8601=seconds)] watchdog start"

while true; do
  for gpu in 0 1 2 3; do
    port=$((35100 + gpu * 200))
    claim=$(find "${RUN}/queue/claims" -maxdepth 1 -name 'route_*.claim' \
      -exec grep -l "^gpu=${gpu}$" {} + 2>/dev/null | head -1)
    [[ -n "${claim}" ]] || continue
    route=${claim##*route_}
    route=${route%.claim}
    route_num=$((10#${route}))
    carla_log=${RUN}/logs/carla_gpu${gpu}_route${route}.log
    [[ -f "${carla_log}" ]] || continue
    fatal=0
    if grep -aqE \
      'Signal 11 caught|GameThread timed out waiting for RenderThread|Engine crash handling finished' \
      "${carla_log}"; then
      fatal=1
    else
      worker_log=${RUN}/worker_gpu${gpu}.log
      if [[ -f "${worker_log}" ]]; then
        last_update=$(stat -c %Y "${worker_log}" 2>/dev/null || echo 0)
        now=$(date +%s)
        if (( now - last_update >= 360 )); then
          fatal=1
          echo "[$(date --iso-8601=seconds)] gpu=${gpu} route=${route_num} no evaluator progress for $((now - last_update))s"
        fi
      fi
    fi
    (( fatal )) || continue
    pid=$(pgrep -f \
      "timeout .*PORT=${port} .*ROUTES_SUBSET=${route_num} .*collect_autocarla_server.sh" \
      2>/dev/null | head -1)
    if [[ -n "${pid}" ]]; then
      echo "[$(date --iso-8601=seconds)] gpu=${gpu} route=${route_num} fatal CARLA; terminate attempt pid=${pid}"
      kill -TERM "${pid}" 2>/dev/null || true
    fi
  done
  sleep 10
done
