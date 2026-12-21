#!/usr/bin/env bash
set -euo pipefail

ssh -T -o BatchMode=yes -o ConnectTimeout=7 gist 'python3 -' <<'PY'
import json
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

run = Path('/home/jovyan/dataset/byeongjae/runs/lincoln_p6_lidar_signed_delta2_post_v1_20261016')
camera = Path('/home/jovyan/dataset/byeongjae/runs/lincoln_camera_plucker6_sensor_post_v1_20261013/train/camera')
models = ('model_0030_1', 'model_0030_0', 'model_0030_2')

def last_history(stage, model):
    path = run / 'train' / stage / model / 'history.json'
    try:
        rows = json.loads(path.read_text())
        row = rows[-1]
        val = row.get('val', {})
        return len(rows), row.get('selection_value'), val
    except Exception:
        return 0, None, {}

def fmt(value):
    return '-' if value is None else f'{float(value):.6f}'

status = (run / 'STATUS').read_text().strip() if (run / 'STATUS').exists() else 'WAITING'
print('Lincoln P6 + Signed D/O Delta2 LiDAR — GIST TRAINING')
print('Updated:', datetime.now(timezone(timedelta(hours=9))).strftime('%Y-%m-%d %H:%M:%S KST'))
print('ORDER   fixed Camera P6 -> LiDAR signed delta2 -> Post -> B2D220')
print('DATA    paired Lincoln 4 Hz | D/O only builds 2-channel training targets | SE(3) OFF')
print('STATE  ', status)
print()
print('MODEL          CAMERA P6      LIDAR SIGNED DELTA2                          POST')
for model in models:
    camera_ok = (camera / model / 'TRAIN_COMPLETE').exists()
    le, ls, lv = last_history('lidar', model)
    pe, ps, pv = last_history('post', model)
    lidar_done = (run / 'train' / 'lidar' / model / 'TRAIN_COMPLETE').exists()
    post_done = (run / 'train' / 'post' / model / 'TRAIN_COMPLETE').exists()
    lidar_text = (
        f"{'DONE' if lidar_done else 'RUN ':4} e{le:02d} sel={fmt(ls)} "
        f"dD={fmt(lv.get('lidar_delta_density'))} "
        f"dO={fmt(lv.get('lidar_delta_occupancy'))}"
    )
    post_text = f"{'DONE' if post_done else 'RUN ':4} e{pe:02d} sel={fmt(ps)} val={fmt(pv.get('loss'))}"
    print(f"{model:13}  {'FIXED' if camera_ok else 'MISS ':6}         {lidar_text:72} {post_text}")

print('\nLIVE')
for stage in ('lidar', 'post'):
    values = []
    for model in models:
        path = run / 'logs' / f'{stage}_{model}.log'
        try:
            lines = path.read_text(errors='replace').splitlines()
            line = next((x for x in reversed(lines) if f'stage={stage} epoch=' in x and ' batch=' in x), '-')
        except Exception:
            line = '-'
        values.append(f'{model[-1]}:{line.split("phase=", 1)[-1] if line != "-" else "-"}')
    print(f'{stage.upper():7}', ' | '.join(values))

try:
    gpu = subprocess.check_output(
        ['nvidia-smi', '--query-gpu=index,utilization.gpu,memory.used', '--format=csv,noheader,nounits'],
        text=True,
    ).strip().replace('\n', ' | ')
except Exception:
    gpu = '-'
print('\nGPU    ', gpu)
print('Ctrl-C: dashboard only; remote pipeline continues')
PY
