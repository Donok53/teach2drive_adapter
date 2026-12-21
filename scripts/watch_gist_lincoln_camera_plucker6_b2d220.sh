#!/usr/bin/env bash
set -u

REFRESH_SEC=${REFRESH_SEC:-5}
ONCE=${ONCE:-0}
# When invoked by the external `watch` command stdout is a pipe, not a TTY.
# Emit one snapshot in that case so `watch` can perform the refresh itself.
if [[ ! -t 1 ]]; then
  ONCE=1
fi
RUN=${RUN:-/home/jovyan/dataset/byeongjae/runs/eval_lincoln_camera_plucker6_sensor_post_b2d220_gist_20261014}
TRAIN=${TRAIN:-/home/jovyan/dataset/byeongjae/runs/lincoln_camera_plucker6_sensor_post_v1_20261013}
REFERENCE=/home/jovyan/dataset/byeongjae/runs/eval_bench2drive_tfv5_lincoln_paired_sensor_post_220_gist_4gpu_20260915
NATIVE=/home/jovyan/dataset/byeongjae/runs/eval_bench2drive_native_lincoln_tfpp_canonical_220_4gpu_seed0_20260826/results/merged_policy_preserving_clean220.json
DASH_TITLE=${DASH_TITLE:-Lincoln Camera P6 + LiDAR Distribution2 + Post — Bench2Drive220 GIST}
ARCH_LABEL=${ARCH_LABEL:-Camera Plucker-6D + LiDAR density/occupancy + Post | native PID}

if [[ "${ONCE}" != 1 ]]; then
  printf '\033[?25l'
  trap 'printf "\033[?25h\n"' EXIT INT TERM
fi

first=1
while true; do
  printf -v remote_cmd 'python3 - %q %q %q %q %q %q' \
    "${RUN}" "${TRAIN}" "${REFERENCE}" "${NATIVE}" \
    "${DASH_TITLE}" "${ARCH_LABEL}"
  output=$(ssh -T -o BatchMode=yes -o ConnectTimeout=7 gist "${remote_cmd}" 2>/dev/null <<'PY'
from datetime import datetime, timedelta, timezone
from pathlib import Path
import csv
import json
import re
import subprocess
import sys

run, train, reference, native_file = map(Path, sys.argv[1:5])
dash_title, arch_label = sys.argv[5:7]
now = datetime.now(timezone.utc)
kst = timezone(timedelta(hours=9))
models = ('model_0030_1', 'model_0030_0', 'model_0030_2')

def fields(path):
    try:
        return dict(x.split('=', 1) for x in path.read_text(errors='replace').splitlines() if '=' in x)
    except OSError:
        return {}

def load_rows(root):
    rows = {}
    for summary in root.glob('summary_gpu*.tsv'):
        try:
            with summary.open(newline='') as handle:
                for row in csv.DictReader(handle, delimiter='\t'):
                    if row.get('mission'):
                        rows[row['mission']] = row
        except OSError:
            pass
    return rows

def load_native(path, task_file, fallback_keys):
    try:
        records = json.loads(path.read_text())['_checkpoint']['records']
    except (OSError, KeyError, json.JSONDecodeError):
        return {}
    try:
        task_keys = [line.split('\t', 1)[0] for line in task_file.read_text().splitlines() if line.strip()]
    except OSError:
        # The queued run has no panel yet.  The completed reference summary
        # contains the same official B2D220 mission keys and is sufficient to
        # map the native evaluator's RouteScenario IDs before launch.
        task_keys = list(fallback_keys)
    suffix_to_key = {key.rsplit('_r', 1)[-1]: key for key in task_keys}
    rows = {}
    for record in records:
        match = re.search(r'RouteScenario_(\d+)', str(record.get('route_id', '')))
        if not match or match.group(1) not in suffix_to_key:
            continue
        scores = record.get('scores', {})
        ds = float(scores.get('score_composed', 0.0))
        rc = float(scores.get('score_route', 0.0))
        rows[suffix_to_key[match.group(1)]] = {
            'score_composed': ds,
            'score_route': rc,
            'outcome': 'PASS' if ds >= 99.999 and rc >= 99.999 else 'FAIL',
        }
    return rows

def score(rows, keys):
    if not keys:
        return None
    ds = sum(float(rows[k]['score_composed']) for k in keys) / len(keys)
    rc = sum(float(rows[k]['score_route']) for k in keys) / len(keys)
    passed = sum(rows[k].get('outcome') == 'PASS' for k in keys)
    return ds, rc, 100.0 * passed / len(keys), passed

ready = sum((train / 'train' / 'post' / m / 'TRAIN_COMPLETE').exists() for m in models)
current = load_rows(run)
ref = load_rows(reference)
native = load_native(native_file, run / 'panel' / 'tasks.tsv', ref)
keys = sorted(current)
same = sorted(set(current) & set(ref))
same_native = sorted(set(current) & set(native))
cur_score = score(current, keys)
same_cur = score(current, same)
same_ref = score(ref, same)
same_native_cur = score(current, same_native)
same_native_ref = score(native, same_native)
ref_full = score(ref, sorted(ref))
native_full = score(native, sorted(native))
n = len(current)

if (run / 'ALL_EVAL_COMPLETE').exists() or n >= 220:
    state = 'DONE'
elif (run / 'EVAL_STARTED').exists():
    state = 'RUNNING'
else:
    state = f'QUEUED — waiting Post training ({ready}/3 complete)'

valid_times = [p.stat().st_mtime for p in (run / 'queue' / 'done').glob('*.done')
               if fields(p).get('result') == 'valid']
rate = eta = None
if len(valid_times) >= 4 and max(valid_times) > min(valid_times):
    rate = (len(valid_times) - 1) * 3600 / (max(valid_times) - min(valid_times))
    eta = (220 - n) / max(rate, 1e-9)

print(dash_title)
print('Updated:', now.astimezone(kst).strftime('%Y-%m-%d %H:%M:%S KST'))
print('SETUP   Lincoln MKZ 2020 | shifted RGB+LiDAR | official TFv5×3')
print('ARCH   ', arch_label)
print('ENV     official B2D220 | CARLA 0.9.15 | Epic | 10 FPS | seed 0 | timeout 7200s')
print('STATE  ', state)
filled = min(28, int(28 * n / 220))
print(f"PROGRESS [{'#' * filled}{'-' * (28 - filled)}] {n}/220 ({100*n/220:5.1f}%)")
if cur_score:
    print(f'SCORE   CURRENT {cur_score[0]:6.2f}/{cur_score[1]:6.2f}/{cur_score[2]:6.2f}% DS/RC/SR')
else:
    print('SCORE   CURRENT      -  /   -  /   -    DS/RC/SR')
if ref_full:
    print(f'REF     V1 10D/8D {ref_full[0]:6.2f}/{ref_full[1]:6.2f}/{ref_full[2]:6.2f}% full 220 | paired Lincoln data')
if native_full:
    print(f'REF     NATIVE   {native_full[0]:6.2f}/{native_full[1]:6.2f}/{native_full[2]:6.2f}% full 220 | canonical sensors')
if same:
    print(f'SAME    N={len(same):3d} CURRENT  {same_cur[0]:6.2f}/{same_cur[1]:6.2f}/{same_cur[2]:6.2f}%')
    print(f'        N={len(same):3d} V1 10D   {same_ref[0]:6.2f}/{same_ref[1]:6.2f}/{same_ref[2]:6.2f}% '
          f'| CUR-V1 {same_cur[0]-same_ref[0]:+6.2f}/{same_cur[1]-same_ref[1]:+6.2f}/{same_cur[2]-same_ref[2]:+6.2f}p')
if same_native:
    print(f'        N={len(same_native):3d} NATIVE   {same_native_ref[0]:6.2f}/{same_native_ref[1]:6.2f}/{same_native_ref[2]:6.2f}% '
          f'| CUR-NAT {same_native_cur[0]-same_native_ref[0]:+6.2f}/{same_native_cur[1]-same_native_ref[1]:+6.2f}/{same_native_cur[2]-same_native_ref[2]:+6.2f}p')
if state == 'DONE':
    print('ETA     complete')
elif eta is not None:
    end = now.astimezone(kst) + timedelta(hours=eta)
    print(f'ETA     {rate:4.1f} routes/h | {eta:4.1f}h / {end:%m-%d %H:%M} KST')
else:
    if state == 'RUNNING':
        print('ETA     waiting for first completed routes')
    else:
        print('ETA     starts automatically after training')

print('\nACTIVE ROUTES — elapsed | V1 DS/RC/PF | NATIVE DS/RC/PF')
active = []
for claim in (run / 'queue' / 'claims').glob('*.claim'):
    if (run / 'queue' / 'done' / f'{claim.stem}.done').exists():
        continue
    data = fields(claim)
    age = max(0, int(now.timestamp() - claim.stat().st_mtime))
    active.append((int(data.get('gpu', -1)), claim.stem, age))
if not active:
    print('- no active route')
for gpu, key, age in sorted(active):
    row = ref.get(key)
    native_row = native.get(key)
    rhs = '-' if row is None else f"{float(row['score_composed']):5.1f}/{float(row['score_route']):5.1f}/{row.get('outcome','-')[:1]}"
    nat = '-' if native_row is None else f"{float(native_row['score_composed']):5.1f}/{float(native_row['score_route']):5.1f}/{native_row.get('outcome','-')[:1]}"
    print(f'GPU{gpu} {key:<24} {age//60:3d}m{age%60:02d}s | {rhs} | {nat}')

print('\nRECENT RESULTS — CURRENT | V1 | NATIVE DS/RC/PF')
recent = []
for key, row in current.items():
    done = run / 'queue' / 'done' / f'{key}.done'
    recent.append((done.stat().st_mtime if done.exists() else 0, key, row))
if not recent:
    print('- no completed route')
for _, key, row in sorted(recent, reverse=True)[:4]:
    rhs_row = ref.get(key)
    native_row = native.get(key)
    lhs = f"{float(row['score_composed']):5.1f}/{float(row['score_route']):5.1f}/{row.get('outcome','-')[:1]}"
    rhs = '-' if rhs_row is None else f"{float(rhs_row['score_composed']):5.1f}/{float(rhs_row['score_route']):5.1f}/{rhs_row.get('outcome','-')[:1]}"
    nat = '-' if native_row is None else f"{float(native_row['score_composed']):5.1f}/{float(native_row['score_route']):5.1f}/{native_row.get('outcome','-')[:1]}"
    print(f'{key:<26} {lhs} | {rhs} | {nat}')
try:
    raw = subprocess.check_output(
        ['nvidia-smi', '--query-gpu=index,utilization.gpu,memory.used', '--format=csv,noheader'],
        text=True)
    print('\nGPU     ' + ' | '.join(x.strip().replace(' %,', '%').replace(' MiB', 'MiB') for x in raw.splitlines()))
except Exception:
    pass
print('Ctrl-C: dashboard only; remote training/evaluation continues')
PY
  )
  if [[ "${ONCE}" == 1 ]]; then
    printf '%s\n' "${output}"
    break
  fi
  if [[ "${first}" == 1 ]]; then
    printf '\033[2J\033[H%s\033[J' "${output}"
    first=0
  else
    printf '\033[H%s\033[J' "${output}"
  fi
  sleep "${REFRESH_SEC}"
done
