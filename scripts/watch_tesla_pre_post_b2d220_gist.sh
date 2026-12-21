#!/usr/bin/env bash
set -u

RUN=${RUN:-/home/jovyan/dataset/byeongjae/runs/eval_bench2drive_tfv5_tesla_shifted_se3_pre_post_220_gist_4gpu_20260831}
PANEL=${PANEL:-${RUN}/panel}
TOTAL=${TOTAL:-220}

valid=$(grep -l '^result=valid$' "${RUN}"/queue/done/*.done 2>/dev/null | wc -l)
infra=$(grep -l '^result=infra_exhausted$' "${RUN}"/queue/done/*.done 2>/dev/null | wc -l)
active=$(find "${RUN}/queue/claims" -maxdepth 1 -type f -name '*.claim' 2>/dev/null | wc -l)
pending=$((TOTAL - valid - infra - active))

printf 'Tesla pre_post — Bench2Drive220 (Tesla + shifted camera/LiDAR)\n'
printf 'Updated: %s\n\n' "$(TZ=Asia/Seoul date '+%Y-%m-%d %H:%M:%S KST')"
printf 'PROGRESS  valid %3d/%d | active %d | pending %3d | infra %d\n' \
  "${valid}" "${TOTAL}" "${active}" "${pending}" "${infra}"

tail -q -n +2 "${RUN}"/summary_gpu*.tsv 2>/dev/null |
  awk -F '\t' '
    NF >= 13 && !seen[$1]++ {
      n++; ds += $11; rc += $9; penalty += $10
      pass += ($7 == "PASS")
      abnormal += ($8 != "Completed")
    }
    END {
      if (n) {
        printf "SCORES    DS %.2f | RC %.2f | penalty %.4f | PASS %d/%d | abnormal %d\n", \
          ds/n, rc/n, penalty/n, pass, n, abnormal
      } else {
        print "SCORES    waiting for first valid result"
      }
    }'

printf '\n%-4s %-9s %-24s %-8s %-29s %-7s %-8s\n' \
  GPU STATE ROUTE TOWN SCENARIO TRY LOG_AGE
now=$(date +%s)
for gpu in 0 1 2 3; do
  claim=$(grep -l "^gpu=${gpu}$" "${RUN}"/queue/claims/*.claim 2>/dev/null | head -1)
  if [[ -z "${claim}" ]]; then
    printf '%-4s %-9s %-24s %-8s %-29s %-7s %-8s\n' "${gpu}" IDLE - - - - -
    continue
  fi
  key=$(basename "${claim}" .claim)
  attempt=$(cat "${RUN}/queue/attempts/${key}.count" 2>/dev/null || printf -- '-')
  route=$(awk -F '\t' -v key="${key}" '$1 == key {print $2}' "${PANEL}/tasks.tsv")
  town=$(grep -o 'town="[^"]*"' "${route}" 2>/dev/null | head -1 | cut -d'"' -f2)
  scenario=$(grep -o '<scenario[^>]*type="[^"]*"' "${route}" 2>/dev/null |
    head -1 | sed -n 's/.*type="\([^"]*\)".*/\1/p')
  log="${RUN}/attempts/${key}.attempt${attempt}.gpu${gpu}.log"
  modified=$(stat -c %Y "${log}" 2>/dev/null || printf '0')
  age=$((now - modified))
  if grep -qE 'Setting up the agent|Game time' "${log}" 2>/dev/null; then
    state=RUN
  elif grep -q 'Loading the world' "${log}" 2>/dev/null; then
    state=LOADING
  else
    state=STARTING
  fi
  printf '%-4s %-9s %-24s %-8s %-29s %-7s %6ss\n' \
    "${gpu}" "${state}" "${key}" "${town:--}" "${scenario:--}" "${attempt}" "${age}"
done

printf '\nGPU USAGE\n'
nvidia-smi --query-gpu=index,memory.used,utilization.gpu \
  --format=csv,noheader,nounits 2>/dev/null |
  awk -F ', *' '{printf "GPU%s  %5s MiB  %3s%%\n", $1, $2, $3}'

printf '\nRECENT RESULTS\n'
find "${RUN}/queue/done" -maxdepth 1 -type f -name '*.done' -printf '%T@ %f\n' 2>/dev/null |
  sort -nr | head -8 | while read -r _ name; do
    key=${name%.done}
    row=$(grep -h -m1 "^${key}"$'\t' "${RUN}"/summary_gpu*.tsv 2>/dev/null || true)
    if [[ -n "${row}" ]]; then
      awk -F '\t' '{printf "%-24s DS=%6.2f RC=%6.2f PEN=%6.3f %-5s %s\n", $1,$11,$9,$10,$7,$8}' <<< "${row}"
    else
      printf '%-24s INFRA_EXHAUSTED\n' "${key}"
    fi
  done

printf '\nCtrl-C: dashboard only; evaluation continues in tmux\n'
