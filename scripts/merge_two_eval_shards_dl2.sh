#!/usr/bin/env bash
set -euo pipefail

SHARD0_ROOT=${SHARD0_ROOT:?Set SHARD0_ROOT}
SHARD1_ROOT=${SHARD1_ROOT:?Set SHARD1_ROOT}
OUTPUT_ROOT=${OUTPUT_ROOT:?Set OUTPUT_ROOT}
PID0=${PID0:?Set PID0}
PID1=${PID1:?Set PID1}

mkdir -p "${OUTPUT_ROOT}"
while kill -0 "${PID0}" 2>/dev/null || kill -0 "${PID1}" 2>/dev/null; do
  sleep 30
done

python3 - "${SHARD0_ROOT}/summary.tsv" "${SHARD1_ROOT}/summary.tsv" \
  "${OUTPUT_ROOT}/summary.tsv" <<'PY'
import csv
import sys
from pathlib import Path

source_paths = [Path(sys.argv[1]), Path(sys.argv[2])]
output_path = Path(sys.argv[3])
rows = []
fieldnames = None
for path in source_paths:
    if not path.is_file():
        raise SystemExit(f"missing shard summary: {path}")
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if fieldnames is None:
            fieldnames = reader.fieldnames
        elif reader.fieldnames != fieldnames:
            raise SystemExit(f"summary columns differ: {path}")
        rows.extend(reader)

rows.sort(key=lambda row: int(row["index"]))
indices = [int(row["index"]) for row in rows]
if indices != list(range(20)):
    raise SystemExit(f"expected indices 0..19, got {indices}")

with output_path.open("w", encoding="utf-8", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t")
    writer.writeheader()
    writer.writerows(rows)
PY

touch "${OUTPUT_ROOT}/MERGE_COMPLETE"
