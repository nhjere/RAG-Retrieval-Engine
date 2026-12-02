#!/usr/bin/env bash
# Runs the full benchmark and makes the speedup graphs.
# Usage (from anywhere):  bash benchmark/run.sh
# Options via environment: DATASETS="small medium"  REPEAT=5  THREADS=2,4,6,8,12  NPROBE=16
set -euo pipefail

cd "$(dirname "$0")/.."          # proj3/
DATASETS=${DATASETS:-"small medium"}
REPEAT=${REPEAT:-5}
THREADS=${THREADS:-2,4,6,8,12}
NPROBE=${NPROBE:-16}

go build -o bin/search ./cmd/search
mkdir -p benchmark/results

for d in $DATASETS; do
  if [ ! -f "data/$d/passages.fbin" ]; then
    echo "missing data/$d (download it from the link in the report, or run python3 scripts/embed.py)"
    exit 1
  fi
  echo "=== $d ==="
  ./bin/search -data "data/$d" -mode bench -nprobe "$NPROBE" -repeat "$REPEAT" \
    -threadlist "$THREADS" -out "benchmark/results/$d.csv"
done

python3 benchmark/plot.py
