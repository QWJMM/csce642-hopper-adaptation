#!/usr/bin/env bash
# Train DR and Oracle with random single-actuator drops (train_hopper_actuator_drop.py), PARALLEL
# runs at a time. Completed runs (model.pt + static.csv) are skipped; an incomplete run directory
# (e.g. from an interrupted job) stops the script -- move it away and start again.
#
#   PYTHON=.venv/Scripts/python.exe PARALLEL=10 bash scripts/report/run_actuator_drop.sh
#
# Logs: $OUT/logs/<method>_seed<k>.log
set -euo pipefail
cd "$(dirname "$0")/../.."
PYTHON=${PYTHON:-.venv/Scripts/python.exe}
OUT=${OUT:-runs/actuator_drop_training}
PARALLEL=${PARALLEL:-10}
METHODS=${METHODS:-"dr oracle"}
SEEDS=${SEEDS:-"1 2 3 4 5 6 7 8 9 10"}
mkdir -p "$OUT/logs"
export PYTHON OUT

for m in $METHODS; do for s in $SEEDS; do
  d="$OUT/$m/seed_$s"
  if [[ -d "$d" && ! ( -f "$d/model.pt" && -f "$d/static.csv" ) ]]; then
    echo "incomplete run directory $d: move it away first" >&2; exit 1
  fi
done; done

for m in $METHODS; do for s in $SEEDS; do echo "$m $s"; done; done \
  | xargs -P "$PARALLEL" -L 1 bash -c '
      m=$0; s=$1; d="$OUT/$m/seed_$s"
      if [[ -f "$d/model.pt" && -f "$d/static.csv" ]]; then echo "skip (done): $m seed $s"; exit 0; fi
      echo "start: $m seed $s ($(date +%H:%M))"
      if "$PYTHON" scripts/report/train_hopper_actuator_drop.py --repo . --out "$OUT" --method "$m" --seed "$s" \
           > "$OUT/logs/${m}_seed${s}.log" 2>&1; then
        echo "done: $m seed $s ($(date +%H:%M)) $(tail -1 "$OUT/logs/${m}_seed${s}.log")"
      else
        echo "FAILED: $m seed $s, see $OUT/logs/${m}_seed${s}.log" >&2; exit 255
      fi'

echo "all runs finished: $(ls "$OUT"/*/seed_*/static.csv | wc -l) of $(( $(echo $METHODS | wc -w) * $(echo $SEEDS | wc -w) ))"
