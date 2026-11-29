#!/usr/bin/env bash
# Phase 3 evaluation (no training) of every trained (method, seed) in OUT, PARALLEL at a time,
# followed by the aggregate analysis. Completed runs (phase3_meta.json with the same settings) are skipped.
#
#   PYTHON=.venv/Scripts/python.exe OUT=runs/screen_hopper METHODS="nominal dr oracle history_mlp rma" \
#     SEEDS="1 2 3 4 5 6 7 8 9 10" EPISODES=10 PARALLEL=8 bash scripts/phase3.sh
# rma_true_z is evaluated automatically inside every rma job.
# ANALYZE=0 skips the final analyze_phase3.py call (e.g. when methods from several roots are analysed
# together afterwards with analyze_phase3.py --import).
set -euo pipefail
OUT=${OUT:?set OUT}
METHODS=${METHODS:-"nominal dr oracle history_mlp rma"}
SEEDS=${SEEDS:-"1 2 3 4 5 6 7 8 9 10"}
EPISODES=${EPISODES:-10}
T0=${T0:-300}
CHANGE_VALUE=${CHANGE_VALUE:-0.3}
PARALLEL=${PARALLEL:-1}
PYTHON=${PYTHON:-python}
ANALYZE=${ANALYZE:-1}
cd "$(dirname "$0")/.."
mkdir -p "$OUT/logs"
export OUT EPISODES T0 CHANGE_VALUE PYTHON

for m in $METHODS; do for s in $SEEDS; do echo "$m $s"; done; done \
  | xargs -P "$PARALLEL" -L 1 bash -c '
      m=$0; s=$1; d="$OUT/$m/seed_$s"
      if [[ ! -f "$d/model.pt" ]]; then echo "missing model: $d" >&2; exit 255; fi
      "$PYTHON" scripts/phase3_eval.py --run-dir "$d" --episodes "$EPISODES" --t0 "$T0" \
          --change-value "$CHANGE_VALUE" >> "$OUT/logs/phase3_${m}_seed${s}.log" 2>&1
      echo "phase3 done: $m seed $s"'

[[ $ANALYZE == 0 ]] && exit 0
analysis_methods=""
for m in $METHODS; do analysis_methods="$analysis_methods $m"; [[ $m == rma ]] && analysis_methods="$analysis_methods rma_true_z"; done
"$PYTHON" scripts/analyze_phase3.py --root "$OUT" --methods $analysis_methods
