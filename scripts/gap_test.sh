#!/usr/bin/env bash
# Phase 1 gap test: M0 (nominal) / M1 (dr) / M5 (oracle) x SEEDS on ENV_ID.
#
# Usage (defaults shown; override any variable on the command line):
#   ENV_ID=Hopper-v5 STEPS=2000000 SEEDS="1 2 3" NUM_ENVS=1 PARALLEL=3 OUT=runs/gap_test \
#       bash scripts/gap_test.sh
#
# Smoke test:
#   STEPS=20000 SEEDS="1" OUT=runs/smoke_test MAX_PARAMS=5 bash scripts/gap_test.sh
#
# Phase 2 methods (rma_true_z / rma_const_z are evaluated automatically for rma runs):
#   METHODS="nominal dr oracle history_mlp rma" ENV_ID=Hopper-v5 STEPS=2000000 OUT=runs/screen_hopper bash scripts/gap_test.sh
#
# Adding NEW methods to an existing OUT (old runs untouched; analysis over all of them):
#   METHODS="history_mlp rma" ANALYZE_METHODS="nominal dr oracle history_mlp rma" OUT=runs/screen_hopper ...
#
# Adding seeds to an existing OUT (completed runs are skipped; settings must match, see run_one.sh):
#   ENV_ID=Hopper-v5 SEEDS="1 2 3 4 5 6 7 8 9 10" STEPS=2000000 OUT=runs/screen_hopper bash scripts/gap_test.sh
#
# Wide range -- use a NEW output dir so the eval set matches:
#   GAIN_RANGE="0.1 1.5" MASS_RANGE="0.5 1.5" OUT=runs/headroom_2m/wide_gain_mass bash scripts/gap_test.sh
set -euo pipefail

export ENV_ID=${ENV_ID:-Hopper-v5}
export STEPS=${STEPS:-2000000}
export NUM_ENVS=${NUM_ENVS:-1}
export OUT=${OUT:-runs/gap_test}
export GAIN_RANGE=${GAIN_RANGE:-}   # e.g. "0.1 1.5"; empty = config default
export MASS_RANGE=${MASS_RANGE:-}   # e.g. "0.5 1.5" (scale of body mass + inertia); empty = config default
export MAX_PARAMS=${MAX_PARAMS:-}   # evaluate only the first K parameter sets (smoke tests)
export NUM_STEPS=${NUM_STEPS:-}     # PPO rollout length per env; empty = config default (2048)
export TARGET_KL=${TARGET_KL:-}     # PPO early stopping; empty = config default (0.02), "none" = off
export RMA_PHASE2_STEPS=${RMA_PHASE2_STEPS:-}  # rma only: requested phase-2 steps; empty = config (500k)
export ENCODER_LR=${ENCODER_LR:-}   # history_mlp only: encoder learning rate; empty = same as PPO
export PYTHON=${PYTHON:-python}
EXTRA_PAIRS=${EXTRA_PAIRS:-}        # extra comparisons for the analysis, e.g. "oracle_const:dr"
GAIN_THRESHOLD=${GAIN_THRESHOLD:-}  # analysis: split parameter sets by min(gain) < this (default 0.5)
ANALYZE_METHODS=${ANALYZE_METHODS:-}  # analysis: methods to include (default = METHODS); lets you add new
                                      # methods to an existing OUT and still compare against the old ones
SEEDS=${SEEDS:-"1 2 3"}
METHODS=${METHODS:-"nominal dr oracle"}
PARALLEL=${PARALLEL:-1}             # training runs executed at the same time

cd "$(dirname "$0")/.."
mkdir -p "$OUT/logs"

# 1) Shared evaluation parameter set: created once, never overwritten.
export PARAMS="$OUT/eval_params.json"
if [[ ! -f "$PARAMS" ]]; then
  gain_args=()
  if [[ -n "$GAIN_RANGE" ]]; then gain_args=(--gain-range $GAIN_RANGE); fi
  if [[ -n "$MASS_RANGE" ]]; then gain_args+=(--mass-range $MASS_RANGE); fi
  "$PYTHON" scripts/make_eval_params.py --env-id "$ENV_ID" --out "$PARAMS" ${gain_args[@]+"${gain_args[@]}"}
fi

# 2) Train + evaluate every (method, seed), PARALLEL jobs at a time.
for m in $METHODS; do for s in $SEEDS; do echo "$m $s"; done; done \
  | xargs -P "$PARALLEL" -L 1 bash scripts/run_one.sh

# 3) Aggregate (figures + IQM/CI + gap decision) into $OUT/analysis/.
extra=()
if [[ -n "$EXTRA_PAIRS" ]]; then extra=(--extra-pairs $EXTRA_PAIRS); fi
if [[ -n "$GAIN_THRESHOLD" ]]; then extra+=(--gain-threshold "$GAIN_THRESHOLD"); fi
"$PYTHON" scripts/analyze_gap.py --root "$OUT" --methods ${ANALYZE_METHODS:-$METHODS} ${extra[@]+"${extra[@]}"}
