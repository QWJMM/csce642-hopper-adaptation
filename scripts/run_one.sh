#!/usr/bin/env bash
# Train + evaluate a single (method, seed). Called by gap_test.sh; can also be used on its own
# (e.g. as the body of a Slurm array job on HPRC).
#   usage: bash scripts/run_one.sh METHOD SEED
# Required env vars: OUT ENV_ID STEPS NUM_ENVS PARAMS PYTHON
# Optional env vars: GAIN_RANGE="lo hi", MASS_RANGE="lo hi", MAX_PARAMS=K, NUM_STEPS=N (PPO rollout length per env),
#                    TARGET_KL=x|none (PPO early stopping; empty = config default 0.02),
#                    RMA_PHASE2_STEPS=N (rma only: requested phase-2 env steps; default from config),
#                    ENCODER_LR=x (history_mlp only: learning rate of the history encoders)
#
# Resume behaviour (so seeds can be added to an existing OUT):
#   * model.pt + eval_train_range.csv + eval_nominal.csv present -> run is complete, skipped
#   * model.pt present but evaluation missing                     -> only the evaluation is run
#   * otherwise                                                   -> train (overwrites partial files) + evaluate
# A completed run is only reused if its config.yaml matches the requested env / steps / num_envs /
# gain range / target_kl / num_steps; otherwise the script stops with an error instead of mixing settings.
set -euo pipefail
method=$1
seed=$2
cd "$(dirname "$0")/.."

train_args=()
if [[ -n "${GAIN_RANGE:-}" ]]; then train_args=(--gain-range $GAIN_RANGE); fi
if [[ -n "${MASS_RANGE:-}" ]]; then train_args+=(--mass-range $MASS_RANGE); fi
if [[ -n "${NUM_STEPS:-}" ]]; then train_args+=(--num-steps "$NUM_STEPS"); fi
if [[ -n "${TARGET_KL:-}" ]]; then train_args+=(--target-kl "$TARGET_KL"); fi
if [[ -n "${RMA_PHASE2_STEPS:-}" ]]; then train_args+=(--rma-phase2-steps "$RMA_PHASE2_STEPS"); fi
if [[ -n "${ENCODER_LR:-}" ]]; then train_args+=(--encoder-lr "$ENCODER_LR"); fi
eval_args=()
if [[ -n "${MAX_PARAMS:-}" ]]; then eval_args=(--max-params "$MAX_PARAMS"); fi

run_dir="$OUT/$method/seed_$seed"
log="$OUT/logs/${method}_seed${seed}.log"
mkdir -p "$OUT/logs"

if [[ -f "$run_dir/model.pt" ]]; then
  # Existing model: make sure it was trained with the settings requested now.
  "$PYTHON" scripts/check_run_config.py --run-dir "$run_dir" --method "$method" --env-id "$ENV_ID" \
      --total-steps "$STEPS" --num-envs "$NUM_ENVS" ${train_args[@]+"${train_args[@]}"}
  if [[ -f "$run_dir/eval_train_range.csv" && -f "$run_dir/eval_nominal.csv" ]]; then
    echo "skip (complete): $method seed $seed"
    exit 0
  fi
  echo "evaluate only (model exists): $method seed $seed"
else
  "$PYTHON" scripts/train.py --method "$method" --env-id "$ENV_ID" --seed "$seed" \
      --total-steps "$STEPS" --num-envs "$NUM_ENVS" --out-dir "$OUT" ${train_args[@]+"${train_args[@]}"} > "$log" 2>&1
fi
"$PYTHON" scripts/evaluate.py --run-dir "$run_dir" --params "$PARAMS" \
    ${eval_args[@]+"${eval_args[@]}"} >> "$log" 2>&1
echo "done: $method seed $seed (log: $log)"
