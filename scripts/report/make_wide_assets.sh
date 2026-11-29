#!/usr/bin/env bash
# Build results_wide/ (wide gain + mass range setting) from EXISTING runs -- no training, no evaluation.
#
#   PYTHON=.venv/Scripts/python.exe bash scripts/report/make_wide_assets.sh
#
# Steps (each only reads runs/; nothing under runs/ is overwritten -- step 2 writes a NEW directory):
#   1. completeness / config check of all 6 methods x 10 seeds (stops here on any problem)
#   2. analyze_gap.py over ALL methods -> $ROOT/analysis_full/ (the batch-wise $ROOT/analysis/ is left untouched);
#      its feasibility.csv (infeasible parameter sets) and phase2_pairs.csv / gap_summary.md (consistency check)
#      are inputs of step 4
#   3. KL early stopping (scripts/diagnose/kl_early_stop.py) -> $OUT/kl_early_stop.*
#   4. tables, figures and README (scripts/report/make_report_assets.py), incl. the feasible-only sensitivity and
#      the default-range vs wide-range comparison
set -euo pipefail

cd "$(dirname "$0")/../.."
PYTHON=${PYTHON:-.venv/Scripts/python.exe}
ROOT=${ROOT:-runs/headroom_2m/wide_gain_mass}
OUT=${OUT:-results_wide}
GAP=${GAP:-$ROOT/analysis_full}
NARROW=${NARROW:-results_replication}
NARROW_SCREEN=${NARROW_SCREEN:-runs/screen_hopper}
NARROW_FROZEN=${NARROW_FROZEN:-runs/hmlp_frozen}
mkdir -p "$OUT"

STEP1="$PYTHON scripts/report/check_completeness.py --root $ROOT --out $OUT/completeness.md"
STEP2="$PYTHON scripts/analyze_gap.py --root $ROOT --out $GAP --import hmlp_frozen=$ROOT/history_mlp_frozen \
--methods nominal dr oracle history_mlp hmlp_frozen rma \
--extra-pairs dr:nominal hmlp_frozen:dr hmlp_frozen:history_mlp rma:hmlp_frozen oracle:dr rma:rma_const_z"
STEP3="$PYTHON scripts/diagnose/kl_early_stop.py --out $OUT --screen $ROOT --frozen $ROOT"

$STEP1
$STEP2 > /dev/null
$STEP3

"$PYTHON" scripts/report/make_report_assets.py --out "$OUT" --screen "$ROOT" --frozen "$ROOT" \
  --pairs dr:nominal rma:dr oracle:dr oracle:rma rma:history_mlp rma:hmlp_frozen history_mlp:dr hmlp_frozen:dr \
          hmlp_frozen:history_mlp rma_true_z:rma rma:rma_const_z rma_true_z:rma_const_z \
  --reference-pairs "$GAP/phase2_pairs.csv" --reference-summaries "$GAP/gap_summary.md" \
  --feasibility "$GAP/feasibility.csv" \
  --narrow-pairwise "$NARROW/pairwise.csv" --narrow-screen "$NARROW_SCREEN" --narrow-frozen "$NARROW_FROZEN" \
  --probe --ablation-history "" --ablation-frozen "" --phase3 "" --mac-pairwise "" --mac-kl "" \
  --upstream "$STEP1" "$STEP2" "$STEP3" --driver "PYTHON=$PYTHON bash scripts/report/make_wide_assets.sh"
