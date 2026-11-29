#!/usr/bin/env bash
# Render every report clip (mp4 + GIF + comic strip PNG/PDF) into results_wide/videos/ -- no training.
#
#   PYTHON=.venv/Scripts/python.exe bash scripts/report/make_videos.sh
#
# Needs the optional video dependencies: pip install -e ".[video]"  (imageio, imageio-ffmpeg).
# The clips are chosen by the fixed rules in scripts/report/render_rollouts.py (never by looking at frames); the
# script first checks that every rendered episode reproduces the main evaluation's return and stops otherwise.
set -euo pipefail

cd "$(dirname "$0")/../.."
PYTHON=${PYTHON:-.venv/Scripts/python.exe}
ROOT=${ROOT:-runs/headroom_2m/wide_gain_mass}
OUT=${OUT:-results_wide/videos}

"$PYTHON" scripts/report/render_rollouts.py all --root "$ROOT" --infeasible results_wide/infeasible_sets.csv \
  --out "$OUT"
