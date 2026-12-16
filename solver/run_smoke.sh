#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-python}"
OUT="${1:-$(mktemp -d)}"

mkdir -p "$OUT"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"

"$PYTHON" "$ROOT/DataGeneration/genData_stochastic_fourierBC.py" \
  --out_root "$OUT" \
  --nsamples 1 \
  --start_id 0 \
  --seed0 12345 \
  --res 16 \
  --length 1.0 \
  --T_init 1.0 \
  --dT 0.4 \
  --Ra_min 1e4 \
  --Ra_max 1e4 \
  --fixed_Ma 8.27e-4 \
  --numT_left_min 1 \
  --numT_left_max 1 \
  --numT_right_min 1 \
  --numT_right_max 1 \
  --numT_top_min 0 \
  --numT_top_max 0 \
  --numT_bot_min 0 \
  --numT_bot_max 0 \
  --fr_mode derived \
  --buoyancy shifted \
  --save_plot 0 \
  --max_tries 1

sample_dir="$OUT/sample_000000"
test -s "$sample_dir/meta.json"
test -s "$sample_dir/T_comp.npy"
test -s "$sample_dir/T_bouss.npy"
printf 'Smoke test passed: %s\n' "$sample_dir"
