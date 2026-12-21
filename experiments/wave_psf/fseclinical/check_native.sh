#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python test_llr_solver.py
python check_wave_solvers.py
python smoke_driver.py
python native_compare.py
one=$(python native_check.py --full)
two=$(python native_check.py)
echo "$one"
[[ "$one" == "$two" ]]
