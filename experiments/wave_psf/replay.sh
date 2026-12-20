#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
mkdir -p data out
python acquisitions.py
python enriched.py
python fit.py
python geometry.py
python compact.py
python coefficients.py
python stress.py
python native.py
python detail.py
python verify.py
python render.py
