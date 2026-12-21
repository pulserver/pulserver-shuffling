#!/usr/bin/env bash
# Run from a disposable clinical experiment copy containing the required results/ inputs.
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export FFT_THREADS="${FFT_THREADS:-6}"
python paired_csf.py
python score_csf.py
python local_csf.py
python echoes_csf.py
python global_csf.py
python show_csf.py
python curves_csf.py
python verify_csf.py
