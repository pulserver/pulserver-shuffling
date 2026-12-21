#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export RX_THREADS="${RX_THREADS:-8}"
g++ -std=c++17 -O3 -march=native -ffast-math -fopenmp -fPIC -shared rx_cpu.cpp -o rx_cpu.so -l:libfftw3f.so.3
python - <<'PY'
from paired_csf import phantom
from recovery import lowres
from receive import make
from project_rx import prepare,measure
import numpy as np
np.save('mask.npy',lowres(phantom()))
make(32)
prepare(32,8)
measure(32,8)
PY
python solve_rx.py 32_8_0 fit --solver fista --rank 3 --prior fixed
python solve_rx.py 32_8_0 fit --rank 3 --prior fixed
python compare_admm.py
python show_admm.py
python verify_admm.py
