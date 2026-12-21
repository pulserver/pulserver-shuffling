#!/usr/bin/env bash
# Run in a disposable copy. The MPRAGE fixture has its own results and rx directories.
set -euo pipefail
cd "$(dirname "$0")"
root=$PWD
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export RX_THREADS="${RX_THREADS:-8}"
export PYTHONPATH="$root:$root/..${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p mprage/{rx,results}
case "${1:-all}" in
  prepare|all)
    # Copy only the shared anatomy check and previously fitted GRE calibration.
    cp results/llr_16.npz mprage/results/
    cp rx/{Q,low}32_5_32_0.npy mprage/rx/
    cd mprage
    if [[ ! -s results/mprage.json ]]; then
        python ../mprage_inputs.py
    fi
    python - <<'PY'
from paired_csf import phantom
from recovery import lowres
from receive import make
from project_rx import prepare
import numpy as np
np.save('mask.npy', lowres(phantom()))
make(32)
prepare(32,8)
PY
    python ../mp_physics.py
    if [[ "${1:-all}" == prepare ]]; then exit; fi ;;
  cpu) cd mprage ;;
  *) echo 'Use prepare, cpu or all.'; exit 1 ;;
esac
g++ -std=c++17 -O3 -march=native -ffast-math -fopenmp -fPIC -shared -DMPRAGE ../rx_cpu.cpp -o rx_cpu.so -l:libfftw3f.so.3
python ../wave_rx.py
python ../solve_rx.py 32_8_0 fit --rank 3 --prior fixed
python ../solve_rx.py 32_8_0 fit --solver fista --rank 3 --prior fixed
python ../compare_admm.py
python ../regions_mp.py
python ../show_admm.py
python ../verify_admm.py
