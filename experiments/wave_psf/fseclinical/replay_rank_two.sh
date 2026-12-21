#!/usr/bin/env bash
# Run in a disposable copy. The two fixtures have separate measurement folders.
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export RX_THREADS="${RX_THREADS:-8}"
case "${1:-all}" in
  prepare|all)
    python - <<'PY'
import numpy as np
from paired_csf import phantom
from recovery import lowres
from receive import make
from project_rx import prepare, measure
np.save('mask.npy', lowres(phantom()))
make(32)
prepare(32,8)
measure(32,8)
PY
    bash replay_mprage.sh prepare
    if [[ "${1:-all}" == prepare ]]; then exit; fi ;;
  cpu|extended) ;;
  *) echo 'Use prepare, cpu, all or extended.'; exit 1 ;;
esac
driver=$PWD
for d in . mprage;do
  (
    cd "$d"
    defs=(-DRANK_TWO)
    if [[ $d == mprage ]]; then defs+=(-DMPRAGE); fi
    g++ -std=c++17 -O3 -march=native -ffast-math -fopenmp -fPIC -shared "${defs[@]}" "$driver/rx_cpu.cpp" -o rx_cpu.so -l:libfftw3f.so.3
    python "$driver/wave_rx.py" 2
    python "$driver/rank_metrics.py" projection
    arm(){
        python "$driver/solve_rx.py" 32_8_0 fit --rank 2 --prior "$1" --weight "$2"
        python "$driver/rank_metrics.py" "$3"
        python "$driver/rank_regions.py" "$3"
    }
    if [[ "${1:-all}" == extended ]]; then
        arm shift 0 shift_0
        arm shift 1e-5 shift_1
        arm shift 4e-5 shift_4
        arm wavelet 3e-6 wavelet_0.3
    else
        arm fixed 8e-5 fixed_8
        arm shift 8e-5 shift_8
        arm shift 2e-5 shift_2
        python "$driver/verify_rank_two.py"
        if [[ -s rx/32_8_0_fit_admm_c8.npy ]]; then
            python "$driver/rank_metrics.py" rank3 rx/32_8_0_fit_admm_c8.npy
            python "$driver/rank_regions.py" rank3 rx/32_8_0_fit_admm_c8.npy
        fi
        if [[ -s r2/rank3_planes.npz ]]; then
            python "$driver/show_rank_two.py"
        else
            python "$driver/show_rank_two.py" shift_8
            python "$driver/show_rank_two.py" shift_2
        fi
    fi
  )
done
