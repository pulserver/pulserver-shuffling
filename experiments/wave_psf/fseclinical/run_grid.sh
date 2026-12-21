#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
root=$PWD
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export RX_THREADS=${RX_THREADS:-8} WAVE_NZ=256
export OMP_STACKSIZE=16M
mode=$1
n=$2
case "$n" in 256|360|416) ;; *) exit 2 ;; esac
cd "grid$n"
if [[ $mode == cpu || $mode == check ]]; then
    g++ -std=c++17 -O3 -march=native -ffast-math -fopenmp -fPIC -shared -DRANK_TWO -DWAVE_MEASURE -DMPRAGE \
        -DWAVE_NZ="$n" -DWAVE_NY="$n" -DWAVE_NX=1260 -DMPRAGE_LINES=7424 \
        "$root/rx_cpu.cpp" -o rx_cpu.so -l:libfftw3f.so.3
    python "$root/grid_solve.py" check
    if [[ $mode == cpu ]]; then
        python "$root/grid_solve.py" cpu
        python "$root/grid_solve.py" score
    fi
elif [[ $mode == gpu ]]; then
    steps=${GPU_STEPS:-12}
    tag="grid_gpu_${steps}"
    weight=$(python -c "print(2e-5*256/$n)")
    python "$root/bench_rx.py" --device "${DEVICE:-cuda:0}" --channels 32 --coils 16 --batch 1 --phase-grid \
        --rank 2 --steps "$steps" --prior shift --weight "$weight" --solver admm --cg-steps 4 --reuse-residual \
        --save-coeff "rx/$tag.npy" --output "rx/$tag.json"
    python "$root/grid_solve.py" gpu_score "rx/$tag.npy" "$tag"
else exit 2; fi
