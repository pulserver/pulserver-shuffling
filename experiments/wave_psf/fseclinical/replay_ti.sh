#!/usr/bin/env bash
# Run only in a disposable copy with the baseline GRE calibration and archived MPRAGE data.
set -euo pipefail
cd "$(dirname "$0")"
root=$PWD
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export RX_THREADS="${RX_THREADS:-8}"
export PYTHONPATH="$root:$root/../../../src${PYTHONPATH:+:$PYTHONPATH}"
k=shift_2_32_16_0_fit_admm
if [[ ! -s mprage/r2/early8.json && -s mprage/r2/shift_2_c8.npy ]]; then
    (cd mprage && python "$root/early_metrics.py" shift_2)
fi
if [[ ! -s mprage/r2/early8.json ]]; then
    echo "Use the TI archive or prepare the earlier 22-train MPRAGE fixture first." >&2
    exit 1
fi
case "${1:-all}" in
  prepare|all)
    mkdir -p {target,matched}/{results,rx,r2}
    cp results/llr_16.npz target/results/
    cp rx/{Q,low}32_5_32_0.npy target/rx/
    (
        cd target
        if [[ ! -s results/train2.npz ]]; then
            python -c 'from mprage_inputs import build; build(rz=7,shots=26)'
        fi
        python - <<'PY'
import numpy as np
from paired_csf import phantom
from recovery import lowres
from receive import make
from project_rx import prepare
import mp_physics
seq=np.load('results/train2.npz')
assert len(seq['t'])==6656
np.save('mask.npy', lowres(phantom()))
make(32)
prepare(32,16)
mp_physics.make()
mp_physics.measure("32_16_0")
PY
        python "$root/mprage_boundary.py" study
        python "$root/temporal_probe.py"
    )
    (
        cd matched
        ln -sfn ../target/{mask.npy,fields.npy,bank.npy} .
        ln -sfn ../../target/rx/32_16_0_{data,fit,true}.npy rx/
        cp ../target/results/{train2.npz,signals.npz,aligned.npz,mprage.json} results/
        python "$root/mprage_boundary.py" build
    )
    [[ "${1:-all}" != prepare ]] || exit 0 ;;
  cpu) ;;
  *) echo 'Use prepare, cpu or all.'; exit 1 ;;
esac
for d in target matched;do
    steps=8
    if [[ $d == matched ]];then steps=12;fi
    (
        cd "$d"
        g++ -std=c++17 -O3 -march=native -ffast-math -fopenmp -fPIC -shared -DRANK_TWO -DMPRAGE -DMPRAGE_LINES=6656 "$root/rx_cpu.cpp" -o rx_cpu.so -l:libfftw3f.so.3
        python "$root/wave_rx.py" 2 32_16_0
        python "$root/solve_rx.py" 32_16_0 fit --rank 2 --prior shift --weight 2e-5 --steps "$steps"
        if [[ "$steps" == 12 ]]; then python "$root/early_metrics.py" "$k" 10; fi
        for ((i=8;i<=steps;i+=4)); do
            tag=$k
            if [[ "$i" != 8 ]];then tag="${k}_step$i";fi
            python "$root/rank_metrics.py" "$tag" "r2/${k}_c$i.npy"
            python "$root/rank_regions.py" "$tag" "r2/${k}_c$i.npy"
            python "$root/early_metrics.py" "$k" "$i"
        done
    )
done
python verify_ti.py
python show_ti.py
