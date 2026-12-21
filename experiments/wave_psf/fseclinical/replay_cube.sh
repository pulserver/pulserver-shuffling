#!/usr/bin/env bash
# Run in a disposable copy. The archive has the two sequence fixtures and
# GRE calibration factors for both geometries. Only "sequence" needs src.
set -euo pipefail
cd "$(dirname "$0")"
root=$PWD
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export RX_THREADS="${RX_THREADS:-8}"
export PYTHONPATH="$root:$root/..:$root/../../../src${PYTHONPATH:+:$PYTHONPATH}"
export WAVE_NZ=256
action=${1:-check}
case "$action" in
  sequence)
    mkdir -p full/results base/results
    (cd full && python -c "from mprage_inputs import build; build(rz=9,shots=29,cube=True)" && python "$root/gre_history.py")
    (cd base && python -c "from mprage_inputs import build; build(rz=7,shots=26)")
    ;;
  full|frozen)
    cd full
    mkdir -p rx
    python "$root/cube.py" phantom gre
    if [[ $action == full ]]; then
        python "$root/cube.py" signals calibrate
        python "$root/precision_probe.py"
        python "$root/tissue_fit.py"
    else
        python -c 'from project_rx import prepare; prepare(32,16)'
    fi
    python "$root/cube.py" measure
    python "$root/point_dft.py"
    python "$root/voxel_check.py"
    (cd "$root" && bash link_cube.sh)
    ;;
  matched)
    export WAVE_NZ=176
    mkdir -p {base,three,weighted}/{results,rx}
    (
      cd base
      python - <<'PY'
import numpy as np
from paired_csf import phantom
from recovery import lowres
from receive import make
from project_rx import prepare
import mp_physics
from mprage_boundary import study, build
np.save('mask.npy', lowres(phantom()))
make(32)
prepare(32,16)
mp_physics.make()
study()
build()
mp_physics.measure("32_16_0")
PY
    )
    for d in three weighted; do
      (
        cd "$d"
        ln -sfn ../base/{mask.npy,fields.npy,bank.npy} .
        ln -sfn ../../base/rx/32_16_0_{data,fit,true}.npy rx/
        cp ../base/results/{train2.npz,signals.npz,aligned.npz,mprage.json} results/
        rank=2
        if [[ $d == three ]];then rank=3;fi
        python "$root/fit_basis.py" "$rank" "$d"
      )
    done
    ;;
  cpu|gpu)
    d=${2:-full}
    rank=2
    n=1260
    m=7424
    extra=()
    case "$d" in
      full|fullti|fullbase|fullmid|psf_nom|psf_shape|psf_tone|psf_refine|psf_refine_gpu|psf_shape_gpu|psf_tone_gpu|psf_truth) extra=(--reuse-residual) ;;
      fullthree) rank=3; extra=(--reuse-residual) ;;
      base|weighted|three)
        export WAVE_NZ=176
        n=1200
        m=6656
        if [[ $d == three ]];then rank=3;fi ;;
      *) echo "Use full, fullmid, psf_nom, psf_shape, psf_tone, psf_truth, fullbase, fullti, fullthree, base, weighted or three" >&2;exit 1 ;;
    esac
    cd "$d"
    iterations=12
    if [[ $action == gpu ]]; then iterations=${GPU_STEPS:-12}; fi
    opts=(--rank "$rank" --steps "$iterations" --prior shift --weight 2e-5 --solver admm --cg-steps 4 "${extra[@]}")
    if [[ $action == cpu ]];then
        flag=()
        if [[ $rank == 2 ]];then flag=(-DRANK_TWO);fi
        if [[ $WAVE_NZ == 256 ]]; then flag+=(-DWAVE_MEASURE);fi
        g++ -std=c++17 -O3 -march=native -ffast-math -fopenmp -fPIC -shared "${flag[@]}" -DMPRAGE \
            -DWAVE_NZ="$WAVE_NZ" -DWAVE_NX="$n" -DMPRAGE_LINES="$m" \
            "$root/rx_cpu.cpp" -o rx_cpu.so -l:libfftw3f.so.3
        python "$root/wave_rx.py" "$rank" 32_16_0
        if [[ $d == full || $d == fullmid ]]; then python "$root/csf_drive.py"; fi
        python "$root/solve_rx.py" 32_16_0 fit "${opts[@]}"
        python "$root/compare_rank.py" 8 12
    else
        if [[ -n ${SAVE_COEFF:-} ]]; then opts+=(--save-coeff "$SAVE_COEFF"); fi
        python "$root/bench_rx.py" --device "${DEVICE:-cuda:0}" --channels 32 --coils 16 \
            --batch "${BATCH:-1}" --output "${OUTPUT:-rx/gpu.json}" "${opts[@]}"
    fi
    ;;
  check)
    python "$root/verify_cube.py"
    python "$root/show_cube.py"
    if [[ -f counter/paired.npz ]]; then python "$root/show_csf_pair.py"; fi
    ;;
  *) echo "Use sequence, full, frozen, matched, cpu, gpu or check" >&2;exit 1 ;;
esac
