#!/usr/bin/env bash
# Companion to the frozen CPU cases. Keep a separate working copy per device.
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 WAVE_NZ=256
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
arm() {
    local d=$1 steps=$2
    SAVE_COEFF="rx/gpu_c${steps}.npy" OUTPUT="rx/gpu_${steps}.json" GPU_STEPS="$steps" BATCH=1 bash replay_cube.sh gpu "$d"
    python a40_scores.py "$d" "$steps"
}
case "${1:-help}" in
  prepare)
    sha256sum --quiet -c SHA256SUMS
    python check_reuse.py
    python check_shift.py
    python -m unittest test_llr_solver test_next
    python smoke_driver.py
    bash replay_cube.sh frozen
    bash prepare_mid.sh
    python a40_parity.py fixture
    ;;
  parity)
    nvidia-smi
    python -m pip freeze > gpu_packages.txt
    for d in full fullmid fullthree; do arm "$d" 12; done
    python a40_parity.py
    ;;
  convergence)
    for d in full fullmid fullthree; do
        for steps in 24 48; do arm "$d" "$steps"; done
    done
    ;;
  stress)
    test -f psf_truth/rx/gpu_12.json || { echo "Run the psf stage first" >&2; exit 2; }
    for steps in 24 48; do arm psf_truth "$steps"; done
    # Compare identical raw data and true trajectories with and without map estimation.
    for d in fullmid psf_truth; do
        for steps in 12 48; do
            (
                cd "$d"
                python ../bench_rx.py --device "${DEVICE:-cuda:0}" --channels 32 --coils 16 --batch 1 \
                    --rank 2 --steps "$steps" --prior shift --weight 2e-5 --solver admm --cg-steps 4 \
                    --reuse-residual --maps true --save-coeff "rx/gpu_ctrue_${steps}.npy" --output "rx/gpu_true_${steps}.json"
            )
            python a40_scores.py "$d" "true_${steps}"
        done
    done
    ;;
  grid)
    python grid_data.py 256 360
    for n in 256 360; do bash run_grid.sh gpu "$n"; done
    ;;
  psf)
    test -f fullmid/rx/gpu_c12.npy || arm fullmid 12
    WAVE_NZ=256 python psf_inputs.py
    arm psf_nom 12
    python psf_volume.py --tag gpu
    python -c "from psf_transfer import test; test('volume_psf_gpu.json','transfer_gpu.json')"
    arm psf_shape_gpu 12
    python psf_refine.py gpu
    arm psf_refine_gpu 12
    arm psf_truth 12
    # The harmonic fit hit a search bound under stress. Keep it as an optional negative control.
    if [[ ${HARMONIC_CONTROL:-0} == 1 ]]; then arm psf_tone_gpu 12; fi
    ;;
  *) echo "Use prepare, parity, convergence, grid, psf or stress" >&2; exit 2 ;;
esac
