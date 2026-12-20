#!/usr/bin/env bash
# First generate the raw Wave fixture with replay.sh in a disposable copy.
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p results
python attribution.py f0
python attribution.py m0
for script in tissue_check conditioning spatial_prior blind_psf alternate_init combined paired_prior timing_sweep timing_fast external_time long_train basis_limits fast_blind check_wave_support shot_clock verify_residual figures_coeff; do
    python "$script.py"
done
