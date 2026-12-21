#!/usr/bin/env bash
# Run from the directory containing full/ after the full CPU reconstruction.
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
export WAVE_NZ=256 RX_THREADS="${RX_THREADS:-8}"
export MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p counter/rx
cd counter
ln -sfn ../full/{mask.npy,fields.npy,results,rx_cpu.so} .
ln -sfn ../../full/rx/32_16_0_{data,fit,true}.npy rx/
python "$src/csf_pair.py"
