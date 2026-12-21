#!/usr/bin/env bash
# Run in a disposable copy with the archived clinical inputs.
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export RX_THREADS="${RX_THREADS:-8}"
export FFT_THREADS="${FFT_THREADS:-6}"
mkdir -p rx
case "${1:-all}" in
  prepare|all)
    python -c "from paired_csf import prepare; prepare()"
    python receive.py
    python estimate_rx.py
    python compression_rx.py
    python rx_controls.py
    python project_rx.py 16 8
    python project_rx.py 32 8
    if [[ "${1:-all}" == prepare ]]; then exit; fi ;;
  cpu) ;;
  *) echo 'Use prepare, cpu or all.'; exit 1 ;;
esac
g++ -std=c++17 -O3 -march=native -ffast-math -fopenmp -fPIC -shared rx_cpu.cpp -o rx_cpu.so -l:libfftw3f.so.3
python wave_rx.py
python matched_rx.py
python -c "from score_rx import score; score('ideal')"
python curvature_rx.py
for label in 16_8_0 32_8_0; do
    python solve_rx.py "$label" fit true --solver fista --rank 3 --prior fixed
    python -c "from score_rx import score,compare; score('${label}_true'); score('${label}_fit'); compare('$label')"
done
python history_rx.py
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python bench_rx.py --device cpu --coils 1 --solver fista --steps 1 --repeat 1 --output rx/smoke.json --rank 3 --prior fixed
python verify_rx.py
python show_rx.py
