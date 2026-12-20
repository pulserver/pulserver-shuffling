#!/usr/bin/env bash
# Run in a disposable copy after the parent experiment's replay.sh.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$PWD/..:$PWD/../csfcheck:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export FFT_THREADS="${FFT_THREADS:-6}"
test -f ../out/f0_mrd.npy && test -f ../out/object.npz || { echo 'Run the parent replay.sh first.'; exit 1; }
if [[ ! -e data ]]; then ln -s ../data data; fi
python protocol.py
python dictionary_fse.py
python generalization.py
python ../csfcheck/fse_history.py --input-dir ../out --results-dir ../csfcheck/results
python ../csfcheck/fse_clinical_history.py --sequence fixture8.seq --tissues ../out/object.npz --results-dir ../csfcheck/results
python ../csfcheck/fse_clinical_history.py --sequence fixture2.seq --tissues ../out/object.npz --results-dir results
for script in align epg_control states volume validate_volume recovery rank4 llr bartorch_reference psfstudy compare_volume show_fse show_physics export_fse; do
    python "$script.py"
done
python verify_clinical.py BrainWeb-FSE-volume.npz
