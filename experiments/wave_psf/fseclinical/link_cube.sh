#!/usr/bin/env bash
# The full, fullti and fullthree folders share measurements, support, history, and maps.
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
for arm in fullti fullthree fullbase; do
    mkdir -p "$arm"/{rx,results}
    (
      cd "$arm"
      ln -sfn ../full/{mask.npy,fields.npy,bank.npy} .
      ln -sfn ../../full/rx/32_16_0_{data,fit,true}.npy rx/
      cp ../full/results/{train2.npz,signals.npz,aligned.npz,mprage.json} results/
      if [[ $arm == fullti ]]; then
        python "$src/fit_basis.py" 2 weighted
      elif [[ $arm == fullbase ]]; then
        python "$src/fit_basis.py" 2 unweighted
      else
        python "$src/fit_basis.py" 3 unweighted
      fi
    )
done
