#!/usr/bin/env bash
# Add the intermediate long-T1 weighting arm to the existing full experiment.
set -euo pipefail
cd "$(dirname "$0")"
test -f full/rx/32_16_0_data.npy
mkdir -p fullmid/{results,rx}
ln -sfn ../full/{mask.npy,fields.npy,bank.npy} fullmid/
ln -sfn ../../full/rx/32_16_0_{data,fit,true}.npy fullmid/rx/
cp full/results/{train2.npz,signals.npz,aligned.npz,mprage.json} fullmid/results/
python - <<'PY'
import numpy as np
from tissue_fit import tissue
u = tissue(np.load('fullmid/bank.npy'),0.30)
np.testing.assert_allclose(u.conj().T @ u,np.eye(2),atol=2e-6)
np.save('fullmid/results/basis.npy',u)
PY
