"""Paired-GRE control for the same support and ridge as combined.py."""

import json

import numpy as np

from attribution import Case, P, R, bt, ct, dx, makeop, nrmse
from fit import WaveCalibration
from phases import correction


def run():
    rows = []
    for key in ["f1", "m1"]:
        a = Case(key)
        U = a.base[:, :2]
        mask = np.load(R / f"{key}_alt_support_0.0001.npz")["mask"]
        rec = json.loads((P / "p1_refined.json").read_text())
        cal = WaveCalibration.from_trajectory(
            a.nom, mask.shape, (0.048, 0.256), scale=rec["scale"], delay=rec["delay"]
        )
        y = a.y * ct(correction(a.nom, rec))
        op = makeop(a.maps * mask, U, dx, a.pos, a.nom, a.k0, calibration=cal)
        for ridge in [1.0e-5, 1.0e-4]:
            sol = bt.optim.cg(y, op, lambda_=ridge, maxiter=70, tol=1.0e-7)
            c = sol.numpy().reshape(2, -1)
            truth = a.c0[:2]
            stat = dict(
                name=key,
                source="paired",
                ridge=ridge,
                coeff=[nrmse(abs(v), abs(t)) for v, t in zip(c, truth)],
                series=nrmse(abs(U @ c), abs(a.frames)),
                data=nrmse(op(sol).numpy(), y.numpy()),
            )
            print(stat, flush=True)
            rows.append(stat)
            np.savez_compressed(
                R / f"{key}_paired_support_{ridge}.npz",
                c=sol.numpy(),
                target=truth.reshape(sol.shape),
                mask=mask,
            )
            (R / "paired_prior.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    run()
