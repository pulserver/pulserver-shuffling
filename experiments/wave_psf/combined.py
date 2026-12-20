"""Combine the GRE support with image-based calibration. No Wave-on GRE feeds this solve."""

import json

import numpy as np
from scipy.ndimage import binary_dilation, binary_fill_holes

from attribution import Case, P, R, bt, centered, ct, dx, grids, makeop, nrmse


def run(key):
    a = Case(key)
    U = a.base[:, :2]
    reference = grids(np.load(P / "p1.npz"), "p1")[0]
    rss = np.linalg.norm(centered(reference, (1, 2, 3), True)[:, :, :, 32:96], axis=0)
    mask = binary_dilation(
        np.stack([binary_fill_holes(sl > 0.1 * np.percentile(rss, 99)) for sl in rss])
    )
    rows = []
    for label in ["alt", "nominal"]:
        k = a.nom
        y = a.y
        if label == "alt":
            k = np.load(R / (key + "_alt.npz"))["fit"]
            off = [
                v["offset_mm"] * 0.001
                for v in json.loads((R / (key + "_alt.json")).read_text())["planes"]
            ]
            y = y * ct(np.exp(2j * np.pi * ((0.5 * dx) * (k - a.nom).sum(1) + k @ off)))
        op = makeop(a.maps * mask, U, dx, a.pos, k, a.k0)
        for ridge in [1.0e-5, 1.0e-4]:
            sol = bt.optim.cg(y, op, lambda_=ridge, maxiter=70, tol=1.0e-7)
            c = sol.numpy().reshape(2, -1)
            truth = a.c0[:2]
            stat = dict(
                name=key,
                source=label,
                ridge=ridge,
                support_fraction=float(mask.mean()),
                excluded_signal=float(
                    np.linalg.norm(truth[:, ~mask.ravel()]) / np.linalg.norm(truth)
                ),
                coeff=[nrmse(abs(v), abs(t)) for v, t in zip(c, truth)],
                series=nrmse(abs(U @ c), abs(a.frames)),
                data=nrmse(op(sol).numpy(), y.numpy()),
            )
            print(stat, flush=True)
            rows.append(stat)
            np.savez_compressed(
                R / f"{key}_{label}_support_{ridge}.npz",
                c=sol.numpy(),
                target=truth.reshape(sol.shape),
                mask=mask,
            )
            (R / f"{key}_combined.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    run("f1")
    run("m1")
