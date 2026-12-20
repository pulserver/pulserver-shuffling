"""Explore an external GRE support prior. This is a noiseless sensitivity test."""

from scipy.ndimage import binary_dilation, binary_fill_holes

from attribution import Case, P, R, bt, centered, dx, grids, json, makeop, np, nrmse


def run():
    rows = []
    for key in ["f0", "m0"]:
        a = Case(key)
        U = a.base[:, :2]
        reference = grids(np.load(P / "p0.npz"), "p0")[0]
        rss = np.linalg.norm(
            centered(reference, (1, 2, 3), True)[:, :, :, 32:96], axis=0
        )
        mask = binary_dilation(
            np.stack(
                [binary_fill_holes(sl > 0.1 * np.percentile(rss, 99)) for sl in rss]
            )
        )
        for ridge in [1.0e-5, 1.0e-4]:
            op = makeop(a.maps * mask, U, dx, a.pos, a.nom, a.k0)
            sol = bt.optim.cg(a.y, op, lambda_=ridge, maxiter=70, tol=1.0e-7)
            c = sol.numpy().reshape(2, -1)
            truth = a.c0[:2]
            rows.append(
                dict(
                    name=key,
                    ridge=ridge,
                    support_fraction=float(mask.mean()),
                    excluded_signal=float(
                        np.linalg.norm(truth[:, ~mask.ravel()]) / np.linalg.norm(truth)
                    ),
                    coeff=[nrmse(abs(v), abs(t)) for v, t in zip(c, truth)],
                    series=nrmse(abs(U @ c), abs(a.frames)),
                    data=nrmse(op(sol).numpy(), a.y.numpy()),
                )
            )
            print(rows[-1], flush=True)
            np.savez_compressed(
                R / f"{key}_support_{ridge}.npz",
                c=sol.numpy(),
                target=truth.reshape(sol.shape),
                mask=mask,
            )
            (R / "prior.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    run()
