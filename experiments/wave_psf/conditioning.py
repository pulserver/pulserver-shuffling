"""Non-deployable controls on 4 mm data. No truth mask is used by the main solves."""

import json

from attribution import Case, R, bt, ct, dx, makeop, np, nrmse, shape


def run():
    a = Case("f0")
    U = a.base[:, :2]
    true = a.c0[:2].reshape(2, *shape)
    rows = []
    mask = np.any(a.F > 0, 0).reshape(shape)
    # A matched-data ablation that holds the sequence and sampling fixed.
    for source, maps, restricted, ridge in [
        ("matched", a.truth, False, 1.0e-5),
        ("matched", a.truth, True, 1.0e-5),
        ("scanner", a.maps, True, 1.0e-5),
        ("scanner", a.maps, False, 1.0e-4),
        ("scanner", a.maps, False, 1.0e-3),
    ]:
        op = makeop(maps * mask if restricted else maps, U, dx, a.pos, a.nom, a.k0)
        y = op(ct(true)) if source == "matched" else a.y
        sol = bt.optim.cg(y, op, lambda_=ridge, maxiter=70, tol=1.0e-7)
        c = sol.numpy()
        stats = dict(
            input=source,
            oracle_mask=restricted,
            ridge=ridge,
            coeff=[nrmse(abs(v), abs(t)) for v, t in zip(c, true)],
            inside=[nrmse(abs(v[mask]), abs(t[mask])) for v, t in zip(c, true)],
            data=nrmse(op(sol).numpy(), y.numpy()),
        )
        if source == "matched":
            err = c - true
            yerr = op(ct(err)).numpy()
            stats["relative_visibility"] = float(
                (np.linalg.norm(yerr) / np.linalg.norm(err))
                / (np.linalg.norm(y.numpy()) / np.linalg.norm(true))
            )
        print(stats, flush=True)
        rows.append(stats)
        (R / "conditioning.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    run()
