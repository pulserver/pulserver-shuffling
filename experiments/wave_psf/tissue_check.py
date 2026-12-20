"""Use known compartments to check time courses. This oracle is excluded from all reconstructions."""

import json

import numpy as np

from attribution import Case, P, R, nrmse


def check(key):
    a = Case(key)
    y = a.y.numpy()
    t2 = np.load(P / "object.npz")["pairs"][:, 1]
    d = np.load(P / (key + ".npz"))
    tau = float(d["dwell"]) * 1e-6 * (np.arange(y.shape[-1]) - y.shape[-1] // 2)
    raw = np.stack(list(a.independent()))
    flat = np.einsum("tc,catbx->atbx", a.S, raw)
    raw *= np.exp(-tau / t2[:, None])[:, None, None, None, :]
    decay = np.einsum("tc,catbx->atbx", a.S, raw)
    # Fit three complex weights per echo to half the coils, evaluate the other half.
    fit = []
    for j in range(len(a.S)):
        A = raw[:, ::2, j].reshape(3, -1).T
        fit.append(np.linalg.lstsq(A, y[::2, j].ravel(), rcond=None)[0])
    fit = np.asarray(fit)
    free = np.einsum("tc,catbx->atbx", fit, raw)
    result = {
        "constant": nrmse(flat, y),
        "with_decay": nrmse(decay, y),
        "held_out_decay": nrmse(decay[1::2], y[1::2]),
        "held_out_fitted": nrmse(free[1::2], y[1::2]),
        "tissue_complex": [nrmse(b, t) for b, t in zip(fit.T, a.S.T)],
    }
    result["c_mag"] = [
        nrmse(abs(v), abs(t))
        for v, t in zip(a.base[:, :2].conj().T @ fit @ a.F, a.c0[:2])
    ]
    print(key, result, flush=True)
    (R / (key + "_tissues.json")).write_text(json.dumps(result, indent=2))
    np.savez(R / (key + "_tissues.npz"), independent=a.S, estimated=fit)


if __name__ == "__main__":
    check("f0")
    check("m0")
