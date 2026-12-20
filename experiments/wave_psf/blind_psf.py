"""Experimental ShflPSF adaptation for rectangular volumes in the Pulserver frame.
See Iyer et al., arXiv:2103.15881 and sidward/wave-shuffling, lib/shflpsf.m.
"""

import json

import numpy as np
from pulserver.recon.handlers.pics import wavelet_axes
from scipy.optimize import minimize

from attribution import Case, P, R, bt, centered, ct, dx, makeop, nrmse, torch
from native import shift, subject


def axis(n, step):
    return (np.arange(n) - n // 2) * step


def spread(x, phase):
    n = x.shape[1]
    w = (phase.shape[-1] - n) // 2
    k = centered(np.pad(x, ((0, 0), (w, w))), (-1,))
    return centered(k * np.exp(2j * np.pi * phase), (-1,), True)[:, w : w + n]


def refine_plane(x, coord, k):
    """Estimate one independent axis using the plane near zero on the other axis."""
    h = int(np.argmax(abs(np.fft.rfft(k))[1:]) + 1)
    t = np.arange(len(k)) * 2 * np.pi * h / len(k)
    W = np.stack([np.cos(t), np.sin(t)])
    q = np.zeros_like(k)
    offset = 0.0
    log = []
    for move in [False, True, False]:
        n = x.shape[1]
        w = (len(k) - n) // 2
        spec = centered(np.pad(x / np.linalg.norm(x), ((0, 0), (w, w))), (-1,))

        def phase(p):
            if move:
                return p[0] * 0.001 * (k + q)
            return coord[:, None] * (p @ W)

        def objective(p):
            y = centered(spec * np.exp(2j * np.pi * phase(p)), (-1,), True)
            grad = y - np.roll(y, 1, axis=-1)
            if move:
                grad = grad - np.roll(grad, 1, axis=0)
            return 0.5 * np.tanh(50 * abs(grad)).sum()

        p0 = np.zeros(1 if move else 2)
        r = minimize(
            objective,
            p0,
            method="Nelder-Mead",
            options=dict(xatol=1.0e-8, fatol=1.0e-8, maxiter=2000),
        )
        assert r.success
        log.append([float(objective(p0)), float(r.fun)])
        x = spread(x, phase(r.x))
        if move:
            offset = float(r.x[0]) * 0.001
        else:
            q += r.x @ W
    return q, offset, dict(h=h, offset_mm=offset * 1000, costs=log)


def native():
    a = subject()
    k = np.load(P / "clinical_g8_32.npy")
    rows = []
    for stress in [0, 1]:
        real = shift(k, [1.4, 0.8]) * [0.96, 1.04] if stress else k
        for i, x in enumerate([a[:, 128], a[88]]):
            coord = axis(len(x), 0.001)
            delta = real[:, i] - k[:, i]
            initial = spread(x, -coord[:, None] * delta)
            est, off, info = refine_plane(initial, coord, k[:, i])
            post = spread(x, coord[:, None] * (est - delta) + off * (k[:, i] + est))
            info.update(
                axis="zy"[i],
                stress=stress,
                before=nrmse(abs(initial), x),
                after=nrmse(abs(post), x),
                rms_before=float(delta.std()),
                rms_after=float((est - delta).std()),
            )
            rows.append(info)
            print("native", info, flush=True)
    (R / "blind_native.json").write_text(json.dumps(rows, indent=2))


def run(key):
    torch.manual_seed(7)
    a = Case(key)
    U = a.base[:, :2]
    op = makeop(a.maps, U[:, :1], dx, a.pos, a.nom, a.k0)
    norm = bt.optim.data_scaling(a.y, A=op)
    prior = bt.priors.Wavelet(wavelet_axes(op.ishape, (-1, -2, -3)), 0.005)
    x = bt.optim.fista(a.y / norm, op, prior, maxiter=50, eigen=True).numpy()[0]
    calibrate(a, x, "blind")


def calibrate(a, x, label):
    key = a.key
    U = a.base[:, :2]
    q = []
    offsets = []
    details = []
    for i, plane in enumerate([x[:, 32], x[6]]):
        delta, off, info = refine_plane(
            plane, axis(len(plane), dx) + 0.5 * dx, a.nom[:, i]
        )
        q.append(delta)
        offsets.append(off)
        details.append(info)
    delta = np.stack(q, axis=1)
    fitted = a.nom + delta
    d = (0.5 * dx) * delta.sum(1) + fitted @ np.asarray(offsets)
    measured = a.y * ct(np.exp(2j * np.pi * d))
    model = makeop(a.maps, U, dx, a.pos, fitted, a.k0)
    sol = bt.optim.cg(measured, model, lambda_=1e-5, maxiter=70, tol=1e-7)
    c = sol.numpy()
    target = a.c0[:2].reshape(c.shape)
    real = shift(a.nom, [0.35, 0.2]) * [0.96, 1.04] if key.endswith("1") else a.nom
    stats = dict(
        key=key,
        planes=details,
        rms_before=(real - a.nom).std(0).tolist(),
        rms_after=(real - fitted).std(0).tolist(),
        coeff=[nrmse(abs(y), abs(t)) for y, t in zip(c, target)],
        series=nrmse(abs(U @ c.reshape(2, -1)), abs(a.frames)),
    )
    print(key, stats, flush=True)
    (R / (key + "_" + label + ".json")).write_text(json.dumps(stats, indent=2))
    np.savez_compressed(
        R / (key + "_" + label + ".npz"),
        c=c,
        target=target,
        nom=a.nom,
        fit=fitted,
        real=real,
        initial=x,
    )


if __name__ == "__main__":
    native()
    for key in ["f1", "m1", "f0", "m0"]:
        run(key)
