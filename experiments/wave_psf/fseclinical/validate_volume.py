"""Adjoint and normal checks against an explicit spatial coil and independent direct DFT samples."""

import numpy as np

from volume import Encoding, N, R, Y, Z, fx, rel, shape


def run():
    seq = np.load(R / "train2.npz")
    op = Encoding(seq, np.load(R / "basis.npy"))
    rng = np.random.default_rng(167)
    v = np.zeros(shape, "F")
    pts = np.array([[69, 90, 137], [128, 93, 65], [95, 155, 134], [74, 132, 100]])
    v[tuple(pts.T)] = np.array([0.92, 0.1 + 0.45j, -0.4 + 0.2j, 1.3j])
    a = fx(v, seq["k0"], seq["wave"])
    b = np.fft.fftshift(op.f(v), axes=0).transpose(1, 2, 0) * op.sign[:, :, None]
    error = rel(a, b)
    del b
    direct = []
    for i in [3, 65, 1234, 3307, 7578]:
        iz, iy = seq["z"][i] - 88, seq["y"][i] - 128
        # Direct phase of an explicitly modulated receive channel.
        dz, dy = [-1, 1]
        k = np.column_stack(
            [
                seq["wave"] + [iz / 0.176, iy / 0.256],
                seq["k0"] + (np.arange(N) - 210) / 0.420,
            ]
        )
        p = (pts - [88, 128, 128]) * 0.001
        coil = np.exp(2j * np.pi * (p[:, 0] * dz / 0.176 + p[:, 1] * dy / 0.256))
        d = (np.exp(-2j * np.pi * k @ p.T) @ (v[tuple(pts.T)] * coil)) / np.sqrt(
            Z * Y * N
        )
        direct.append(rel(a[(iz - dz) % Z, (iy - dy) % Y], d))
    del a
    y = np.load("measurements.npy", mmap_mode="r")
    # Dense coefficient test includes all lines, all channels and complex phases.
    coeff = rng.standard_normal((3, *shape), dtype="f") + 1j * rng.standard_normal(
        (3, *shape), dtype="f"
    )
    lhs = np.zeros_like(y)
    for r in range(3):
        data = fx(coeff[r], seq["k0"], seq["wave"])
        for c, (z, k, w) in enumerate(op.ids):
            lhs[c] += data[z, k] * (w * op.U[op.t, r, None])
        del data
    adj = op.rhs(y)
    a = np.vdot(lhs, y)
    b = np.vdot(coeff, adj)
    dt = float(abs(a - b) / max(abs(a), abs(b)))
    del adj
    exp = op.rhs(lhs)
    del lhs
    fast = op.normal(coeff)
    normal = rel(exp, fast)
    stats = dict(
        explicit_vs_fast_forward=error,
        analytic_DFT_max=max(direct),
        complex_dot=dt,
        normal=normal,
    )
    print(stats, flush=True)
    import json

    (R / "operator_checks.json").write_text(json.dumps(stats, indent=2))
    assert max(error, normal, max(direct)) < 2.0e-5 and dt < 3.0e-4


if __name__ == "__main__":
    run()
