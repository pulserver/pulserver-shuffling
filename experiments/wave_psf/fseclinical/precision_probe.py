"""Finite precision control for the spoiled train. Propagate signed Fourier orders.

This is a numerical oracle in the experiment only. No signal generated here enters
the inverse problem. Exact integer shifts implement one winding per TR.
"""

import json
from pathlib import Path

import numpy as np

from gre_history import evolution


def direct(seq, points, initial, fp32, rf):
    real = np.float32 if fp32 else np.float64
    ctype = np.complex64 if fp32 else np.complex128
    T1, T2 = points.astype(real).T
    n = len(seq["tx"])
    phi = np.arange(n) * np.deg2rad(117) * (np.arange(n) + 1) / 2
    if rf == "played":
        tx = seq["ph"]
        rx = seq["rx"]
    else:
        tx = rx = phi
    # Propagate two initial Z values, avoiding truncation by retaining all signed orders.
    F = np.zeros((2 * n + 1, 2, len(points)), ctype)
    Z = np.zeros_like(F)
    Z[n, 1] = -1

    def delay(dt):
        e1 = np.exp(-real(dt) / T1)
        e2 = np.exp(-real(dt) / T2)
        F[:] *= e2
        Z[:] *= e1
        Z[n] += real(1) - e1

    delay(seq["tx"][0])
    out = []
    for j in range(n):
        angle = real(seq["flips"][j])
        rot = ctype(np.exp(1j * tx[j]))
        p = F * rot.conjugate()
        # Real and imaginary components in the RF frame, transformed to signed orders.
        px = (p + p[::-1].conj()) * real(0.5)
        py = (p - p[::-1].conj()) * ctype(-0.5j)
        c, s = np.cos(angle), np.sin(angle)
        F = rot * (px + ctype(1j) * (c * py - s * Z))
        Z = s * py + c * Z
        delay(seq["adc"][j] - seq["tx"][j])
        out.append((F[n] * ctype(np.exp(-1j * rx[j]))).conj())
        F[1:] = F[:-1].copy()
        F[0] = 0
        delay((seq["tx"][j + 1] if j + 1 < n else seq["tr"]) - seq["adc"][j])
    z = initial
    hist = []
    a, b = np.array(out).transpose(1, 0, 2)
    for i in range(32):
        if i >= 3:
            hist.append(a + (b - a) * z)
        z = Z[n, 0].real + (Z[n, 1].real - Z[n, 0].real) * z
    return np.array(hist)


def check():
    from mprage_boundary import dictionary

    D = Path("results")
    tr = np.load(D / "train2.npz")
    points = np.load(D / "signals.npz")["points"]
    t = json.loads((D / "limits.json").read_text())["inversion_center_s"]
    z0 = 1 + (evolution(points)[1] - 1) * np.exp(-t / points[:, 0])
    ref = np.load(D / "aligned.npz")["carry"]
    engine = dictionary(tr, points, len(ref), initial=z0)

    def err(a, b):
        return (
            np.linalg.norm(a - b, axis=(0, 1)) / np.linalg.norm(b, axis=(0, 1))
        ).tolist()

    report = {}
    for mode in ("played", "ideal"):
        for single in (False, True):
            s = direct(tr, points, z0, single, mode)
            report[mode + ("_32" if single else "_64")] = dict(
                vs_iso=err(s, ref), vs_engine=err(s, engine)
            )
    assert max(report["played_64"]["vs_iso"]) < 1e-10
    print(report)
    Path("precision.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    check()
