"""Diagnostic at fixed views. Requires the CPU FFTW build in each case directory."""

import json
from pathlib import Path

import numpy as np
from scipy import fft

from wave_rx import Wave


def central():
    # Coordinates are cycles across the 256 mm field of view, in z,y,x order.
    s = np.load("results/train2.npz")
    u = np.load("results/basis.npy").astype("D")
    h = np.arange(len(s["wave"]))
    x = 0.256 * ((h - 630) / 1.260 + s["k0"])
    keep = abs(x) <= 8
    pe = np.stack((s["z"], s["y"]), 1).astype(float) - 128
    r2 = np.sum((pe[:, None] + s["wave"][keep] * 0.256) ** 2, axis=-1) + x[keep] ** 2
    v = u[s["t"]]
    result = {"nearest": float(np.sqrt(r2.min())), "balls": {}}
    for r in (1, 1.5, 2, 2.5, 3, 4, 6, 8):
        n = (r2 <= r * r).sum(1)
        gram = v.conj().T @ (v * n[:, None])
        result["balls"][r] = {
            "samples": int(n.sum()),
            "views": int((n > 0).sum()),
            "eigenvalues": np.linalg.eigvalsh(gram).tolist(),
        }
    return result


def mode():
    # Compress the exact normal operator to a 2D subspace, without any regularizer.
    # Use the known coil phase gauge and one shared unit-norm proton density template.
    maps = np.load("rx/32_16_0_true.npy", mmap_mode="r")
    op = Wave(maps, 2)
    f = np.load("fields.npy", mmap_mode="r")[:, op.mask]
    a = f.sum(0).astype("d")
    a /= np.linalg.norm(a)
    x = np.zeros((2, len(a)), "F")
    g = np.zeros((2, 2), "D")
    for j in range(2):
        x.fill(0)
        x[j] = a
        g[:, j] = op.apply(0, x=x).astype("D") @ a
    np.testing.assert_allclose(g, g.conj().T, atol=2e-8)
    return {
        "gram_real": g.real.tolist(),
        "gram_imag": g.imag.tolist(),
        "eigenvalues": np.linalg.eigvalsh(g).tolist(),
        "condition": float(np.linalg.cond(g)),
    }


def errors():
    mask = np.load("mask.npy")
    f = np.load("fields.npy", mmap_mode="r")[:, mask]
    u = np.load("results/basis.npy")
    s = np.load("results/aligned.npz")["carry"].mean(0)
    c = np.load("r2/shift_2_32_16_0_fit_admm_c12.npy")
    axis = (fft.fftfreq(256) * 256) ** 2
    r2 = axis[:, None, None] + axis[None, :, None] + axis[None, None, :]
    stats = {}
    for j in (31, 48):
        e = np.zeros(mask.shape, "f")
        e[mask] = abs(u[j] @ c) - abs(s[j] @ f)
        power = abs(fft.fftn(e)) ** 2
        stats[j] = {
            r: float(100 * power[r2 <= r * r].sum(dtype="d") / power.sum(dtype="d"))
            for r in (1, 2, 4, 8, 16)
        }
    return stats


def paired():
    # Run inside psf_truth after both solves have finished.
    f = Path("r2/shift_2_32_16_0_fit_admm_c12.npy")
    a, b = np.load(Path("../psf_refine") / f), np.load(f)
    u = np.load("results/basis.npy")

    def rel(x, y):
        return float(100 * np.linalg.norm(abs(x) - abs(y)) / np.linalg.norm(abs(y)))

    return {
        "coeff_pct": [rel(x, y) for x, y in zip(a, b, strict=True)],
        "ti_pct": {j: rel(u[j] @ a, u[j] @ b) for j in (2, 31, 48, 128)},
    }


if __name__ == "__main__":
    import sys

    p = Path("central_cpu.json")
    out = json.loads(p.read_text()) if p.exists() else {}
    for arg in sys.argv[1:]:
        data = {"mode": mode, "central": central, "errors": errors, "paired": paired}[
            arg
        ]()
        print(arg, data, flush=True)
        out[arg] = data
        p.write_text(json.dumps(out, indent=2))
