"""Measure the 2-by-2 encoding Gram on one smooth spatial mode.

The physical samples of h times coil sensitivity are independent of train
position. Summing line energies by time leaves only a tiny matrix product.
"""

import json
from pathlib import Path

import numpy as np

from mp_physics import fourier


def main():
    m = np.load("mask.npy")
    h = np.zeros(m.shape, "F")
    z, y, x = np.ogrid[-88:88, -128:128, -128:128]
    h.real = np.exp(-(x * x + y * y + z * z) / (2 * 32**2)) * m
    h /= np.linalg.norm(h)
    maps = np.load("rx/32_16_0_true.npy", mmap_mode="r")
    seqs = [np.load(f"../{d}/results/train2.npz") for d in ("mprage", "target")]
    ref = seqs[1]
    np.testing.assert_allclose(seqs[0]["wave"], ref["wave"], atol=5e-6)
    np.testing.assert_allclose(seqs[0]["k0"], ref["k0"], atol=2e-6)
    U = np.load("results/basis.npy")[:, :2].astype("D")
    np.testing.assert_array_equal(U, np.load("../mprage/results/basis.npy")[:, :2])
    weights = np.zeros((16, 176, 256))
    image = np.zeros_like(h)
    for i, coil in enumerate(maps):
        image[m] = h[m] * coil
        data = fourier(image, ref["k0"], ref["wave"])
        weights[i] = np.sum(np.square(np.abs(data)), axis=-1, dtype="d")
        del data
    np.testing.assert_allclose(
        weights.sum(),
        np.sum(abs(h[m]) ** 2 * np.sum(abs(maps) ** 2, axis=0)),
        rtol=1.0e-5,
    )
    np.save("probe_energy.npy", weights)
    out = {}
    for seq in seqs:
        z, y, t = seq["z"] - 88, seq["y"] - 128, seq["t"]
        for n in (8, 16):
            p = weights[:n, z, y].sum(0)
            a = np.bincount(t, weights=p, minlength=256)
            g = U.conj().T @ (a[:, None] * U)
            np.testing.assert_allclose(
                g, U[t].conj().T @ (p[:, None] * U[t]), atol=1.0e-12
            )
            eig = np.linalg.eigvalsh(g)
            offsets = []
            for j in range(256):
                s = np.roll(a, j)
                offsets.append(np.linalg.eigvalsh(U.conj().T @ (s[:, None] * U))[0])
            rec = {
                "c1_energy": g[0, 0].real,
                "c2_energy": g[1, 1].real,
                "correlation": abs(g[0, 1]) / np.sqrt(g[0, 0].real * g[1, 1].real),
                "eig_min": eig[0],
                "eig_max": eig[1],
                "encoding_condition": np.sqrt(eig[1] / eig[0]),
                "min_eig_percentile": 100
                * float(np.mean(np.asarray(offsets) <= offsets[0])),
                "median_min_eig": np.median(offsets),
                "min_eig_all": offsets,
            }
            out[f"{len(t) // 256}_{n}"] = rec
            print(
                len(t) // 256,
                n,
                {key: round(v, 6) for key, v in rec.items() if key != "min_eig_all"},
                flush=True,
            )
    Path("probe.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
