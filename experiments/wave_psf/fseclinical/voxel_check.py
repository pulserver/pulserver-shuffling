"""Signal-model stress test under a piecewise constant voxel assumption."""

import json
from pathlib import Path

import numpy as np


def run():
    y = np.load("rx/32_16_0_data.npy", mmap_mode="r")
    q = np.load("results/train2.npz")
    z = (q["z"] - 128) / 0.256
    v = (q["y"] - 128) / 0.256
    w = q["wave"]
    kx = (np.arange(len(w)) - len(w) // 2) / (len(w) * 0.001) + q["k0"]
    energy = np.zeros(y.shape[1:], dtype="d")
    for row in y:
        energy += abs(row) ** 2
    total = energy.sum()
    outside = outside71 = change = box = 0.0
    for i in range(0, len(z), 128):
        sl = slice(i, i + 128)
        kz = z[sl, None] + w[None, :, 0]
        ky = v[sl, None] + w[None, :, 1]
        radius = np.maximum(abs(kz), abs(ky))
        env = np.sinc(0.001 * kx[None, :]) * np.sinc(0.001 * kz) * np.sinc(0.001 * ky)
        e = energy[sl]
        outside += e[radius > 500].sum()
        outside71 += e[radius > 500 / 0.71].sum()
        change += np.sum(e * (1 - env) ** 2)
        box += np.sum(e * env**2)
    result = {
        "outside_pct": 100 * outside / total,
        "outside_071_pct": 100 * outside71 / total,
        "box_change_pct": 100 * np.sqrt(change / total),
        "box_norm": np.sqrt(box),
        "norm": np.sqrt(total),
    }
    print(result)
    Path("voxel.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    run()
