"""Reconstruction accuracy over the entire 3D grid for retained CSF history."""

import json
from pathlib import Path

import numpy as np

R = Path("results")


def energy(x):
    return float(np.sum(abs(x) ** 2, dtype="d"))


def run():
    U = np.load(R / "basis.npy")
    S = np.load(R / "aligned.npz")["carry"].astype("F").mean(0)
    fields = np.load("fields.npy", mmap_mode="r")
    results = {}
    for mode in ["warm", "cold"]:
        x = np.load("carry_" + mode + ".npy", mmap_mode="r")
        rows = {}
        for key, row, c in [
            ("c" + str(i + 1), q, x[i]) for i, q in enumerate(U.T @ S)
        ] + [("e" + str(i + 1), S[i], i) for i in [0, 23, 63, 127, 255]]:
            t = np.einsum("j,jzyx->zyx", row, fields)
            v = np.einsum("j,jzyx->zyx", U[c], x) if isinstance(c, int) else c
            rows[key] = 100 * np.sqrt(energy(abs(v) - abs(t)) / energy(t))
        results[mode] = rows
        print(mode, rows)
    Path("global_csf.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    run()
