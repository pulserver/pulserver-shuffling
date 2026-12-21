"""Look for focal changes and widespread signal leakage in the paired FSE experiment."""

import csv
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt, uniform_filter

R = Path("results")


def measure(method):
    f = np.load("fields.npy", mmap_mode="r")
    c, g, w = f
    d = distance_transform_edt(c < 0.05)
    roi = ((g > 0.95 * 0.86) | (w > 0.95 * 0.77)) & (c == 0) & (d >= 5)

    def box(x):
        return uniform_filter(x.astype("d"), size=5, mode="constant") * 125

    centers = roi & (box(roi) > 99.5)
    assert centers.sum() > 1000
    p = np.where(roi)
    data = f[(slice(None), *p)]
    A, B = [
        np.load(arm + "_" + method + ".npy", mmap_mode="r")[(slice(None), *p)]
        for arm in ["carry", "reset"]
    ]
    U = np.load(R / "basis.npy")
    S = np.load(R / "aligned.npz")["carry"].astype("F").mean(0)

    def weighted(arr):
        grid = np.zeros_like(c)
        grid[p] = arr
        return box(grid)[centers]

    rows = []
    for i in [0, 23, 63, 127, 255]:
        ref = abs(S[i] @ data)
        delta = abs(U[i] @ B) - abs(U[i] @ A)
        ratios = 100 * abs(delta) / ref
        energy = np.sqrt(np.maximum(0, weighted(delta**2)) / weighted(ref**2)) * 100
        k = energy.argmax()
        pos = np.argwhere(centers)[k]
        rows.append(
            dict(
                method=method,
                echo=i + 1,
                n_centers=int(centers.sum()),
                voxel_p99=np.percentile(ratios, 99),
                voxel_p999=np.percentile(ratios, 99.9),
                patch_p99=np.percentile(energy, 99),
                patch_max=energy[k],
                z=pos[0],
                y=pos[1],
                x=pos[2],
            )
        )
        print(method, i + 1, rows[-1], flush=True)
    with open("local_" + method + ".csv", "w", newline="") as fp:
        dest = csv.DictWriter(fp, fieldnames=rows[0])
        dest.writeheader()
        dest.writerows(rows)


if __name__ == "__main__":
    for m in sys.argv[1:] or ["warm", "cold"]:
        measure(m)
