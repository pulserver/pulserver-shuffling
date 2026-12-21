"""Measure tissue errors away from fluid, using the prior 3 mm definition."""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt


def run(name, source=None, *, rank=2):
    mask = np.load("mask.npy")
    f = np.load("fields.npy", mmap_mode="r")[:, mask]
    csf = np.zeros_like(mask)
    csf[mask] = f[0] >= 0.2
    distance = distance_transform_edt(~csf)[mask]
    groups = {
        "tissue_gt3mm": (distance > 3) & ((f[1] + f[2]) > 0.5),
        "fluid": f[0] > 0.8,
    }
    r = Path(f"r{rank}")
    c = np.load(source or r / f"{name}_c8.npy", mmap_mode="r")
    with np.load(r / f"{name}_planes.npz") as data:
        U, S = data["U"], data["S"]
    rows = {}
    for key, sel in groups.items():
        ix = np.flatnonzero(sel)
        num = den = 0.0
        for start in range(0, len(ix), 8192):
            sl = ix[start : start + 8192]
            ref = abs(S @ f[:, sl])
            num += np.sum((abs(U @ c[:, sl]) - ref) ** 2, dtype="d")
            den += np.sum(ref**2, dtype="d")
        rows[key] = {"count": len(ix), "series": 100 * np.sqrt(num / den)}
    print(name, rows, flush=True)
    (r / f"{name}_regions.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    run(*sys.argv[1:])
