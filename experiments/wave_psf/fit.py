"""Use unmodified BARTorch WaveCalibration on the acquired samples."""

import json
import sys
import time
from pathlib import Path

import numpy as np
from bartorch.linop import WaveCalibration
from scipy.ndimage import binary_erosion

P = Path("out")


def grids(d, key):
    vol = []
    for mask in [d["mask"], ~d["mask"]]:
        _, z, y = d["rows"][mask].T
        assert len(z) == len(set(zip(z, y)))
        v = np.zeros((12, 12, 64, 128), "F")
        v[:, z, y] = np.load(P / (key + "_mrd.npy"))[mask].transpose(1, 0, 2)
        vol.append(v)
    return vol


def estimate(v, b, k, fov):
    region = np.any(v != 0, axis=(0, -1))
    margin = np.ceil(abs(k).max(0) * fov).astype(int)
    keep = binary_erosion(region, np.ones(2 * margin + 1)) & np.any(
        b != 0, axis=(0, -1)
    )
    if not keep.any():
        return dict(lines=0)
    start = time.time()
    cal = WaveCalibration(v, b, k, (*v.shape[1:3], v.shape[-1] // 2), fov)
    return dict(
        lines=int(keep.sum()),
        scale=cal.scale,
        delay=cal.delay,
        seconds=time.time() - start,
    )


def run(key):
    d = np.load(P / (key + ".npz"))
    v, b = grids(d, key)
    nom = np.load(P / (key[0] + "0.npz"))["wave"]
    np.testing.assert_allclose(
        d["wave"], nom * ([0.96, 1.04] if key.endswith("1") else [1, 1]), atol=2.0e-4
    )
    out = {}
    for ny in [24, 26, 28, 32, 36, 40, 48] if key.startswith("g") else [32]:
        cen = v.copy()
        cen[:, :, : 32 - ny // 2] = 0
        cen[:, :, 32 + ny // 2 :] = 0
        r = estimate(cen, b, nom, (0.048, 0.256))
        print(key, ny, r, flush=True)
        out[ny] = r
        (P / (key + "_fit.json")).write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    for key in sys.argv[1:] or ["g0", "g1", "p0", "p1", "f0", "f1", "m0", "m1"]:
        run(key)
