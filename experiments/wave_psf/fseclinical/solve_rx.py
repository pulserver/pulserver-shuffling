"""Full 1 mm rank-three solve. Sparse support storage, dense block proximal map."""

import json
import sys
import time

import numpy as np

from llr import shrink
from receive import R
from wave_rx import Wave


def solve(label, arm, steps=40, lam=8.0e-5):
    tag = f"{label}_{arm}"
    maps = np.load(R / f"{tag}.npy", mmap_mode="r")
    op = Wave(maps)
    t0 = time.perf_counter()
    y = op.load(label)
    y2 = np.linalg.norm(y.astype("D"))
    b = op.apply(1, y=y)
    del y
    x = np.zeros_like(b)
    z = x.copy()
    buf = np.zeros((3, *op.mask.shape), "F")
    ij = np.flatnonzero(op.mask)
    # Each phase-encoding point is visited once. The row-norm bound follows
    # from a unitary FFT, unit-modulus Wave factors and contractive compression.
    step = np.float32(0.98 / (np.sum(op.U**2, axis=1).max() * 1.0001))
    assert step * op.L <= 1
    t = 1.0
    info = dict(
        step=float(step),
        L=op.L,
        weight=lam,
        seconds_rhs=time.perf_counter() - t0,
        steps={},
    )
    print(tag, info, flush=True)
    for i in range(1, steps + 1):
        a = op.apply(0, x=z) if i > 1 else np.zeros_like(z)
        z += step * (b - a)
        buf.reshape(3, -1)[:, ij] = z
        f = shrink(buf, lam * step)
        new = np.ascontiguousarray(f.reshape(3, -1)[:, ij])
        del f
        u = 0.5 * (1 + np.sqrt(1 + 4 * t * t))
        z = new + np.float32((t - 1) / u) * (new - x)
        x = new
        t = u
        dt = time.perf_counter() - t0
        print(tag, i, round(dt, 2), flush=True)
        if i in (10, 20, 30, steps):
            np.save(R / f"{tag}_c{i}.npy", x)
            info["steps"][i] = dt
    resid = op.apply(2, x=x) - op.load(label)
    info["residual_pct"] = 100 * np.linalg.norm(resid.astype("D")) / y2
    print(info, flush=True)
    (R / f"{tag}_solver.json").write_text(json.dumps(info, indent=2))


if __name__ == "__main__":
    for arm in sys.argv[2:] or ["true", "fit"]:
        solve(sys.argv[1], arm)
