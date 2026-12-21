"""Empirical Rayleigh quotients on the masked normal operator, without changing step size."""

import json

import numpy as np

from receive import R
from wave_rx import Wave


def power(label, iters=7):
    m = np.load(R / f"{label}_fit.npy", mmap_mode="r")
    op = Wave(m)
    rng = np.random.default_rng(42)
    x = rng.normal(size=(3, op.p)).astype("F")
    x += 1j * rng.normal(size=x.shape).astype("f")

    def dot(u, v):
        return float(np.sum((u.conj() * v).real, dtype="d"))

    x /= np.sqrt(dot(x, x))
    rows = []
    for i in range(iters):
        a = op.apply(0, x=x)
        v = dot(x, a)
        rows.append(
            dict(
                iteration=i + 1,
                rayleigh=v,
                residual_norm=np.sqrt(dot(a - v * x, a - v * x)),
            )
        )
        x = a / np.float32(np.sqrt(dot(a, a)))
        print(label, i + 1, v, flush=True)
    (R / f"{label}_power.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    for label in ("16_8_0", "32_8_0"):
        power(label)
