"""Re-run the prior 16 ideal Fourier modes with the conservative step on the original data."""

import json

import numpy as np

from llr import shrink
from receive import R
from volume import Encoding, build
from wave_rx import Wave


class Ideal(Wave):
    def __init__(self):
        mask = np.load("mask.npy")
        super().__init__(np.ones((1, mask.sum()), "F"))
        self.G = np.ascontiguousarray(build(self.seq, self.U)[1])

    def normal(self, x):
        assert (
            x.shape == (3, self.p) and x.flags.c_contiguous and x.dtype == np.complex64
        )
        out = np.zeros_like(x)
        self.lib.rx(
            3, 1, 3, *[v.ctypes.data for v in [*self.args, x, self.G, out, self.work]]
        )
        return out


def run():
    op = Ideal()
    f = np.load("carry_rhs.npy", mmap_mode="r")
    b = np.ascontiguousarray(f[:, op.mask])
    old = Encoding(op.seq, op.U)
    test = old.normal(np.array(f))[:, op.mask]
    error = np.linalg.norm(op.normal(b) - test) / np.linalg.norm(test)
    print("operator", error, flush=True)
    assert error < 3.0e-6
    del test, old
    buf = np.zeros((3, *op.mask.shape), "F")
    ij = np.flatnonzero(op.mask)
    step = np.float32(0.98 / (np.sum(op.U**2, axis=1).max() * 1.0001))
    x = np.zeros_like(b)
    z = x.copy()
    t = 1.0
    for j in range(1, 41):
        z += step * (b - op.normal(z))
        buf.reshape(3, -1)[:, ij] = z
        f = shrink(buf, step * 8.0e-5)
        new = np.ascontiguousarray(f.reshape(3, -1)[:, ij])
        previous = t
        t = 0.5 * (1 + np.sqrt(1 + 4 * t * t))
        z = new + np.float32((previous - 1) / t) * (new - x)
        x = new
        del f
        if not j % 10:
            np.save(R / f"ideal_c{j}.npy", x)
            print("ideal", j, flush=True)
    (R / "ideal_operator.json").write_text(
        json.dumps(dict(relative=float(error), step=float(step)))
    )


if __name__ == "__main__":
    run()
