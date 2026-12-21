"""FFTW operator with the clinical mask and centered acquisition signs."""

import ctypes as ct
import os
import time

import numpy as np

from receive import R, shape
from volume import fx, phase


class Wave:
    def __init__(self, maps):
        self.mask = np.load("mask.npy")
        seq = self.seq = np.load("results/train2.npz")
        t, z, y = [seq[k] for k in ("t", "z", "y")]
        self.sign = 1 - 2 * ((z + y) % 2)
        idx = ((z - 88) % 176) * 256 + (y - 128) % 256
        assert np.unique(idx).size == 9216
        self.U = np.load("results/basis.npy")
        u = (self.U[t].T * self.sign).astype("f")
        h = np.arange(420)
        ramp = np.exp(-2j * np.pi * seq["k0"] * 0.001 * np.where(h < 210, h, h - 420))
        wave = phase(np.fft.ifftshift(seq["wave"], axes=0))
        bounds = np.r_[0, np.cumsum(self.mask.sum(-1).ravel())]
        ix = (np.nonzero(self.mask)[2] - 128) % 420
        self.nc, p = maps.shape
        self.p = p
        assert p == int(self.mask.sum())
        assert maps.dtype == np.complex64
        self.args = [
            np.ascontiguousarray(v, dtype=d)
            for v, d in zip(
                [bounds, ix, idx, u, ramp, wave, maps],
                ["i", "i", "i", "f", "F", "F", "F"],
            )
        ]
        self.L = float(
            np.sum(self.U**2, axis=1).max() * np.sum(abs(maps) ** 2, axis=0).max()
        )
        self.threads = int(os.getenv("RX_THREADS", "8"))
        self.work = np.zeros((3, 176, 256, 420), "F")
        self.lib = ct.CDLL("./rx_cpu.so")
        self.lib.init_rx.restype = None
        self.lib.rx.restype = None
        self.lib.rx.argtypes = [ct.c_int] * 3 + [ct.c_void_p] * 11
        self.lib.init_rx()

    def apply(self, mode, x=None, y=None):
        out = np.zeros((3, self.p), "F")
        if x is None:
            x = out
        if y is None:
            y = np.empty((self.nc, 420, 9216), "F")
        assert x.shape == out.shape and y.shape == (self.nc, 420, 9216)
        assert (
            x.flags.c_contiguous
            and y.flags.c_contiguous
            and x.dtype == y.dtype == np.complex64
        )
        self.lib.rx(
            mode,
            self.nc,
            self.threads,
            *[v.ctypes.data for v in [*self.args, x, y, out, self.work]],
        )
        return y if mode == 2 else out

    def load(self, label):
        return np.ascontiguousarray(
            np.fft.ifftshift(
                np.load(R / f"{label}_data.npy", mmap_mode="r")[: self.nc].transpose(
                    0, 2, 1
                ),
                axes=1,
            )
        )


def check():
    label = "16_8_0"
    sm = np.load(R / f"{label}_true.npy", mmap_mode="r")[:2]
    op = Wave(sm)
    rng = np.random.default_rng(42)
    a = rng.standard_normal((3, op.p), dtype="f") + 1j * rng.standard_normal(
        (3, op.p), dtype="f"
    )
    t0 = time.perf_counter()
    y = op.apply(2, x=a)
    print("fwd", time.perf_counter() - t0, flush=True)
    t0 = time.perf_counter()
    b = op.apply(0, x=a)
    print("normal", time.perf_counter() - t0, flush=True)
    ref = op.apply(1, y=y)
    err = np.linalg.norm(b - ref) / np.linalg.norm(ref)
    d = op.load(label)
    lhs = np.vdot(y.astype("D"), d.astype("D"))
    rhs = np.vdot(a.astype("D"), op.apply(1, y=d).astype("D"))
    dot = abs(lhs - rhs) / abs(lhs)
    seq = op.seq
    t, z, w = [seq[k] for k in ("t", "z", "y")]
    f = np.zeros(shape, "F")
    oracle = np.zeros((9216, 420), "F")
    for j in range(3):
        f[op.mask] = sm[0] * a[j]
        oracle += (
            fx(f, seq["k0"], seq["wave"])[(z - 88) % 176, (w - 128) % 256]
            * op.U[t, j, None]
        )
    e = np.linalg.norm(oracle - np.fft.fftshift(y[0].T, axes=1)) / np.linalg.norm(
        oracle
    )
    stats = dict(dot=float(dot), normal=float(err), forward=float(e))
    print(stats, flush=True)
    assert max(stats.values()) < 2.0e-6
    import json

    (R / "checks.json").write_text(json.dumps(stats))


if __name__ == "__main__":
    check()
