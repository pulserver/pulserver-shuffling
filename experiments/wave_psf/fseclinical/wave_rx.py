"""FFTW operator with the clinical mask and centered acquisition signs."""

import ctypes as ct
import os
import time

import numpy as np

from receive import R, shape
from volume import fx, phase


class Wave:
    def __init__(self, maps, rank=3):
        self.mask = np.load("mask.npy")
        seq = self.seq = np.load("results/train2.npz")
        t, z, y = [seq[k] for k in ("t", "z", "y")]
        self.sign = 1 - 2 * ((z + y) % 2)
        nz, ny, nx = self.mask.shape
        if nx != 256 or (
            self.mask.shape != shape and not (ny == nz and ny in (360, 416))
        ):
            raise ValueError("Invalid phase-grid dimensions")
        idx = ((z - nz // 2) % nz) * ny + (y - ny // 2) % ny
        if not (
            t.shape == z.shape == y.shape == (len(t),) and np.unique(idx).size == len(t)
        ):
            raise ValueError("Expected distinct phase locations")
        self.N, self.M = len(seq["wave"]), len(t)
        self.lib = ct.CDLL("./rx_cpu.so")
        if not hasattr(self.lib, "rx_compact") or self.lib.rx_compact() != 1:
            raise ValueError("Recompile rx_cpu.cpp for compact workspace storage")
        compiled_y = self.lib.rx_ny() if hasattr(self.lib, "rx_ny") else 256
        if (
            nz != self.lib.rx_nz()
            or ny != compiled_y
            or (self.N, self.M)
            != (
                self.lib.rx_readout(),
                self.lib.rx_lines(),
            )
        ):
            raise ValueError(
                "Recompile rx_cpu.cpp for this sequence. Use -DMPRAGE for Wave MPRAGE."
            )
        self.rank = rank
        if rank != self.lib.rx_rank() or rank not in (2, 3):
            raise ValueError("Recompile rx_cpu.cpp with -DRANK_TWO for rank two")
        self.U = np.load("results/basis.npy")[:, :rank].copy()
        if (
            self.mask.dtype != bool
            or self.U.shape != (256, rank)
            or seq["wave"].shape != (self.N, 2)
        ):
            raise ValueError(
                "Invalid fixture dimensions for the fixed-rank FFTW harness"
            )
        u = (self.U[t].T * self.sign).astype("F")
        h = np.arange(self.N)
        ramp = np.exp(
            -2j * np.pi * seq["k0"] * 0.001 * np.where(h < self.N // 2, h, h - self.N)
        )
        if ny == 256:
            wave = phase(np.fft.ifftshift(seq["wave"], axes=0), nz)
        else:
            coord = (np.arange(ny) - ny // 2) * (0.256 / ny)
            k = np.fft.ifftshift(seq["wave"], axes=0)
            parts = np.exp(-2j * np.pi * k[:, :, None] * coord).astype("F")
            wave = parts[:, 0, :, None] * parts[:, 1, None, :]
        bounds = np.r_[0, np.cumsum(self.mask.sum(-1).ravel())]
        ix = (np.nonzero(self.mask)[2] - 128) % self.N
        self.nc, p = maps.shape
        self.p = p
        assert p == int(self.mask.sum())
        assert maps.dtype == np.complex64
        self.args = [
            np.ascontiguousarray(v, dtype=d)
            for v, d in zip(
                [bounds, ix, idx, u, ramp, wave, maps],
                ["i", "i", "i", "F", "F", "F", "F"],
            )
        ]
        self.L = float(
            np.sum(abs(self.U) ** 2, axis=1).max()
            * np.sum(abs(maps) ** 2, axis=0).max()
        )
        self.threads = int(os.getenv("RX_THREADS", "8"))
        self.work = np.zeros(
            (rank, self.N, int(np.count_nonzero(np.diff(bounds)))), "F"
        )
        self.lib.init_rx.restype = None
        self.lib.rx.restype = None
        self.lib.rx.argtypes = [ct.c_int] * 3 + [ct.c_void_p] * 11
        self.lib.init_rx()

    def apply(self, mode, x=None, y=None):
        out = np.zeros((self.rank, self.p), "F")
        if x is None:
            x = out
        if y is None:
            y = np.empty((self.nc, self.N, self.M), "F")
        assert x.shape == out.shape and y.shape == (self.nc, self.N, self.M)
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
        data = np.load(R / f"{label}_data.npy", mmap_mode="r")
        out = np.empty((self.nc, self.N, self.M), "F")
        for c in range(self.nc):
            out[c] = np.fft.ifftshift(data[c].T, axes=0)
        return out


def check(rank=3, label=None):
    if label is None:
        label = (
            "32_8_0" if rank == 2 or os.path.exists("results/mprage.json") else "16_8_0"
        )
    sm = np.load(R / f"{label}_true.npy", mmap_mode="r")[:2]
    op = Wave(sm, rank)
    rng = np.random.default_rng(42)
    a = rng.standard_normal((rank, op.p), dtype="f") + 1j * rng.standard_normal(
        (rank, op.p), dtype="f"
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
    del ref, d, b
    dot = abs(lhs - rhs) / abs(lhs)
    seq = op.seq
    t, z, w = [seq[k] for k in ("t", "z", "y")]
    f = np.zeros(shape, "F")
    if op.N in (1200, 1260):
        from mp_physics import fourier as transform
    else:
        transform = fx
    oracle = np.zeros((op.M, op.N), "F")
    for j in range(rank):
        f[op.mask] = sm[0] * a[j]
        oracle += (
            transform(f, seq["k0"], seq["wave"])[
                (z - shape[0] // 2) % shape[0], (w - 128) % 256
            ]
            * op.U[t, j, None]
        )
    e = np.linalg.norm(oracle - np.fft.fftshift(y[0].T, axes=1)) / np.linalg.norm(
        oracle
    )
    stats = {"dot": float(dot), "normal": float(err), "forward": float(e)}
    print(stats, flush=True)
    assert max(stats.values()) < 2.0e-6
    import json

    (R / ("checks.json" if rank == 3 else "checks2.json")).write_text(json.dumps(stats))


if __name__ == "__main__":
    import sys

    check(int(sys.argv[1]) if len(sys.argv) > 1 else 3, *sys.argv[2:])
