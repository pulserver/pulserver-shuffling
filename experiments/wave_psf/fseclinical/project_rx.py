"""Apply the same GRE-derived unitary projection to data and normalized native maps."""

import sys
import time

import numpy as np

from estimate_rx import expand
from receive import R, shape
from volume import fx


def prepare(n=16, k=8, noise=0):
    label = f"{n}_{k}_{noise}"
    tag = f"{n}_5_32_{noise}"
    Q = np.load(R / f"Q{tag}.npy")[:k]
    mask = np.load("mask.npy")
    mm = np.load(R / f"low{tag}.npy")
    truth = np.load(R / f"maps{n}.npy", mmap_mode="r")
    np.testing.assert_allclose(Q @ Q.conj().T, np.eye(k), atol=2.0e-6)
    for name in ["true", "fit"]:
        out = np.lib.format.open_memmap(
            R / f"{label}_{name}.npy", mode="w+", dtype="F", shape=(k, int(mask.sum()))
        )
        if name == "true":
            for j in range(0, truth.shape[1], 65536):
                out[:, j : j + 65536] = Q @ truth[:, j : j + 65536]
        else:
            ss = np.zeros(mask.sum(), "f")
            for j in range(n):
                sm = expand(mm[j])[mask]
                ss += abs(sm) ** 2
                out[:] += Q[:, j, None] * sm
            out[:] /= np.sqrt(ss)
        out.flush()
        print(
            label,
            name,
            "rss",
            np.percentile(np.sum(abs(out) ** 2, axis=0), [0, 50, 100]),
            flush=True,
        )
        del out


def measure(n=16, k=8, noise=0):
    label = f"{n}_{k}_{noise}"
    mask = np.load("mask.npy")
    maps = np.load(R / f"{label}_true.npy", mmap_mode="r")
    fields = np.load("fields.npy", mmap_mode="r")
    D = np.load("results/signals.npz")
    seq = np.load("results/train2.npz")
    t, z, y = [seq[v] for v in ["t", "z", "y"]]
    S = np.load("results/aligned.npz")["carry"].astype("F").reshape(-1, 3)
    out = np.lib.format.open_memmap(
        R / f"{label}_data.npy", mode="w+", dtype="F", shape=(k, len(t), 420)
    )
    delay = (np.arange(420) - 210) * 4.0e-6
    m = np.zeros(shape, "F")
    start = time.perf_counter()
    for coil, v in enumerate(maps):
        m[mask] = v
        for j, f in enumerate(fields):
            decay = np.exp(-delay / D["points"][j, 1]).astype("f")
            for parity in [0, 1]:
                sel = t % 2 == parity
                spatial = fx(f * m, seq["kx_echo"][parity], seq["wave"])
                out[coil, sel] += spatial[(z[sel] - 88) % 176, (y[sel] - 128) % 256] * (
                    S[sel, j, None] * decay
                )
                del spatial
        print(label, coil, time.perf_counter() - start, flush=True)
    out.flush()


if __name__ == "__main__":
    args = tuple(int(x) for x in sys.argv[1:])
    prepare(*args)
    measure(*args)
