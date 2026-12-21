"""Full 1 mm accelerated CPU control. Idealized Fourier receive modes with a diagonalizable spatial Gram."""

import json
import os
import time
from pathlib import Path

import numpy as np
from scipy import fft

R = Path("results")
W = int(os.environ.get("FFT_THREADS", "6"))
Z, Y, X, N = 176, 256, 256, 420
shape = (Z, Y, X)
D = np.load(R / "signals.npz")


def rel(x, y):
    return float(np.linalg.norm(x - y) / np.linalg.norm(y))


def modes():
    # A unitary change of virtual channels preserves least squares. These modes
    # approximate a smooth 4x4 receive lattice with no readout dependence.
    a = np.array([(z, y) for z in range(-2, 2) for y in range(-2, 2)])
    w = np.exp(-np.sum((a + 0.5) ** 2, axis=1) / 3.0)
    return list(zip(a, np.sqrt(w / w.sum()).astype("f")))


def phase(k, nz=Z):
    z = (np.arange(nz) - nz // 2) * 0.001
    y = (np.arange(Y) - Y // 2) * 0.001
    return (
        np.exp(-2j * np.pi * k[:, 0, None] * z).astype("F")[:, :, None]
        * np.exp(-2j * np.pi * k[:, 1, None] * y).astype("F")[:, None, :]
    )


def build(seq, U):
    t, z, y = [seq[v] for v in ["t", "z", "y"]]
    rank = U.shape[1]
    # The operator keeps natural FFT order and incorporates the centered spatial origin.
    G = np.zeros((rank, rank, Z, Y), "f")
    ids = []
    for (dz, dy), weight in modes():
        iz = (z - Z // 2 - dz) % Z
        iy = (y - Y // 2 - dy) % Y
        G[:, :, iz, iy] += (weight**2 * U[t, :, None] * U[t, None, :]).transpose(
            1, 2, 0
        )
        ids.append((iz, iy, weight))
    return ids, G


def fx(img, k0, wave):
    # Independent reference, direct phase multiplication on a padded centered grid.
    x = np.arange(X) - X // 2
    ramp = np.exp(-2j * np.pi * 0.001 * k0 * x).astype("F")
    v = np.pad(img * ramp, ((0, 0), (0, 0), ((N - X) // 2,) * 2))
    v = fft.fftshift(
        fft.fft(fft.ifftshift(v, axes=2), norm="ortho", workers=W, overwrite_x=True),
        axes=2,
    )
    v = np.ascontiguousarray(v.transpose(2, 0, 1))
    v *= phase(wave)
    v = fft.fftn(
        fft.ifftshift(v, axes=(1, 2)),
        axes=(1, 2),
        norm="ortho",
        workers=W,
        overwrite_x=True,
    )
    return v.transpose(1, 2, 0).copy()


def data(seq, fields, signals, ids):
    # Full temporal signals, never projected onto the reconstruction basis.
    t = seq["t"]
    out = np.zeros((len(ids), len(t), N), "F")
    delay = (np.arange(N) - N // 2) * 4.0e-6
    for j, f in enumerate(fields):
        decay = np.exp(-delay / D["points"][j, 1]).astype("f")
        for parity in [0, 1]:
            pick = np.flatnonzero(t % 2 == parity)
            kx = seq["kx_echo"][parity]
            v = fx(f, kx, seq["wave"])
            for c, (z, y, w) in enumerate(ids):
                out[c, pick] += (
                    v[z[pick], y[pick]]
                    * (
                        w
                        * signals[pick if len(signals) == len(t) else t[pick], j, None]
                    )
                    * decay
                )
            del v
    return out


class Encoding:
    def __init__(self, seq, U):
        self.ids, self.G = build(seq, U)
        self.t = seq["t"]
        self.U = U
        self.rank = U.shape[1]
        self.p = np.fft.ifftshift(phase(seq["wave"]), axes=0)
        self.ramp = np.exp(
            -2j * np.pi * 0.001 * seq["k0"] * (np.arange(X) - X // 2)
        ).astype("F")
        self.sign = (
            1 - 2 * ((np.arange(Z)[:, None] + np.arange(Y)[None, :]) % 2)
        ).astype("f")

    def f(self, x):
        a = np.zeros((Z, Y, N), "F")
        a[:, :, :128] = x[:, :, 128:] * self.ramp[128:]
        a[:, :, -128:] = x[:, :, :128] * self.ramp[:128]
        a = fft.fft(a, axis=-1, workers=W, norm="ortho", overwrite_x=True)
        a = np.ascontiguousarray(a.transpose(2, 0, 1))
        a *= self.p
        return fft.fftn(a, axes=(1, 2), norm="ortho", workers=W, overwrite_x=True)

    def h(self, v):
        # Destructive, input is a private workspace.
        v = fft.ifftn(v, axes=(1, 2), workers=W, norm="ortho", overwrite_x=True)
        v *= self.p.conj()
        a = np.ascontiguousarray(v.transpose(1, 2, 0))
        a = fft.ifft(a, axis=2, workers=W, norm="ortho", overwrite_x=True)
        return (
            np.concatenate([a[:, :, -128:], a[:, :, :128]], axis=2) * self.ramp.conj()
        )

    def rhs(self, y):
        out = []
        for u in self.U.T:
            b = np.zeros((Z, Y, N), "F")
            for (z, k, w), v in zip(self.ids, y):
                b[z, k] += v * (w * u[self.t] * self.sign[z, k])[:, None]
            b = np.fft.ifftshift(b, axes=-1)
            out.append(self.h(np.ascontiguousarray(b.transpose(2, 0, 1))))
        return np.stack(out)

    def normal(self, x):
        v = np.empty((self.rank, N, Z, Y), "F")
        for i in range(self.rank):
            v[i] = self.f(x[i])
        out = np.empty_like(x)
        for i in range(self.rank):
            b = np.einsum("jzy,jnzy->nzy", self.G[i], v, optimize=False)
            out[i] = self.h(b)
        return out


def metrics(c, truth, S, U, fields):
    coeff = [rel(abs(x), abs(t)) for x, t in zip(c, truth)]
    vals = []
    for i in [0, 23, 63, 127, 255]:
        f = np.einsum("j,jzyx->zyx", S[i], fields)
        e = np.einsum("j,jzyx->zyx", U[i], c)
        vals.append(rel(abs(e), abs(f)))
    return dict(coeff=coeff, contrast=vals, complex_coeff=rel(c, truth))


def inner(x, y):
    # Accumulate into double precision to avoid biased norms of very long arrays.
    u, v = x.view("f").reshape(-1), y.view("f").reshape(-1)
    return sum(
        np.sum(u[i : i + 262144] * v[i : i + 262144], dtype=np.float64)
        for i in range(0, len(u), 262144)
    )


def solve(op, y, fields, S, label, steps=24, ridge=1.0e-3):
    start = time.time()
    U = op.U
    b = op.rhs(y)
    truth = np.einsum("ij,jzyx->izyx", U.T @ S, fields)
    r = b.copy()
    p = r.copy()
    x = np.zeros_like(p)
    rr = inner(r, r)
    y2 = inner(y, y)
    records = []
    for n in range(1, steps + 1):
        ap = op.normal(p)
        ap += ridge * p
        alpha = np.float32(rr / inner(p, ap))
        x += alpha * p
        r -= alpha * ap
        old, rr = rr, inner(r, r)
        p *= np.float32(rr / old)
        p += r
        print(label, n, round(time.time() - start, 1), flush=True)
        if n in [1, 3, 6, 12, 18, 24, 36, steps]:
            m = metrics(x, truth, S, U, fields)
            m.update(
                iter=n,
                ridge=ridge,
                seconds=time.time() - start,
                data=float(
                    np.sqrt(
                        max(
                            0,
                            (y2 - inner(x, b) - inner(x, r) - ridge * inner(x, x)) / y2,
                        )
                    )
                ),
            )
            print(m, flush=True)
            records.append(m)
            (R / f"{label}.json").write_text(json.dumps(records, indent=2))
            if n not in (6, steps):
                continue
            np.savez_compressed(
                R / f"{label}_{n}.npz",
                c=x[:, [72, 88, 108]],
                target=truth[:, [72, 88, 108]],
                U=U,
                S=S,
                fields=fields[:, [72, 88, 108]],
                coronal=x[:, :, 128],
                sagittal=x[:, :, :, 128],
            )
            np.save(f"{label}.npy", x)
    return records


if __name__ == "__main__":
    seq = np.load(R / "train2.npz")
    fields = np.load("fields.npy", mmap_mode="r")
    U = D["U"][:, :3].copy()
    print("imag", abs(U.imag).max(), flush=True)
    for u in U.T:
        u *= np.exp(-1j * np.angle(u[abs(u).argmax()]))
    print("imag after", abs(U.imag).max(), flush=True)
    assert abs(U.imag).max() < 2.0e-5
    U = U.real.copy().astype("f")
    S = D["S"].astype("F")
    op = Encoding(seq, U)
    start = time.time()
    y = data(seq, fields, S, op.ids)
    print("data", time.time() - start, flush=True)
    np.save("measurements.npy", y)
    np.save(R / "basis.npy", U)
