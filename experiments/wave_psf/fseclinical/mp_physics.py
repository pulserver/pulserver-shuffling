"""Wave MPRAGE. Independent isochromats inside each RF-spoiled train."""

import json
import time
from pathlib import Path

import numpy as np
from scipy import fft

from receive import R, shape
from volume import phase

D = Path("results")


def evolution(seq, points, samples, initial=None):
    t1, t2 = points.T
    tx = seq["tx"]
    te = seq["adc"] - tx
    tr = float(seq["tr"])
    spin = np.exp(2j * np.pi * np.arange(samples)[:, None] / samples)
    # Evolve all tissue pools once from two longitudinal initial conditions.
    # The inversion-to-inversion map is affine with one ideal boundary spoiler.
    m0 = np.array([0.0, 1.0])[:, None, None]
    z = np.broadcast_to(-m0, (2, samples, len(t1))).copy()
    f = np.zeros_like(z, dtype=complex)
    last = 0.0
    signals = []
    for i, ti in enumerate(tx):
        dt = ti - last
        z = 1 + (z - 1) * np.exp(-dt / t1)
        f *= np.exp(-dt / t2) * spin
        ax = np.exp(1j * seq["ph"][i])
        c, s = np.cos(seq["flips"][i]), np.sin(seq["flips"][i])
        v = f * ax.conjugate()
        f = (v.real + 1j * (v.imag * c - z * s)) * ax
        z = v.imag * s + z * c
        signals.append((f.mean(1) * np.exp(-te[i] / t2 - 1j * seq["rx"][i])).conj())
        last = ti
    z = 1 + (z.mean(1) - 1) * np.exp(-(tr - last) / t1)
    a, b = np.array(signals).transpose(1, 0, 2)
    history = []
    mz = np.ones_like(t1) if initial is None else initial
    nshots, extra = divmod(len(seq["t"]), len(tx))
    assert extra == 0 and nshots > 0
    for i in range(nshots + 3):
        if i >= 3:
            history.append(a + (b - a) * mz)
        mz = z[0] + (z[1] - z[0]) * mz
    return np.array(history)


def make(initial=None):
    d = np.load(D / "signals.npz")
    seq = np.load(D / "train2.npz")
    s = evolution(seq, d["points"], 1025, initial)
    delta = abs(s - evolution(seq, d["points"], 513, initial)).max()
    assert delta < 1.0e-10
    if initial is not None:
        np.savez(D / "aligned.npz", carry=s)
        return
    u = np.linalg.svd(
        d["bank"] / np.linalg.norm(d["bank"], axis=0), full_matrices=False
    )[0][:, :3].copy()
    for v in u.T:
        v *= np.exp(-1j * np.angle(v[abs(v).argmax()]))
    u = u.astype("F")
    mean = s.mean(0)

    def err(y):
        return (
            np.linalg.norm(y - mean, axis=0) / np.linalg.norm(mean, axis=0)
        ).tolist()

    info = {
        "epg_relative": err(d["epg"]),
        "projection_relative": err(u @ (u.conj().T @ mean)),
        "grid_abs": delta,
        "step": 0.98 / (np.sum(abs(u) ** 2, axis=1).max() * 1.0001),
    }
    print(info, flush=True)
    (D / "physics.json").write_text(json.dumps(info, default=float))
    np.save(D / "basis.npy", u)
    np.savez(D / "aligned.npz", carry=s)


def fourier(img, k0, wave):
    n = len(wave)
    x = np.arange(256) - 128
    ramp = np.exp(-2j * np.pi * 0.001 * k0 * x).astype("F")
    pad = (n - 256) // 2
    v = np.pad(img * ramp, ((0, 0), (0, 0), (pad, pad)))
    v = fft.fftshift(
        fft.fft(
            fft.ifftshift(v, axes=2), axis=2, norm="ortho", workers=7, overwrite_x=True
        ),
        axes=2,
    )
    v = np.ascontiguousarray(v.transpose(2, 0, 1))
    v *= phase(wave, img.shape[0])
    v = fft.fftn(
        fft.ifftshift(v, axes=(1, 2)),
        axes=(1, 2),
        norm="ortho",
        workers=7,
        overwrite_x=True,
    )
    return v.transpose(1, 2, 0)


def measure(label="32_8_0"):
    seq = np.load(D / "train2.npz")
    z, y = seq["z"] - shape[0] // 2, seq["y"] - 128
    n = len(seq["wave"])
    fields = np.load("fields.npy", mmap_mode="r")
    maps = np.load(R / f"{label}_true.npy", mmap_mode="r")
    mask = np.load("mask.npy")
    S = np.load(D / "aligned.npz")["carry"].astype("F").reshape(-1, 3)
    t2 = np.load(D / "signals.npz")["points"][:, 1]
    out = np.lib.format.open_memmap(
        R / f"{label}_data.npy", mode="w+", dtype="F", shape=(len(maps), len(z), n)
    )
    delay = (np.arange(n) - n // 2) * 4.0e-6
    m = np.zeros(shape, "F")
    start = time.perf_counter()
    for coil, v in enumerate(maps):
        m[mask] = v
        for j, f in enumerate(fields):
            a = fourier(f * m, seq["k0"], seq["wave"])
            out[coil] += a[z, y] * (S[:, j, None] * np.exp(-delay / t2[j]).astype("f"))
            del a
        print(coil, time.perf_counter() - start, flush=True)
    out.flush()


if __name__ == "__main__":
    make()
    measure()
