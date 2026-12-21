"""Circular loop arrays on a cylinder. Quasistatic field with RSS normalization."""

import os
import time
from pathlib import Path

import numpy as np
from scipy import fft
from scipy.special import ellipe, ellipk

R = Path("rx")
R.mkdir(exist_ok=True)

# The cube driver sets this flag before importing fixture modules.
shape = (int(os.environ.get("WAVE_NZ", "176")), 256, 256)
if shape[0] not in (176, 256):
    raise ValueError("Expected 176 or 256 partitions")


def circular(x, y, z, a, angle, z0):
    # Local loop normal u points radially out, tangent v lies in the axial plane.
    ca, sa = np.cos(angle), np.sin(angle)
    u = ca * x + sa * y - 128.0
    v = -sa * x + ca * y
    h = z - z0
    rho = np.hypot(v, h)
    d2 = (a - rho) ** 2 + u**2
    q = (a + rho) ** 2 + u**2
    m = 4 * a * rho / q
    K, E = ellipk(m), ellipe(m)
    bu = (K + (a * a - rho**2 - u * u) / d2 * E) / np.sqrt(q)
    bv = (
        u
        * v
        / np.maximum(rho**2, 1.0e-12)
        * (-K + (a * a + rho**2 + u * u) / d2 * E)
        / np.sqrt(q)
    )
    return (bu - 1j * bv) * np.exp(-1j * angle)


def array(n, x, y, z):
    for j, z0 in enumerate(
        np.linspace(-45, 45, 2) if n == 16 else np.linspace(-69, 69, 4)
    ):
        for t in range(8):
            yield circular(
                x, y, z, 50 if n == 16 else 41, 2 * np.pi * (t + 0.5 * (j % 2)) / 8, z0
            )


def gre(f):
    E = np.exp(-0.0085 / np.array([4.3, 1.295324, 0.887]))
    t = np.deg2rad(1.0)
    return (np.sin(t) * (1 - E) / (1 - E * np.cos(t))).astype("f") @ f


def fftc(v):
    return fft.fftshift(
        fft.fftn(fft.ifftshift(v), norm="ortho", workers=6, overwrite_x=True)
    )


def make(n):
    started = time.perf_counter()
    mask = np.load("mask.npy")
    z, y, x = np.nonzero(mask)
    f = np.load("fields.npy", mmap_mode="r")
    amplitude = gre(f[:, mask])
    z, y, x = z - 88, y - 128, x - 128
    M = np.lib.format.open_memmap(
        R / f"maps{n}.npy", mode="w+", dtype="F", shape=(n, len(x))
    )
    rss = np.zeros(len(x))
    for j, m in enumerate(array(n, x, y, z)):
        M[j] = m
        rss += abs(m) ** 2
    rss = np.sqrt(rss)
    assert np.isfinite(rss).all() and rss.min() > 0
    print(n, "fields", time.perf_counter() - started, flush=True)
    low = []
    for j in range(n):
        M[j] /= rss
        s = np.zeros(shape, "F")
        s[mask] = M[j] * amplitude
        # Central 24 partitions x 32 phase encodes, retain 48 readout frequencies.
        low.append(fftc(s)[76:100, 112:144, 104:152].copy())
    M.flush()
    np.save(R / f"gre{n}.npy", np.stack(low))
    print(n, "gre", time.perf_counter() - started, flush=True)


if __name__ == "__main__":
    for n in (16, 32):
        make(n)
