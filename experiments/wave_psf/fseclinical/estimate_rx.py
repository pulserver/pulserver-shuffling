"""Fit 3D NLINV on a dedicated GRE center. Stream zero fill one channel at a time."""

import json
import time

import numpy as np
from scipy import fft

from receive import R, gre, shape


def expand(a, out=shape):
    k = fft.fftshift(fft.fftn(fft.ifftshift(a)))
    buf = np.zeros(out, "F")
    buf[
        tuple(slice(n // 2 - m // 2, n // 2 + m // 2) for n, m in zip(out, k.shape))
    ] = k
    return fft.fftshift(
        fft.ifftn(fft.ifftshift(buf), workers=6, overwrite_x=True)
    ) * np.float32(buf.size / k.size)


def calibrate(n, sob=5, width=32, noise=0, seed=1001):
    import torch
    from bartorch.apps import nlinv_maps

    mask = np.load("mask.npy")
    f = np.load("fields.npy", mmap_mode="r")[:, mask]
    v = np.load(R / f"gre{n}.npy")[:, :, :, 24 - width // 2 : 24 + width // 2].copy()
    truth = np.load(R / f"maps{n}.npy", mmap_mode="r")
    tag = f"{n}_{sob}_{width}_{noise}"
    if noise:
        rng = np.random.default_rng(seed)
        v += np.float32(noise / np.sqrt(2)) * (
            rng.normal(size=v.shape) + 1j * rng.normal(size=v.shape)
        )
    t = time.perf_counter()
    maps = (
        nlinv_maps(torch.from_numpy(v), size=48, sobolev=sob, phase_pole=6)
        .numpy()
        .copy()
    )
    fit = time.perf_counter() - t
    assert np.isfinite(maps).all()
    np.save(R / f"low{tag}.npy", maps)
    print(tag, "fit", fit, flush=True)
    W = v.reshape(n, -1)
    vals, vec = np.linalg.eigh(W @ W.conj().T)
    Q = vec[:, ::-1].conj().T.copy()
    np.save(R / f"Q{tag}.npy", Q)
    norm = np.zeros(mask.sum(), "d")
    h = np.zeros(mask.sum(), "D")
    for j in range(n):
        a = expand(maps[j])[mask].astype("D")
        norm += abs(a) ** 2
        h += a.conj() * truth[j]
    residual = np.sqrt(np.clip(1 - abs(h) ** 2 / norm, 0, 1))
    w = gre(f).astype("d") ** 2
    m = f.sum(0) > 0.5
    info = dict(
        tag=tag,
        fit_s=fit,
        fit_and_check_s=time.perf_counter() - t,
        weighted_pct=100 * np.sqrt(np.average(residual**2, weights=w)),
        percentiles_pct=(100 * np.percentile(residual[m], [50, 95, 99])).tolist(),
        compression_energy_pct={
            k: float(100 * vals[-k:].sum() / vals.sum())
            for k in (4, 6, 8, 12, 16, 24, 32)
            if k <= n
        },
    )
    print(info, flush=True)
    (R / f"fit{tag}.json").write_text(json.dumps(info, indent=2))


if __name__ == "__main__":
    for n in (16, 32):
        calibrate(n)
