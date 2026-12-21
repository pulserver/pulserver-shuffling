"""Cloud FFTW grid checks and scoring on the common physical bandwidth."""

import json
import sys
from pathlib import Path

import numpy as np
from scipy import fft
from scipy.ndimage import distance_transform_edt

from grid_data import common
from native_prior import result_stem


def checks():
    from wave_rx import Wave

    maps = np.load("rx/32_16_0_fit.npy", mmap_mode="r")[:1]
    op = Wave(maps, 2)
    n = op.mask.shape[0]
    seq = op.seq
    rng = np.random.default_rng(99)
    idx = rng.choice(op.p, 8192, replace=False)
    x = np.zeros((2, op.p), "F")
    x[:, idx] = rng.normal(size=(2, len(idx))) + 1j * rng.normal(size=(2, len(idx)))
    y = op.apply(2, x=x)
    normal = op.apply(0, x=x)
    ref = op.apply(1, y=y)
    gram = np.linalg.norm(normal - ref) / np.linalg.norm(ref)
    del normal, ref
    b = op.load("32_16_0")
    h = op.apply(1, y=b)
    u = np.sum(y.conj() * b, dtype="D")
    v = np.sum(x.conj() * h, dtype="D")
    dot = abs(u - v) / abs(u)
    z, p, r = np.unravel_index(np.flatnonzero(op.mask)[idx], op.mask.shape)
    points = np.array(
        [(z - n // 2) * 0.256 / n, (p - n // 2) * 0.256 / n, (r - 128) * 0.001]
    )
    predicted = []
    exact = []
    for i, j in [
        (0, 13),
        (333, 630),
        (777, 623),
        (4500, 1122),
        (7000, 258),
        (7423, 1259),
        (222, 0),
        (331, 810),
    ]:
        k = (
            np.array([(seq["z"][i] - n // 2) / 0.256, (seq["y"][i] - n // 2) / 0.256])
            + seq["wave"][j]
        )
        phase = np.r_[k, seq["k0"] + (j - 630) / 1.260] @ points
        a = op.U[seq["t"][i]] @ x[:, idx]
        exact.append(
            np.dot(a * maps[0, idx], np.exp(-2j * np.pi * phase))
            / np.sqrt(n * n * 1260)
        )
        predicted.append(y[0, (j - 630) % 1260, i])
    direct = np.linalg.norm(np.subtract(exact, predicted)) / np.linalg.norm(exact)
    report = {"dot": float(dot), "normal": float(gram), "direct": float(direct)}
    Path("rx/checks.json").write_text(json.dumps(report))
    print(report, flush=True)
    assert max(report.values()) < 5e-6


def score(source, tag):
    mask = np.load("mask.npy")
    compact = np.load(source, mmap_mode="r")
    assert compact.shape == (2, mask.sum())
    U = np.load("results/basis.npy")
    S = np.load("results/aligned.npz")["carry"].mean(0)
    # Exact central Fourier coefficients of the voxel integral used in grid_data.py.
    f = np.load("../full/fields.npy", mmap_mode="r")
    w = np.sinc(fft.fftfreq(256))
    env = np.outer(w, w).astype("f")[:, :, None]
    target = np.empty_like(f)
    for j in range(3):
        for sl in range(0, 256, 16):
            p = np.s_[:, :, sl : sl + 16]
            target[j][p] = fft.ifft2(
                fft.fft2(f[j][p], axes=(0, 1)) * env, axes=(0, 1)
            ).real
    raw = np.zeros_like(mask, dtype="F")
    c = np.empty((2, 256, 256, 256), "F")
    for j, v in enumerate(compact):
        raw[mask] = v
        c[j] = common(raw)
    del raw
    # Include the entire output FOV, including any leakage outside the mask.
    distant = (
        (distance_transform_edt(f[0] < 0.2) > 3) & (f[0] == 0) & (f[1] + f[2] > 0.5)
    )
    gm = f[1] > 0.95 * 0.86
    wm = f[2] > 0.95 * 0.77

    def energy(x):
        return np.sum(abs(x) ** 2, dtype="d")

    def rel(x, y):
        return float(100 * np.sqrt(energy(x - y) / energy(y)))

    def diff(x):
        return x[gm].mean(dtype="d") - x[wm].mean(dtype="d")

    stats = {"coeff_pct": [], "frames": {}}
    t = target.reshape(3, -1)
    for j, v in enumerate(c):
        stats["coeff_pct"].append(rel(abs(v.ravel()), abs((U[:, j].conj() @ S) @ t)))
    for j in (0, 2, 31, 48, 56, 64, 128):
        r = abs(S[j] @ t).reshape(f[0].shape)
        a = abs(U[j] @ c.reshape(2, -1)).reshape(r.shape)
        stats["frames"][j] = {
            "whole_pct": rel(a, r),
            "zero_csf_pct": rel(a[distant], r[distant]),
            "contrast_pct": float(100 * diff(a) / diff(r)),
        }
    Path(tag + ".json").write_text(json.dumps(stats, indent=2))
    np.savez_compressed(tag + ".npz", c=c[:, 112], fields=target[:, 112], U=U, S=S)
    print(tag, stats, flush=True)


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "check":
        checks()
    elif mode == "cpu":
        from solve_rx import solve

        weight = 2e-5 * 256 / np.load("mask.npy", mmap_mode="r").shape[0]
        solve(
            "32_16_0",
            "fit",
            steps=12,
            lam=weight,
            rank=2,
            prior="shift",
            reuse_residual=True,
        )
    elif mode == "score":
        weight = 2e-5 * 256 / np.load("mask.npy", mmap_mode="r").shape[0]
        stem = result_stem("32_16_0", "fit", "admm", 2, "shift", weight)
        score(f"{stem}_c12.npy", "grid_cpu")
    elif mode == "gpu_score":
        score(*sys.argv[2:])
    else:
        raise ValueError(mode)
