"""Wave forward quadrature on the clinical acquisition. All z/y arrays are centered."""

import json
from pathlib import Path

import numpy as np
from scipy import fft


def ft(x):
    return fft.fftshift(fft.fft2(fft.ifftshift(x)))


def ift(x):
    return fft.fftshift(fft.ifft2(fft.ifftshift(x)))


def synthesize(spectrum, n, shift, indices, band):
    # Continuous Fourier series coefficients of a piecewise constant 1 mm source.
    # A finite FOV gives a periodic spectrum of the point samples times sinc.
    m = np.arange(-band // 2, band // 2)
    envelope = np.sinc(m / 256)
    idx = (128 + m) % 256
    v = spectrum[np.ix_(idx, idx)] * np.outer(envelope, envelope).astype("f")
    a = (n - band) // 2
    # Inverse transform carries 1/n^2, so the subsequent sum needs no scale.
    spatial = ift(np.pad(v, a))
    mod = np.exp(-2j * np.pi * shift[:, None] * (np.arange(n) - n // 2) / n).astype("F")
    return ft(spatial * np.outer(*mod))[tuple(indices + n // 2)]


def run():
    base = Path("full")
    seq = np.load(base / "results/train2.npz")
    t, z, y, w = [seq[k] for k in ("t", "z", "y", "wave")]
    loc = np.array([z, y]) - 128
    views = np.arange(len(t))
    field = np.load(base / "fields.npy", mmap_mode="r")
    mask = np.load(base / "mask.npy")
    maps = np.load(base / "rx/32_16_0_true.npy", mmap_mode="r")
    data = np.load(base / "rx/32_16_0_data.npy", mmap_mode="r")
    signal = np.load(base / "results/aligned.npz")["carry"].reshape(-1, 3)
    t2 = np.load(base / "results/signals.npz")["points"][:, 1]
    inds = np.unique(
        np.r_[np.arange(6, 1260, 24), np.arange(610, 651, 4), 629, 631, 0, 1259]
    )
    kx = (inds - 630) / 1.260 + seq["k0"]
    dx = np.exp(
        -2j * np.pi * (np.arange(256) - 128)[:, None] * 0.001 * kx[None]
    ).astype("F")
    dx /= np.sqrt(256 * 256 * 1260)
    # Compare phase sampling only. Readout-axis integration is analytic and fixed.
    phase = w[inds] * 0.256
    moved = phase[:, :, None] + loc
    box = np.prod(np.sinc(moved / 256), axis=1) * np.sinc(kx[:, None] / 1000)
    arms = ((256, 256), (360, 256), (416, 256), (360, 360), (416, 416))
    scores = {f"{a}_{b}": np.zeros((3, 2)) for a, b in arms}
    native = 0.0
    totals = 0.0
    outside = np.abs(moved).max(1) > 128
    for i, coil in enumerate(maps):
        obj = np.zeros(mask.shape, "F")
        obj[mask] = coil
        roi = np.any(mask, axis=2)
        hybrid = np.zeros((3, len(inds), 256, 256), "F")
        for j in range(3):
            hybrid[j][:, roi] = ((field[j][roi] * obj[roi]) @ dx).T
        for p, h in enumerate(inds):
            mix = signal * np.exp(-(h - 630) * 4e-6 / t2) * np.sinc(kx[p] / 1000)
            ref = data[i, :, h] * box[p]
            spec = [ft(a) for a in hybrid[:, p]]
            model = np.zeros((len(arms), len(t)), complex)
            direct = np.zeros(len(t), complex)
            mod = np.exp(-2j * np.pi * phase[p, :, None] * (np.arange(256) - 128) / 256)
            for j in range(3):
                direct += mix[:, j] * ft(hybrid[j, p] * np.outer(*mod))[z, y]
                for b, (n, bw) in enumerate(arms):
                    model[b] += mix[:, j] * synthesize(spec[j], n, phase[p], loc, bw)
            native += np.sum(abs(direct - data[i, :, h] * np.sinc(kx[p] / 1000)) ** 2)
            totals += np.sum(abs(direct) ** 2)
            for name, v in zip(scores, model):
                for a, m in enumerate([views, ~outside[p], outside[p]]):
                    scores[name][a] += [
                        np.sum(abs(v[m] - ref[m]) ** 2),
                        np.sum(abs(ref[m]) ** 2),
                    ]
        print("coil", i, "point check", np.sqrt(native / totals), flush=True)
    stats = {k: (100 * np.sqrt(v[:, 0] / v[:, 1])).tolist() for k, v in scores.items()}
    for k, v in stats.items():
        print(k, np.round(v, 4))
    assert np.sqrt(native / totals) < 2e-6
    m = np.abs(w[:, None] * 0.256 + loc.T[None]).max(-1)
    info = {
        "relative_point_error": np.sqrt(native / totals),
        "readout_indices": inds.tolist(),
        "coils": len(maps),
        "lines": len(t),
        "columns": ["all", "within_256", "outside_256"],
        "percent": stats,
        "grid_overflow_pct": {n: 100 * (m > n / 2).mean() for n in (256, 360, 416)},
    }
    Path("grid_check.json").write_text(json.dumps(info, indent=2))


if __name__ == "__main__":
    run()
