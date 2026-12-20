"""One-millimeter independent spatial model. The forward calculation uses no BART wave operators."""

import json
from pathlib import Path

import numpy as np
from fit import P, estimate
from scipy import fft
from scipy.interpolate import CubicSpline


def subject():
    from pulserver_virtual_scanner import BrainWeb

    b = BrainWeb(directory=Path("data"), susceptibility=False)
    m = b.fractions
    a = m[2:178, ::-1, ::-1, 1:4].copy()
    a[..., 1] += m[2:178, ::-1, ::-1, 8]
    obj = np.zeros((176, 256, 256), "f")
    obj[:, 19:236, 37:218] = a @ np.array([1.0, 0.86, 0.77], "f")
    return obj


def spectrum(x):
    return fft.fftshift(
        fft.fft(
            fft.ifftshift(np.pad(x, ((0, 0), (0, 0), (128, 128))), axes=-1),
            axis=-1,
            workers=2,
        ),
        axes=-1,
    )


def encode(hyb, k):
    z = (np.arange(176) - 88) * 0.001
    y = (np.arange(256) - 128) * 0.001
    out = np.empty((1, *hyb.shape), "F")
    for a in range(0, len(k), 32):
        ix = slice(a, a + 32)
        f = np.exp(-2j * np.pi * z[:, None] * k[ix, 0]).astype("F")[:, None, :]
        g = np.exp(-2j * np.pi * y[:, None] * k[ix, 1]).astype("F")[None, :, :]
        v = hyb[:, :, ix] * f * g
        out[0, :, :, ix] = fft.fftshift(
            fft.fftn(fft.ifftshift(v, axes=(0, 1)), axes=(0, 1), workers=2), axes=(0, 1)
        )
    return out


def shift(k, d):
    t = np.arange(len(k))
    return np.column_stack(
        [CubicSpline(t, v)(np.maximum(0, t - q)) for v, q in zip(k.T, d, strict=True)]
    )


def evaluate():
    img = subject()
    z, y, x = np.ogrid[-88:88, -128:128, -128:128]
    s = np.exp(1j * (0.005 * x - 0.006 * y + 0.009 * z)) / (
        1 + ((x + 60) / 140) ** 2 + (y / 130) ** 2 + ((z - 35) / 120) ** 2
    )
    h = spectrum(img * s.astype("F"))
    del s
    ref = encode(h, np.zeros((512, 2)))
    rec = []
    for cycles in [8, 2]:
        k = np.load(P / f"clinical_g{cycles}_32.npy")
        for scale, delay in [([0.96, 1.04], [1.4, 0.8]), ([1.0, 1.0], [0.0, 0.0])]:
            played = shift(k, delay) * scale
            wav = encode(h, played)
            for ny, nz in [(24, 16), (26, 18), (28, 20), (32, 24), (36, 24)]:
                vol = np.zeros_like(ref)
                sl = np.s_[
                    :, 88 - nz // 2 : 88 + nz // 2, 128 - ny // 2 : 128 + ny // 2
                ]
                vol[sl] = ref[sl]
                r = estimate(vol, wav, k, (0.176, 0.256))
                r.update(
                    ny=ny, nz=nz, cycles=cycles, target_scale=scale, target_delay=delay
                )
                print(r, flush=True)
                rec.append(r)
                (P / "native.json").write_text(json.dumps(rec, indent=2))
                del vol
            del wav


if __name__ == "__main__":
    evaluate()
