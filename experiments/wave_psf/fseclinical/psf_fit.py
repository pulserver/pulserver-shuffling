"""Image-only Wave calibration after Iyer et al., Eqs. 11-14.
Compare the previous main-harmonic approximation and a constrained response.
All lengths in metres, trajectory in cycles/m, readout in acquisition order.
"""

import json
from pathlib import Path

import numpy as np
from scipy import fft
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize


def err(a, b):
    return float(100 * np.linalg.norm(a - b) / np.linalg.norm(b))


def inj(k, gain, delay_us):
    # Independent simulator. Extrapolation limited to a few dwell times.
    time = 4.0 * np.arange(len(k))
    return gain * CubicSpline(time, k, bc_type="natural")(time - delay_us)


def echo(a, k0, n):
    x = (np.arange(a.shape[-1]) - a.shape[-1] // 2) * 0.001
    w = (n - len(x)) // 2
    return fft.fftshift(
        fft.fft(
            fft.ifftshift(
                np.pad(a * np.exp(-2j * np.pi * k0 * x), ((0, 0), (w, w))), axes=-1
            ),
            axis=-1,
            norm="ortho",
        ),
        axes=-1,
    )


def image(v, k0, size):
    n = v.shape[-1]
    w = (n - size) // 2
    out = fft.fftshift(
        fft.ifft(fft.ifftshift(v, axes=-1), axis=-1, norm="ortho"), axes=-1
    )
    return out[:, w : w + size] * np.exp(
        2j * np.pi * k0 * 0.001 * (np.arange(size) - size // 2)
    )


def spread(a, d, k0):
    coord = (np.arange(len(a)) - len(a) // 2) * 0.001
    return image(
        echo(a, k0, len(d)) * np.exp(-2j * np.pi * coord[:, None] * d), k0, a.shape[1]
    )


def response(k, kind):
    t = np.arange(len(k))
    if kind == "tone":
        h = np.argmax(abs(np.fft.rfft(k))[1:]) + 1
        H = np.stack(
            [np.cos(2 * np.pi * h * t / len(k)), np.sin(2 * np.pi * h * t / len(k))]
        )
        return lambda p: p @ H
    if kind != "shape":
        raise ValueError(kind)
    # Gain in percent and delay in ADC samples. Tangent extension outside the ADC.
    ext = np.r_[
        k[0] + np.arange(-12, 0) * (k[1] - k[0]),
        k,
        k[-1] + np.arange(1, 13) * (k[-1] - k[-2]),
    ]
    return lambda p: (
        (1 + p[0] / 100) * np.interp(t - p[1] + 12, np.arange(len(ext)), ext) - k
    )


def fit(a, k, k0, kind="shape", stride=3, window="full"):
    # Fix the perpendicular plane at the true origin. No offset parameter.
    line = (np.arange(len(a)) - len(a) // 2) * 0.001
    f = response(k, kind)
    keep = np.flatnonzero(np.linalg.norm(a, axis=1) > 1.0e-6 * np.linalg.norm(a))[
        ::stride
    ]
    spec = fft.ifftshift(echo(a[keep] / np.linalg.norm(a), k0, len(k)), axes=-1)

    if window not in ("full", "crop", "inside"):
        raise ValueError(window)
    active = abs(a[keep]) > 0
    start = (len(k) - a.shape[1]) // 2
    end = start + a.shape[1]

    def cost(p):
        d = f(p)
        d = fft.ifftshift(d - d.mean())
        x = fft.ifft(
            spec * np.exp(2j * np.pi * line[keep, None] * d), axis=-1, norm="ortho"
        )
        grad = abs(x - np.roll(x, 1, axis=-1))
        if window != "full":
            grad = fft.fftshift(grad, axes=-1)[:, start:end]
            if window == "inside":
                grad = grad[active]
        return float(np.tanh(50 * grad).sum() / 2)

    init = np.array([[0.0, 0.0], [0.25, 0], [0, 0.25]])
    # Same cost and number of parameters in both arms.
    r = minimize(
        cost,
        np.zeros(2),
        method="Nelder-Mead",
        bounds=[(-24, 24)] * 2 if kind == "tone" else [(-8, 8), (-6, 6)],
        options={"initial_simplex": init, "xatol": 2e-5, "fatol": 2e-6, "maxiter": 300},
    )
    if not r.success:
        raise RuntimeError(r.message)
    return f(r.x), {
        "parameters": r.x.tolist(),
        "cost": [cost(np.zeros(2)), float(r.fun)],
        "nfev": r.nfev,
    }


def phantoms():
    f = np.load("full/fields.npy", mmap_mode="r")
    S = np.load("full/results/aligned.npz")["carry"].mean(0)
    U = np.load("full/results/basis.npy")
    return [
        (U[:, 0].conj() @ S) @ p.reshape(3, -1)
        for p in (f[:, :, 128, :], f[:, 128, :, :])
    ]


def test():
    seq = np.load("full/results/train2.npz")
    out = []
    images = {}
    # Equal-arm controls and delays of both signs. The last case contains an
    # additional delayed component outside the fitted family.
    for i, flat in enumerate(phantoms()):
        k = seq["wave"][:, i]
        k0 = seq["k0"]
        x = flat.reshape(256, 256)
        np.testing.assert_allclose(spread(x, np.zeros_like(k), k0), x, atol=1.0e-12)
        for label, gain, delay in [
            ("null", 1, 0),
            ("mild", [0.995, 1.005][i], [2, -3][i]),
            ("stress", [0.96, 1.04][i], [14, 8][i]),
            ("mixture", [1.015, 0.985][i], [-5, 6][i]),
        ]:
            real = inj(k, gain, delay)
            if label == "mixture":
                # Interpolate a second response at a longer delay without uncontrolled tails.
                real = 0.985 * real + 0.015 * inj(k, 1, 16.0)
            delta = real - k
            a = spread(x, delta, k0)
            images[f"{label}_{i}_ref"] = x
            images[f"{label}_{i}_start"] = a
            for kind in ["tone", "shape"]:
                pred, info = fit(a, k, k0, kind)
                post = spread(a, -pred, k0)
                images[f"{label}_{i}_{kind}"] = post
                info.update(
                    case=label,
                    axis="zy"[i],
                    model=kind,
                    truth=[gain, delay],
                    rms_before=delta.std(),
                    rms_after=(delta - pred).std(),
                    dc_residual=(delta - pred).mean(),
                    before=err(abs(a), abs(x)),
                    after=err(abs(post), abs(x)),
                    ideal=err(abs(spread(a, -delta, k0)), abs(x)),
                )
                out.append(info)
                print(
                    label,
                    i,
                    kind,
                    *np.round(
                        [
                            *info["parameters"],
                            info["rms_before"],
                            info["rms_after"],
                            info["before"],
                            info["after"],
                            info["ideal"],
                        ],
                        4,
                    ),
                    flush=True,
                )
    Path("planes_psf.json").write_text(json.dumps(out, indent=2))
    np.savez_compressed(
        "planes_psf.npz",
        **{k: v.astype("F") for k, v in images.items() if k.startswith("stress")},
    )


if __name__ == "__main__":
    test()
