"""Numerical spot checks and map sensitivity to noise in the dedicated GRE."""

import json

import numpy as np

from estimate_rx import calibrate, expand
from receive import R, circular


def independent():
    # Integrate the vector Biot-Savart law directly with a polygonal loop.
    rng = np.random.default_rng(16)
    pts = rng.uniform(-65, 65, (30, 3))
    angle = 1.1
    a = 41.0
    z0 = 23.0
    u = np.array([np.cos(angle), np.sin(angle), 0])
    v = np.array([-u[1], u[0], 0])
    e = np.eye(3)[2]
    theta = np.arange(4097) * 2 * np.pi / 4096
    src = (
        128 * u + z0 * e + a * (np.outer(np.cos(theta), v) + np.outer(np.sin(theta), e))
    )
    r = pts[:, None] - (src[1:] + src[:-1]) / 2
    b = np.sum(
        np.cross(np.diff(src, axis=0), r) / np.linalg.norm(r, axis=-1)[:, :, None] ** 3,
        axis=1,
    )
    oracle = (b[:, 0] - 1j * b[:, 1]) / 2
    test = circular(*pts.T, a, angle, z0)
    err = np.linalg.norm(oracle - test) / np.linalg.norm(oracle)
    assert err < 2.0e-6
    low = np.load(R / "low16_5_32_0.npy")[0]
    q = rng.integers([0, 0, 0], [176, 256, 256], (24, 3))
    k = np.fft.fftshift(np.fft.fftn(np.fft.ifftshift(low))) / low.size
    axes = [np.arange(m) - m // 2 for m in low.shape]
    phase = [
        np.exp(2j * np.pi * np.outer(p / n - 0.5, a))
        for p, n, a in zip(q.T, (176, 256, 256), axes)
    ]
    ref = np.einsum("ijk,pi,pj,pk->p", k, *phase, optimize=True)
    full = expand(low)[tuple(q.T)]
    interp = np.linalg.norm(ref - full) / np.linalg.norm(ref)
    assert interp < 2.0e-6
    info = dict(biot_savart=err, interpolation=interp)
    print(info, flush=True)
    (R / "physics.json").write_text(json.dumps(info))


if __name__ == "__main__":
    independent()
    for n in (16, 32):
        calibrate(n, sob=5, width=48)
        calibrate(n, sob=5, width=32, noise=0.0069)
