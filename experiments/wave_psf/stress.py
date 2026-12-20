"""Signal-domain ablations. Physical delays and Wave gains are already in the measured inputs."""

import json

import numpy as np
from fit import P, estimate, grids
from phases import correction


def main():
    d = np.load(P / "p1.npz")
    k = np.load(P / "p0.npz")["wave"]
    v, b = grids(d, "p1")
    fov = (0.048, 0.256)
    rng = np.random.default_rng(20261220)
    records = []
    for seed in range(4):

        def noisy(x):
            if seed == 0:
                return x
            i = np.nonzero(np.any(x != 0, axis=(0, -1)))
            signal = x[:, i[0], i[1]]
            n = (
                rng.standard_normal(signal.shape)
                + 1j * rng.standard_normal(signal.shape)
            ) / np.sqrt(2)
            out = x.copy()
            out[:, i[0], i[1]] += n * np.sqrt(np.mean(abs(signal) ** 2)) * 0.1
            return out

        a, c = noisy(v), noisy(b)
        for width in [26, 28, 32]:
            ref = a.copy()
            ref[:, :, : 32 - width // 2] = 0
            ref[:, :, 32 + width // 2 :] = 0
            r = estimate(ref, c, k, fov)
            for iteration in range(2):
                r = estimate(ref, c * correction(k, r), k, fov)
            inner = np.zeros_like(c)
            inner[:, 2:10, 32 - (width - 24) // 2 : 32 + (width - 24) // 2] = c[
                :, 2:10, 32 - (width - 24) // 2 : 32 + (width - 24) // 2
            ]
            sub = estimate(ref, inner * correction(k, r), k, fov)
            full = estimate(ref, c * correction(k, r), k, fov)
            np.testing.assert_allclose(
                [full["scale"], full["delay"]],
                [sub["scale"], sub["delay"]],
                atol=1.0e-7,
            )
            r.update(replicate=seed, ny=width)
            records.append(r)
            print(r, flush=True)
            (P / "stress.json").write_text(json.dumps(records, indent=2))


if __name__ == "__main__":
    main()
