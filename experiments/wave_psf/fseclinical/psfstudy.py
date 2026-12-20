"""Full grid central-impulse normal-operator PSF for each subspace coefficient."""

import json

from volume import R, W, Y, Z, build, fft, np, phase


def run():
    U = np.load(R / "basis.npy")
    base = np.load(R / "train2.npz")
    t = base["t"]
    # A reassignment control preserves the number of views per echo, not within-train ordering.
    results = []
    for cycles in [0, 2, 5, 8]:
        wave = (
            np.zeros_like(base["wave"])
            if not cycles
            else np.load(R / f"train{cycles}.npz")["wave"]
        )
        if cycles:
            for k in ("t", "z", "y"):
                np.testing.assert_array_equal(
                    np.load(R / f"train{cycles}.npz")[k], base[k]
                )
        if cycles == 0:
            max_spread = np.ones((Z, Y))
            energy = np.ones_like(max_spread)
        else:
            p = phase(wave).transpose(1, 2, 0).copy()
            a = abs(
                fft.fftshift(fft.ifft(p, axis=-1, workers=W, overwrite_x=True), axes=2)[
                    :, :, 82:338
                ]
            )
            max_spread = np.max(a, axis=2)
            energy = np.sum(a * a, axis=2)
            del a, p
        for mode in ["actual", "random", "block"]:
            lab = dict(t=t, z=base["z"], y=base["y"])
            if mode == "random":
                lab["t"] = np.random.default_rng(7).permutation(t)
            if mode == "block":
                ordered = np.empty_like(t)
                ordered[np.lexsort((lab["y"], lab["z"]))] = np.sort(t)
                lab["t"] = ordered
            g = build(lab, U)[1]
            kern = np.abs(fft.fftshift(fft.ifftn(g, axes=(2, 3)), axes=(2, 3)))
            origin = np.diag(kern[:, :, 88, 128]).copy()
            peak = []
            leak = []
            for j in range(3):
                x = kern[:, j].copy()
                x[j, 88, 128] = 0.0
                peak.append((np.max(x * max_spread, axis=(1, 2)) / origin[j]).tolist())
                leak.append(float(np.sqrt(np.sum((x * x) * energy)) / origin[j]))
            results.append(
                dict(
                    cycles=cycles,
                    ordering=mode,
                    peak=peak,
                    energy_ratio=leak,
                    diag=origin.tolist(),
                )
            )
            print(
                cycles,
                mode,
                np.round(np.max(peak, axis=1), 4),
                np.round(leak, 4),
                flush=True,
            )
    (R / "psf.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    run()
