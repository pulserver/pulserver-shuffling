"""Simulate the complete BrainWeb volume, sequential GRE and 29-train MPRAGE."""

import json
import sys
from pathlib import Path

import numpy as np
from scipy import fft
from scipy.ndimage import binary_dilation, binary_fill_holes

from fit_basis import fit
from gre_history import evolution
from receive import R, array, shape

assert shape == (256, 256, 256), "Set WAVE_NZ=256 in this process"
D = Path("results")


def phantom():
    import gzip
    import subprocess

    def read(key):
        p = Path(key + ".gz")
        if not p.exists():
            url = (
                "https://brainweb.bic.mni.mcgill.ca/cgi/brainweb1/?do_download_alias=phantom_1.0mm_normal_"
                + key
                + "&format_value=raw_short&zip_value=gnuzip&download_for_real=%5BStart+download%21%5D"
            )
            subprocess.run(
                ["curl", "-fsSL", "--retry", "2", "-o", str(p), url], check=True
            )
        return (
            np.frombuffer(gzip.decompress(p.read_bytes()), "<u2")
            .reshape(181, 217, 181)[:, ::-1, ::-1]
            .astype("f")
            / 4095
        )

    fields = np.zeros((3, *shape), "f")
    fields[:, 38:219, 19:236, 37:218] = [
        read("csf"),
        (read("gry") + read("gli")) * 0.86,
        read("wht") * 0.77,
    ]
    np.save("fields.npy", fields)
    pd = fields.sum(0)
    # Favorable anatomical support for the solver, never used to clip the simulated object.
    v = fft.fftn(pd, axes=(0, 1), workers=2)
    v[16:-16] = 0
    v[:, 16:-16] = 0
    rss = abs(fft.ifftn(v, axes=(0, 1), workers=2, overwrite_x=True))
    mask = binary_dilation(
        np.stack([binary_fill_holes(r) for r in rss > 0.06 * np.percentile(rss, 99)]),
        iterations=2,
    )
    np.save("mask.npy", mask)
    np.save("support.npy", mask | (pd > 0))
    print(
        "voxels",
        mask.sum(),
        (mask | (pd > 0)).sum(),
        "excluded PD energy fraction",
        np.sum(pd[~mask] ** 2) / np.sum(pd**2),
        flush=True,
    )


def gre():
    mask = np.load("support.npy")
    z, y, x = np.nonzero(mask)
    z, y, x = z - 128, y - 128, x - 128
    f = np.load("fields.npy", mmap_mode="r")
    pts = np.load(D / "signals.npz")["points"]
    G = np.load(D / "gre.npz")
    s, initial = evolution(pts)
    n = 32
    M = np.lib.format.open_memmap(
        R / "maps32.npy", mode="w+", dtype="F", shape=(n, len(x))
    )
    rss = np.zeros(len(x))
    for j, m in enumerate(array(n, x, y, z)):
        M[j] = m
        rss += abs(m) ** 2
    rss = np.sqrt(rss)
    assert np.isfinite(rss).all() and rss.min() > 0
    print("field done", flush=True)
    ph = np.exp(-2j * np.pi * G["kx"][24] * x / 256).astype("F")
    out = np.zeros((n, 32, 32, 48), "F")
    a = np.zeros(shape, "F")
    # Separable centered Fourier encoding with crops after each axis.
    for j in range(n):
        M[j] /= rss
        a[mask] = M[j] * ph
        for i in range(3):
            b = a * f[i]
            for axis, half in [(2, 24), (1, 16), (0, 16)]:
                b = fft.fft(
                    np.roll(b, 128, axis=axis),
                    axis=axis,
                    norm="ortho",
                    workers=2,
                    overwrite_x=True,
                )
                b = np.take(b, np.arange(-half, half), axis=axis)
            out[j, G["z"], G["y"]] += b[G["z"], G["y"]] * s[:, :, i]
        if j % 8 == 7:
            print("GRE", j, flush=True)
    M.flush()
    np.save(R / "gre32.npy", out)
    # Independent direct Fourier sums at selected ADC samples.
    check = []
    for l, h in [(0, 2), (528, 24), (541, 15), (957, 38)]:
        k = x * G["kx"][h] + y * (G["y"][l] - 16) + z * (G["z"][l] - 16)
        direct = (
            np.dot((s[l, h] @ f[:, mask]) * M[0], np.exp(-2j * np.pi * k / 256)) / 4096
        )
        check.append(
            float(abs(direct - out[0, G["z"][l], G["y"][l], h]) / abs(out[0]).max())
        )
    print("GRE DFT", check, flush=True)
    assert max(check) < 1.0e-5
    Path("gre_check.json").write_text(
        json.dumps(dict(dft_errors=check, initial=initial.tolist()))
    )


def calibrate():
    from estimate_rx import calibrate as estimate
    from project_rx import prepare

    np.testing.assert_array_equal(np.load("mask.npy"), np.load("support.npy"))
    estimate(32)
    prepare(32, 16)


def signals():
    import mp_physics
    from mprage_boundary import dictionary
    from mprage_inputs import training_points

    delay = json.loads((D / "limits.json").read_text())["inversion_center_s"]

    def z0(pts):
        return 1 + (evolution(pts)[1] - 1) * np.exp(-delay / pts[:, 0])

    pts = np.load(D / "signals.npz")["points"]
    train = np.array(training_points())
    seq = np.load(D / "train2.npz")
    mp_physics.make(initial=z0(pts))
    h = np.load(D / "aligned.npz")["carry"]
    assert len(h) == 29
    check = dictionary(seq, pts, 29, initial=z0(pts))
    err = np.linalg.norm(check - h, axis=(0, 1)) / np.linalg.norm(h, axis=(0, 1))
    print("EPG vs isochromats", err, flush=True)
    peak = float(abs(check - h).max())
    within = bool(max(err) < 1.0e-5)
    if not within:
        print(
            "FLAG. Temporal relative tolerance 1e-5 exceeded. Inspect history.json",
            flush=True,
        )
    assert peak < 1.0e-6, "Large absolute signal discrepancy"
    started = mp_physics.evolution(seq, pts, 513)
    gap = np.linalg.norm(h - started, axis=(0, 1)) / np.linalg.norm(h, axis=(0, 1))
    Path("history.json").write_text(
        json.dumps(
            dict(
                relative_pass=within,
                max_abs=peak,
                initial=z0(pts).tolist(),
                relative=err.tolist(),
                vs_equilibrium=gap.tolist(),
            ),
            indent=2,
        )
    )
    bank = dictionary(seq, train, 29, initial=z0(train)).mean(0)
    np.save("bank.npy", bank)
    for k in (2, 3):
        q, _ = fit(bank, k, False)
        np.save(D / f"basis{k}.npy", q)


if __name__ == "__main__":
    for job in sys.argv[1:]:
        if job == "measure":
            import mp_physics

            mp_physics.measure("32_16_0")
        else:
            dict(phantom=phantom, gre=gre, calibrate=calibrate, signals=signals)[job]()
