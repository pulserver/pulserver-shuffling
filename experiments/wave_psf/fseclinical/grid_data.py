"""One acquisition for both grids. Integrate 1 mm voxels along z and y.
Readout and timing stay on the original discrete model.
"""

from pathlib import Path

import numpy as np
from scipy import fft

from estimate_rx import expand


def link(p, target):
    import os

    if not p.is_symlink() and not p.exists():
        p.symlink_to(os.path.relpath(target, p.parent))
    assert p.samefile(target)


def prepare(n):
    src = Path("fullmid")
    d = Path(f"grid{n}")
    for sub in ("rx", "results"):
        (d / sub).mkdir(parents=True, exist_ok=True)
    for k in ("basis.npy", "signals.npz", "aligned.npz", "mprage.json"):
        link(d / "results" / k, src / "results" / k)
    seq = dict(np.load(src / "results/train2.npz"))
    z, y, w = [seq[k] for k in ("z", "y", "wave")]
    seq.update(z=z - 128 + n // 2, y=y - 128 + n // 2)
    np.savez(d / "results/train2.npz", **seq)
    raw = "rx/32_16_0_data.npy"
    sm = "rx/32_16_0_fit.npy"
    mask = np.load(src / "mask.npy")
    if n == 256:
        link(d / sm, src / sm)
        link(d / "mask.npy", src / "mask.npy")
        data = np.load(src / raw, mmap_mode="r")
        assert not (d / raw).is_symlink()
        out = np.lib.format.open_memmap(d / raw, mode="w+", dtype="F", shape=data.shape)
        for start in range(0, len(z), 256):
            sl = slice(start, start + 256)
            env = np.sinc((z[sl, None] - 128) / 256 + 0.001 * w[None, :, 0]) * np.sinc(
                (y[sl, None] - 128) / 256 + 0.001 * w[None, :, 1]
            )
            out[:, sl] = data[:, sl] * env[None].astype("f")
        out.flush()
        return
    link(d / raw, Path("grid256") / raw)
    # Resample the same mask on the synthetic grid using physical coordinates.
    q = np.floor((np.arange(n) - n // 2) * 256 / n + 128.5).astype(int).clip(0, 255)
    m = mask[q[:, None], q[None]]
    np.save(d / "mask.npy", m)
    # Re-expand original 32 NLINV maps, normalize, apply identical compression.
    Q = np.load("full/rx/Q32_5_32_0.npy")[:16]
    low = np.load("full/rx/low32_5_32_0.npy")
    assert not (d / sm).is_symlink()
    v = np.lib.format.open_memmap(
        d / sm, mode="w+", dtype="F", shape=(16, int(m.sum()))
    )
    ss = np.zeros(v.shape[1], "f")
    for j in range(len(low)):
        a = expand(low[j], out=m.shape)[m]
        ss += abs(a) ** 2
        for c in range(len(v)):
            v[c] += Q[c, j] * a
        if j % 8 == 7:
            print("grid", n, j + 1, "coils", flush=True)
    assert ss.min() > 0
    v /= np.sqrt(ss)
    v.flush()
    assert np.max(np.sum(abs(v) ** 2, axis=0)) < 1.0001


def common(c):
    # Crop the central 256 x 256 Fourier coefficients at fixed FOV, slab by slab.
    n = c.shape[0]
    assert c.shape == (n, n, 256)
    if n == 256:
        return c
    out = np.empty((256, 256, 256), "F")
    r = slice(n // 2 - 128, n // 2 + 128)
    for i in range(0, 256, 16):
        axes = (0, 1)
        s = fft.fftshift(
            fft.fft2(
                fft.ifftshift(c[:, :, i : i + 16], axes=axes), axes=axes, norm="ortho"
            ),
            axes=axes,
        )
        out[:, :, i : i + 16] = fft.fftshift(
            fft.ifft2(fft.ifftshift(s[r, r], axes=axes), axes=axes, norm="ortho"),
            axes=axes,
        )
    return out


if __name__ == "__main__":
    import sys

    for n in sys.argv[1:]:
        assert int(n) in (256, 360, 416)
        prepare(int(n))
