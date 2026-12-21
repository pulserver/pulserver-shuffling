"""Inject known responses into the 16-coil, 7,424-view acquisition."""

import os
from pathlib import Path

import numpy as np

from psf_fit import inj


def create(d, trajectory, data=None):
    base = Path("fullmid")
    out = Path(d)
    for folder in ("rx", "results"):
        (out / folder).mkdir(exist_ok=True, parents=True)
    for key in [
        "mask.npy",
        "fields.npy",
        "bank.npy",
        "rx/32_16_0_fit.npy",
        "rx/32_16_0_true.npy",
        "results/aligned.npz",
        "results/basis.npy",
        "results/signals.npz",
        "results/mprage.json",
    ]:
        p = out / key
        if not p.exists() and not p.is_symlink():
            p.symlink_to(os.path.relpath(base / key, p.parent))
        assert p.samefile(base / key)
    if data:
        p = out / "rx/32_16_0_data.npy"
        target = Path(data) / "rx/32_16_0_data.npy"
        if not p.exists() and not p.is_symlink():
            p.symlink_to(os.path.relpath(target, p.parent))
        assert p.resolve() == target.resolve()
    seq = dict(np.load(base / "results/train2.npz"))
    seq["wave"] = trajectory
    np.savez(out / "results/train2.npz", **seq)


def stress():
    w = np.load("fullmid/results/train2.npz")["wave"]
    played = np.column_stack([inj(w[:, 0], 0.96, 14.0), inj(w[:, 1], 1.04, 8.0)])
    create("psf_truth", played)
    create("psf_nom", w, "psf_truth")
    os.chdir("psf_truth")
    import point_dft
    from csf_drive import rows

    mask = np.load("mask.npy")
    seq = np.load("results/train2.npz")
    picks = [seq[k] - 128 for k in ("z", "y")]
    maps = np.load("rx/32_16_0_true.npy", mmap_mode="r")
    fields = np.load("fields.npy", mmap_mode="r")
    signals = np.load("results/aligned.npz")["carry"].astype("F").reshape(-1, 3)
    t2 = np.load("results/signals.npz")["points"][:, 1]
    out = np.lib.format.open_memmap(
        "rx/32_16_0_data.npy",
        mode="w+",
        dtype="F",
        shape=(len(maps), len(signals), len(w)),
    )
    img = np.zeros(mask.shape, "F")
    for i, coil in enumerate(maps):
        img[mask] = coil
        for j in range(3):
            a = rows(img * fields[j], seq, *picks)
            a *= np.exp(-(np.arange(len(w)) - 630) * 4e-6 / t2[j]).astype("f")
            a *= signals[:, j, None]
            out[i] += a
            del a
        print("stress coil", i, flush=True)
    out.flush()
    point_dft.inspect()


if __name__ == "__main__":
    stress()
