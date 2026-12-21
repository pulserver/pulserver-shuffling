"""Full-volume, shot-mean magnitude reference and an eight-voxel grid diagnostic."""

import json
import sys
from pathlib import Path

import numpy as np


def energy(a):
    return float(np.sum(abs(a) ** 2, dtype=np.float64))


def err(a, b):
    return 100 * np.sqrt(energy(abs(a) - abs(b)) / energy(b))


def edges(rec, ref, mask, inside):
    """Ratio of RMS jumps in the magnitude error on grid edges vs inside blocks."""
    field = np.zeros((*mask.shape, 2), dtype=np.float32)
    field[mask, 0] = abs(rec)
    field[mask, 1] = abs(ref)
    sums = np.zeros((8, 3))
    count = np.zeros(8)
    for axis in range(3):
        data = np.moveaxis(field, axis, 0)
        where = np.moveaxis(inside, axis, 0)
        valid = where[1:] & where[:-1]
        grad = np.diff(data, axis=0)
        for i in range(8):
            sl = slice((i - 1) % 8, None, 8)
            a, b = grad[sl][valid[sl]].T
            sums[i] += energy(a - b), energy(a), energy(b)
            count[i] += len(a)
    out = sums.sum(0)
    return {
        "boundary_ratio": np.sqrt(
            (sums[0, 0] / count[0]) / (sums[1:, 0].sum() / count[1:].sum())
        ),
        "phase_to_internal_ratios": np.sqrt(
            (sums[:, 0] / count) / ((out[0] - sums[:, 0]) / (count.sum() - count))
        ).tolist(),
        "gradient_error_pct": 100 * np.sqrt(out[0] / out[2]),
        "gradient_norm_ratio": np.sqrt(out[1] / out[2]),
    }


def score(name, source=None, *, rank=None):
    if rank is None:
        rank = 3 if name == "rank3" else 2
    out = Path("r2" if name == "rank3" else f"r{rank}")
    out.mkdir(exist_ok=True)
    mask = np.load("mask.npy")
    fields = np.load("fields.npy", mmap_mode="r")[:, mask]
    inside = np.zeros_like(mask)
    inside[mask] = fields.sum(0) > 0.4
    seq = np.load("results/train2.npz")
    mp = "adc" in seq
    times = (seq["adc"] if mp else seq["te"][6:]) * 1000
    frames = [0, 31, 63, 128, 255] if mp else [0, 23, 63, 127, 255]
    S = np.load("results/aligned.npz")["carry"].astype("F").mean(0)
    U = np.load("results/basis.npy")[:, :rank]
    T = (U.conj().T @ S) @ fields
    c = (
        T
        if name == "projection"
        else np.load(source or out / f"{name}_c8.npy", mmap_mode="r")
    )
    assert c.shape == T.shape and np.isfinite(c).all()
    scores = {"coefficients": [err(a, b) for a, b in zip(c, T)]}
    if name != "projection":
        scores["edges"] = {
            f"c{j + 1}": edges(a, b, mask, inside) for j, (a, b) in enumerate(zip(c, T))
        }
        for j in (frames[1], frames[3]):
            scores["edges"][f"e{j + 1}"] = edges(U[j] @ c, S[j] @ fields, mask, inside)
    num = np.zeros(len(S))
    den = np.zeros(len(S))
    for i in range(0, c.shape[1], 8192):
        sl = slice(i, i + 8192)
        ref = abs(S @ fields[:, sl])
        error = abs(U @ c[:, sl]) - ref
        num += np.sum(error**2, axis=1, dtype="d")
        den += np.sum(ref**2, axis=1, dtype="d")
    scores.update(
        series=100 * np.sqrt(num.sum() / den.sum()),
        frame_pct=(100 * np.sqrt(num / den)).tolist(),
    )
    print(
        name,
        scores["coefficients"],
        scores["series"],
        [scores["frame_pct"][i] for i in frames],
        scores.get("edges", {}),
        flush=True,
    )
    ix = np.zeros(mask.shape, dtype="i")
    ix[mask] = np.arange(mask.sum()) + 1
    save = {}
    for plane, v in [
        ("ax", ix[mask.shape[0] // 2 - 16]),
        ("cor", ix[::-1, 124, :]),
        ("sag", ix[::-1, :, 128]),
    ]:
        for suffix, a in [("c", c), ("f", fields)]:
            tmp = a[:, v - 1].copy()
            tmp[:, v == 0] = 0
            save[plane + suffix] = tmp
    np.savez_compressed(
        out / f"{name}_planes.npz", S=S, U=U, te=times, frames=frames, **save
    )
    (out / f"{name}_score.json").write_text(json.dumps(scores, indent=2))


if __name__ == "__main__":
    score(*sys.argv[1:])
