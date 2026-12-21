"""Cross-check ADC samples by direct summation. No FFT, basis or gridding."""

import json
from pathlib import Path

import numpy as np


def inspect():
    seq = np.load("results/train2.npz")
    t, z, y, w = [seq[k] for k in ("t", "z", "y", "wave")]
    assert len(t) == 7424 and len(w) == 1260
    S = np.load("results/aligned.npz")["carry"]
    T2 = np.load("results/signals.npz")["points"][:, 1]
    y0 = np.load("rx/32_16_0_data.npy", mmap_mode="r")
    maps = np.load("rx/32_16_0_true.npy", mmap_mode="r")
    mask = np.load("mask.npy")
    coords = np.array(np.nonzero(mask), float) * 0.001 - 0.128
    f = np.load("fields.npy", mmap_mode="r")[:, mask]
    kyz = np.stack([(z - 128) / 0.256, (y - 128) / 0.256], 1)
    kx = (np.arange(1260) - 630) / 1.260 + seq["k0"]
    high = (w.max(0) + kyz.max(0) > 500).tolist()
    count = 0
    for start in range(0, len(t), 128):
        k = kyz[start : start + 128, None, :] + w[None]
        count += int(np.sum((abs(k) > 500).any(-1)))
    # Corners of k-space, the center of the played trajectory and different echo times.
    exact = []
    saved = []
    indices = []
    for l, h in [
        (0, 0),
        (7423, 1259),
        (2224, 204),
        (164, 630),
        (2790, 856),
        (119, 647),
        *(
            (int(np.argmin(np.sum((kyz + w[h]) ** 2, axis=1))), h)
            for h in (500, 615, 626, 629, 630, 631, 633, 655, 821)
        ),
    ]:
        k = np.r_[kyz[l] + w[h], kx[h]]
        a = S[l // 256, t[l]] * np.exp(-(h - 630) * 4e-6 / T2)
        data = (a @ f) * np.exp(-2j * np.pi * (k @ coords))
        exact.append(
            np.array([np.dot(m, data) for m in maps]) / np.sqrt(256 * 256 * 1260)
        )
        saved.append(y0[:, l, h])
        indices.append([l, h])
    exact, saved = map(np.asarray, (exact, saved))
    rel = float(np.linalg.norm(saved - exact) / np.linalg.norm(exact))
    info = dict(
        relative=rel,
        samples=int(saved.size),
        indices=indices,
        exceed=high,
        fraction_outside=count / (len(t) * len(w)),
        max_cycles_per_m=np.maximum(
            abs(kyz.min(0) + w.min(0)), abs(kyz.max(0) + w.max(0))
        ).tolist(),
    )
    print(info, flush=True)
    Path("direct.json").write_text(json.dumps(info, indent=2))
    assert rel < 5e-6


if __name__ == "__main__":
    inspect()
