"""Full-volume reference metrics in an RSS-normalized sensitivity gauge."""

import json
import sys
from pathlib import Path

import numpy as np
from receive import R

D = Path("results")
ECHO = [0, 31, 63, 128, 255] if (D / "mprage.json").exists() else [0, 23, 63, 127, 255]


def norm2(a):
    return float(np.sum(abs(a) ** 2, dtype="d"))


def err(a, b):
    return 100 * np.sqrt(norm2(abs(a) - abs(b)) / norm2(b))


def read():
    mask = np.load("mask.npy")
    S = np.load(D / "aligned.npz")["carry"].astype("F").mean(0)
    U = np.load(D / "basis.npy")
    f = np.load("fields.npy", mmap_mode="r")
    assert not np.any(f[:, ~mask])
    return mask, f[:, mask], S, U


def score(label, steps=40):
    mask, f, S, U = read()
    T = (U.conj().T @ S) @ f
    c = np.load(R / f"{label}_c{steps}.npy", mmap_mode="r")
    rows = {f"c{i + 1}": err(a, b) for i, (a, b) in enumerate(zip(c, T))}

    ss = 0.0
    ee = 0.0
    for i in range(0, f.shape[1], 8192):
        sl = slice(i, i + 8192)
        ref = S @ f[:, sl]
        rec = U @ c[:, sl]
        ss += norm2(ref)
        ee += norm2(abs(ref) - abs(rec))
    rows["series"] = 100 * np.sqrt(ee / ss)
    for i in ECHO:
        rows[f"e{i + 1}"] = err(U[i] @ c, S[i] @ f)
    print(label, steps, {k: round(v, 3) for k, v in rows.items()}, flush=True)
    (R / f"{label}_score{steps}.json").write_text(json.dumps(rows, indent=2))
    if (steps == 40 and "_admm" not in label) or (steps == 8 and "_admm" in label):
        seq = np.load(D / "train2.npz")
        inds = np.zeros(mask.shape, dtype="i")
        inds[mask] = np.arange(mask.sum()) + 1
        save = {}
        for name, plane in [
            ("ax", inds[72]),
            ("cor", inds[::-1, 124, :]),
            ("sag", inds[::-1, :, 128]),
        ]:
            for k, arr in [("c", c), ("f", f)]:
                tmp = arr[:, plane - 1].copy()
                tmp[:, plane == 0] = 0
                save[name + k] = tmp
        np.savez_compressed(
            R / f"{label}_planes.npz",
            S=S,
            U=U,
            te=(seq["adc"] if "adc" in seq else seq["te"][6:]) * 1000,
            **save,
        )


def compare(tag):
    _mask, f, S, U = read()
    A, B = [
        np.load(R / f"{tag}_{arm}_c40.npy", mmap_mode="r") for arm in ["true", "fit"]
    ]
    T = (U.conj().T @ S) @ f
    rows = {}
    for i in range(3):
        rows["c" + str(i + 1)] = 100 * np.sqrt(
            norm2(abs(A[i]) - abs(B[i])) / norm2(T[i])
        )
    for i in ECHO:
        rows["e" + str(i + 1)] = 100 * np.sqrt(
            norm2(abs(U[i] @ A) - abs(U[i] @ B)) / norm2(S[i] @ f)
        )
    print(tag, "paired changes", rows)
    (R / f"{tag}_delta.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    for t in sys.argv[1:] or ["16_8_0", "32_8_0"]:
        for name in ["true", "fit"]:
            for n in (10, 20, 30, 40):
                score(t + "_" + name, n)
        compare(t)
