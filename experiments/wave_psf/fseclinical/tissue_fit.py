"""Exploratory long-T1 weighting on the same training dictionary. No tissue maps in the fit."""

import json
from pathlib import Path

import numpy as np

from fit_basis import fit


def tissue(bank, w):
    # The first 18 T1/T2 pairs span T1 0.65–1.6 s, the final 12 span 3.5–5 s.
    assert bank.shape == (256, 30)
    a = bank.astype("D") / np.linalg.norm(bank.astype("D"), axis=0)
    a[:, 18:] *= w
    u = np.linalg.svd(a, full_matrices=False)[0][:, :2]
    u *= np.exp(-1j * np.angle(u[np.argmax(abs(u), axis=0), np.arange(2)]))
    return u.astype("F")


def run():
    bank = np.load("bank.npy")
    d = Path("results")
    S = np.load(d / "aligned.npz")["carry"].mean(0)
    f = np.load("fields.npy", mmap_mode="r")[:, np.load("mask.npy")]
    gm, wm = f[1] > 0.95 * 0.86, f[2] > 0.95 * 0.77
    ix = [2, 31, 48, 56, 64, 128]
    ref = abs(S[ix] @ f)

    def contrast(x):
        return x[:, gm].mean(1) - x[:, wm].mean(1)

    result = {}
    for name, q in [
        (str(w), tissue(bank, w))
        for w in [0, 0.03, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.75, 1]
    ] + [("TI", fit(bank, 2, True)[0]), ("three", fit(bank, 3, False)[0])]:
        P = q @ (q.conj().T @ S)
        x = abs(P[ix] @ f)
        e = np.linalg.norm(P - S, axis=0) / np.linalg.norm(S, axis=0) * 100
        result[name] = dict(
            signal_pct=e.tolist(),
            nrmse_pct=(
                100 * np.linalg.norm(x - ref, axis=1) / np.linalg.norm(ref, axis=1)
            ).tolist(),
            contrast_pct=(100 * contrast(x) / contrast(ref)).tolist(),
        )
        if name == "0.2":
            np.save(d / "basis.npy", q)
    Path("long_t1.json").write_text(json.dumps(dict(frames=ix, sweep=result), indent=2))


if __name__ == "__main__":
    run()
