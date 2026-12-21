"""Weighted reduced-rank fit using only the 30 training tissue pairs."""

import sys

import numpy as np


def fit(D, k, weighted):
    A = D.astype("D") / np.linalg.norm(D.astype("D"), axis=0)
    # Equal weight for each time point relative to training ensemble energy.
    # Limit gain to 5 in amplitude near the null.
    rms = np.linalg.norm(A, axis=1)
    w = 1 / np.maximum(rms / rms.max(), 0.20) if weighted else np.ones(len(A))
    u = np.linalg.svd(A * w[:, None], full_matrices=False)[0][:, :k]
    q = np.linalg.qr(u / w[:, None])[0]
    q *= np.exp(-1j * np.angle(q[np.argmax(abs(q), axis=0), np.arange(k)]))
    np.testing.assert_allclose(q.conj().T @ q, np.eye(k), atol=1.0e-10)
    return q.astype("F"), w


if __name__ == "__main__":
    k = int(sys.argv[1])
    q, w = fit(np.load("bank.npy"), k, sys.argv[2] == "weighted")
    np.save("results/basis.npy", q)
    np.save("results/weights.npy", w)
