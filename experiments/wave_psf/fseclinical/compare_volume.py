"""Full-volume direct residual, coefficient energy, and temporal contrast tests. No 4D expansion."""

import json
import sys

import numpy as np

from volume import R, build, fx, inner


def sq(v):
    return float(np.sum(abs(v) ** 2, dtype="d"))


def run(tag):
    n = 16 if tag in ("llr", "smooth", "llr2") else 24
    x = np.load(tag + ".npy", mmap_mode="r")
    a = np.load(R / f"{tag}_{n}.npz")
    U = a["U"]
    S = a["S"]
    fields = np.load("fields.npy", mmap_mode="r")
    F = fields.reshape(3, -1)
    K = np.array([[np.sum(u * v, dtype="d") for u in F] for v in F])

    def energy(b):
        return np.trace(b @ K @ b.conj().T).real

    e = energy(S)
    residual = energy(S - U @ (U.T @ S))
    targets = np.einsum("ij,jzyx->izyx", U.T @ S, fields)
    coeff = [np.sqrt(sq(abs(v) - abs(t)) / sq(t)) for v, t in zip(x, targets)]
    norms = [np.sqrt(sq(t) / e) for t in targets]
    total = np.sqrt((sq(x - targets) + residual) / e)
    del targets
    maps = [v > 0.95 * pd for v, pd in zip(fields, [1.0, 0.86, 0.77])]
    frames = []
    for i in [0, 23, 63, 127, 255]:
        f = abs(np.einsum("j,jzyx->zyx", S[i], fields))
        v = abs(np.einsum("j,jzyx->zyx", U[i], x))
        frames.append(
            dict(
                index=i,
                nrmse=np.sqrt(sq(f - v) / sq(f)),
                reference=[float(f[m].mean()) for m in maps],
                recovery=[float(v[m].mean()) for m in maps],
            )
        )
    y = np.load("carry_data.npy", mmap_mode="r")
    seq = np.load(R / "train2.npz")
    t = seq["t"]
    m = np.zeros_like(y)
    ids, _ = build(seq, U)
    for j, c in enumerate(x):
        k = fx(c, seq["k0"], seq["wave"])
        for i, (z, w, l) in enumerate(ids):
            m[i] += k[z, w] * (l * U[t, j, None])
        del k
    m -= y
    data = np.sqrt(inner(m, m) / inner(y, y))
    rec = dict(
        name=tag,
        coeff=coeff,
        norm_ratio=norms,
        complex_series=total,
        complex_basis=np.sqrt(residual / e),
        data=data,
        frames=frames,
    )
    print(
        tag,
        np.round(coeff, 5),
        np.round(norms, 5),
        np.round([total, rec["complex_basis"], data], 5),
        flush=True,
    )
    (R / f"{tag}_score.json").write_text(json.dumps(rec, indent=2))


if __name__ == "__main__":
    for name in sys.argv[1:] or ["carry2", "carry3", "llr", "smooth", "llr2", "carry4"]:
        run(name)
