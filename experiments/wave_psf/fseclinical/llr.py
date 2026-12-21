"""Warm-started FISTA on 8-cube local nuclear norms. Fixed disjoint blocks for this control."""

import json
import time
from functools import lru_cache

from volume import Encoding, R, metrics, np


@lru_cache(maxsize=4)
def _fixed(shape, block):
    from native_prior import build_prior

    return build_prior(shape, 1.0, kind="fixed", block=block)


def shrink(x, tau, block=8):
    """Fixed partition for the original controls, with BART's LLR prior."""
    import torch

    term = _fixed(x.shape, block)
    out = term.prox(torch.from_numpy(np.ascontiguousarray(x)), gamma=float(tau)).numpy()
    # Singular-value thresholding preserves zero spatial rows exactly.
    # Remove roundoff there to preserve the original support constraint.
    out[:, ~np.any(x, axis=0)] = 0
    return out


def run(lam, steps=16, rank=3):
    seq = np.load(R / "train2.npz")
    fields = np.load("fields.npy", mmap_mode="r")
    U = np.load(R / "basis.npy")[:, :rank]
    S = np.load(R / "aligned.npz")["carry"].astype("F").mean(0)
    op = Encoding(seq, U)
    mask = np.load("mask.npy")
    y = np.load("carry_data.npy", mmap_mode="r")
    b = op.rhs(y)
    truth = np.einsum("ij,jzyx->izyx", U.T @ S, fields)
    step = np.float32(0.98 / np.linalg.eigvalsh(op.G.transpose(2, 3, 0, 1)).max())
    x = np.load(f"carry{rank}.npy")
    z = x.copy()
    t = 1.0
    label = ("llr" if lam else "smooth") + ("" if rank == 3 else str(rank))
    rows = []
    start = time.time()
    for i in range(1, steps + 1):
        z -= step * (op.normal(z) - b)
        if lam:
            new = shrink(z, lam * step)
        else:
            new = z
        new *= mask
        u = 0.5 * (1 + np.sqrt(1 + 4 * t * t))
        z = new + np.float32((t - 1) / u) * (new - x)
        x = new
        t = u
        print(label, i, time.time() - start, flush=True)
        if i in (4, 8, steps):
            rec = metrics(x, truth, S, U, fields)
            rec.update(
                iter=i, step=float(step), weight=lam, seconds=time.time() - start
            )
            print(rec, flush=True)
            rows.append(rec)
            (R / f"{label}.json").write_text(json.dumps(rows, indent=2))
    np.savez_compressed(
        R / f"{label}_{steps}.npz",
        c=x[:, [72, 88, 108]],
        target=truth[:, [72, 88, 108]],
        U=U,
        S=S,
        fields=fields[:, [72, 88, 108]],
        coronal=x[:, :, 128],
        sagittal=x[:, :, :, 128],
    )
    np.save(f"{label}.npy", x)


if __name__ == "__main__":
    run(8.0e-5)
    run(0.0)
    run(8.0e-5, rank=2)
