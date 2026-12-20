"""Warm-started FISTA on 8-cube local nuclear norms. Fixed disjoint blocks for this control."""

import json
import time

from volume import Encoding, R, X, Y, Z, metrics, np


def shrink(x, tau, block=8):
    r = len(x)
    a = (
        x.reshape(r, Z // block, block, Y // block, block, X // block, block)
        .transpose(1, 3, 5, 0, 2, 4, 6)
        .reshape(-1, r, block**3)
    )
    for i in range(0, len(a), 256):
        m = a[i : i + 256]
        d, v = np.linalg.eigh(m @ m.conj().transpose(0, 2, 1))
        s = np.maximum(0, 1 - tau / np.sqrt(np.maximum(d, 1.0e-14)))
        m[:] = ((v * s[:, None, :]) @ v.conj().transpose(0, 2, 1)) @ m
    return (
        a.reshape(Z // block, Y // block, X // block, r, block, block, block)
        .transpose(3, 0, 4, 1, 5, 2, 6)
        .reshape(x.shape)
    )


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
