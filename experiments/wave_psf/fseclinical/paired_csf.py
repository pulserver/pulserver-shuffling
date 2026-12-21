"""Clinical Wave FSE. Two arms differ only in inter-train CSF history."""

import gzip
import subprocess
import time
from pathlib import Path

import numpy as np

from llr import shrink
from recovery import Masked, lowres
from volume import R, data, inner


def phantom():
    def read(key):
        p = Path(key + ".gz")
        if not p.exists():
            url = (
                "https://brainweb.bic.mni.mcgill.ca/cgi/brainweb1/?do_download_alias=phantom_1.0mm_normal_"
                + key
                + "&format_value=raw_short&zip_value=gnuzip&download_for_real=%5BStart+download%21%5D"
            )
            subprocess.run(
                ["curl", "-fsSL", "--retry", "2", "-o", str(p), url], check=True
            )
        a = np.frombuffer(gzip.decompress(p.read_bytes()), "<u2").reshape(181, 217, 181)
        return a[2:178, ::-1, ::-1].astype("f") / 4095

    fields = np.zeros((3, 176, 256, 256), "f")
    fields[:, :, 19:236, 37:218] = [
        read("csf"),
        (read("gry") + read("gli")) * 0.86,
        read("wht") * 0.77,
    ]
    np.testing.assert_array_equal(
        fields[:, [72, 88, 108]], np.load(R / "llr_16.npz")["fields"]
    )
    np.save("fields.npy", fields)
    return fields


def prepare():
    f = phantom()
    mask = lowres(f)
    print("support", mask.mean(), flush=True)
    assert mask.sum() == 2694440
    np.save("mask.npy", mask)
    u = np.load(R / "basis.npy")
    seq = np.load(R / "train2.npz")
    op = Masked(seq, u, mask)
    h = np.load(R / "aligned.npz")
    for name in ["carry", "reset"]:
        s = h["carry"].copy()
        if name == "reset":
            s[:, :, 0] = h["spoil_all"][:, :, 0]
        np.testing.assert_array_equal(s[:, :, 1:], h["carry"][:, :, 1:])
        y = data(seq, f, s.astype("F").reshape(-1, 3), op.ids)
        np.save(name + "_rhs.npy", op.rhs(y))
        del y
        print(name, "ready", flush=True)


def cg(op, b, name):
    x = np.zeros_like(b)
    r = b.copy()
    p = b.copy()
    rr = inner(r, r)
    t0 = time.perf_counter()
    for i in range(24):
        ap = op.normal(p)
        ap += 3.0e-6 * p
        alpha = np.float32(rr / inner(p, ap))
        x += alpha * p
        r -= alpha * ap
        old, rr = rr, inner(r, r)
        p *= np.float32(rr / old)
        p += r
        print("CG", name, i + 1, time.perf_counter() - t0, flush=True)
    np.save(name + "_cg.npy", x)
    return x


def fista(op, b, name, x, steps):
    step = np.float32(0.98 / np.linalg.eigvalsh(op.G.transpose(2, 3, 0, 1)).max())
    z = x.copy()
    t = 1.0
    t0 = time.perf_counter()
    for i in range(steps):
        # The masked adjoint and normal operator restrict the gradient to support.
        z -= step * (op.normal(z) - b)
        new = shrink(z, 8.0e-5 * step)
        new *= op.mask
        nxt = 0.5 * (1 + np.sqrt(1 + 4 * t * t))
        z = new + np.float32((t - 1) / nxt) * (new - x)
        x = new
        t = nxt
        print("FISTA", name, i + 1, time.perf_counter() - t0, flush=True)
    np.save(name + ".npy", x)


def run(mode):
    op = Masked(
        np.load(R / "train2.npz"), np.load(R / "basis.npy"), np.load("mask.npy")
    )
    for tag in ["carry", "reset"]:
        b = np.load(tag + "_rhs.npy")
        if mode == "warm":
            fista(op, b, tag + "_warm", cg(op, b, tag), 16)
        elif mode == "cold":
            fista(op, b, tag + "_cold", np.zeros_like(b), 40)
        else:
            raise ValueError(mode)


if __name__ == "__main__":
    prepare()
    run("warm")
    run("cold")
