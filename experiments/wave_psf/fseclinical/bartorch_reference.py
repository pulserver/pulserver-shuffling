"""One physical 3D sensitivity with x dependence. Compare stock WaveSense to direct FFT encoding of the full volume."""

import json

import numpy as np
from reconstruct import ct, makeop

from volume import N, R, fx, rel

if __name__ == "__main__":
    seq = np.load(R / "train2.npz")
    coeff = np.load("carry3.npy")
    U = np.load(R / "basis.npy")
    z, y, x = np.ogrid[-88:88, -128:128, -128:128]
    coil = (
        np.exp(1j * (0.007 * z + 0.011 * x - 0.014 * y))
        / (1.0 + ((x + 87) / 92) ** 2 + ((y - 86) / 110) ** 2 + (z / 96) ** 2)
    ).astype("F")
    t = seq["t"]
    a = np.zeros((len(t), N), "F")
    for j, c in enumerate(coeff):
        k = fx(c * coil, seq["k0"], seq["wave"])
        a += k[seq["z"] - 88, seq["y"] - 128] * U[t, j, None]
        del k
    pos = (
        np.stack([seq["z"], seq["y"]], axis=-1)
        .reshape(36, 256, 2)
        .transpose(1, 0, 2)
        .copy()
    )
    op = makeop(
        coil[None], U, 0.001, pos, seq["wave"], float(seq["k0"]), toeplitz=False
    )
    v = op(ct(coeff))
    b = v.numpy()[0].transpose(1, 0, 2).reshape(a.shape)
    err = rel(b, a)
    print(v.shape, err, flush=True)
    (R / "bartorch.json").write_text(
        json.dumps(dict(shape=list(v.shape), forward=err), indent=2)
    )
    assert err < 1.0e-4
