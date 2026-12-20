"""One more coefficient on the same carry data, same first three axes and support."""

import numpy as np

from recovery import Masked
from volume import D, R, solve

if __name__ == "__main__":
    U = D["U"][:, :4].copy()
    for u in U.T:
        u *= np.exp(-1j * np.angle(u[abs(u).argmax()]))
    np.testing.assert_allclose(U[:, :3].real, np.load(R / "basis.npy"), atol=2.0e-6)
    assert abs(U.imag).max() < 2.0e-5
    fields = np.load("fields.npy", mmap_mode="r")
    y = np.load("carry_data.npy", mmap_mode="r")
    op = Masked(
        np.load(R / "train2.npz"), U.real.copy().astype("f"), np.load("mask.npy")
    )
    S = np.load(R / "aligned.npz")["carry"].astype("F").mean(0)
    solve(op, y, fields, S, "carry4", steps=24, ridge=3.0e-6)
