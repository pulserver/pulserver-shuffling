"""Stress and null controls for using c1 from an initial rank-two solve in ShflPSF."""

from blind_psf import Case, P, calibrate, np


def run(key):
    a = Case(key)
    U = a.base[:, :2]
    base = np.load(P / f"coeff_{key}_nominal.npz")
    np.testing.assert_allclose(abs(base["U"]), abs(U), atol=1.0e-5)
    x = base["c"][0]
    calibrate(a, x, "alt")


if __name__ == "__main__":
    for key in ["m1", "m0", "f1", "f0"]:
        run(key)
