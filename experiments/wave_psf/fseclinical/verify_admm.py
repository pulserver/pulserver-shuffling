"""Verify the stored three-plane results, objective decomposition and run budgets."""

import json
from pathlib import Path

import numpy as np


def verify():
    mp = Path("results/mprage.json").exists()
    root = Path("rx")

    def load(stem):
        return json.loads((root / (stem + ".json")).read_text())

    tag = "32_8_0_fit"
    admm = tag + "_admm"
    f = load(tag + "_solver")
    a = load(admm + "_solver")
    assert a["weight"] == f["weight"] == 8.0e-5 and a["cg"] == 4
    assert [r["calls"] for r in a["history"]] == list(range(4, 40, 5))
    assert "40" in f["steps"] and "8" in a["steps"]
    stats = load("objective")
    U = np.load("results/basis.npy")
    np.testing.assert_allclose(U.conj().T @ U, np.eye(3), atol=2.0e-6)
    ref = np.load(root / (tag + "_planes.npz"))
    region = load("regions") if mp else None
    for name, n in [(admm, 8), (admm + "_primal", 8), (tag, 40)]:
        row = stats[f"{name}_{n}"]
        err = load(f"{name}_score{n}")
        assert row["calls"] == 39 and np.isfinite(list(err.values())).all()
        np.testing.assert_allclose(
            row["objective"], row["half_squared_residual"] + row["penalty"]
        )
        np.testing.assert_allclose(
            row["coefficients"], [err[k] for k in ("c1", "c2", "c3")]
        )
        pred = np.load(root / (name + "_planes.npz"))
        for k in ["U", "S", "te", "axf", "corf", "sagf"]:
            np.testing.assert_array_equal(pred[k], ref[k])
        np.testing.assert_array_equal(pred["U"], U)
        np.testing.assert_array_equal(pred["axc"][:, 124], pred["corc"][:, 103])
        np.testing.assert_array_equal(pred["axc"][:, :, 128], pred["sagc"][:, 103])
        assert all(np.isfinite(pred[k]).all() for k in pred)
        if mp and not name.endswith("_primal"):
            arm = region["ADMM" if name == admm else "FISTA"]["all"]
            np.testing.assert_allclose(arm["series"], err["series"], rtol=1.0e-5)
            for i in [1, 32, 64, 129, 256]:
                np.testing.assert_allclose(
                    arm["frames"][i - 1], err[f"e{i}"], rtol=1.0e-5
                )
    print("MPRAGE" if mp else "FSE", "checks passed")


if __name__ == "__main__":
    verify()
