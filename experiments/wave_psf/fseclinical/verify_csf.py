"""Saved-result consistency checks and numerical controls for the support constraint."""

import csv
from pathlib import Path

import numpy as np

from llr import shrink
from volume import X, Y, Z

R = Path("results")


def verify():
    arms = np.load(R / "aligned.npz")
    err = np.linalg.norm(
        arms["carry"][:, :, 0] - arms["spoil_all"][:, :, 0]
    ) / np.linalg.norm(arms["carry"][:, :, 0])
    assert abs(err - 0.02885596) < 1.0e-6
    archived = np.load(R / "carry3_24.npz")
    for mode in ("cg", "warm", "cold"):
        v = np.load("sections_" + mode + ".npz")
        np.testing.assert_array_equal(v["fields"], archived["fields"])
        np.testing.assert_array_equal(v["U"], archived["U"])
        if mode == "cg":
            np.testing.assert_allclose(v["carry"], archived["c"], atol=2.0e-5)
        with open("paired_" + mode + ".csv") as fp:
            tab = list(csv.DictReader(fp))
        assert len(tab) == 96
        for arm in ["carry", "reset"]:
            assert np.isfinite(v[arm]).all()
        assert np.any(v["carry"] != v["reset"])
        for key in ["e1", "e24", "e64", "e128", "e256", "c1", "c2", "c3"]:
            far = {
                row["tissue"]: row
                for row in tab
                if row["out"] == key and row["distance"] == "far"
            }
            assert [int(far[t]["n"]) for t in ["gm", "wm", "combined"]] == [
                6084,
                161474,
                167558,
            ]
            for metric in ["magnitude_pct", "complex_pct", "mag_error_carry_pct"]:
                vals = [float(far[t][metric]) for t in ["gm", "wm", "combined"]]
                assert min(vals[:2]) - 1.0e-4 <= vals[2] <= max(vals[:2]) + 1.0e-4
        if mode != "cg":
            with open("local_" + mode + ".csv") as fp:
                local = list(csv.DictReader(fp))
            assert len(local) == 5 and all(
                float(k["patch_max"]) >= float(k["patch_p99"]) for k in local
            )
            curve = np.genfromtxt("echoes_" + mode + ".csv", delimiter=",", names=True)
            assert len(curve) == 256
            np.testing.assert_allclose(curve["ms"], v["te"])
            for row in tab:
                if (
                    row["distance"] == "far"
                    and row["tissue"] == "combined"
                    and row["out"].startswith("e")
                ):
                    k = int(row["out"][1:]) - 1
                    for metric in [
                        "magnitude_pct",
                        "complex_pct",
                        "mag_error_carry_pct",
                        "mag_error_reset_pct",
                    ]:
                        np.testing.assert_allclose(
                            float(row[metric]), curve[metric][k], rtol=2.0e-5
                        )
    print("Archived solver and paired CSF checks passed.")


def prox_control():
    # Compare block Gram shrinkage to direct SVD on a masked complex test patch.
    rng = np.random.default_rng(42)
    a = np.zeros((3, Z, Y, X), "F")
    b = rng.normal(size=(3, 512)) + 1j * rng.normal(size=(3, 512))
    b[:, ::3] = 0.0
    a[:, :8, :8, :8] = b.reshape(3, 8, 8, 8)
    u, s, v = np.linalg.svd(b, full_matrices=False)
    direct = (u * np.maximum(0, s - 2.0)) @ v
    fast = shrink(a, 2.0)[:, :8, :8, :8].reshape(3, -1)
    np.testing.assert_allclose(fast, direct, atol=6.0e-6)
    assert np.all(fast[:, ::3] == 0)
    print("Masked LLR check passed.")


if __name__ == "__main__":
    verify()
    prox_control()
