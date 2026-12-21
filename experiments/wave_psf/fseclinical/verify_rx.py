"""Numerical gates on the archived Wave FSE receive-array controls."""

import csv
import json
from pathlib import Path

import numpy as np

R = Path("rx")


def read(name):
    return json.loads((R / (name + ".json")).read_text())


def main():
    report = read("checks")
    assert report["forward"] < 2e-6 and report["normal"] < 2e-6 and report["dot"] < 2e-6
    assert max(read("physics").values()) < 2e-6
    assert read("ideal_operator")["relative"] < 3e-6
    smoke = read("smoke")
    assert max(smoke["normal_relative"], smoke["adjoint_relative"]) < 5e-5
    with open(R / "history.csv") as fp:
        h = list(csv.DictReader(fp))
    assert len(h) == 20
    for n in (16, 32):
        cal = f"{n}_5_32_0"
        Q = np.load(R / f"Q{cal}.npy")
        np.testing.assert_allclose(Q @ Q.conj().T, np.eye(n), atol=2e-6)
        k = np.load(R / f"gre{n}.npy")[:, :, :, 8:40].reshape(n, -1)
        pct = (
            100
            * np.sum(abs(Q[:8] @ k) ** 2, dtype="d")
            / np.sum(abs(k) ** 2, dtype="d")
        )
        np.testing.assert_allclose(
            pct, read("fit" + cal)["compression_energy_pct"]["8"], atol=0.0001
        )
        assert read("fit" + cal)["weighted_pct"] < 1.5
        tag = f"{n}_8_0"
        ref = np.load(R / f"{tag}_true_planes.npz")
        pred = np.load(R / f"{tag}_fit_planes.npz")
        for field in ("U", "S", "te", "axf", "corf", "sagf"):
            np.testing.assert_array_equal(ref[field], pred[field])
        for a, b in [
            ("axc", (3, 256, 256)),
            ("corc", (3, 176, 256)),
            ("sagc", (3, 176, 256)),
        ]:
            assert pred[a].shape == ref[a].shape == b
            assert np.isfinite(pred[a]).all() and np.isfinite(ref[a]).all()
        np.testing.assert_array_equal(pred["axc"][:, 124], pred["corc"][:, 103])
        np.testing.assert_array_equal(pred["axc"][:, :, 128], pred["sagc"][:, 103])
        np.testing.assert_array_equal(
            pred["axf"], np.load("results/llr_16.npz")["fields"][:, 0]
        )
        delta = read(tag + "_delta")
        for arm in ["true", "fit"]:
            key = tag + "_" + arm
            r = read(key + "_score40")
            alt = read(tag + ("_true" if arm == "fit" else "_fit") + "_score40")
            record = next(v for v in h if v["label"] == key and v["step"] == "40")
            for k, val in delta.items():
                np.testing.assert_allclose(r[k], float(record[k]), rtol=1.0e-5)
                assert abs(r[k] - alt[k]) - 1.0e-4 <= val <= r[k] + alt[k] + 1.0e-4
        assert read(tag + "_true_solver")["step"] == read(tag + "_fit_solver")["step"]
        ray = [x["rayleigh"] for x in read(tag + "_power")]
        assert np.all(np.diff(ray) > 0)
        assert ray[-1] <= read(tag + "_fit_solver")["L"] * 1.001
        print(n, "channels passed")


if __name__ == "__main__":
    main()
