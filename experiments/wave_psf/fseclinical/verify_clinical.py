"""Regression controls on saved results. Optionally compare the sparse 3D export."""

import json
import sys
from pathlib import Path

import numpy as np

R = Path("results")


def read(name):
    return json.loads((R / (name + ".json")).read_text())


def main():
    seq = np.load(R / "train2.npz")
    np.testing.assert_array_equal(seq["t"], np.tile(np.arange(256), 36))
    assert len(set(zip(seq["z"], seq["y"]))) == 9216
    te = seq["te"][6:] * 1000
    np.testing.assert_allclose(te, 30.242 + np.arange(256) * 4.32, atol=0.00001)
    assert max(read("operator_checks").values()) < 2e-5
    assert read("bartorch")["forward"] < 1e-6
    for name in ["carry2", "carry3", "carry4", "llr", "llr2", "smooth"]:
        n = 24 if name.startswith("carry") else 16
        a = np.load(R / f"{name}_{n}.npz")
        u = a["U"]
        np.testing.assert_allclose(u.T @ u, np.eye(u.shape[1]), atol=2e-6)
        np.testing.assert_allclose(
            np.einsum("ij,jzyx->izyx", u.T @ a["S"], a["fields"]),
            a["target"],
            atol=2e-6,
        )
        score = read(name + "_score")
        m = read(name)[-1]
        np.testing.assert_allclose(score["coeff"], m["coeff"], rtol=0.001)
        np.testing.assert_allclose(
            [v["nrmse"] for v in score["frames"]], m["contrast"], rtol=0.001
        )
    assert read("llr_score")["coeff"][2] < read("smooth_score")["coeff"][2]
    assert (
        read("llr_score")["frames"][0]["nrmse"]
        < read("llr2_score")["frames"][0]["nrmse"]
    )
    assert read("clinical_epg")["True"] == read("clinical_epg")["False"]
    d = np.load(R / "aligned.npz")
    np.testing.assert_allclose(d["carry"].astype("F").mean(0), a["S"], atol=1.0e-6)
    delta = np.linalg.norm(d["spoil_all"] - d["carry"], axis=(0, 1)) / np.linalg.norm(
        d["carry"], axis=(0, 1)
    )
    np.testing.assert_allclose(delta, read("aligned")["spoil_all"])
    assert 0.028 < delta[0] < 0.030 and max(delta[1:]) < 0.001
    states = {row["count"]: row["complex"][0] for row in read("states")}
    assert states[64] > 0.01 and states[540] < 1e-4 and states[1080] < 2.0e-6
    result = json.loads(Path("../csfcheck/results/fse_history.json").read_text())[
        "replay_controls"
    ]
    assert (
        result["carry_adc_aligned"]["held_out_coil_nrmse"]
        < 0.004
        < result["basis_fixed_point"]["held_out_coil_nrmse"]
    )
    if len(sys.argv) > 1:
        v = np.load(sys.argv[1])
        a = np.load(R / "llr_16.npz")
        j = v["indices"]
        assert (
            tuple(v["shape"]) == (176, 256, 256)
            and np.all(np.diff(j) > 0)
            and j[0] >= 0
            and j[-1] < 176 * 65536
        )
        np.testing.assert_array_equal(v["U"], a["U"])
        np.testing.assert_allclose(v["te_ms"], te)
        c = v["c"]
        for k, z in enumerate([72, 88, 108]):
            match = j // 65536 == z
            plane = np.zeros((3, 65536), dtype="F")
            plane[:, j[match] % 65536] = c[:, match]
            np.testing.assert_array_equal(plane.reshape(3, 256, 256), a["c"][:, k])
        print("Sparse volume matches all three saved planes.")
    print("Clinical FSE result checks passed.")


if __name__ == "__main__":
    main()
