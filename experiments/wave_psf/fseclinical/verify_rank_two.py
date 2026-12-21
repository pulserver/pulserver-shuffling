"""Check archived metrics and planes after each rank-two replay."""

import json
from pathlib import Path

import numpy as np


def verify():
    r = Path("r2")

    def info(tag):
        return json.loads((r / (tag + ".json")).read_text())

    check = json.loads(Path("rx/checks2.json").read_text())
    assert max(check.values()) < 2.0e-6
    U = np.load("results/basis.npy")[:, :2]
    np.testing.assert_allclose(U.conj().T @ U, np.eye(2), atol=2.0e-6)
    S = np.load("results/aligned.npz")["carry"].astype("F").mean(0)
    seq = np.load("results/train2.npz")
    t = (seq["adc"] if "adc" in seq else seq["te"][6:]) * 1000
    controls = ["fixed_8", "shift_8", "shift_2"]
    for tag in controls:
        run = info(tag + "_solver")
        assert run["kind"] == tag.split("_")[0]
        np.testing.assert_allclose(
            run["bart_weight"] * 27.31510905263758, run["weight"]
        )
        assert [x["calls"] for x in run["history"]] == list(range(4, 40, 5))
        assert np.isfinite(run["residual_pct"])
        score = info(tag + "_score")
        assert len(score["coefficients"]) == 2 and len(score["frame_pct"]) == 256
        assert np.isfinite(score["frame_pct"]).all()
        assert np.isfinite(score["coefficients"]).all()
        assert min(score["frame_pct"]) <= score["series"] <= max(score["frame_pct"])
        for j in ("c1", "c2"):
            e = score["edges"][j]
            ratios = np.asarray(e["phase_to_internal_ratios"])
            assert len(ratios) == 8 and np.isfinite(ratios).all()
            np.testing.assert_allclose(ratios[0], e["boundary_ratio"])
        with np.load(r / (tag + "_planes.npz")) as d:
            for k, ref in [("U", U), ("S", S), ("te", t)]:
                np.testing.assert_allclose(d[k], ref, atol=2.0e-6)
            for k in ("c", "f"):
                for plane in ["ax", "cor", "sag"]:
                    assert np.isfinite(d[plane + k]).all()
                np.testing.assert_array_equal(d["ax" + k][:, 124], d["cor" + k][:, 103])
                np.testing.assert_array_equal(
                    d["ax" + k][:, :, 128], d["sag" + k][:, 103]
                )
    print("Wave MPRAGE" if "adc" in seq else "Wave FSE", "rank-two checks passed.")


if __name__ == "__main__":
    verify()
