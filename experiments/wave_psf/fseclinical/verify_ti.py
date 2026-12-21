"""Integrity checks for the early-TI experiment. Run in the fixture root."""

import json
from pathlib import Path

import numpy as np

from early_metrics import FRAMES, LABEL


def load(path):
    return json.loads(Path(path).read_text())


def verify():
    study = load("target/study.json")
    assert max(study["epg_vs_isochromats"]) < 1e-5
    assert study["ix"] == FRAMES
    assert np.load("target/bank.npy").shape == (256, 30)
    for d, updates in [("target", 8), ("matched", 12)]:
        path = Path(d)
        seq = np.load(path / "results/train2.npz")
        meta = load(path / "results/mprage.json")
        assert abs(meta["duration"] - 72.5) < 1e-6
        np.testing.assert_array_equal(seq["t"], np.tile(np.arange(256), 26))
        assert np.unique(seq["z"] * 256 + seq["y"]).size == 6656
        times = 1000 * seq["tx"][[2, 31, 48, 56, 64, 128]]
        np.testing.assert_allclose(
            times, [41.6, 285.2, 428, 495.2, 562.4, 1100], atol=0.002
        )
        np.testing.assert_allclose(1000 * (seq["adc"] - seq["tx"]), 3.242, atol=0.002)
        assert max(load(path / "rx/checks2.json").values()) < 2e-6
        u = np.load(path / "results/basis.npy")[:, :2]
        np.testing.assert_allclose(u.conj().T @ u, np.eye(2), atol=2e-6)
        S = np.load(path / "results/aligned.npz")["carry"].astype("F").mean(0)
        r = path / "r2"
        run = load(r / (LABEL + "_solver.json"))
        assert run["rank"] == 2 and run["kind"] == "shift" and run["cg"] == 4
        np.testing.assert_allclose(run["weight"], 2e-5)
        assert [x["calls"] for x in run["history"]] == list(range(4, 5 * updates, 5))
        assert np.isfinite(run["residual_pct"])
        for n in range(8, updates + 1, 4):
            stem = LABEL + ("" if n == 8 else f"_step{n}")
            stats = load(r / (stem + "_score.json"))
            reg = load(r / (stem + "_regions.json"))
            early = load(r / f"early{n}.json")
            a = early["frames"]
            assert (
                len(stats["frame_pct"]) == 256 and np.isfinite(stats["frame_pct"]).all()
            )
            assert len(stats["coefficients"]) == 2
            assert reg["tissue_gt3mm"]["count"] == early["counts"]["tissue"]
            assert reg["fluid"]["count"] == early["counts"]["fluid"]
            np.testing.assert_allclose(
                np.array(stats["frame_pct"])[FRAMES],
                [a[str(i)]["nrmse"] for i in FRAMES],
                atol=0.0002,
            )
            tag = "uniform256_2" if d == "matched" else "original_2"
            np.testing.assert_allclose(
                study["projection"][tag]["frames_pct"],
                [a[str(i)]["projection"] for i in FRAMES],
                atol=0.001,
            )
            with np.load(r / (stem + "_planes.npz")) as x:
                np.testing.assert_allclose(x["U"], u, atol=2e-6)
                np.testing.assert_allclose(x["S"], S, atol=2e-6)
                np.testing.assert_allclose(x["te"], seq["adc"] * 1e3)
                for f in ("c", "f"):
                    assert all(
                        np.isfinite(x[o + f]).all() for o in ("ax", "cor", "sag")
                    )
                    np.testing.assert_array_equal(
                        x["ax" + f][:, 124], x["cor" + f][:, 103]
                    )
                    np.testing.assert_array_equal(
                        x["ax" + f][:, :, 128], x["sag" + f][:, 103]
                    )
    for name in ["train2", "aligned"]:
        with (
            np.load("target/results/" + name + ".npz") as a,
            np.load("matched/results/" + name + ".npz") as b,
        ):
            for k in a.files:
                np.testing.assert_array_equal(a[k], b[k])
    print(
        "Verified TI convention, acquisition labels, signal checks, matched inputs, solver budgets and plane intersections."
    )


if __name__ == "__main__":
    verify()
