"""Verify archive conventions and the measured controls using only the compact fixtures."""

from pathlib import Path

import numpy as np

from early_metrics import LABEL
from psf_fit import fit, response
from show_next import arm, read
from tissue_fit import tissue


def run():
    base = arm("fullmid")
    q = np.load("full/results/train2.npz")
    nom = q["wave"]
    played = np.load("psf_truth/results/train2.npz")["wave"]
    U = tissue(np.load("full/bank.npy"), 0.3)
    np.testing.assert_allclose(
        U @ U.conj().T, base["U"] @ base["U"].conj().T, atol=5e-7
    )
    bank = np.load("full/bank.npy").astype("D")
    err = np.linalg.norm(bank - U @ (U.conj().T @ bank), axis=0) / np.linalg.norm(
        bank, axis=0
    )
    np.testing.assert_allclose(
        [max(err[:18]), max(err[18:])], [0.041738, 0.117005], atol=1e-5
    )
    for name in ["fullmid", "psf_nom", "psf_shape", "psf_refine", "psf_truth"]:
        d = arm(name)
        np.testing.assert_array_equal(base["axf"], d["axf"])
        np.testing.assert_array_equal(base["S"], d["S"])
        np.testing.assert_array_equal(base["U"], d["U"])
        t = np.load(name + "/results/train2.npz")
        for k in q:
            if k != "wave" or name in ("fullmid", "psf_nom"):
                np.testing.assert_array_equal(t[k], q[k])
        sol = read(name + "/r2/" + LABEL + "_solver.json")
        assert (
            sol["solver"] == "admm"
            and sol["kind"] == "shift"
            and sol["normal_calls"] == 48
        )
        assert sol["residual_drift_over_rhs"] < 5e-5 and sol["weight"] == 2e-5
        assert max(read(name + "/rx/checks2.json").values()) < 2e-6
        score = read(name + "/r2/" + LABEL + "_step12_score.json")
        np.testing.assert_allclose(score["coefficients"], d["coefficients"], atol=2e-4)
        for k, m in d["frames"].items():
            np.testing.assert_allclose(
                score["frame_pct"][int(k)], m["nrmse"], atol=2e-4
            )
        print(name, "pooled magnitude NRMSE (%)", score["series"])
    assert read("psf_truth/direct.json")["relative"] < 5e-6
    ctrl = read("mid_control/counter/paired.json")["metrics"]
    assert ctrl["zero_csf"]["count"] == 668122
    for j, triple in ctrl["far"]["frames"].items():
        np.testing.assert_allclose(triple[1], base["frames"][j]["tissue"], atol=2e-4)
        assert abs(triple[2] - triple[1]) <= triple[0] <= triple[2] + triple[1]
    fits = read("volume_psf_cpu.json")
    planes = np.load("volume_psf_cpu.npz")
    corrected = np.load("psf_shape/results/train2.npz")["wave"]
    for f, target in [("fullmid", nom), ("psf_nom", played)]:
        for i, k in enumerate(nom.T):
            d, info = fit(planes[f"{f}_{i}"], k, q["k0"], window="inside")
            rec = fits[f]["shape"][i]
            np.testing.assert_allclose(
                info["parameters"], rec["parameters"], atol=0.002
            )
            assert np.std(k + d - target[:, i]) < (0.10 if f == "fullmid" else 0.75)
            if f == "psf_nom":
                np.testing.assert_allclose(
                    k + response(k, "shape")(np.array(rec["parameters"])),
                    corrected[:, i],
                    atol=1e-7,
                )
    final = np.load("psf_refine/results/train2.npz")["wave"]
    update = read("volume_refined_cpu.json")
    for i, k in enumerate(nom.T):
        a, b = fits["psf_nom"]["shape"][i]["parameters"]
        g, t = update["additional_fit"][i]["parameters"]
        params = [a + g + a * g / 100, b + t]
        np.testing.assert_allclose(params, update["psf_nom"]["shape"][i]["parameters"])
        np.testing.assert_allclose(
            k + response(k, "shape")(params), final[:, i], atol=1e-7
        )
        assert np.std((played - final)[:, i]) < 0.10
    assert (
        read("transfer_refined_cpu.json")["psf_nom"]["shape"]["complex_error_pct"] < 1.5
    )
    for folder in ("fullmid", "psf_truth"):
        values = read(folder + "/central_cpu.json")
        info = values["mode"]
        h = np.array(info["gram_real"]) + 1j * np.array(info["gram_imag"])
        np.testing.assert_allclose(h, h.conj().T, atol=2e-8)
        np.testing.assert_allclose(np.linalg.eigvalsh(h), info["eigenvalues"])
        for row in values["errors"].values():
            assert np.all(np.diff(list(row.values())) >= 0) and max(row.values()) <= 100
    assert read("grid_check.json")["relative_point_error"] < 2e-6
    for n in (256, 360):
        root = Path("grid" + str(n))
        seq = np.load(root / "results/train2.npz")
        np.testing.assert_array_equal(seq["wave"], nom)
        for k in ("z", "y"):
            np.testing.assert_array_equal(seq[k] - n // 2, q[k] - 128)
        assert max(read(root / "rx/checks.json").values()) < 5e-6
        a = np.load(root / "grid_cpu.npz")
        np.testing.assert_allclose(a["U"], base["U"], atol=2e-6)
        np.testing.assert_array_equal(
            a["fields"], np.load("grid256/grid_cpu.npz")["fields"]
        )
        assert a["c"].shape == (2, 256, 256) and np.isfinite(a["c"]).all()
        assert all(
            np.isfinite(v["whole_pct"])
            for v in read(root / "grid_cpu.json")["frames"].values()
        )
    print("Clinical controls and archived planes verified.")


if __name__ == "__main__":
    run()
