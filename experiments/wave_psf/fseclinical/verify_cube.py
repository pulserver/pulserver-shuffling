"""Recompute consistency checks on the archived time series, labels and crossed planes."""

import json
from pathlib import Path

import numpy as np

from fit_basis import fit
from show_cube import arms, frames, load, ranks
from tissue_fit import tissue


def get(p):
    return json.loads(Path(p).read_text())


def run():

    for nm, r in zip(arms, ranks):
        d = load(nm)
        a = Path(nm)
        tr = np.load(a / "results/train2.npz")
        cube = nm.startswith("full")
        shots = 29 if cube else 26
        assert tr["wave"].shape == ((1260 if cube else 1200), 2)
        np.testing.assert_array_equal(tr["t"], np.tile(np.arange(256), shots))
        assert np.unique(tr["z"] * 256 + tr["y"]).size == shots * 256
        np.testing.assert_allclose(tr["tx"][128], 1.1, atol=2e-6)
        np.testing.assert_allclose(tr["tr"], 2.5)
        np.testing.assert_allclose(np.diff(tr["tx"]), 0.0084)
        np.testing.assert_allclose(
            get(a / "results/mprage.json")["duration"], (shots + 3) * 2.5
        )
        anchor = "full" if cube else "base"
        base = np.load(anchor + "/results/train2.npz")
        if nm != anchor:
            for key in base:
                np.testing.assert_array_equal(base[key], tr[key])
            np.testing.assert_array_equal(d["S"], load(anchor)["S"])
        sol = get(a / f"r{r}" / "shift_2_32_16_0_fit_admm_solver.json")
        assert sol["normal_calls"] == (48 if cube else 59)
        assert (
            sol["rank"] == r
            and sol["kind"] == "shift"
            and sol["solver"] == "admm"
            and sol["cg"] == 4
        )
        np.testing.assert_allclose(sol["weight"], 2.0e-5)
        if cube:
            assert (
                max(
                    get(
                        a / "rx" / ("checks.json" if r == 3 else "checks2.json")
                    ).values()
                )
                < 2e-6
            )
            assert sol["residual_drift_over_rhs"] < 5e-5
        u = d["U"]
        bank = np.load(a / "bank.npy")
        assert u.shape == (256, r) and bank.shape == (256, 30)
        ref = (
            tissue(bank, 0.2)
            if nm == "full"
            else fit(bank, r, nm in ("weighted", "fullti"))[0]
        )
        np.testing.assert_allclose(u @ u.conj().T, ref @ ref.conj().T, atol=5e-7)
        np.testing.assert_allclose(u.conj().T @ u, np.eye(r), atol=2e-6)
        for suf in ("c", "f"):
            x, y, z = (d[key + suf] for key in ("ax", "cor", "sag"))
            at = y.shape[1] // 2 + 15
            np.testing.assert_array_equal(x[:, 124, :], y[:, at])
            np.testing.assert_array_equal(x[:, :, 128], z[:, at])
            np.testing.assert_array_equal(y[:, :, 128], z[:, :, 124])
        np.testing.assert_allclose(
            d["coefficients"], d["score"]["coefficients"], atol=2e-4
        )
        for j in frames:
            row = d["frames"][str(j)]
            np.testing.assert_allclose(row["ti_ms"], tr["tx"][j] * 1000)
            np.testing.assert_allclose(
                row["nrmse"], d["score"]["frame_pct"][j], atol=2e-4
            )
            np.testing.assert_allclose(
                row["contrast_recovery_pct"],
                100 * row["recovered"]["gm_minus_wm"] / row["reference"]["gm_minus_wm"],
            )
        print(nm, "pooled", d["score"]["series"], "coefficients", d["coefficients"])
    assert max(get("full/rx/checks2.json").values()) < 2e-6
    assert max(get("full/gre_check.json")["dft_errors"]) < 1e-5
    assert get("full/direct.json")["relative"] < 5e-6
    np.testing.assert_allclose(np.load("full/results/gre.npz")["duration"], 1.976)
    assert max(get("full/precision.json")["played_64"]["vs_iso"]) < 1.0e-10
    assert (
        max(i["max_error"] for i in get("full/results/limits.json")["integral"])
        < 1.0e-5
    )
    assert get("full/csf_drive.json")["far_count"] == load("full")["counts"]["tissue"]
    check = get("full/history.json")
    assert check["relative_pass"] == (max(check["relative"]) < 1.0e-5)
    if not check["relative_pass"]:
        print(
            "FLAG. Temporal tolerance missed for",
            np.array(["CSF", "GM", "WM"])[np.array(check["relative"]) >= 1e-5],
        )
    print("Archive consistency verified. Scientific flags remain in the report.")


if __name__ == "__main__":
    run()
