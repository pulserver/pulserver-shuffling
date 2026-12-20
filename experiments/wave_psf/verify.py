"""Recompute coefficient errors and check engineering tolerances for the fixed phantom."""

import csv
import json
from pathlib import Path

import numpy as np

P = Path("out")


def load(name):
    return json.loads((P / (name + ".json")).read_text())


def check():
    if not __debug__:
        raise RuntimeError("Run without -O")
    compact = load("compact")
    for mode in ("0", "1"):
        expected = [1.0, 1.0] if mode == "0" else [0.96, 1.04]
        delay = [0.0, 0.0] if mode == "0" else [0.35, 0.2]
        for fit in (load("p" + mode + "_refined"), compact[mode]):
            assert fit["lines"] == 64
            np.testing.assert_allclose(fit["scale"], expected, atol=0.002)
            np.testing.assert_allclose(fit["delay"], delay, atol=0.01)
        assert load("g" + mode + "_fit")["24"]["lines"] == 0
    assert compact["1mm"]["off"] == 768 and compact["1mm"]["on"] == 64
    assert compact["1mm"]["duration"] < 10.0
    checks = load("coverage")
    assert len(checks) == 6
    for r in checks:
        assert r["eligible"] == (64 if r["cycles"] == 8 else 96)
        assert r["diff_from_GRE"] < 0.005
    native = load("native")
    assert len(native) == 20
    for row in native:
        if row["ny"] == 24:
            assert row["lines"] == 0
        if row["ny"] == 32:
            np.testing.assert_allclose(row["scale"], row["target_scale"], atol=0.001)
            np.testing.assert_allclose(row["delay"], row["target_delay"], atol=0.01)
    stress = load("stress")
    assert len(stress) == 12
    for row in stress:
        if row["ny"] == 32:
            np.testing.assert_allclose(row["scale"], [0.96, 1.04], atol=0.003)
            np.testing.assert_allclose(row["delay"], [0.35, 0.20], atol=0.01)
    rows = []
    for key in ["f0", "m0", "f1", "m1"]:
        errors = {}
        with np.load(P / f"coeff_{key}_refined.npz") as base:
            targets = base["target"]
            U = base["U"]
        np.testing.assert_allclose(U.conj().T @ U, np.eye(2), atol=2.0e-6)
        methods = ["nominal", "stock", "mixed_refined", "32", "refined", "compact"]
        if key[-1] == "1":
            methods.append("injected")
        for method in methods:
            with np.load(P / f"coeff_{key}_{method}.npz") as d:
                np.testing.assert_allclose(d["target"], targets)
                np.testing.assert_allclose(d["U"], U)
                err = np.array(
                    [
                        np.linalg.norm(abs(x) - abs(y)) / np.linalg.norm(y)
                        for x, y in zip(d["c"], targets, strict=True)
                    ]
                )
                assert np.isfinite(err).all()
                np.testing.assert_allclose(err, d["err"], rtol=2.0e-6)
                errors[method] = err
                rows.append(
                    [
                        key,
                        method,
                        *list(100 * err),
                        100 * float(d["series"]),
                        100 * float(d["residual"]),
                    ]
                )
        control = errors["injected" if key[-1] == "1" else "nominal"]
        for method in ["compact", "refined"]:
            np.testing.assert_allclose(errors[method], control, atol=0.005)
    with open("results.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "case",
                "method",
                "c1_magnitude_pct",
                "c2_magnitude_pct",
                "series_magnitude_pct",
                "raw_residual_pct",
            ]
        )
        w.writerows(rows)
    print(
        len(rows),
        "coefficient checks passed. These checks cover calibration and do not certify absolute image accuracy.",
    )


if __name__ == "__main__":
    check()
