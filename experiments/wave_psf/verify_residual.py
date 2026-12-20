"""Recompute coefficient errors and check fixed fixture invariants. No package imports."""

import csv
import json
from pathlib import Path

import numpy as np

R = Path("results")
P = Path("out")


def load(name):
    return json.loads((R / (name + ".json")).read_text())


def errors(p):
    d = np.load(p)
    return [
        float(np.linalg.norm(abs(x) - abs(t)) / np.linalg.norm(t))
        for x, t in zip(d["c"], d["target"])
    ]


def main():
    report = []

    def record(key, name, path, expected):
        e = errors(path)
        assert np.all(np.isfinite(e))
        np.testing.assert_allclose(e, expected, rtol=1.0e-5, atol=1.0e-6)
        report.append([key, name.lstrip("_"), *e] + [""] * (4 - len(e)))

    for kind in ["f", "m"]:
        key = kind + "0"
        r = {row["case"]: row for row in load(key)}
        assert len(r) == 13 and r["projected"]["forward"] < 1.0e-5
        for label in ["nlinv", "nlinv_long", "original4", "wide", "wide3", "wide4"]:
            record(key, label, R / f"{key}_{label}.npz", r[label]["coeff"])
        for suffix in ["0", "1"]:
            k = kind + suffix
            for label in ["alt", "blind"]:
                rec = load(k + "_" + label)
                record(k, label, R / f"{k}_{label}.npz", rec["coeff"])
                for plane in rec["planes"]:
                    assert all(b <= a + 1.0e-7 for a, b in plane["costs"])
            for label in ["nominal", "refined"]:
                path = P / f"coeff_{k}_{label}.npz"
                record(k, label, path, np.load(path)["err"])
        a = load(kind + "1_alt")
        assert a["coeff"][1] < np.load(P / f"coeff_{kind}1_nominal.npz")["err"][1]
        assert (
            load(key + "_tissues")["held_out_fitted"]
            < load(key + "_tissues")["held_out_decay"]
        )
        for row in load(kind + "1_combined"):
            label = row["source"] + "_support_" + str(row["ridge"])
            record(
                row["name"],
                label,
                R / (row["name"] + "_" + label + ".npz"),
                row["coeff"],
            )
    for row in load("paired_prior") + load("prior"):
        label = row.get("source", "") + "_support_" + str(row["ridge"])
        record(
            row["name"],
            label,
            R / (row["name"] + "_" + label.lstrip("_") + ".npz"),
            row["coeff"],
        )
    for name in ["fse", "mprage"]:
        d = np.load(R / f"{name}_extended_long.npz")
        np.testing.assert_allclose(d["U"].conj().T @ d["U"], np.eye(4), atol=2.0e-6)
        assert d["target"].shape == (4, 217, 181)
        b = load(name + "_limits")
        assert b["slice_oracle"][2]["slice"] < 1.0e-6
        assert b["slice_oracle"][1]["slice"] <= b["two_families"][1]["slice"]
    ts = load("timing_fast")
    assert len(ts) == 6
    for t in ts:
        assert t["timing_ok"]
        tr = 3.2 if t["kind"] == "f" else 2.5
        np.testing.assert_allclose(
            t["duration_s"],
            (t["dummy"] + (t["reference"] + t["imaging"]) / 256) * tr,
            atol=1.0e-5,
        )
    for k, groups in load("support").items():
        for g in groups:
            assert g["eligible"] == (64 if k.endswith("_24") else 0)
            if k.startswith("MEGRE"):
                assert g["same_slot"] == g["pairs"] == g["matched_ECO"]
            else:
                assert (
                    g["max_slot_rounding_error_us"] < 2 and g["same_slot"] < g["pairs"]
                )
    assert len(load("clock")) == 8
    for row in load("clock"):
        assert row["generated"]["rf_us"] == row["serialized"]["rf_us"]
        if row["modulation"] != "constant" or row["excitation"] != "slab":
            np.testing.assert_allclose(
                row["generated"]["rf_us"], [2500000.0], rtol=0, atol=1
            )
    assert len(load("blind_fast")) == 4
    for row in load("blind_fast"):
        assert row["after"] < row["before"]
    with (R / "coefficients.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["case", "method", "c1", "c2", "c3", "c4"])
        writer.writerows(report)
    print("Verified", len(report), "coefficient comparisons and fixture checks")


if __name__ == "__main__":
    main()
