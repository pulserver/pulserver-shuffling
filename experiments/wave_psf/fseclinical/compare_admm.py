"""Objective and accuracy comparison on the same supported coefficient field."""

import json

import numpy as np
from receive import R
from volume import X, Y, Z

from score_rx import err, norm2, read, score
from wave_rx import Wave


def llr(a, mask):
    c = np.zeros((3, Z, Y, X), "F")
    c[:, mask] = a
    v = (
        c.reshape(3, Z // 8, 8, Y // 8, 8, X // 8, 8)
        .transpose(1, 3, 5, 0, 2, 4, 6)
        .reshape(-1, 3, 512)
    )
    s = 0.0
    for i in range(0, len(v), 256):
        block = v[i : i + 256].astype("D")
        s += np.linalg.svd(block, compute_uv=False).sum(dtype="d")
    return float(s)


def run():
    tag = "32_8_0_fit"
    admm = tag + "_admm"
    data = json.loads((R / f"{admm}_solver.json").read_text())
    control = json.loads((R / f"{tag}_solver.json").read_text())
    assert (
        data["weight"] == control["weight"]
        and data["cg"] == 4
        and "40" in control["steps"]
    )
    assert [r["calls"] for r in data["history"]] == list(range(4, 40, 5))
    op = Wave(np.load(R / "32_8_0_fit.npy", mmap_mode="r"))
    y = op.load("32_8_0")
    denom = norm2(y)
    mask, f, S, U = read()
    T = (U.conj().T @ S) @ f
    report = {}
    for name in [tag, admm, admm + "_primal"]:
        steps = 40 if name == tag else 8
        score(name, steps)
        for j in [40] if name.endswith("_primal") else [10, 20, 30, 40]:
            n = j if name == tag else j // 5
            c = np.load(R / f"{name}_c{n}.npy", mmap_mode="r")
            row = {"calls": j - 1, "coefficients": [err(v, t) for v, t in zip(c, T)]}
            if j == 40:
                r = op.apply(2, x=c) - y
                row["residual_pct"] = 100 * np.sqrt(norm2(r) / denom)
                row["half_squared_residual"] = norm2(r) / 2
                row["penalty"] = data["weight"] * llr(c, mask)
                row["objective"] = row["half_squared_residual"] + row["penalty"]
                test = json.loads((R / f"{name}_score{steps}.json").read_text())
                np.testing.assert_allclose(
                    row["coefficients"], [test[f"c{i}"] for i in (1, 2, 3)]
                )
                if name == "32_8_0_fit":
                    reference = json.loads((R / (name + "_solver.json")).read_text())
                    np.testing.assert_allclose(
                        reference["residual_pct"], row["residual_pct"], rtol=1.0e-5
                    )
                del r
            report[f"{name}_{n}"] = row
            print(name, j, row, flush=True)
        (R / "objective.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    run()
