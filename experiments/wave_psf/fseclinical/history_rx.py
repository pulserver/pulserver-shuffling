"""Finite-iteration controls, including the original large-step ideal result."""

import csv

import numpy as np

from receive import R
from score_rx import err, read


def history():
    _, fields, S, U = read()
    T = (U.T @ S) @ fields
    rows = []
    for label in ("ideal", "16_8_0_fit", "16_8_0_true", "32_8_0_fit", "32_8_0_true"):
        for i in [10, 20, 30, 40]:
            path = R / f"{label}_c{i}.npy"
            if not path.exists():
                continue
            c = np.load(path, mmap_mode="r")
            row = dict(label=label, step=i)
            row.update({f"c{j + 1}": err(a, b) for j, (a, b) in enumerate(zip(c, T))})
            row.update(
                {
                    f"e{j + 1}": err(U[j] @ c, S[j] @ fields)
                    for j in [0, 23, 63, 127, 255]
                }
            )
            rows.append(row)
            print(
                label,
                i,
                *[round(row[q], 2) for q in ["c1", "c2", "c3", "e1", "e64"]],
                flush=True,
            )
    with open(R / "history.csv", "w", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    history()
