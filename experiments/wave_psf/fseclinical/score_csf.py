"""Re-estimate magnitude and complex changes in pure tissue across paired 3D reconstructions."""

import csv
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt

R = Path("results")
ECHO = [0, 23, 63, 127, 255]


def norm(a):
    return float(np.sqrt(np.sum(np.abs(a) ** 2, dtype=np.float64)))


def describe(a, b, t, scale):
    assert norm(t) > 0
    delta = np.abs(b) - np.abs(a)
    denominator = norm(t)
    return dict(
        magnitude_pct=100 * norm(delta) / denominator,
        complex_pct=100 * norm(b - a) / denominator,
        bias_pct=100
        * np.mean(delta, dtype=np.float64)
        / np.mean(abs(t), dtype=np.float64),
        p99_abs=float(np.percentile(abs(delta), 99)),
        p999_abs=float(np.percentile(abs(delta), 99.9)),
        change_first_echo_pct=100 * norm(delta) / scale,
        mag_error_carry_pct=100 * norm(abs(a) - abs(t)) / denominator,
        mag_error_reset_pct=100 * norm(abs(b) - abs(t)) / denominator,
    )


def score(method):
    f = np.load("fields.npy", mmap_mode="r")
    c, g, w = f
    d = distance_transform_edt(c < 0.05).astype("f")
    A = np.load("carry_" + method + ".npy", mmap_mode="r")
    B = np.load("reset_" + method + ".npy", mmap_mode="r")
    U = np.load(R / "basis.npy")
    S = np.load(R / "aligned.npz")["carry"].astype("F").mean(0)
    T = U.T @ S
    te = np.load(R / "train2.npz")["te"][6:] * 1.0e3
    if method == "cg":
        np.testing.assert_allclose(
            A[:, [72, 88, 108]], np.load(R / "carry3_24.npz")["c"], atol=2.0e-5
        )
    results = []
    for tissue, m in [
        ("gm", g > 0.95 * 0.86),
        ("wm", w > 0.95 * 0.77),
        ("combined", (g > 0.95 * 0.86) | (w > 0.95 * 0.77)),
    ]:
        for label, shell in [
            ("near", d <= 2),
            ("mid", (d > 2) & (d < 5)),
            ("far", d >= 5),
            ("deep", d >= 10),
        ]:
            j = np.where(m & (c == 0) & shell)
            a = A[(slice(None), *j)]
            b = B[(slice(None), *j)]
            v = f[(slice(None), *j)]
            assert np.all(v[0] == 0)
            meta = dict(method=method, tissue=tissue, distance=label, n=len(j[0]))
            base = norm(S[0] @ v)
            for i in ECHO:
                y = U[i] @ a
                z = U[i] @ b
                r = S[i] @ v
                results.append(
                    dict(
                        **meta,
                        out="e" + str(i + 1),
                        ms=round(te[i], 3),
                        **describe(y, z, r, base),
                    )
                )
            for i in range(len(U.T)):
                ref = T[i] @ v
                results.append(
                    dict(
                        **meta,
                        out="c" + str(i + 1),
                        ms="",
                        **describe(a[i], b[i], ref, norm(T[0] @ v)),
                    )
                )
    with open("paired_" + method + ".csv", "w", newline="") as fp:
        dest = csv.DictWriter(fp, fieldnames=results[0])
        dest.writeheader()
        dest.writerows(results)
    pick = [72, 88, 108]
    np.savez_compressed(
        "sections_" + method + ".npz",
        carry=A[:, pick],
        reset=B[:, pick],
        d=d[pick],
        fields=f[:, pick],
        U=U,
        S=S,
        te=te,
    )
    for row in results:
        if row["tissue"] == "combined" and row["distance"] == "far":
            print(
                method,
                row["out"],
                *(
                    round(row[k], 5)
                    for k in [
                        "magnitude_pct",
                        "complex_pct",
                        "change_first_echo_pct",
                        "mag_error_carry_pct",
                    ]
                ),
                flush=True,
            )


if __name__ == "__main__":
    for method in sys.argv[1:] or ["cg", "warm", "cold"]:
        score(method)
