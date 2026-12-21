"""All 256 echoes in the pure parenchyma region at least 5 mm from CSF."""

import csv
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt

R = Path("results")


def energy(x):
    return np.sum(abs(x) ** 2, axis=1, dtype=np.float64)


def run(method):
    f = np.load("fields.npy", mmap_mode="r")
    c, g, w = f
    d = distance_transform_edt(c < 0.05)
    roi = ((g > 0.95 * 0.86) | (w > 0.95 * 0.77)) & (c == 0) & (d >= 5)
    p = np.where(roi)
    data = f[(slice(None), *p)]
    A, B = [
        np.load(arm + "_" + method + ".npy", mmap_mode="r")[(slice(None), *p)]
        for arm in ["carry", "reset"]
    ]
    U = np.load(R / "basis.npy")
    S = np.load(R / "aligned.npz")["carry"].astype("F").mean(0)
    te = np.load(R / "train2.npz")["te"][6:] * 1000.0
    totals = np.zeros((5, len(U)))
    for i in range(0, len(p[0]), 4096):
        sl = slice(i, i + 4096)
        a = U @ A[:, sl]
        b = U @ B[:, sl]
        ref = S @ data[:, sl]
        totals += np.stack(
            [
                energy(ref),
                energy(abs(a) - abs(b)),
                energy(a - b),
                energy(abs(a) - abs(ref)),
                energy(abs(b) - abs(ref)),
            ]
        )
    truth, mag, cx, ea, eb = totals
    vals = dict(
        reference_pct=100 * np.sqrt(truth / truth[0]),
        magnitude_pct=100 * np.sqrt(mag / truth),
        complex_pct=100 * np.sqrt(cx / truth),
        change_first_echo_pct=100 * np.sqrt(mag / truth[0]),
        mag_error_carry_pct=100 * np.sqrt(ea / truth),
        mag_error_reset_pct=100 * np.sqrt(eb / truth),
    )
    with open("echoes_" + method + ".csv", "w", newline="") as fp:
        dest = csv.writer(fp)
        dest.writerow(["echo", "ms", *vals])
        dest.writerows(zip(range(1, 257), te, *vals.values()))
    for key in ["magnitude_pct", "change_first_echo_pct", "mag_error_carry_pct"]:
        print(
            method,
            key,
            "first 64 max / first 128 max / all max / weighted all echoes",
            np.max(vals[key][:64]),
            np.max(vals[key][:128]),
            np.max(vals[key]),
            np.sqrt(np.average(vals[key] ** 2, weights=truth)),
        )
    print(
        "pooled",
        method,
        "change / carry error / reset error",
        100 * np.sqrt(np.array([mag.sum(), ea.sum(), eb.sum()]) / truth.sum()),
    )


if __name__ == "__main__":
    for m in sys.argv[1:] or ["warm", "cold"]:
        run(m)
