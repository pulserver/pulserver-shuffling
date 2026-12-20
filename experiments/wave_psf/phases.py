"""Reapply the half-voxel receiver correction after fitting Wave deviations."""

import numpy as np
from fit import P, estimate, grids
from scipy.interpolate import CubicSpline


def delta(k, r):
    t = np.arange(len(k))
    return np.column_stack(
        [
            CubicSpline(t, v)(np.maximum(t - d, 0)) * g - v
            for v, d, g in zip(k.T, r["delay"], r["scale"], strict=True)
        ]
    )


def correction(k, r):
    return np.exp(2j * np.pi * 0.002 * delta(k, r).sum(1)).astype("F")


def refine(key, r):
    d = np.load(P / (key + ".npz"))
    v, b = grids(d, key)
    k = np.load(P / (key[0] + "0.npz"))["wave"]
    for _ in range(2):
        r = estimate(v, b * correction(k, r), k, (0.048, 0.256))
    return r
