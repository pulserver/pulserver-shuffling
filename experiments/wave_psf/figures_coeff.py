"""Numerical figures from BrainWeb arrays. All images are magnitudes."""

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = Path("results")
P = Path("out")


def label(fig, x, y, s, size=12, bold=False, mid=False, color="#142e43"):
    fig.text(
        x,
        y,
        s,
        ha="center" if mid else "left",
        va="center",
        color=color,
        fontsize=size,
        weight="bold" if bold else "normal",
    )


def norm(v):
    return np.linalg.norm(v.ravel())


def image(fig, x, y, w, v, limit, heat=False):
    height = w * fig.get_figwidth() / fig.get_figheight()
    ax = fig.add_axes((x - w / 2, y - height / 2, w, height))
    ax.imshow(
        v,
        cmap="inferno" if heat else "gray",
        vmin=0,
        vmax=limit,
        interpolation="nearest",
    )
    ax.set_axis_off()


def save(fig, file):
    fig.savefig(file, dpi=165, facecolor="white")
    plt.close(fig)


def high():
    fig = plt.figure(figsize=(12, 13))
    label(
        fig,
        0.036,
        0.966,
        "BrainWeb     /     What survives a rank-four solve?",
        21,
        True,
    )
    label(
        fig,
        0.036,
        0.932,
        "4 mm   •   12 channels   •   nominal hardware   •   NLINV coil maps   •   70 CG iterations",
        12,
    )
    for i, c in enumerate(["c₁", "c₂", "c₃", "c₄"]):
        label(fig, 0.25 + i * 0.207, 0.889, c, 17, True, True)
    for j, key in enumerate(["f0", "m0"]):
        d = np.load(R / f"{key}_original4.npz")
        t, x = abs(d["target"]), abs(d["c"])
        y = 0.777 - j * 0.412
        label(fig, 0.024, y + 0.03, ["FSE", "MPRAGE"][j], 13, True)
        label(fig, 0.024, y - 0.003, "Target", 11)
        label(fig, 0.024, y - 0.204, "Recovered", 11)
        for i, (a, b) in enumerate(zip(t, x)):
            cx = 0.25 + i * 0.207
            limit = max(np.percentile(a, 99.9), np.percentile(b, 99))
            for z, k in enumerate([a, b]):
                image(fig, cx, y - z * 0.204, 0.174, k[5, 8:, 4:60], limit)
            label(
                fig,
                cx,
                y - 0.102,
                f"{100 * norm(b - a) / norm(a):.1f}% error",
                10.5,
                True,
                True,
                "#a53718" if i > 1 else "#006c66",
            )
    label(
        fig,
        0.036,
        0.047,
        "Each target and recovery pair shares a window. Errors are full-volume magnitude NRMSE.",
        11,
    )
    label(
        fig,
        0.036,
        0.024,
        "The last two FSE targets have only 0.25% and 0.14% of the time-series norm. Their estimates are dominated by error.",
        10.6,
    )
    save(fig, "BrainWeb-rank-four.png")


def clinical():
    fig = plt.figure(figsize=(12, 7.3))
    label(fig, 0.03, 0.944, "BrainWeb     /     256-readout trains at 1 mm", 21, True)
    label(
        fig,
        0.03,
        0.885,
        "Projected targets only   •   extended dictionary   •   individual magnitude windows   •   no undersampling or inversion",
        11.5,
    )
    for i, c in enumerate(["c₁", "c₂", "c₃", "c₄"]):
        label(fig, 0.25 + i * 0.208, 0.814, c, 16, True, True)
    for j, key in enumerate(["fse", "mprage"]):
        d = np.load(R / f"{key}_extended_long.npz")
        t = abs(d["target"])
        y = 0.628 - j * 0.367
        label(fig, 0.025, y + 0.02, key.upper(), 13, True)
        label(fig, 0.025, y - 0.018, ["4.32 ms ESP", "8.40 ms ESP"][j], 10.5)
        for i, a in enumerate(t):
            cx = 0.25 + i * 0.208
            image(
                fig,
                cx,
                y,
                0.185,
                np.pad(a, ((0, 0), (18, 18))),
                np.percentile(a, 99.85),
            )
            label(
                fig,
                cx,
                y - 0.175,
                f"{100 * norm(a) / norm(t):.2f}% of coefficient norm",
                9.5,
                True,
                True,
                "#006c66",
            )
    label(
        fig,
        0.03,
        0.027,
        "The percentages compare each spatial L2 norm with the norm of the four-coefficient stack on this slice.",
        10.5,
    )
    save(fig, "BrainWeb-256-train.png")


def blind():
    fig = plt.figure(figsize=(15.4, 11.7))
    label(
        fig, 0.029, 0.957, "BrainWeb     /     Image-based Wave calibration", 21, True
    )
    label(
        fig,
        0.029,
        0.916,
        "4 mm   •   injected gain and delay errors   •   rank-two reconstruction   •   common GRE-derived NLINV maps",
        12,
    )
    for i, s in enumerate(
        [
            "Target",
            "Nominal",
            "Paired GRE",
            "ShflPSF¹",
            "ShflPSF²",
            "² + support",
            "GRE + support",
        ]
    ):
        label(fig, 0.158 + i * 0.129, 0.858, s, 12, True, True)
    for j, key in enumerate(["f1", "m1"]):
        sets = [np.load(P / f"coeff_{key}_{v}.npz") for v in ["nominal", "refined"]]
        sets += [
            np.load(R / f"{key}_{v}.npz")
            for v in ["blind", "alt", "alt_support_0.0001", "paired_support_0.0001"]
        ]
        for i in [0, 1]:
            a = abs(sets[0]["target"][i])
            y = 0.752 - (j * 2 + i) * 0.191
            label(fig, 0.018, y + 0.012, ["FSE", "MPRAGE"][j], 12, True)
            label(fig, 0.018, y - 0.012, ["c₁", "c₂"][i], 13, True)
            for col, data in enumerate([None, *sets]):
                b = a if data is None else abs(data["c"][i])
                if data is not None:
                    np.testing.assert_allclose(abs(data["target"][i]), a, atol=2.0e-5)
                cx = 0.158 + col * 0.129
                image(fig, cx, y, 0.124, b[5, 8:, 4:60], np.percentile(a, 99.9))
                if col:
                    label(
                        fig,
                        cx,
                        y - 0.095,
                        f"{100 * norm(b - a) / norm(a):.2f}%",
                        11,
                        True,
                        True,
                        "#006c66",
                    )
    label(
        fig,
        0.028,
        0.046,
        "¹ Rank-one FISTA initializer.   ² First coefficient from a rank-two CG initializer.   Final two columns add a GRE mask and increase ridge to 10⁻⁴.",
        10.7,
    )
    label(
        fig,
        0.028,
        0.021,
        "Matched display range within each row. Values show magnitude NRMSE over the entire volume. The 1 mm accelerated solve remains untested.",
        10.6,
    )
    save(fig, "BrainWeb-ShflPSF.png")


if __name__ == "__main__":
    high()
    clinical()
    blind()
