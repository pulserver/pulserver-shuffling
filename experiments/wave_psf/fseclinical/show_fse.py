"""Replot stored axial sections from the full 3D solve and calibrated scales."""

import matplotlib

matplotlib.use("Agg")
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

R = Path("results")
ink = "#142c43"
green = "#006860"
gray = "#455f72"


def text(fig, x, y, s, size=11, bold=False, center=False, color=ink):
    fig.text(
        x,
        y,
        s,
        ha="center" if center else "left",
        va="center",
        fontsize=size,
        color=color,
        weight="bold" if bold else "normal",
    )


def panel(fig, cx, cy, w, x, scale, heat=False):
    h = w * fig.get_figwidth() / fig.get_figheight()
    ax = fig.add_axes((cx - w / 2, cy - h / 2, w, h))
    ax.imshow(
        x[12:244, 12:244],
        vmin=0,
        vmax=scale,
        cmap="inferno" if heat else "gray",
        interpolation="nearest",
    )
    ax.set_axis_off()


def score(name):
    return json.loads((R / (name + "_score.json")).read_text())


def header(fig, title):
    text(fig, 0.026, 0.958, title, 21, True)
    text(
        fig,
        0.026,
        0.919,
        "BrainWeb   /   1 mm isotropic   •   256 × 256 × 176   •   36 trains × 256 readouts   •   R = 4.89   •   synthetic receive fields",
        11.7,
        color=gray,
    )


def save(fig, title):
    fig.savefig("BrainWeb-FSE-" + title + ".png", dpi=180, facecolor="white")
    plt.close(fig)


def coeffs():
    a = np.load(R / "carry3_24.npz")
    b = np.load(R / "llr_16.npz")
    fig = plt.figure(figsize=(12, 11.8))
    header(fig, "Wave FSE   /   Recovery of the first three coefficients")
    cx = np.linspace(0.224, 0.88, 4)
    for x, s in zip(
        cx, ["Projected target", "CG", "CG + local low rank", "Magnitude error"]
    ):
        text(fig, x, 0.861, s, 12, True, True)
    for i in range(3):
        t, c, v = [abs(x[i, 2]) for x in (a["target"], a["c"], b["c"])]
        top = np.percentile(t, 99.9)
        k = [5, 5, 1][i]
        y = 0.735 - 0.247 * i
        text(fig, 0.027, y + 0.025, ["c₁", "c₂", "c₃"][i], 19, True)
        text(
            fig,
            0.027,
            y - 0.006,
            f"{100 * score('llr')['norm_ratio'][i]:.2f}%",
            11,
            True,
            color=green,
        )
        text(fig, 0.027, y - 0.031, "of norm", 10, color=gray)
        for j, img in enumerate([t, c, v, abs(v - t) * k]):
            panel(fig, cx[j], y, 0.207, img, top, j == 3)
        for j, name in enumerate(["carry3", "llr"]):
            text(
                fig,
                cx[j + 1],
                y - 0.121,
                f"{100 * score(name)['coeff'][i]:.2f}% error",
                11,
                True,
                True,
                green,
            )
        text(
            fig, cx[3], y - 0.121, f"0 – {100 / k:g}% of window", 10, False, True, gray
        )
    text(
        fig,
        0.026,
        0.067,
        "Each row uses the same magnitude window across the first three panels. Error is measured against the projected target.",
        10.6,
    )
    text(
        fig,
        0.026,
        0.042,
        "Percentages at left are coefficient-to-series L2 norm ratios. Reported errors are full-volume magnitude NRMSE.",
        10.6,
    )
    text(
        fig,
        0.026,
        0.017,
        "Known Wave trajectory and coil profiles. The final estimate uses 24 CG iterations followed by 16 FISTA iterations.",
        10.3,
        color=gray,
    )
    save(fig, "coefficients")


def frames():
    a = np.load(R / "llr_16.npz")
    b = np.load(R / "llr2_16.npz")
    fig = plt.figure(figsize=(14, 12.3))
    header(fig, "Wave FSE   /   Reconstructed contrasts along the train")
    cx = np.linspace(0.202, 0.902, 5)
    times = np.load(R / "train2.npz")["te"][6:] * 1000.0
    for j, i in enumerate([0, 23, 63, 127, 255]):
        text(fig, cx[j], 0.863, f"{times[i]:.1f} ms", 13, True, True)
        text(fig, cx[j], 0.839, f"Acquired echo {i + 1}", 10, False, True, gray)

        def synth(A, truth=False):
            return abs(
                np.einsum(
                    "r,ryx->yx",
                    A["S" if truth else "U"][i],
                    A["fields" if truth else "c"][:, 2],
                )
            )

        t = synth(a, True)
        r2 = synth(b)
        r3 = synth(a)
        top = np.percentile(t, 99.94) * [1.23, 1.12, 1.0, 1.0, 1.0][j]
        for l, v in enumerate([t, r2, r3, 5 * abs(r3 - t)]):
            y = 0.732 - 0.187 * l
            panel(fig, cx[j], y, 0.147, v, top, l == 3)
            if j == 0:
                for q, line in enumerate(
                    [
                        ["Signal", "reference"],
                        ["Rank 2", "CG + LLR"],
                        ["Rank 3", "CG + LLR"],
                        ["Absolute", "error ×5"],
                    ][l]
                ):
                    text(fig, 0.018, y + 0.013 - 0.026 * q, line, 11, q == 0)
            if l in (1, 2):
                met = score("llr2" if l == 1 else "llr")
                text(
                    fig,
                    cx[j],
                    y - 0.094,
                    f"{100 * met['frames'][j]['nrmse']:.2f}%",
                    10.7,
                    True,
                    True,
                    green,
                )
    text(
        fig,
        0.025,
        0.060,
        "Times are physical echo times after excitation. The six unacquired startup echoes precede the displayed train. Each column has its own window.",
        10.7,
    )
    text(
        fig,
        0.025,
        0.035,
        "The reference averages the full modeled signal across imaging shots. Errors use the entire 3D volume. Both ranks use 24 CG and 16 local low-rank FISTA steps.",
        10.7,
    )
    save(fig, "contrasts")


def fourth():
    a = np.load(R / "carry4_24.npz")
    fig = plt.figure(figsize=(12, 7.3))
    header(fig, "Wave FSE   /   Does a fourth coefficient help?")
    cx = np.linspace(0.22, 0.88, 4)
    for i in range(4):
        t, x = abs(a["target"][i, 2]), abs(a["c"][i, 2])
        text(fig, cx[i], 0.835, ["c₁", "c₂", "c₃", "c₄"][i], 15, True, True)
        top = max(np.percentile(t, 99.9), np.percentile(x, 99))
        for j, img in enumerate([t, x]):
            y = 0.635 - 0.346 * j
            if i == 0:
                text(fig, 0.015, y, ["Target", "CG"][j], 11, True)
            panel(fig, cx[i], y, 0.197, img, top)
        text(
            fig,
            cx[i],
            0.103,
            f"{100 * score('carry4')['coeff'][i]:.2f}% error",
            11,
            True,
            True,
            green,
        )
    text(
        fig,
        0.026,
        0.044,
        "Rank-four, 24-step CG solve. Each target and estimate share the same scale. Weak modes can have very large relative error.",
        10.5,
    )
    save(fig, "rank4")


if __name__ == "__main__":
    coeffs()
    frames()
    if (R / "carry4_score.json").exists():
        fourth()
