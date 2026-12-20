"""Numerical controls behind the clinical FSE image experiments."""

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = Path("results")


def run():
    states = json.loads((R / "states.json").read_text())
    gen = json.loads((R / "generalization.json").read_text())
    a = np.load(R / "aligned.npz")
    t = np.load(R / "train2.npz")["te"][6:] * 1000.0
    fig, ax = plt.subplots(2, 2, figsize=(12, 8.4))
    fig.subplots_adjust(
        left=0.085, right=0.97, bottom=0.105, top=0.835, wspace=0.265, hspace=0.48
    )
    colors = ["#14696b", "#ca6236", "#5b55a2"]
    fig.text(
        0.028,
        0.945,
        "Wave FSE   /   Inter-train coherence and basis accuracy",
        size=20,
        weight="bold",
        color="#142c43",
    )
    fig.text(
        0.028,
        0.896,
        "Clinical timing   •   256 readouts per train   •   36 imaging shots   •   nominal B₁ in panels A–C",
        size=12,
        color="#435b6d",
    )
    for axis, caption in zip(
        ax.ravel(),
        [
            "A    Mean CSF signal",
            "B    CSF error when states are reset",
            "C    EPG convergence against isochromats",
            "D    Worst projection error on held-out tissues",
        ],
    ):
        axis.set_title(
            caption, loc="left", size=12, weight="bold", color="#142c43", pad=10
        )
        axis.grid(axis="y", color="#dde6e7", lw=0.8)
        axis.spines[["top", "right"]].set_visible(False)
        axis.spines[["bottom", "left"]].set_color("#97aab4")
        axis.tick_params(labelsize=9, colors="#405666")
    for k, name, color in zip(
        ["carry", "spoil_all", "spoil_transverse"],
        ["Carry both", "Reset both", "Reset transverse"],
        colors,
    ):
        a0 = a[k][:, :, 0]
        ax[0, 0].plot(t, abs(a0.mean(0)), label=name, lw=1.5, color=color)
        if k != "carry":
            base = a["carry"][:, :, 0]
            vals = np.linalg.norm(a0 - base, axis=1) / np.linalg.norm(base, axis=1)
            ax[0, 1].plot(
                np.arange(1, 37),
                100 * vals,
                label=name,
                color=color,
                marker="o",
                ms=2.3,
            )
    ax[0, 0].set(xlabel="Physical echo time (ms)", ylabel="Magnitude per unit density")
    ax[0, 1].set(xlabel="Imaging train", ylabel="Complex NRMSE (%)", ylim=(0, 4))
    for j, name in enumerate(["CSF", "Gray matter", "White matter"]):
        ax[1, 0].semilogy(
            [s["count"] for s in states],
            [100 * s["complex"][j] for s in states],
            "-o",
            color=colors[j],
            label=name,
            ms=4,
        )
    ax[1, 0].set(xlabel="Retained EPG states", ylabel="Complex NRMSE (%)")
    for k, name, c in zip(
        ["baseline", "b1_grid"], ["Nominal B₁ bank", "B₁-augmented bank"], colors
    ):
        y = [
            100
            * max(
                v["relative"]
                for v in gen
                if v["rank"] == r
                and v["model"] == k
                and 0.85 <= v["b1"] <= 1.15
                and v["group"] != "outside"
            )
            for r in range(2, 7)
        ]
        ax[1, 1].semilogy(range(2, 7), y, "-o", label=name, color=c)
    ax[1, 1].set(xticks=range(2, 7), xlabel="Subspace rank", ylabel="Complex NRMSE (%)")
    for axis in ax.ravel():
        axis.legend(frameon=True, fontsize=9, framealpha=0.95, edgecolor="white")
    fig.text(
        0.028,
        0.023,
        "D covers eight tissue pairs at five transmit scalings from 0.85 to 1.15. All panels describe model behavior. Physical spoiling remains unverified.",
        size=10,
        color="#435b6d",
    )
    fig.savefig("BrainWeb-FSE-physics.png", dpi=165)


if __name__ == "__main__":
    run()
