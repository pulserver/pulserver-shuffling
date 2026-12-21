"""Echo-dependent leakage and total error on a fixed signal scale."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def curves():
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.7))
    navy = "#142f4b"
    fig.subplots_adjust(left=0.074, right=0.97, top=0.72, bottom=0.228, wspace=0.22)
    fig.text(
        0.028,
        0.92,
        "How much signal spreads into distant gray and white matter?",
        fontsize=18,
        fontweight="bold",
        color=navy,
    )
    fig.text(
        0.028,
        0.852,
        "BrainWeb    /    167,558 voxels at least 5 mm from CSF    •    Rank 3    •    40 normal-operator evaluations per solve",
        color="#385570",
        fontsize=11.5,
    )
    for m, label, color in [
        ("warm", "24 CG then 16 LLR-FISTA", "#076e74"),
        ("cold", "40 LLR-FISTA from zero", "#c94e23"),
    ]:
        v = np.genfromtxt("echoes_" + m + ".csv", names=True, delimiter=",")
        for ax, s in zip(
            axes,
            [
                v["change_first_echo_pct"],
                v["mag_error_carry_pct"] * v["reference_pct"] / 100,
            ],
        ):
            ax.plot(v["ms"], s, label=label, color=color, lw=2.2)
    for ax, title in zip(
        axes,
        [
            "A   Change from altering CSF alone",
            "B   Total error with retained CSF history",
        ],
    ):
        ax.set_title(
            title, loc="left", fontsize=13, color=navy, fontweight="bold", pad=12
        )
        ax.set_xlabel("Physical echo time (ms)", color=navy)
        ax.set_ylabel("% of first-echo signal norm", color=navy)
        ax.spines[["right", "top"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#97aebb")
        ax.tick_params(colors=navy)
        ax.set_ylim(bottom=0)
        ax.set_xlim(0, 1150)
        ax.grid(axis="y", color="#e4eaec")
        ax.legend(frameon=False, loc="upper right", fontsize=10)
    fig.text(
        0.028,
        0.073,
        "Both panels use the same reference signal from the first echo. This prevents nearly vanished late tissue signal from inflating relative changes.",
        color=navy,
        fontsize=10.6,
    )
    fig.text(
        0.028,
        0.032,
        "Panel A compares the two magnitude reconstructions. Panel B compares the retained-history reconstruction with the independent tissue reference.",
        color=navy,
        fontsize=10.6,
    )
    fig.savefig("BrainWeb-CSF-echoes.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    curves()
