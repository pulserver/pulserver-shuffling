"""Plot the two clinical reconstructions and the magnitude change in pure GM and WM."""

import csv

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize


def draw(method="warm"):
    a = np.load("sections_" + method + ".npz")
    index = 2
    x, y = [a[k][:, index] for k in ("carry", "reset")]
    c, g, w = a["fields"][:, index]
    tissue = ((g > 0.95 * 0.86) | (w > 0.95 * 0.77)) & (c == 0)
    cols = [
        ("c1", "c₁"),
        ("c2", "c₂"),
        ("c3", "c₃"),
        ("e1", "30 ms"),
        ("e24", "130 ms"),
        ("e64", "302 ms"),
    ]
    u = np.concatenate((np.eye(3), a["U"][[0, 23, 63]]))
    with open("paired_" + method + ".csv") as fp:
        vals = {
            r["out"]: float(r["magnitude_pct"])
            for r in csv.DictReader(fp)
            if r["distance"] == "far" and r["tissue"] == "combined"
        }
    navy = "#172e44"
    gray = "#3f5c70"
    fig = plt.figure(figsize=(15.4, 9), facecolor="white")

    def put(x, y, text, s=11, b=False, color=navy, align="left"):
        fig.text(
            x,
            y,
            text,
            fontsize=s,
            color=color,
            fontweight="bold" if b else "normal",
            ha=align,
            va="center",
        )

    put(
        0.025,
        0.954,
        "How much does CSF history change the rest of the brain?",
        22,
        True,
    )
    solver = {
        "warm": "24 CG + 16 LLR-FISTA",
        "cold": "40 LLR-FISTA, zero start",
        "cg": "24 CG",
    }[method]
    put(
        0.025,
        0.899,
        "BrainWeb    /    1 mm isotropic    •    Wave FSE    •    Rank 3    •    "
        + solver
        + "    •    Only CSF changes between acquisitions",
        12,
        color=gray,
    )
    coords = [0.128, 0.261, 0.394, 0.548, 0.681, 0.814]
    for j, (key, label) in enumerate(cols):
        left = coords[j]
        put(left + 0.0615, 0.837, label, 13, True, align="center")
        ref, alt = [abs(np.einsum("r,ryx->yx", u[j], v)) for v in (x, y)]
        scale = np.percentile(ref, 99.9) * 1.06
        if j == 0:
            first_window = scale
        delta = np.where(
            tissue, abs(alt - ref) / (first_window if j < 3 else scale) * 100, 0
        )
        for i, v in enumerate([ref, alt, delta]):
            y0 = 0.607 - 0.226 * i
            ax = fig.add_axes((left, y0, 0.123, 0.123 * 15.4 / 9))
            ax.imshow(
                v[22:234, 22:234],
                cmap="gray" if i < 2 else "inferno",
                interpolation="nearest",
                vmin=0,
                vmax=scale if i < 2 else 1.0,
            )
            ax.axis("off")
            if not j:
                for k, txt in enumerate(
                    [
                        ["CSF history", "retained"],
                        ["CSF history", "reset"],
                        ["Change in", "GM and WM"],
                    ][i]
                ):
                    put(0.022, y0 + 0.123 - 0.035 * k, txt, 11.3, k == 0)
        put(left + 0.0615, 0.12, f"{vals[key]:.3f}%", 12, True, "#006958", "center")
    put(0.022, 0.12, "≥5 mm", 11, True)
    put(
        0.022,
        0.073,
        "Absolute change in pure GM and WM. Colors show a percentage of the c₁ window for coefficients and the corresponding window for echoes.",
        10.4,
        color=gray,
    )
    put(
        0.022,
        0.038,
        "Numbers give the 3D magnitude change relative to the reference signal at least 5 mm from CSF. The images show axial slice 109. Windows match within columns.",
        10.4,
        color=gray,
    )
    bar = fig.colorbar(
        ScalarMappable(norm=Normalize(0, 1), cmap="inferno"),
        cax=fig.add_axes((0.949, 0.168, 0.009, 0.184)),
        ticks=[0, 0.5, 1.0],
    )
    bar.outline.set_visible(False)
    bar.ax.tick_params(labelsize=9, length=0)
    fig.savefig("BrainWeb-CSF-" + method + ".png", dpi=166)
    plt.close(fig)


if __name__ == "__main__":
    draw("warm")
    draw("cold")
