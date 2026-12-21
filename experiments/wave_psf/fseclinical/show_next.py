"""Replot stored BrainWeb coefficients, contrasts and errors without running the solver."""

import json
from pathlib import Path

import numpy as np

from early_metrics import LABEL
from show_rx import accent, muted, note, panel, plane, plt


def read(path):
    return json.loads(Path(path).read_text())


def arm(name):
    key = Path(name) / ("r3" if name == "fullthree" else "r2")
    scores = read(key / "early12.json")
    with np.load(key / (LABEL + "_step12_planes.npz")) as x:
        return {**dict(x), **scores}


def grid(n):
    key = Path(f"grid{n}")
    s = read(key / "grid_cpu.json")
    z = np.load(key / "grid_cpu.npz")
    return {
        "axc": z["c"],
        "axf": z["fields"],
        "U": z["U"],
        "S": z["S"],
        "coefficients": s["coeff_pct"],
        "frames": {j: {"nrmse": v["whole_pct"]} for j, v in s["frames"].items()},
    }


def value(d, j, truth=False, ori="ax"):
    v = plane("c" + str(-j) if j < 0 else "e" + str(j + 1), d, ori, truth)
    return v if ori == "ax" else v[16:240]


def metric(d, j):
    return d["coefficients"][-1 - j] if j < 0 else d["frames"][str(j)]["nrmse"]


def label(j):
    return ["c₁", "c₂"][-j - 1] if j < 0 else f"{24.8 + 8.4 * j:g} ms"


def finish(fig, key):
    fig.savefig("BrainWeb-Wave-" + key + ".png", dpi=165)
    plt.close(fig)


def figure(key, heads, arms, title, desc, footer, compare=False):
    rows = [2, 31, 48, 56, 128] if compare else [-1, -2, 2, 31, 48, 128]
    if key == "Calibration":
        rows = [-1, -2, 2, 31, 48, 56, 128]
    width = 13.2
    height = 2.2 + 2.55 * len(rows)
    fig = plt.figure(figsize=(width, height))

    def y(a):
        return 1 - a / height

    note(fig, 0.028, y(0.36), title, 18, True)
    note(fig, 0.028, y(0.72), desc, 11, color=muted)
    xs = np.linspace(0.196, 0.9, 5)
    for x, h in zip(xs, heads):
        note(fig, x, y(1.19), h, 11.5, True, True)
    for i, j in enumerate(rows):
        ref = value(arms[0], j, True)
        pretty = arms[0]["axf"][:, 16:240, 16:240]
        pick = (pretty[1:].sum(0) > 0.5) & (pretty[0] < 0.10)
        lo, hi = np.percentile(ref[pick], [1, 99])
        if j < 0:
            lo, hi = 0, np.percentile(ref, 99.9)
        r = 2.45 + i * 2.55
        note(fig, 0.015, y(r), label(j), 11.5, True)
        images = [value(a, j) for a in arms]
        for k, (x, v) in enumerate(zip(xs, [ref] + images)):
            panel(fig, x, y(r), 0.163, v, hi * 1.14, vmin=0.50 * lo)
            if k:
                note(
                    fig,
                    x,
                    y(r + 1.23),
                    f"{metric(arms[k - 1], j):.2f}%",
                    11,
                    True,
                    True,
                    accent,
                )
        if not compare:
            for x, v in zip(xs[3:], images):
                panel(fig, x, y(r), 0.163, abs(v - ref), 0.16 * hi, cmap="magma")
    note(fig, 0.025, y(height - 0.49), footer, 10, color=muted)
    note(
        fig,
        0.025,
        y(height - 0.23),
        "All percentages use whole-volume magnitude NRMSE. Each row uses one reference window."
        + ("" if compare else " Error maps saturate at 16% of the reference scale."),
        10,
        color=muted,
    )
    finish(fig, key)


def orthogonal():
    d = arm("fullmid")
    fig = plt.figure(figsize=(11.9, 14.4))
    note(fig, 0.03, 0.972, "Wave MPRAGE    /    Rank two on BrainWeb", 18, True)
    note(
        fig,
        0.03,
        0.945,
        "Long-T₁ weight 0.30   •   1 mm isotropic   •   16 virtual coils   •   NLINV and 12 shifted LLR-ADMM updates",
        11,
        color=muted,
    )
    xs = [0.223, 0.437, 0.651, 0.865]
    for x, h in zip(xs, ["Axial reference", "Axial", "Coronal", "Sagittal"]):
        note(fig, x, 0.904, h, 12, True, True)
    for j, y in zip([-1, -2, 31, 48, 128], np.linspace(0.81, 0.133, 5)):
        note(fig, 0.015, y + 0.012, label(j), 11, True)
        note(fig, 0.015, y - 0.013, f"{metric(d, j):.2f}%", 10, True, color=accent)
        a = value(d, j, True)
        hi = np.percentile(a, 99.7)
        for x, v in zip(
            xs, [a] + [value(d, j, False, ori) for ori in ["ax", "cor", "sag"]]
        ):
            panel(fig, x, y, 0.197, v, hi * 1.08)
    note(
        fig,
        0.03,
        0.027,
        "The coefficient references are projections of the physical time series. Errors are whole-volume magnitude NRMSE.",
        10,
        color=muted,
    )
    finish(fig, "Orthogonal")


def residuals():
    """Signed errors in common magnitude units at the same two early TIs."""
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize

    arms = [arm(d) for d in ("fullmid", "psf_refine", "psf_truth")]
    fig = plt.figure(figsize=(12.4, 12.9))
    note(fig, 0.026, 0.974, "Wave MPRAGE    /    Where the error remains", 18, True)
    note(
        fig,
        0.026,
        0.944,
        "BrainWeb   •   Signed magnitude difference relative to a fixed reference scale for each row",
        11,
        color=muted,
    )
    heads = [
        "Reference",
        "No perturbation",
        "Stress, two fits",
        "Stress, exact trajectory",
    ]
    xs = [0.226, 0.437, 0.648, 0.859]
    for x, h in zip(xs, heads):
        note(fig, x, 0.902, h, 11.5, True, True)
    for y, j in zip([0.799, 0.589, 0.379, 0.169], [-2, 2, 31, 48]):
        r = value(arms[0], j, True)
        a = np.percentile(r, 99.9)
        note(fig, 0.017, y, label(j), 11.5, True)
        panel(fig, xs[0], y, 0.184, r, a * 1.03)
        for x, d in zip(xs[1:], arms):
            panel(
                fig,
                x,
                y,
                0.184,
                (value(d, j) - r) / a * 100,
                20,
                cmap="RdBu_r",
                vmin=-20,
            )
            note(fig, x, y - 0.101, f"{metric(d, j):.2f}%", 11, True, True, accent)
    bar = fig.colorbar(
        ScalarMappable(norm=Normalize(-20, 20), cmap="RdBu_r"),
        cax=fig.add_axes([0.375, 0.045, 0.25, 0.009]),
        orientation="horizontal",
        ticks=[-20, -10, 0, 10, 20],
    )
    bar.ax.tick_params(labelsize=8, length=2)
    bar.outline.set_visible(False)
    note(
        fig,
        0.026,
        0.013,
        "Blue is low and red is high. Colors clip at ±20% of the reference slice’s 99.9th percentile. Labels give volume NRMSE.",
        10,
        color=muted,
    )
    finish(fig, "Residuals")


def main():
    figure(
        "Basis",
        ["Reference", "Weight 1.00", "Weight 0.30", "Weight 0.20", "Rank three"],
        [arm(n) for n in ("fullbase", "fullmid", "full", "fullthree")],
        "Wave MPRAGE    /    Long-T₁ weighting at rank two",
        "BrainWeb   •   256³   •   80 s imaging + 1.976 s GRE   •   Identical measurements and fitted maps",
        "Weights scale the long-T₁ columns before the SVD. Rank three uses the unweighted dictionary.",
        True,
    )
    orthogonal()
    if Path("psf_refine/r2/early12.json").exists():
        figure(
            "Calibration",
            ["Reference", "Uncorrected", "One fit", "Two fits", "No perturbation"],
            [arm(n) for n in ("psf_nom", "psf_shape", "psf_refine", "fullmid")],
            "Wave MPRAGE    /    Blind gradient calibration",
            "BrainWeb   •   1 mm   •   Same stressed data in columns 2–4   •   Gain and delay estimated from c₁",
            "The imposed gain changes were −4% in z and +4% in y. Delays were 14 and 8 µs. Each image solve used 12 ADMM updates.",
            True,
        )
    if Path("psf_truth/r2/early12.json").exists():
        residuals()
    if Path("grid360/grid_cpu.json").exists():
        figure(
            "Grid",
            ["Reference", "256 × 256", "360 × 360", "256 error", "360 error"],
            [grid(256), grid(360)],
            "Wave MPRAGE    /    Phase-encoding grid",
            "BrainWeb   •   Same voxel-integrated data   •   1.00 and 0.71 mm phase sampling   •   1 mm output",
            "Both solutions are evaluated in the same 256 × 256 phase bandwidth. The 360 grid changes the number of unknowns and patch dimensions in mm.",
        )


if __name__ == "__main__":
    main()
