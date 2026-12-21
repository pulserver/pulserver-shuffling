"""Replot stored reference and reconstructed planes. No GPU or raw data required."""

import json
from pathlib import Path

import numpy as np

from show_rx import accent, ink, muted, note, panel, plane, plt

frames = [2, 31, 48, 56, 64, 128]
arms = ["base", "weighted", "three", "fullbase", "fullti", "full", "fullthree"]
titles = ["Rank 2", "TI weighting", "Tissue weighting", "Rank 3"]
ranks = [2, 2, 3, 2, 2, 2, 3]
step12 = "shift_2_32_16_0_fit_admm_step12"


def load(name, step=12):
    root = Path(name) / f"r{ranks[arms.index(name)]}"
    tag = step12 if step == 12 else step12.split("_step")[0]
    with np.load(root / (tag + "_planes.npz")) as x:
        d = dict(x)
    for k in ("score", "regions"):
        d[k] = json.loads((root / (tag + "_" + k + ".json")).read_text())
    d.update(json.loads((root / f"early{step}.json").read_text()))
    return d


def item(d, j, ori="ax", truth=False):
    key = "e" + str(j + 1) if j >= 0 else "c" + str(-j)
    a = plane(key, d, ori, truth)
    if a.shape[0] == 256:
        a = a[16:240]
    return a


def label(j):
    return ["c₁", "c₂", "c₃"][-j - 1] if j < 0 else f"{24.8 + 8.4 * j:.1f} ms"


def error(d, j):
    return d["score"]["coefficients"][-j - 1] if j < 0 else d["frames"][str(j)]["nrmse"]


def comp(data):
    fig = plt.figure(figsize=(13.2, 17.4))
    note(fig, 0.03, 0.976, "Wave MPRAGE    /    256³ at 1 mm", 19, True)
    note(
        fig,
        0.03,
        0.949,
        "BrainWeb   •   80.0 s imaging + 1.976 s GRE   •   16 virtual coils   •   12 ADMM updates with shifted BART LLR",
        12,
        color=muted,
    )
    heads = ["Reference"] + titles
    cols = np.linspace(0.196, 0.9, 5)
    for x, head, line in zip(
        cols,
        heads,
        ["Simulation", "Standard SVD", "Rank 2", "Rank 2", "Standard SVD"],
    ):
        note(fig, x, 0.911, head, 12, True, True)
        note(fig, x, 0.893, line, 10, False, True, muted)
    for cy, j in zip(np.linspace(0.81, 0.133, 6), frames):
        ref = item(data[0], j, truth=True)
        tissue = data[0]["axf"][:, 16:240, 16:240]
        lo, hi = np.percentile(
            ref[(tissue[1:].sum(0) > 0.5) & (tissue[0] < 0.10)], [1, 99]
        )
        note(fig, 0.017, cy + 0.008, label(j), 11, True)
        note(
            fig,
            0.017,
            cy - 0.008,
            "Prior view" if j == 31 else "Near null" if j == 48 else "Fig. 8",
            9.5,
            color=muted,
        )
        for col, (x, a) in enumerate(zip(cols, [ref] + [item(d, j) for d in data])):
            panel(fig, x, cy, 0.153, a, hi * 1.15, vmin=lo * 0.55)
            if col:
                note(
                    fig,
                    x,
                    cy - 0.065,
                    f"{error(data[col - 1], j):.2f}%",
                    11,
                    True,
                    True,
                    accent,
                )
    note(
        fig,
        0.026,
        0.038,
        "All four reconstructions use the same measurements, maps and image windows. Percentages give whole-volume magnitude NRMSE.",
        10,
        color=muted,
    )
    note(
        fig,
        0.026,
        0.021,
        "TI weighting gives more weight to low-signal frames. Tissue weighting reduces the contribution of long-T₁ dictionary entries.",
        10,
        color=muted,
    )
    fig.savefig("BrainWeb-Wave-256-comparison.png", dpi=166)
    plt.close(fig)


def cube(d, name="tissue"):
    variant = "Rank 3" if name == "rank3" else "Rank 2 with reduced long-T₁ weight"
    fig = plt.figure(figsize=(11.6, 18.3))
    note(fig, 0.03, 0.976, "Wave MPRAGE    /    256³ at 1 mm", 20, True)
    note(
        fig,
        0.03,
        0.95,
        "BrainWeb   •   80.0 s imaging + 1.976 s GRE   •   29 trains   •   " + variant,
        11.5,
        color=muted,
    )
    cols = [0.222, 0.438, 0.654, 0.87]
    for x, s in zip(
        cols, ["Reference", "Reconstruction", "Absolute error", "Signed error"]
    ):
        note(fig, x, 0.917, s, 12, True, True)
    for cy, j in zip(np.linspace(0.833, 0.149, 6), frames):
        a, b = item(d, j, truth=True), item(d, j)
        f = d["axf"][:, 16:240, 16:240]
        tissue = (f[1:].sum(0) > 0.5) & (f[0] < 0.1)
        lo, hi = np.percentile(a[tissue], [1, 99])
        note(fig, 0.02, cy + 0.016, label(j), 11, True)
        note(fig, 0.02, cy - 0.001, f"{error(d, j):.2f}%", 11, True, color=accent)
        note(fig, 0.02, cy - 0.017, "NRMSE", 9, color=muted)
        for x, m in zip(cols, [a, b]):
            panel(fig, x, cy, 0.196, m, 1.15 * hi, vmin=0.55 * lo)
        lim = 0.2 * hi
        panel(fig, cols[2], cy, 0.196, abs(b - a), lim, cmap="magma")
        panel(fig, cols[3], cy, 0.196, b - a, lim, cmap="RdBu_r", vmin=-lim)
    note(
        fig,
        0.027,
        0.059,
        "Same tissue window within each row. Absolute errors saturate at 20% of the reference tissue 99th percentile.",
        10.3,
        color=muted,
    )
    note(
        fig,
        0.027,
        0.041,
        "Signed magnitude errors use the same limit. Red indicates overestimation and blue indicates underestimation.",
        10.3,
        color=muted,
    )
    note(
        fig,
        0.027,
        0.023,
        "TI is measured to excitation. Percentages describe the whole volume. Axial slice 113 includes the deep gray nuclei.",
        10.3,
        color=muted,
    )
    fig.savefig(f"BrainWeb-Wave-256-{name}-errors.png", dpi=174)
    plt.close(fig)


def anatomy(d, name="tissue"):
    variant = "Rank 3" if name == "rank3" else "Rank 2 with reduced long-T₁ weight"
    rows = ([-1, -2, -3] if name == "rank3" else [-1, -2]) + frames
    fig = plt.figure(figsize=(10.5, 23.1 * len(rows) / 8))
    note(fig, 0.025, 0.979, "Wave MPRAGE    /    Coefficients and contrasts", 17, True)
    note(
        fig,
        0.025,
        0.96,
        "BrainWeb   •   256³ at 1 mm   •   Shifted BART LLR with ADMM   •   " + variant,
        10.8,
        color=muted,
    )
    cols = [0.286, 0.565, 0.843]
    for x, txt in zip(cols, ["Axial  ·  113", "Coronal  ·  125", "Sagittal  ·  129"]):
        note(fig, x, 0.936, txt, 11.5, True, True)
    ori = ["ax", "cor", "sag"]
    for cy, j in zip(np.linspace(0.862, 0.085, len(rows)), rows):
        note(fig, 0.024, cy + 0.008, label(j), 11.5, True)
        note(fig, 0.024, cy - 0.008, f"{error(d, j):.2f}%", 11, True, color=accent)
        high = np.percentile([item(d, j, k, True) for k in ori], 99.93) * 1.12
        for x, k in zip(cols, ori):
            panel(fig, x, cy, 0.238, item(d, j, k), high)
    note(
        fig,
        0.025,
        0.015,
        "One magnitude scale per row. Coefficient references are complex projections of the shot-mean signal.",
        10,
        color=muted,
    )
    fig.savefig(f"BrainWeb-Wave-256-{name}-planes.png", dpi=163)
    plt.close(fig)


def modes(data):
    fig = plt.figure(figsize=(12.7, 14.4))
    note(
        fig,
        0.024,
        0.973,
        "Wave MPRAGE    /    Which coefficients are recovered?",
        18,
        True,
    )
    note(
        fig,
        0.024,
        0.945,
        "Magnitude, axial plane   •   One reference scale per pair   •   Coefficient definitions depend on the basis",
        11,
        color=muted,
    )
    cols = np.linspace(0.207, 0.928, 6)
    for c, x in enumerate(cols):
        note(
            fig,
            x,
            0.905,
            ("c₁", "c₂", "c₃")[c // 2]
            + ("   reference" if c % 2 == 0 else "   estimate"),
            9.6,
            True,
            True,
        )
    for cy, d, head in zip([0.818, 0.644, 0.47, 0.296], data, titles):
        note(fig, 0.017, cy + 0.007, head, 10, True)
        note(
            fig,
            0.017,
            cy - 0.009,
            "256³" if head in ("Rank 2", "Rank 3") else "Rank 2  ·  256³",
            9,
            color=muted,
        )
        for j in range(len(d["coefficients"])):
            v = item(d, -1 - j, truth=True)
            hi = np.percentile(v, 99.93) * 1.1
            for x, a in zip(cols[2 * j :], [v, item(d, -1 - j)]):
                panel(fig, x, cy, 0.136, a, hi)
            note(
                fig,
                cols[2 * j + 1],
                cy - 0.072,
                f"{error(d, -1 - j):.2f}%",
                10,
                True,
                True,
                accent,
            )
    ax = fig.add_axes([0.12, 0.05, 0.845, 0.137])
    for n, (color, d) in enumerate(zip([muted, "#cc6519", "#6256a2", accent], data)):
        a = [d["frames"][str(j)]["contrast_recovery_pct"] for j in frames]
        ax.plot(np.arange(6), a, color=color, label=titles[n], marker="o", ms=4, lw=2)
    ax.axhline(100, ls="--", color=ink, lw=1)
    ax.set_xticks(np.arange(6), [label(j) for j in frames])
    ax.set_ylabel("GM–WM difference\nrecovered (%)")
    ax.grid(axis="y", alpha=0.16)
    ax.spines[["right", "top"]].set_visible(False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=4, frameon=False)
    fig.savefig("BrainWeb-Wave-256-coefficients.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    data = [load(name) for name in arms[3:]]
    comp(data)
    for d, name in zip(data[-2:], ["tissue", "rank3"]):
        cube(d, name)
        anatomy(d, name)
    modes(data)
