"""Orthogonal coefficient and contrast views with shared intensity windows."""

import json
from pathlib import Path

import numpy as np

from show_rx import accent, muted, note, panel, plane, plt

out = Path("r2")
mp = Path("results/mprage.json").exists()
sequence = "MPRAGE" if mp else "FSE"


def read(name):
    with np.load(out / f"{name}_planes.npz") as f:
        d = dict(f)
    return d, json.loads((out / f"{name}_score.json").read_text())


def scalar(key, stats):
    return stats["coefficients" if key[0] == "c" else "frame_pct"][int(key[1:]) - 1]


def labels(d):
    ks = ["c1", "c2"]
    if mp:
        ks += ["e32", "e64", "e129", "e256"]
    else:
        ks += ["e1", "e24", "e64", "e128"]
    return ks, ["c₁", "c₂"] + [f"{d['te'][int(k[1:]) - 1]:.0f} ms" for k in ks[2:]]


def orthogonal(name):
    d, s = read(name)
    ks, titles = labels(d)
    scale = 2.76
    height = scale * len(ks) + 2.0
    fig = plt.figure(figsize=(10.5, height))

    def y(z):
        return 1 - z / height

    tag = {
        "shift_8": "Shifted LLR   •   λ = 8 × 10⁻⁵",
        "shift_2": "Shifted LLR   •   λ = 2 × 10⁻⁵",
        "fixed_8": "Fixed LLR   •   λ = 8 × 10⁻⁵",
    }[name]
    note(fig, 0.025, y(0.33), f"Wave {sequence}   /   Rank two", 19, True)
    note(
        fig,
        0.025,
        y(0.72),
        f"BrainWeb    •    1 mm isotropic    •    32 → 8 channels    •    GRE NLINV    •    {tag}",
        10.6,
        color=muted,
    )
    coords = [0.288, 0.564, 0.84]
    for x, label in zip(
        coords, ["Axial   ·   73", "Coronal   ·   125", "Sagittal   ·   129"]
    ):
        note(fig, x, y(1.13), label, 12, True, True)
    for i, (k, title) in enumerate(zip(ks, titles)):
        cy = 2.58 + i * scale
        note(fig, 0.022, y(cy - 0.23), title, 14, True)
        note(fig, 0.022, y(cy + 0.11), f"{scalar(k, s):.2f}%", 12, True, color=accent)
        note(fig, 0.022, y(cy + 0.38), "3D error", 9, color=muted)
        grid = ["ax", "cor", "sag"]
        ref = np.concatenate([plane(k, d, o, True).ravel() for o in grid])
        win = np.percentile(ref, 99.93) * 1.12
        for x, o in zip(coords, grid):
            panel(fig, x, y(cy), 0.245, plane(k, d, o), win)
    note(
        fig,
        0.025,
        y(height - 0.45),
        "Magnitude NRMSE over the full volume. The reference sets the window for each row.",
        10,
        color=muted,
    )
    note(
        fig,
        0.025,
        y(height - 0.2),
        (
            "Times run from the inversion centre to the central ADC sample."
            if mp
            else "Echo times include six unacquired startup echoes."
        )
        + "   Slice numbers are one-based.",
        10,
        color=muted,
    )
    fig.savefig(out / f"BrainWeb-{sequence}-{name}.png", dpi=154)
    plt.close(fig)


def compare():
    rows = [
        ("projection", "Reference", "Simulation"),
        ("rank3", "Rank 3", "Fixed  ·  8"),
        ("fixed_8", "Rank 2", "Fixed  ·  8"),
        ("shift_8", "Rank 2", "Shifted  ·  8"),
        ("shift_2", "Rank 2", "Shifted  ·  2"),
    ]
    data = [read(name) for name, _, _ in rows]
    d = data[0][0]
    ks, titles = labels(d)
    fig = plt.figure(figsize=(14, 13.8))
    note(fig, 0.021, 0.971, f"Wave {sequence}   /   Rank and block placement", 19, True)
    note(
        fig,
        0.021,
        0.943,
        "BrainWeb   •   Axial slice 73   •   1 mm isotropic   •   GRE NLINV   •   32 → 8 channels   •   ADMM with 39 normal evaluations",
        11,
        color=muted,
    )
    for j, (k, title) in enumerate(zip(ks, titles)):
        x = 0.199 + 0.143 * j
        note(fig, x, 0.908, title, 13, True, True)
        ims = [plane(k, v, "ax", i == 0) for i, (v, s) in enumerate(data)]
        fields = d["axf"][:, 16:240, 16:240]
        tissue = (fields[1] + fields[2] > 0.5) & (fields[0] < 0.1)
        low, high = np.percentile(ims[0][tissue], [1, 99])
        vmin, win = 0.55 * low, 1.15 * high
        for i, (im, (_, a, b), (_, s)) in enumerate(zip(ims, rows, data)):
            cy = 0.827 - 0.17 * i
            panel(fig, x, cy, 0.133, im, win, vmin=vmin)
            if j == 0:
                note(fig, 0.019, cy + 0.013, a, 12, True)
                note(fig, 0.019, cy - 0.012, b, 10, color=muted)
            if i:
                note(fig, x, cy - 0.077, f"{scalar(k, s):.2f}%", 11, True, True, accent)
    note(
        fig,
        0.022,
        0.038,
        "Weights are in units of 10⁻⁵. Each column uses the same reference tissue window. Bright CSF may saturate.",
        10.7,
        color=muted,
    )
    note(
        fig,
        0.022,
        0.016,
        "Percentages are whole-volume magnitude NRMSE. The rank-three row is the archived fixed-grid run. Rank two uses BARTorch’s native LLR.",
        10.7,
        color=muted,
    )
    fig.savefig(out / f"BrainWeb-{sequence}-rank-two.png", dpi=154)
    plt.close(fig)


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        orthogonal(sys.argv[1])
    else:
        compare()
        for name in ["shift_8", "shift_2"]:
            orthogonal(name)
