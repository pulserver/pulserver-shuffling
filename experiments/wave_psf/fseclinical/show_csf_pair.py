"""Show changes in the tissue-weighted reconstruction after a CSF-only perturbation."""

import json
from pathlib import Path

import numpy as np
from show_cube import item, label, load

from show_rx import accent, muted, note, panel, plt


def show():
    d = load("full")
    stats = json.loads(Path("counter/paired.json").read_text())["metrics"]
    with np.load("counter/paired.npz") as a:
        ctrl = {**d, "axc": a["axc"]}
        f = d["axf"][:, 16:240, 16:240]
        far = a["far"][16:240, 16:240] & (f[1:].sum(0) > 0.5) & (f[0] == 0)
    fig = plt.figure(figsize=(13.4, 11.8))
    note(
        fig,
        0.024,
        0.963,
        "Wave MPRAGE    /    How far does CSF error spread?",
        18,
        True,
    )
    note(
        fig,
        0.024,
        0.928,
        "256³   •   Tissue-weighted rank two   •   Same GRE maps and sampling   •   Only the simulated CSF time course changes",
        11,
        color=muted,
    )
    xs = [0.202, 0.378, 0.554, 0.73, 0.906]
    for x, title, sub in zip(
        xs,
        [
            "Reference",
            "Reconstruction",
            "CSF control",
            "Pair difference",
            "Distant tissue",
        ],
        [
            "Original signal",
            "Original signal",
            "Projected CSF",
            "Magnitude change",
            "No CSF in voxel",
        ],
    ):
        note(fig, x, 0.876, title, 11, True, True)
        note(fig, x, 0.85, sub, 9, False, True, muted)
    for y, j in zip([0.736, 0.547, 0.358, 0.169], [31, 48, 56, 128]):
        v, r, c = item(d, j, truth=True), item(d, j), item(ctrl, j)
        lo, hi = np.percentile(v[(f[1:].sum(0) > 0.5) & (f[0] < 0.10)], [1, 99])
        note(fig, 0.015, y + 0.015, label(j), 11, True)
        t = stats["zero_csf"]["frames"][str(j)][0]
        note(fig, 0.015, y - 0.006, f"{t:.2f}%", 11, True, color=accent)
        note(fig, 0.015, y - 0.025, "Paired change", 8.6, color=muted)
        for x, m in zip(xs, [v, r, c]):
            panel(fig, x, y, 0.16, m, hi * 1.15, vmin=lo * 0.55)
        for x, m in zip(xs[3:], [abs(r - c), abs(r - c) * far]):
            panel(fig, x, y, 0.16, m, 0.1 * hi, cmap="magma")
    note(
        fig,
        0.023,
        0.046,
        "Percentages are paired changes relative to the reference norm in zero-CSF tissue more than 3 mm from fluid. Values use the entire volume.",
        10,
        color=muted,
    )
    note(
        fig,
        0.023,
        0.022,
        "The last two columns saturate at 10% of the original tissue 99th percentile. The final column masks out all other voxels.",
        10,
        color=muted,
    )
    fig.savefig("BrainWeb-Wave-256-CSF.png", dpi=166)
    plt.close(fig)


if __name__ == "__main__":
    show()
