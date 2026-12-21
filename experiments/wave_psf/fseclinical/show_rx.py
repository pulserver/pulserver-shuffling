"""Orthogonal 1 mm BrainWeb displays. Triple view with matched magnitude windows."""

import json

import matplotlib
import numpy as np
from receive import R

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ink = "#132f46"
muted = "#465f73"
accent = "#006b63"


def note(fig, x, y, s, size=11, bold=False, center=False, color=ink):
    fig.text(
        x,
        y,
        s,
        ha="center" if center else "left",
        va="center",
        color=color,
        fontsize=size,
        fontweight="bold" if bold else "normal",
    )


def read(t, steps=40):
    return np.load(R / f"{t}_planes.npz"), json.loads(
        (R / f"{t}_score{steps}.json").read_text()
    )


def plane(k, d, orientation, ref=False):
    a = d[orientation + "c"]
    v = d[orientation + "f"]
    U = d["U"]
    S = d["S"]
    if k[0] == "c":
        j = int(k[1:]) - 1
        b = (
            np.einsum("t,ts,syx->yx", U[:, j].conj(), S, v, optimize=True)
            if ref
            else a[j]
        )
    else:
        j = int(k[1:]) - 1
        b = np.einsum("j,jyx->yx", S[j] if ref else U[j], v if ref else a)
    if orientation == "ax":
        return abs(b[16:240, 16:240])
    if orientation == "cor":
        return abs(b[:, 16:240])
    return abs(b[:, 16:240])


def panel(fig, cx, cy, w, b, scale, cmap="gray", vmin=0):
    h = w * fig.get_figwidth() / fig.get_figheight() * b.shape[0] / b.shape[1]
    ax = fig.add_axes((cx - w / 2, cy - h / 2, w, h))
    ax.imshow(b, cmap=cmap, vmin=vmin, vmax=scale, interpolation="nearest")
    ax.axis("off")


def render(n=16, arm="fit", coef=True):
    label = f"{n}_8_0_" + arm
    d, s = read(label)
    name = "coefficients" if coef else "contrasts"
    rows = ["c1", "c2", "c3"] if coef else ["e1", "e24", "e64", "e128"]
    height = 2.15 + 3.16 * len(rows)
    fig = plt.figure(figsize=(11.65, height))

    def y(a):
        return 1 - a / height

    title = "Subspace coefficients" if coef else "Reconstructed contrasts"
    note(fig, 0.03, y(0.33), "Wave FSE   /   " + title, 19, True)
    method = "GRE • NLINV" if arm == "fit" else "Known sensitivities"
    note(
        fig,
        0.03,
        y(0.72),
        f"BrainWeb   /   1 mm isotropic    •    {n} receive channels → 8 virtual    •    {method}    •    Rank 3    •    40 LLR-FISTA steps",
        11,
        color=muted,
    )
    coords = [0.282, 0.562, 0.842]
    for j, k in enumerate(["Axial  ·  73", "Coronal  ·  125", "Sagittal  ·  129"]):
        note(fig, coords[j], y(1.13), k, 12, True, True)
    for i, k in enumerate(rows):
        cy = 2.82 + 3.16 * i
        lab = ["c₁", "c₂", "c₃"][i] if coef else f"{d['te'][int(k[1:]) - 1]:.1f} ms"
        note(fig, 0.025, y(cy - 0.3), lab, 18 if coef else 13, True)
        note(fig, 0.025, y(cy + 0.03), f"{s[k]:.2f}%", 13, True, color=accent)
        note(fig, 0.025, y(cy + 0.28), "3D error", 10, color=muted)
        grid = ["ax", "cor", "sag"]
        ref = np.concatenate([plane(k, d, o, True).ravel() for o in grid])
        scale = np.percentile(ref, 99.93) * (1.1 if k != "c3" else 5.0)
        for cx, o in zip(coords, grid):
            v = plane(k, d, o)
            panel(fig, cx, y(cy), 0.257, v, scale)
    note(
        fig,
        0.025,
        y(height - 0.54),
        "Each row shares one magnitude window across views and reconstructions. Percentages are whole-volume magnitude NRMSE.",
        10.4,
        color=muted,
    )
    note(
        fig,
        0.025,
        y(height - 0.26),
        "Slice numbers are one-based. The axial plane crosses the basal ganglia and thalami. Synthetic loop arrays with noiseless imaging data.",
        10.4,
        color=muted,
    )
    fig.savefig(R / f"BrainWeb-{n}ch-{arm}-{name}.png", dpi=166)
    plt.close(fig)


def compare(n=16):
    f, s = read(f"{n}_8_0_fit")
    t, r = read(f"{n}_8_0_true")
    delta = json.loads((R / f"{n}_8_0_delta.json").read_text())
    fig = plt.figure(figsize=(15, 10.7))
    note(
        fig,
        0.026,
        0.955,
        "Wave FSE   /   Does GRE calibration explain the remaining error?",
        19,
        True,
    )
    note(
        fig,
        0.026,
        0.912,
        f"BrainWeb    •    1 mm isotropic    •    {n} synthetic receive channels → 8 virtual   •    Matched sampling and data    •    40 LLR-FISTA steps",
        12,
        color=muted,
    )
    for j, (k, lab) in enumerate(
        zip(["c1", "c2", "c3", "e64", "e128"], ["c₁", "c₂", "c₃", "302 ms", "579 ms"])
    ):
        cx = 0.214 + 0.169 * j
        note(fig, cx, 0.862, lab, 13, True, True)
        ref = plane(k, f, "ax", True)
        a, b = plane(k, t, "ax"), plane(k, f, "ax")
        win = np.percentile(ref, 99.9) * (1.1 if k != "c3" else 5.0)
        for i, v in enumerate([ref, a, b, abs(a - b)]):
            cy = 0.747 - 0.201 * i
            panel(
                fig,
                cx,
                cy,
                0.125,
                v,
                win if i < 3 else win * 0.05,
                "gray" if i < 3 else "inferno",
            )
            if not j:
                for q, line in enumerate(
                    [
                        ["Independent", "reference"],
                        ["Known", "sensitivities"],
                        ["GRE", "NLINV"],
                        ["Magnitude", "difference"],
                    ][i]
                ):
                    note(fig, 0.025, cy + 0.014 - 0.029 * q, line, 11, q == 0)
            if i:
                note(
                    fig,
                    cx,
                    cy - 0.101,
                    f"{[{}, r, s, delta][i][k]:.2f}%",
                    11,
                    True,
                    True,
                    accent,
                )
    note(
        fig,
        0.025,
        0.016,
        "Rows two and three show full-volume errors. The last row shows the change between reconstructions, displayed at 20× gain and normalized to the reference for scoring.",
        10.3,
        color=muted,
    )
    fig.savefig(R / f"BrainWeb-{n}ch-comparison.png", dpi=164)
    plt.close(fig)


if __name__ == "__main__":
    for n in (16, 32):
        for arm in ("fit", "true"):
            for coef in (True, False):
                render(n, arm, coef)
        compare(n)
