"""Replot stored BrainWeb magnitude contrasts. No phantom download required."""

import json
from pathlib import Path

import numpy as np

from early_metrics import LABEL
from show_rx import accent, muted, note, panel, plane, plt

cases = [
    ("mprage", "shift_2", 8, "Earlier scan", "22 trains  ·  8 coils"),
    ("target", LABEL, 8, "Longer scan", "26 trains  ·  16 coils"),
    ("matched", LABEL, 8, "Matched basis", "26 trains  ·  16 coils"),
    ("matched", LABEL + "_step12", 12, "Matched basis", "26 trains  ·  16 coils"),
]
frames = [2, 31, 48, 56, 64, 128]


def read(entry):
    path, name, n, *_ = entry
    r = Path(path) / "r2"
    with np.load(r / (name + "_planes.npz")) as z:
        d = dict(z)
    stats = json.loads((r / (name + "_score.json")).read_text())
    e = json.loads((r / f"early{n}.json").read_text())
    return d, stats, e["frames"]


def title(j, e):
    return f"{e[str(j)]['ti_ms']:.1f} ms"


def compare(data):
    fig = plt.figure(figsize=(14, 19))
    note(fig, 0.025, 0.975, "Wave MPRAGE   /   Early inversion times", 20, True)
    note(
        fig,
        0.025,
        0.951,
        "BrainWeb   •   1 mm isotropic   •   Axial slice 73   •   GRE NLINV   •   Rank two   •   Shifted BART LLR   •   λ = 2 × 10⁻⁵",
        12,
        color=muted,
    )
    heads = [("Simulation", "26 trains", "Reference")] + [
        (a, b, f"{n} ADMM updates") for _, _, n, a, b in cases
    ]
    cols = [0.212 + i * 0.171 for i in range(len(heads))]
    for x, (a, b, c) in zip(cols, heads):
        note(fig, x, 0.919, a, 13, True, True)
        note(fig, x, 0.902, b, 10, False, True, muted)
        note(fig, x, 0.886, c, 10, False, True, muted)
    ref = data[1][0]
    f = ref["axf"][:, 16:240, 16:240]
    tissue = (f[1] + f[2] > 0.5) & (f[0] < 0.1)
    for i, j in enumerate(frames):
        cy = 0.813 - i * 0.137
        k = "e" + str(j + 1)
        a = plane(k, ref, "ax", True)
        lo, hi = np.percentile(a[tissue], [1, 99])
        lab = title(j, data[1][2])
        note(fig, 0.017, cy + 0.009, lab, 12, True)
        note(
            fig,
            0.017,
            cy - 0.008,
            "Fig. 8"
            if j not in (31, 48)
            else ("Prior view" if j == 31 else "Stress test"),
            10,
            color=muted,
        )
        panel(fig, cols[0], cy, 0.158, a, 1.15 * hi, vmin=0.55 * lo)
        for x, (d, s, e) in zip(cols[1:], data):
            panel(fig, x, cy, 0.158, plane(k, d, "ax"), 1.15 * hi, vmin=0.55 * lo)
            note(
                fig, x, cy - 0.067, f"{s['frame_pct'][j]:.2f}%", 11, True, True, accent
            )
    note(
        fig,
        0.025,
        0.039,
        "Whole-volume magnitude NRMSE against each scan’s own signal. The reference tissue window is fixed across each row. CSF may saturate.",
        10.5,
        color=muted,
    )
    note(
        fig,
        0.025,
        0.021,
        "TI is measured to excitation. The ADC centre follows 3.24 ms later. The previous 288 ms view is the row at TI 285.2 ms.",
        10.5,
        color=muted,
    )
    fig.savefig("BrainWeb-MPRAGE-TI.png", dpi=158)
    plt.close(fig)


def planes(data):
    d, s, e = data[-1]
    fig = plt.figure(figsize=(10.6, 22.4))
    note(fig, 0.027, 0.978, "Wave MPRAGE   /   Coefficients and contrasts", 17, True)
    note(
        fig,
        0.027,
        0.961,
        "Matched rank two   •   26 trains   •   16 virtual coils   •   12 ADMM updates   •   1 mm isotropic",
        11,
        color=muted,
    )
    xs = [0.288, 0.562, 0.836]
    for x, name in zip(xs, ["Axial  ·  73", "Coronal  ·  125", "Sagittal  ·  129"]):
        note(fig, x, 0.938, name, 12, True, True)
    for i, k in enumerate(["c1", "c2"] + ["e" + str(j + 1) for j in frames]):
        cy = 0.875 - i * 0.114
        j = int(k[1:]) - 1
        name = ["c₁", "c₂"][j] if i < 2 else title(j, e)
        val = s["coefficients" if i < 2 else "frame_pct"][j]
        note(fig, 0.021, cy + 0.009, name, 12, True)
        note(fig, 0.021, cy - 0.008, f"{val:.2f}%", 11, True, color=accent)
        oris = ["ax", "cor", "sag"]
        ref = np.concatenate([plane(k, d, o, True).ravel() for o in oris])
        win = np.percentile(ref, 99.93) * 1.1
        for x, o in zip(xs, oris):
            panel(fig, x, cy, 0.235, plane(k, d, o), win)
    note(
        fig,
        0.025,
        0.014,
        "Full-volume magnitude NRMSE. Each row uses a reference-based window. Times are inversion to excitation.",
        10,
        color=muted,
    )
    fig.savefig("BrainWeb-MPRAGE-TI-planes.png", dpi=155)
    plt.close(fig)


def residuals(data):
    fig = plt.figure(figsize=(13, 9.3))
    note(
        fig, 0.025, 0.96, "Wave MPRAGE   /   Where the early contrast is lost", 18, True
    )
    note(
        fig,
        0.025,
        0.922,
        "Magnitude error in all three planes of the matched reconstruction   •   12 ADMM updates   •   Identical error scale across rows",
        11,
        color=muted,
    )
    d, s, e = data[-1]
    cols = [0.209, 0.417, 0.625, 0.833]
    for x, head in zip(
        cols,
        [
            "Projection  ·  axial",
            "Recovery  ·  axial",
            "Recovery  ·  coronal",
            "Recovery  ·  sagittal",
        ],
    ):
        note(fig, x, 0.864, head, 11, True, True)
    scale = np.percentile(plane("e1", d, "ax", True), 99.9)
    for i, j in enumerate([31, 48, 56]):
        k = "e" + str(j + 1)
        cy = 0.713 - i * 0.266
        note(fig, 0.015, cy + 0.014, title(j, e), 11, True)
        note(
            fig, 0.015, cy - 0.012, f"{s['frame_pct'][j]:.1f}%", 11, True, color=accent
        )
        for l, (x, o) in enumerate(zip(cols, ["ax", "ax", "cor", "sag"])):
            truth = plane(k, d, o, True)
            est = plane(k, d, o)
            if l == 0:
                u = d["U"]
                projected = dict(d)
                projected["S"] = u @ (u.conj().T @ d["S"])
                est = plane(k, projected, o, True)
            panel(fig, x, cy, 0.177, 100 * abs(est - truth) / scale, 8, cmap="magma")
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize

    ax = fig.add_axes((0.946, 0.22, 0.012, 0.47))
    bar = fig.colorbar(ScalarMappable(Normalize(0, 8), cmap="magma"), cax=ax)
    bar.ax.tick_params(labelsize=9)
    note(
        fig,
        0.025,
        0.025,
        "Scale in % of the reference axial 99.9th percentile at TI 24.8 ms. Values above 8% saturate. Left labels give full-volume frame NRMSE.",
        10,
        color=muted,
    )
    fig.savefig("BrainWeb-MPRAGE-TI-errors.png", dpi=158)
    plt.close(fig)


def curve(data):
    fig, ax = plt.subplots(2, 1, figsize=(11, 6.6), sharex=True)
    fig.subplots_adjust(left=0.09, right=0.975, bottom=0.115, top=0.805, hspace=0.19)
    note(
        fig, 0.035, 0.94, "Wave MPRAGE   /   Accuracy at each inversion time", 17, True
    )
    note(
        fig,
        0.035,
        0.894,
        "BrainWeb   •   256 frames   •   The upper plot divides by the signal at that TI. The lower plot uses a common scale within each scan.",
        10,
        color=muted,
    )
    colors = ["#875099", "#bf671c", "#0c5d98", "#00806a"]
    legend = [
        "22 trains, 8 updates",
        "26 trains, 8 updates",
        "Matched, 8 updates",
        "Matched, 12 updates",
    ]
    for i, ((d, s, e), entry) in enumerate(zip(data, cases)):
        seq = np.load(Path(entry[0]) / "results/train2.npz")
        x = seq["tx"] * 1e3
        y = np.array(s["frame_pct"])
        # The stored field Gram determines the energy at all time points.
        gram = np.load("target/field_gram.npy")
        signal = np.sqrt(((d["S"] @ gram) * d["S"].conj()).sum(axis=1).real)
        peak = y * signal / signal.max()
        for j in frames:
            np.testing.assert_allclose(
                peak[j], e[str(j)]["peak_normalized_pct"], atol=0.001
            )
        for a, b in zip(ax, [y, peak]):
            a.plot(
                x,
                b,
                label=legend[i],
                lw=1.6 if i == 3 else 1.15,
                c=colors[i],
                alpha=0.95,
            )
    for a, title in zip(ax, ["Frame NRMSE (%)", "Error / peak norm (%)"]):
        a.spines[["top", "right"]].set_visible(False)
        a.set_ylabel(title, fontsize=10, color=muted)
        a.grid(True, axis="y", color="#d9e3ea", linewidth=0.65)
        a.set_xlim(0, 2180)
        a.set_ylim(bottom=0)
        a.tick_params(labelsize=9)
        for j in (31, 48, 128):
            a.axvline(x[j], color=muted, ls=":", lw=0.8, alpha=0.7)
    ax[0].legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.015),
        fontsize=9,
        ncol=4,
        frameon=False,
    )
    ax[1].set_xticks(
        [0, 285.2, 428, 562.4, 800, 1100, 1400, 1700, 2000],
        ["0", "285", "428", "562", "800", "1100", "1400", "1700", "2000"],
    )
    ax[1].set_xlabel("TI to excitation (ms)", color=muted)
    fig.savefig("BrainWeb-MPRAGE-TI-curve.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    data = [read(item) for item in cases]
    compare(data)
    planes(data)
    residuals(data)
    curve(data)
