"""Compare the weak and dominant coefficients and selected echoes at fixed normal-operator count."""

from pathlib import Path

from show_rx import R, accent, muted, note, np, panel, plane, plt, read


def render():
    mp = Path("results/mprage.json").exists()
    a, aa = read("32_8_0_fit_admm", 8)
    kind = "MPRAGE" if mp else "FSE"
    f, ff = read("32_8_0_fit")
    for k in ["axf", "corf", "sagf", "S", "U"]:
        np.testing.assert_array_equal(a[k], f[k])
    fig = plt.figure(figsize=(14, 9.25))
    note(fig, 0.023, 0.953, f"Wave {kind}   /   Comparing two LLR solvers", 20, True)
    note(
        fig,
        0.023,
        0.909,
        "BrainWeb    •    1 mm isotropic    •    GRE NLINV    •    32 → 8 channels    •    Rank 3    •    39 normal-operator calls in each solve",
        12,
        color=muted,
    )
    for j, (k, title) in enumerate(
        zip(
            ["c1", "c2", "c3", "e32", "e129", "e256"]
            if mp
            else ["c1", "c2", "c3", "e1", "e64", "e128"],
            ["c₁", "c₂", "c₃", "288 ms", "1103 ms", "2170 ms"]
            if mp
            else ["c₁", "c₂", "c₃", "30 ms", "302 ms", "579 ms"],
        )
    ):
        cx = 0.207 + 0.142 * j
        note(fig, cx, 0.845, title, 14, True, True)
        ref = plane(k, a, "ax", True)
        avail = [ref, plane(k, f, "ax"), plane(k, a, "ax")]
        win = max(np.percentile(v, 99.9) for v in avail) * 1.03
        for i, v in enumerate(avail):
            cy = 0.71 - 0.249 * i
            panel(fig, cx, cy, 0.133, v, win)
            if j == 0:
                note(
                    fig,
                    0.018,
                    cy + 0.015,
                    ["Independent", "LLR-FISTA", "LLR-ADMM"][i],
                    12,
                    True,
                )
                note(
                    fig,
                    0.018,
                    cy - 0.018,
                    ["reference", "40 steps", "8 × 4 CG"][i],
                    10,
                    color=muted,
                )
            if i:
                e = [None, ff, aa][i][k]
                note(fig, cx, cy - 0.12, f"{e:.2f}%", 11, True, True, accent)
    note(
        fig,
        0.023,
        0.043,
        "Numbers show magnitude NRMSE over the full volume. Each column uses one window across rows. The ADMM row shows the proximal variable.",
        10.6,
        color=muted,
    )
    fig.savefig(R / f"BrainWeb-{kind}-ADMM.png", dpi=166)
    plt.close(fig)
    if mp:
        for name in ("coefficients", "contrasts"):
            views(a, aa, name)


def views(d, s, name):
    coef = name == "coefficients"
    rows = ["c1", "c2", "c3"] if coef else ["e1", "e32", "e64", "e129", "e256"]
    height = 2.15 + 3.16 * len(rows)
    fig = plt.figure(figsize=(11.65, height))

    def y(a):
        return 1 - a / height

    title = "Subspace coefficients" if coef else "Reconstructed contrasts"
    note(fig, 0.03, y(0.33), "Wave MPRAGE   /   " + title, 19, True)
    method = "GRE NLINV"
    note(
        fig,
        0.03,
        y(0.72),
        f"BrainWeb   /   1 mm isotropic    •    32 receive channels → 8 virtual    •    {method}    •    Rank 3    •    LLR-ADMM, 8 × 4 CG",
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
        scale = (
            max(
                np.percentile(ref, 99.93),
                max(np.percentile(plane(k, d, o), 99.93) for o in grid),
            )
            * 1.05
        )
        for cx, o in zip(coords, grid):
            v = plane(k, d, o)
            panel(fig, cx, y(cy), 0.257, v, scale)
    note(
        fig,
        0.025,
        y(height - 0.54),
        "One magnitude window per row. Errors are whole-volume magnitude NRMSE. Times run from inversion centre to ADC centre.",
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
    fig.savefig(R / f"BrainWeb-MPRAGE-{name}.png", dpi=166)
    plt.close(fig)


if __name__ == "__main__":
    render()
