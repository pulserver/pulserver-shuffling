"""Render magnitude coefficients and absolute errors. Run from the experiment directory."""

import matplotlib

matplotlib.use("Agg")
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

P = Path("out")


def render(native):
    ink = "#142d40"
    sub = "#415a68"
    teal = "#006963"
    fig = plt.figure(figsize=(12.5, 12), facecolor="white")

    def put(x, y, text, size=11, bold=False, center=False, color=ink):
        fig.text(
            x,
            y,
            text,
            fontsize=size,
            color=color,
            weight="bold" if bold else "normal",
            ha="center" if center else "left",
        )

    put(
        0.032,
        0.963,
        "BrainWeb    /    "
        + ("Wave correction at 1 mm" if native else "Wave Shuffling at 4 mm"),
        21,
        True,
    )
    put(
        0.032,
        0.934,
        (
            "Fully sampled coefficient test   •   256 × 256 × 176 grid   •   axial plane 109   •   isolated Wave response"
            if native
            else "Virtual scanner   •   64 × 64 × 12   •   12 channels   •   rank 2   •   axial slice 6   •   32 × 12 calibration"
        ),
        12,
        color=sub,
    )
    headers = (
        ["Target", "Nominal Wave", "GRE fit", "Nominal error", "Fit error  ×1,000"]
        if native
        else [
            "Projected target",
            "Nominal Wave",
            "Mixed reference",
            "Paired GRE",
            "GRE fit error",
        ]
    )
    for col, title in enumerate(headers):
        put(0.197 + 0.177 * col, 0.893, title, 11.3, True, True)
    for j, seq in enumerate(["FSE", "MPRAGE"]):
        if native:
            d = np.load(P / (seq.lower() + "_detail.npz"))
            t, a, b = [abs(d[name]) for name in ["target", "nominal", "fit"]]
            arrays = [t, a, b, abs(a - t), abs(b - t)]
        else:
            items = [
                np.load(P / ("coeff_" + seq.lower()[0] + "1_" + s + ".npz"))
                for s in ["nominal", "mixed_refined", "refined"]
            ]
            t = abs(items[0]["target"])
            for d in items:
                np.testing.assert_allclose(abs(d["target"]), t)
            a, b, c = [abs(d["c"]) for d in items]
            arrays = [t, a, b, c, abs(c - t)]
        for i in [0, 1]:
            top = 0.878 - 0.195 * (2 * j + i) - 0.012 * j
            put(0.018, top - 0.065, seq, 11, True)
            put(0.018, top - 0.094, f"|c{i + 1}|", 15, True)
            peak = t[i].max()
            for col, arr in enumerate(arrays):
                x = 0.197 + 0.177 * col
                error = col >= (3 if native else 4)
                ax = fig.add_axes([x - 0.084, top - 0.168, 0.168, 0.168])
                sl = arr[i, 18:238, 18:238] if native else arr[i, 5, 8:64, 4:60]
                ax.imshow(
                    sl,
                    vmin=0,
                    vmax=(0.0002 if native and col == 4 else 0.20 if error else 1.01)
                    * peak,
                    cmap="inferno" if error else "gray",
                    interpolation="nearest",
                )
                ax.axis("off")
                if col == 0:
                    caption = "Reference"
                elif error:
                    caption = (
                        "0 – 0.02% of peak"
                        if native and col == 4
                        else "0 – 20% of peak"
                    )
                else:
                    err = np.linalg.norm(arr[i] - t[i]) / np.linalg.norm(t[i])
                    caption = f"{err:.3%}" if native else f"{err:.2%}"
                put(
                    x,
                    top - 0.184,
                    caption,
                    10,
                    not error and col > 0,
                    True,
                    teal if not error and col else sub,
                )
    put(
        0.032,
        0.059,
        (
            "The fit uses a 32 × 24 static calibration. Each coefficient was encoded separately. This isolates PSF accuracy and omits undersampling."
            if native
            else "The three reconstructions use identical imaging data and NLINV maps. Only the Wave fit and associated phase correction change."
        ),
        10,
        color=ink,
    )
    put(
        0.032,
        0.036,
        (
            "Numbers are slice magnitude NRMSE. Residuals are absolute magnitude differences. The fit error scale is magnified 1,000×."
            if native
            else "Numbers are volume magnitude NRMSE. The last column shows absolute magnitude differences. FSE uses the interval diagnostic."
        ),
        10,
        color=ink,
    )
    put(
        0.032,
        0.013,
        "Injected z and y gains of 0.96 and 1.04   •   delays of 14 and 8 µs   •   anterior up   •   noiseless",
        9.5,
        color=sub,
    )
    fig.savefig(
        "BrainWeb-Wave-" + ("1mm-diagnostic" if native else "coefficients") + ".png",
        dpi=180,
    )
    plt.close(fig)


if __name__ == "__main__":
    render(True)
    render(False)
