"""Loss of local receive sensitivity power with GRE-derived virtual channels."""

import json

import numpy as np
from matplotlib import pyplot as plt

from receive import R


def measure(n, mask, f):
    truth = np.load(R / f"maps{n}.npy", mmap_mode="r")
    Q = np.load(R / f"Q{n}_5_32_0.npy")
    select = f.sum(0) > 0.5
    k = [4, 6, 8, 12, 16] + ([24, 32] if n == 32 else [])
    powers = np.zeros((len(k), truth.shape[1]), "f")
    for j in range(0, truth.shape[1], 32768):
        sl = slice(j, j + 32768)
        v = np.cumsum(abs(Q @ truth[:, sl]) ** 2, axis=0)
        powers[:, sl] = v[np.array(k) - 1]
    np.testing.assert_allclose(powers[-1], 1.0, atol=2.0e-6)
    result = {
        r: (100 * np.percentile(p[select], [1, 5, 50, 95, 99])).tolist()
        for p, r in zip(powers, k)
    }
    (R / f"local_power{n}.json").write_text(json.dumps(result, indent=2))
    print(n, result[8], result[12], flush=True)
    full = np.full(mask.shape, np.nan, "f")
    full[mask] = np.where(select, powers[k.index(8)], np.nan)
    np.savez_compressed(
        R / f"local_power{n}.npz",
        ax=full[72],
        cor=full[::-1, 124, :],
        sag=full[::-1, :, 128],
    )


def plot():
    fig, axes = plt.subplots(2, 3, figsize=(11.6, 7.7))
    fig.subplots_adjust(
        left=0.1, bottom=0.114, top=0.81, right=0.9, wspace=0.04, hspace=0.06
    )
    navy = "#162f47"
    fig.text(
        0.028,
        0.932,
        "Where does eight-channel compression lose sensitivity?",
        fontsize=18,
        fontweight="bold",
        color=navy,
    )
    fig.text(
        0.028,
        0.882,
        "BrainWeb    /    Voxelwise receive power retained after projection onto the eight leading GRE modes",
        fontsize=12,
        color=navy,
    )
    for i, n in enumerate([16, 32]):
        data = np.load(R / f"local_power{n}.npz")
        for j, key in enumerate(["ax", "cor", "sag"]):
            ax = axes[i, j]
            v = data[key]
            if j == 0:
                v = v[16:240]
            else:
                v = np.pad(v, [(24, 24), (0, 0)], constant_values=np.nan)
            im = ax.imshow(
                v[:, 16:240] * 100,
                cmap="viridis",
                vmin=65,
                vmax=100,
                interpolation="nearest",
            )
            ax.set_facecolor("#0c1521")
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0:
                ax.set_title(
                    ["Axial", "Coronal", "Sagittal"][j],
                    color=navy,
                    fontweight="bold",
                    pad=8,
                )
            if j == 0:
                ax.set_ylabel(f"{n} → 8", color=navy, fontsize=14, fontweight="bold")
    cb = fig.colorbar(
        im, cax=fig.add_axes((0.913, 0.17, 0.015, 0.59)), ticks=range(65, 101, 5)
    )
    cb.ax.set_title("%", color=navy)
    fig.text(
        0.03,
        0.055,
        "Unit RSS before compression. Voxels below 0.5 combined tissue density are hidden. The same scale applies to both arrays.",
        fontsize=10.6,
        color=navy,
    )
    fig.savefig(R / "BrainWeb-receive-power.png", dpi=166)
    plt.close(fig)


if __name__ == "__main__":
    m = np.load("mask.npy")
    f = np.load("fields.npy", mmap_mode="r")[:, m]
    for n in (16, 32):
        measure(n, m, f)
    plot()
