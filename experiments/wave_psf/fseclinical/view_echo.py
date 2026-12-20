"""Example: python view_echo.py BrainWeb-FSE-volume.npz --echo 24 --slice 109"""

import argparse

import numpy as np
from matplotlib import pyplot as plt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("file", nargs="?", default="BrainWeb-FSE-volume.npz")
    p.add_argument("--echo", type=int, default=24, help="Acquired echo, 1 to 256")
    p.add_argument("--slice", type=int, default=109, help="Axial slice, 1 to 176")
    p.add_argument("--output", default="echo.png")
    a = p.parse_args()
    d = np.load(a.file)
    if not (1 <= a.echo <= 256 and 1 <= a.slice <= 176):
        p.error("invalid echo or slice")
    v = np.zeros(tuple(d["shape"]), np.complex64)
    v.ravel()[d["indices"]] = d["U"][a.echo - 1] @ d["c"]
    fig, ax = plt.subplots()
    ax.imshow(abs(v[a.slice - 1]), cmap="gray", interpolation="nearest")
    ax.set_title(
        f"BrainWeb    /    Acquired echo {a.echo}    •    {d['te_ms'][a.echo - 1]:.1f} ms"
    )
    ax.axis("off")
    fig.savefig(a.output, dpi=160, bbox_inches="tight")


if __name__ == "__main__":
    main()
