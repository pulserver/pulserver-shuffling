"""One experimental residual fit on the reconstructed, first-pass corrected c1."""

import json
from pathlib import Path

import numpy as np

from early_metrics import LABEL
from psf_fit import fit, response
from psf_inputs import create


def run(tag="cpu"):
    gpu = tag == "gpu"
    folder = Path("psf_shape_gpu" if gpu else "psf_shape")
    p = "rx/gpu_c12.npy" if gpu else f"r2/{LABEL}_c12.npy"
    c = np.load(folder / p, mmap_mode="r")
    x = np.zeros((256, 256, 256), "F")
    x[np.load(folder / "mask.npy")] = c[0]
    seq = np.load(folder / "results/train2.npz")
    nom = np.load("fullmid/results/train2.npz")["wave"]
    initial = json.loads(Path(f"volume_psf_{tag}.json").read_text())
    new = nom.copy()
    residual = []
    for i, pl in enumerate((x[:, 128, :], x[128])):
        _, stats = fit(pl, seq["wave"][:, i], seq["k0"], window="inside")
        a, b = initial["psf_nom"]["shape"][i]["parameters"]
        g, t = stats["parameters"]
        proposed = [a + g + a * g / 100, b + t]
        new[:, i] += response(nom[:, i], "shape")(proposed)
        residual.append(stats)
        initial["psf_nom"]["shape"][i] = {"parameters": proposed}
    create("psf_refine_gpu" if gpu else "psf_refine", new, "psf_truth")
    initial["additional_fit"] = residual
    truth = np.load("psf_truth/results/train2.npz")["wave"]
    for i, r in enumerate(initial["psf_nom"]["shape"]):
        r.update(
            after_std=float((truth - new)[:, i].std()),
            bias=float((truth - new)[:, i].mean()),
        )
    filename = f"volume_refined_{tag}.json"
    Path(filename).write_text(json.dumps(initial, indent=2))
    print(initial["psf_nom"]["shape"])
    from psf_transfer import test

    test(filename, f"transfer_refined_{tag}.json")


if __name__ == "__main__":
    import sys

    run(*sys.argv[1:])
