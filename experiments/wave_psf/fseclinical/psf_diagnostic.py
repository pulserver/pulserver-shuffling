"""Audit support sensitivity on the measured central coefficient planes.
Refit from compact archived planes. Do not use any truth data in the fit.
"""

import json
from pathlib import Path

import numpy as np

from psf_fit import fit


def run(tag="cpu"):
    q = np.load("full/results/train2.npz")
    nom = q["wave"]
    played = np.load("psf_truth/results/train2.npz")["wave"]
    original = json.loads(Path(f"volume_psf_{tag}.json").read_text())
    saved = np.load(f"volume_psf_{tag}.npz")
    out = []
    for f in ("fullmid", "psf_nom"):
        true = nom if f == "fullmid" else played
        for i, k in enumerate(nom.T):
            x = saved[f"{f}_{i}"]
            for window in ("full", "crop", "inside"):
                pred, info = fit(x, k, q["k0"], window=window)
                key = {"full": "full_shape", "crop": "crop_shape", "inside": "shape"}[
                    window
                ]
                np.testing.assert_allclose(
                    info["parameters"], original[f][key][i]["parameters"], atol=2e-3
                )
            for stride in (1, 2, 4, 5):
                pred, info = fit(x, k, q["k0"], stride=stride, window="inside")
                diff = true[:, i] - k - pred
                out.append(
                    {
                        "arm": f,
                        "axis": "zy"[i],
                        "stride": stride,
                        "parameters": info["parameters"],
                        "std": float(diff.std()),
                    }
                )
    Path(f"diagnostic_{tag}.json").write_text(json.dumps(out, indent=2))
    print(
        "Maximum residual SD by arm, cycles/m",
        {
            f: max(row["std"] for row in out if row["arm"] == f)
            for f in ("fullmid", "psf_nom")
        },
    )


if __name__ == "__main__":
    run()
