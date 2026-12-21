"""Predict independent complex measurements from the inferred waveforms.
Uniform random spins, separate sampling table and random density and phase.
"""

import json
from pathlib import Path

import numpy as np

from psf_fit import response


def test(volume="volume_psf_cpu.json", filename="transfer_cpu.json"):
    q = np.load("full/results/train2.npz")
    nom = q["wave"]
    played = np.load("psf_truth/results/train2.npz")["wave"]
    rng = np.random.default_rng(413)
    r = rng.uniform(-0.090, 0.090, (3, 2048))
    den = rng.uniform(0.25, 1.0, size=r.shape[1]) * np.exp(
        1j * rng.uniform(-np.pi, np.pi, r.shape[1])
    )
    samples = rng.permutation(len(nom))
    pos = rng.integers(-128, 128, (len(samples), 2))
    loc = np.column_stack([pos / 0.256, (samples - 630) / 1.260 + q["k0"]])

    def data(w):
        k = loc.copy()
        k[:, :2] += w[samples]
        return np.exp(-2j * np.pi * (k @ r)) @ den

    fitted = json.loads(Path(volume).read_text())
    out = {}
    for folder, truth in [("fullmid", nom), ("psf_nom", played)]:
        ref = data(truth)
        scores = {}
        for name in ["nominal", "tone", "shape"]:
            w = nom.copy()
            if name != "nominal":
                for i, rec in enumerate(fitted[folder][name]):
                    w[:, i] += response(nom[:, i], name)(np.asarray(rec["parameters"]))

            def error(v, ref=ref):
                return float(100 * np.linalg.norm(data(v) - ref) / np.linalg.norm(ref))

            scores[name] = {
                "complex_error_pct": error(w),
                "after_true_dc_pct": error(w + (truth - w).mean(0)),
            }
        out[folder] = scores
    Path(filename).write_text(json.dumps(out, indent=2))
    print(out)


if __name__ == "__main__":
    test()
