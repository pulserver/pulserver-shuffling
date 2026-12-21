"""Blind fits from the first reconstructed coefficient. Ground truth enters scoring only."""

import argparse
import json
from pathlib import Path

import numpy as np

from early_metrics import LABEL
from psf_fit import fit
from psf_inputs import create


def estimate(folder, checkpoint):
    folder = Path(folder)
    seq = np.load(folder / "results/train2.npz")
    nom = seq["wave"]
    c = np.load(folder / checkpoint, mmap_mode="r")
    m = np.load(folder / "mask.npy")
    x = np.zeros_like(m, dtype="F")
    x[m] = c[0]
    planes = [x[:, 128, :], x[128]]
    result = {}
    for label in ["full_shape", "crop_shape", "tone", "shape"]:
        kind = label.split("_")[-1]
        window = label.split("_")[0] if "_" in label else "inside"
        delta = []
        stats = []
        for i, p in enumerate(planes):
            d, info = fit(p, nom[:, i], seq["k0"], kind, window=window)
            delta.append(d)
            stats.append(info)
        result[label] = (nom + np.column_stack(delta), stats)
    return result, planes, nom


def run(tag="cpu", steps=12, save=True):
    checkpoint = (
        "r2/" + LABEL + f"_c{steps}.npy" if tag == "cpu" else f"rx/{tag}_c{steps}.npy"
    )
    out = {}
    planes = {}
    for folder in ("fullmid", "psf_nom"):
        fitted, pl, nom = estimate(folder, checkpoint)
        for i, p in enumerate(pl):
            planes[f"{folder}_{i}"] = p
        if folder == "psf_nom" and save:
            for name, (wave, _) in fitted.items():
                if name not in ("tone", "shape"):
                    continue
                create(
                    "psf_" + name + ("_gpu" if tag == "gpu" else ""), wave, "psf_truth"
                )
        true = (
            np.load("psf_truth/results/train2.npz")["wave"]
            if folder == "psf_nom"
            else nom
        )
        out[folder] = {}
        for name, (wave, details) in fitted.items():
            for i, rec in enumerate(details):
                diff = true[:, i] - wave[:, i]
                rec.update(
                    before_std=(true[:, i] - nom[:, i]).std(),
                    after_std=diff.std(),
                    bias=diff.mean(),
                    rms=np.sqrt(np.mean(diff**2)),
                )
            print(folder, name, details, flush=True)
            out[folder][name] = details
    Path(f"volume_psf_{tag}.json").write_text(json.dumps(out, indent=2))
    np.savez_compressed(f"volume_psf_{tag}.npz", **planes)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tag", default="cpu")
    p.add_argument("--steps", type=int, default=12)
    p.add_argument("--score-only", action="store_true")
    a = p.parse_args()
    run(a.tag, a.steps, not a.score_only)
