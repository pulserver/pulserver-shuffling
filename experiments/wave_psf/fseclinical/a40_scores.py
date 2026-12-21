"""Use the CPU scoring definitions on the compressed GPU coefficient files."""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt

from early_metrics import FRAMES, LABEL


def score(folder, steps):
    d = Path(folder)
    c = np.load(d / f"rx/gpu_c{steps}.npy", mmap_mode="r")
    m = np.load(d / "mask.npy")
    f = np.load(d / "fields.npy", mmap_mode="r")[:, m]
    fluid = np.zeros_like(m)
    fluid[m] = f[0] >= 0.2
    tissue = (distance_transform_edt(~fluid)[m] > 3) & (f[1] + f[2] > 0.5)
    groups = {
        "all": slice(None),
        "tissue": tissue,
        "zero": tissue & (f[0] == 0),
        "fluid": f[0] > 0.8,
    }
    U = np.load(d / "results/basis.npy")
    S = np.load(d / "results/aligned.npz")["carry"].mean(0)
    assert c.shape == (U.shape[1], int(m.sum()))
    rows = {}
    for name, group in groups.items():
        ix = np.arange(c.shape[1])[group]
        energy = np.zeros((2, 256))
        for i in range(0, len(ix), 8192):
            pick = ix[i : i + 8192]
            truth = abs(S @ f[:, pick])
            energy[0] += np.sum((abs(U @ c[:, pick]) - truth) ** 2, axis=1, dtype="d")
            energy[1] += np.sum(truth**2, axis=1, dtype="d")
        result = np.sqrt(energy[0] / energy[1])
        rows[name] = {
            "series_pct": 100 * np.sqrt(energy[0].sum() / energy[1].sum()),
            "frames_pct": {j: 100 * result[j] for j in FRAMES},
        }
    check = d / f"rx/gpu_{steps}.json"
    if check.exists():
        metrics = json.loads(check.read_text())
        for j, q in metrics["frames"].items():
            np.testing.assert_allclose(
                100 * q["nrmse"], rows["all"]["frames_pct"][int(j)], atol=0.002
            )
    res = d / f"rx/score_{steps}.json"
    res.write_text(json.dumps(rows, indent=2))
    print(folder, steps, {k: round(row["series_pct"], 3) for k, row in rows.items()})
    planes = np.zeros(m.shape, "i")
    planes[m] = np.arange(1, m.sum() + 1)
    saved = {"U": U, "S": S}
    for key, index in [
        ("ax", planes[112]),
        ("cor", planes[::-1, 124, :]),
        ("sag", planes[::-1, :, 128]),
    ]:
        v = c[:, index - 1].copy()
        v[:, index == 0] = 0
        saved[key + "c"] = v
    np.savez_compressed(d / f"rx/planes_{steps}.npz", **saved)
    if steps == 12:
        p = d / f"r{c.shape[0]}" / (LABEL + "_step12_planes.npz")
        if p.exists():
            cpu = np.load(p)
            print(
                "Complex CPU plane differences",
                {
                    k: float(np.linalg.norm(saved[k] - cpu[k]) / np.linalg.norm(cpu[k]))
                    for k in ("axc", "corc", "sagc")
                },
            )


if __name__ == "__main__":
    key = sys.argv[2]
    score(sys.argv[1], key if key in ("true_12", "true_48") else int(key))
