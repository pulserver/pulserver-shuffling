"""Re-solve after replacing only the CSF contribution, holding the fitted maps fixed."""

import json
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt

from early_metrics import FRAMES, LABEL


def compare():
    path = Path("r2") / (LABEL + "_c12.npy")
    a = np.load(Path("../full") / path)
    b = np.load(path)
    m = np.load("mask.npy")
    f = np.load("fields.npy", mmap_mode="r")
    dist = distance_transform_edt(f[0] < 0.2)[m]
    fields = f[:, m]
    U = np.load("results/basis.npy")
    S = np.load("results/aligned.npz")["carry"].mean(0)
    tissue = fields[1] + fields[2] > 0.5

    info = {}
    for name, ids in [
        ("far", (dist > 3) & tissue),
        ("zero_csf", (dist > 3) & tissue & (fields[0] == 0)),
        ("deep", (dist > 10) & tissue & (fields[0] == 0)),
    ]:
        ix = np.flatnonzero(ids)
        if not len(ix):
            raise ValueError("Empty region")
        acc = np.zeros((4, len(S)))
        for start in range(0, len(ix), 8192):
            pick = ix[start : start + 8192]
            truth = abs(S @ fields[:, pick])
            rec = abs(U @ a[:, pick])
            hypothetical = abs(U @ b[:, pick])
            for i, v in enumerate(
                [truth, rec - hypothetical, rec - truth, hypothetical - truth]
            ):
                acc[i] += np.sum(v**2, axis=1, dtype="d")
        ratios = 100 * np.sqrt(acc[1:] / acc[0])
        tail = {}
        for j in FRAMES:
            orig = abs(U[j] @ a[:, ix])
            ctrl = abs(U[j] @ b[:, ix])
            # One scale per frame and ROI avoids division by dark voxels.
            rms = np.sqrt(acc[0, j] / len(ix))
            delta = abs(orig - ctrl) * (100 / rms)
            np.testing.assert_allclose(
                np.sqrt(np.mean(delta**2, dtype="d")), ratios[0, j], atol=2e-4
            )
            tail[j] = np.percentile(delta, [50, 95, 99]).tolist()
        info[name] = {
            "count": len(ix),
            "pooled": (100 * np.sqrt(acc[1:].sum(1) / acc[0].sum())).tolist(),
            "frames": {j: ratios[:, j].tolist() for j in FRAMES},
            "paired_percentiles_50_95_99_pct_reference_rms": tail,
        }
        print(name, len(ix), info[name]["pooled"], flush=True)
    out = {
        "order": [
            "paired magnitude difference",
            "physical vs physical reference",
            "CSF control vs physical reference",
        ],
        "metrics": info,
    }
    Path("paired.json").write_text(json.dumps(out, indent=2))
    arr = np.zeros(m.shape, "i")
    arr[m] = np.arange(1, m.sum() + 1)
    pick = arr[112]
    bb = b[:, pick - 1].copy()
    bb[:, pick == 0] = 0
    np.savez_compressed(
        "paired.npz",
        axc=bb,
        far=(dist > 3)[pick - 1] & (pick != 0),
        zero=fields[0, pick - 1] == 0,
    )


if __name__ == "__main__":
    from csf_drive import replace_csf

    from solve_rx import solve

    if Path.cwd().name != "counter":
        raise ValueError("Use a separate counter folder")
    solve(
        "32_16_0",
        "fit",
        steps=12,
        lam=2.0e-5,
        rank=2,
        prior="shift",
        reuse_residual=True,
        transform_data=replace_csf,
    )
    compare()
