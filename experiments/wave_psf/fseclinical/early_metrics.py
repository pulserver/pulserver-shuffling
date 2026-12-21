"""Selected whole-volume magnitude errors, tissue contrast and spatial variability."""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt

FRAMES = [0, 2, 31, 48, 56, 64, 128, 255]
LABEL = "shift_2_32_16_0_fit_admm"


def err(d, r):
    return float(
        100 * np.sqrt(np.sum((d - r) ** 2, dtype="d") / np.sum(r**2, dtype="d"))
    )


def run(label=LABEL, step=8, *, rank=2):
    r = Path(f"r{rank}")
    c = np.load(r / f"{label}_c{step}.npy", mmap_mode="r")
    mask = np.load("mask.npy")
    f = np.load("fields.npy", mmap_mode="r")[:, mask]
    gm = f[1] > 0.95 * 0.86
    wm = f[2] > 0.95 * 0.77
    fluid = np.zeros(mask.shape, bool)
    fluid[mask] = f[0] >= 0.2
    far = (distance_transform_edt(~fluid)[mask] > 3) & (f[1] + f[2] > 0.5)
    groups = {"tissue": far, "fluid": f[0] > 0.8}
    b = np.load("results/basis.npy")[:, :rank]
    s = np.load("results/aligned.npz")["carry"].astype("F").mean(0)
    seq = np.load("results/train2.npz")
    coeff = b.conj().T @ s @ f
    assert c.shape == coeff.shape
    scale = np.sqrt(
        np.max(np.sum(((s @ (f.astype("d") @ f.T)) * s.conj()).real, axis=1))
    )
    out = {
        "counts": {k: int(v.sum()) for k, v in dict(groups, gm=gm, wm=wm).items()},
        "frames": {},
        "coefficients": [err(abs(v), abs(t)) for v, t in zip(c, coeff)],
    }
    for j in FRAMES:
        a = abs(s[j] @ f)
        pred = abs(b[j] @ c)
        pure = abs(b[j] @ coeff)
        row = {
            "ti_ms": float(seq["tx"][j] * 1000),
            "center_ms": float(seq["adc"][j] * 1000),
            "projection": err(pure, a),
            "nrmse": err(pred, a),
            "peak_normalized_pct": float(
                100 * np.linalg.norm((pred - a).astype("d")) / scale
            ),
            "reconstruction_vs_projected": err(pred, pure),
        }
        for name, ids in groups.items():
            row[name] = err(pred[ids], a[ids])
            row[name + "_projection"] = err(pure[ids], a[ids])
        for name, x in [("reference", a), ("recovered", pred), ("projected", pure)]:
            ag = x[gm]
            aw = x[wm]
            delta = float(ag.mean(dtype="d") - aw.mean(dtype="d"))
            row[name] = {
                "gm_minus_wm": delta,
                "gm_mean": float(ag.mean()),
                "wm_mean": float(aw.mean()),
                "gm_sd": float(ag.std()),
                "wm_sd": float(aw.std()),
            }
        row["contrast_recovery_pct"] = (
            100 * row["recovered"]["gm_minus_wm"] / row["reference"]["gm_minus_wm"]
        )
        row["contrast_projection_pct"] = (
            100 * row["projected"]["gm_minus_wm"] / row["reference"]["gm_minus_wm"]
        )
        out["frames"][j] = row
    print(label, step, "coefficients", np.round(out["coefficients"], 2), flush=True)
    for k in [
        "nrmse",
        "projection",
        "peak_normalized_pct",
        "tissue",
        "contrast_recovery_pct",
    ]:
        print(k, np.round([out["frames"][j][k] for j in FRAMES], 2), flush=True)
    if step in (8, 12):
        full = json.loads(
            (
                r / (label + ("" if step == 8 else f"_step{step}") + "_score.json")
            ).read_text()
        )
        np.testing.assert_allclose(
            [out["frames"][j]["nrmse"] for j in FRAMES],
            np.array(full["frame_pct"])[FRAMES],
            atol=2e-4,
        )
        np.testing.assert_allclose(out["coefficients"], full["coefficients"], atol=2e-4)
    (r / f"early{step}.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    run(
        sys.argv[1] if len(sys.argv) > 1 else LABEL,
        int(sys.argv[2]) if len(sys.argv) > 2 else 8,
    )
