"""Magnitude errors separated by distance from CSF. No source attribution implied."""

import json

import numpy as np
from scipy.ndimage import distance_transform_edt

from score_rx import R, read


def study():
    mask, f, S, U = read()
    T = U.conj().T @ S
    csf = np.zeros(mask.shape, bool)
    csf[mask] = f[0] >= 0.2
    distance = distance_transform_edt(~csf)[mask]
    far = ((f[1] + f[2]) > 0.5) & (distance > 3)
    fluid = f[0] > 0.8
    groups = {"tissue_gt3mm": far, "fluid": fluid, "all": np.ones_like(far)}
    report = {"voxel_counts": {k: int(v.sum()) for k, v in groups.items()}}
    norms = np.linalg.norm(T @ f, axis=1)
    report["coefficient_norm_pct"] = (
        100 * norms / np.sqrt(np.trace(S.conj().T @ S @ (f.astype("d") @ f.T)).real)
    ).tolist()
    for name, label in [
        ("projection", None),
        ("ADMM", "32_8_0_fit_admm_c8"),
        ("FISTA", "32_8_0_fit_c40"),
    ]:
        c = T @ f if label is None else np.load(R / f"{label}.npy", mmap_mode="r")
        rows = {}
        for group, where in groups.items():
            idx = np.flatnonzero(where)
            num = np.zeros(len(S))
            den = np.zeros(len(S))
            for i in range(0, len(idx), 8192):
                sl = idx[i : i + 8192]
                truth = abs(S @ f[:, sl])
                err = truth - abs(U @ c[:, sl])
                num += np.sum(err**2, axis=1, dtype="d")
                den += np.sum(truth**2, axis=1, dtype="d")
            rows[group] = {
                "series": float(100 * np.sqrt(num.sum() / den.sum())),
                "frames": (100 * np.sqrt(num / den)).tolist(),
            }
        if name == "projection":
            gram = f.astype("d") @ f.T
            frame_norm = np.sqrt(((S @ gram) * S.conj()).real.sum(1))
            report["frame_norm_pct_of_peak"] = (
                100 * frame_norm / frame_norm.max()
            ).tolist()
        report[name] = rows
        print(name, {k: r["series"] for k, r in rows.items()}, flush=True)
    (R / "regions.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    study()
