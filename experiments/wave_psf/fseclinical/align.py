"""Express all signals at sample 210 of the readout for independent forward simulation."""

import json
from pathlib import Path

import numpy as np
from fse_history import scanner_stream

R = Path("results")
if __name__ == "__main__":
    timeline, _, _, _ = scanner_stream(Path("fixture2.seq"), 0.001)
    d = np.load(R / "fse_clinical_history.npz")
    off = (210 - timeline.readouts.echo) * 4.0e-6
    factor = np.exp(-off[:, None] / d["pairs"][:, 1]).reshape(d["carry"].shape)
    arms = {k: d[k] * factor for k in ("carry", "spoil_all", "spoil_transverse")}
    arms["basis_fixed_point"] = d["basis_fixed_point"]
    row = {}
    for k, s in arms.items():
        ref = arms["carry"]
        row[k] = [
            float(np.linalg.norm((s - ref)[:, :, i]) / np.linalg.norm(ref[:, :, i]))
            for i in range(3)
        ]
    row["offset_s"] = [float(off.min()), float(off.max())]
    print(row, flush=True)
    (R / "aligned.json").write_text(json.dumps(row, indent=2))
    np.savez_compressed(R / "aligned.npz", **arms)
