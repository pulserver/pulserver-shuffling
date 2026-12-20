"""Convergence of the clinical EPG stream, changing only retained order count."""

import json
from pathlib import Path

import numpy as np
from fse_history import EpgEngine, TissueProperties, scanner, scanner_stream, torch

R = Path("results")
if __name__ == "__main__":
    obj = np.load(R / "fse_clinical_history.npz")
    timeline, _, stream, n = scanner_stream(Path("fixture2.seq"), 0.001)
    level = np.flatnonzero(np.isclose(scanner._LEVELS, 1.0)).item()
    description = scanner._description(stream, np.full((1, n), level), "cpu")
    tissue = TissueProperties(
        t1_ms=1000 * obj["pairs"][:, 0], t2_ms=1000 * obj["pairs"][:, 1]
    )
    ref = obj["carry"].reshape(-1, 3)
    records = []
    for count in [64, 160, 320, 540, 800, 1080]:
        s = (
            EpgEngine()
            .simulate(
                description,
                tissue,
                nstates=count,
                record="all",
                device=torch.device("cpu"),
            )
            .signal.numpy()
            .conj()
            .T
        )
        rec = dict(
            count=count,
            complex=(
                np.linalg.norm(s - ref, axis=0) / np.linalg.norm(ref, axis=0)
            ).tolist(),
            magnitude=(
                np.linalg.norm(abs(s) - abs(ref), axis=0) / np.linalg.norm(ref, axis=0)
            ).tolist(),
        )
        records.append(rec)
        print(rec, flush=True)
        (R / "states.json").write_text(json.dumps(records, indent=2))
