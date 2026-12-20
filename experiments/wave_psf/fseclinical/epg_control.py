"""Replay the actual 2-cycle clinical sequence in the virtual scanner's BlochSim engine."""

import json
from pathlib import Path

import numpy as np
from fse_history import epg_signatures, scanner_stream

R = Path("results")
if __name__ == "__main__":
    d = np.load(R / "fse_clinical_history.npz")
    timeline, events, stream, n = scanner_stream(Path("fixture2.seq"), 0.001)
    ref = d["carry"].reshape(-1, 3)
    results = {}
    for periodic in [True, False]:
        s, count = epg_signatures(timeline, stream, n, d["pairs"], periodic)
        results[str(periodic)] = dict(
            events=count,
            error=(
                np.linalg.norm(s - ref, axis=0) / np.linalg.norm(ref, axis=0)
            ).tolist(),
        )
        print(results, flush=True)
        (R / "clinical_epg.json").write_text(json.dumps(results, indent=2))
    exc = np.flatnonzero((stream.kind == 1) & (stream.use == 1))
    np.savez_compressed(R / "clinical_epg.npz", epg=s, reference=ref)
