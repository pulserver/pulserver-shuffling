"""Measure physical shot intervals before and after Pulseq serialization."""

import json
import tempfile
from pathlib import Path

import numpy as np
import pypulseqpp as pp


def clock(s):
    t = s.rf_times()[0]
    tr = float(np.asarray(s.definitions["TR"]).ravel()[0])
    return dict(
        n=len(t),
        declared=tr,
        rf_us=np.unique(np.round(np.diff(t) * 1e6, 3)).tolist(),
        duration=s.duration()[0],
        duration_per_shot=s.duration()[0] / len(t),
        timing_ok=bool(s.check_timing()[0]),
    )


def main():
    rows = []
    for exc in ["slab", "nonselective"]:
        for amp in [0.006, 0.0]:
            for mod in ["constant", "busse"]:
                s = pp.sequences.fse3D_sequence(
                    pp.Opts(),
                    n_x=256,
                    n_y=256,
                    n_z=176,
                    fov_x=0.256,
                    fov_y=0.256,
                    fov_z=0.176,
                    n_acs_y=24,
                    n_acs_z=16,
                    ry=4,
                    rz=4,
                    n_dummy=3,
                    wave_amplitude=amp,
                    wave_cycles=8,
                    readout_oversampling=2.0,
                    readout_bandwidth_hz=250000.0,
                    etl=60,
                    te=None,
                    tr=2.5,
                    excitation=exc,
                    flip_modulation=mod,
                )
                with tempfile.TemporaryDirectory() as td:
                    p = Path(td) / "tmp.seq"
                    pp.io.write(s, p)
                    entry = dict(
                        excitation=exc,
                        modulation=mod,
                        wave=amp,
                        generated=clock(s),
                        serialized=clock(pp.io.read(p)),
                    )
                    rows.append(entry)
                    print(entry, flush=True)
                    Path("results").mkdir(exist_ok=True)
                    Path("results/clock.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
