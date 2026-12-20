"""Timing of the GRE-only control in isolation. No transfer or recovery time."""

import json
from pathlib import Path

from acquisitions import pp

if __name__ == "__main__":
    records = []
    for n in (176, 256):
        s = pp.sequences.gre3D_sequence(
            pp.Opts(),
            n_x=256,
            n_y=256,
            n_z=n,
            fov_x=0.256,
            fov_y=0.256,
            fov_z=n * 0.001,
            ry=256,
            rz=n,
            n_dummy=3,
            excitation="nonselective",
            n_acs_y=32,
            n_acs_z=24,
            flip_angle_deg=1.0,
            elliptical_sampling=False,
            readout_oversampling=2.0,
            tr=None,
        )
        lab = s.evaluate_labels(evolution="adc")
        assert s.check_timing()[0]
        record = dict(
            nz=n,
            ADC=len(lab["LIN"]),
            duration=s.duration()[0],
            unique=len(set(zip(lab["PAR"], lab["LIN"]))),
        )
        print(record)
        records.append(record)
    Path("results/gre_time.json").write_text(json.dumps(records, indent=2))
