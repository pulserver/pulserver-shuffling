"""Duration, event-count and encoding checks on generated sequences."""

import json
import tempfile
from pathlib import Path

import numpy as np
import pypulseqpp as pp
from pulserver import ir
from pulserver_shuffling.apps.mprage3d_shuffling import mprage3d_shuffling
from pypulseqpp.sequences.sequence.gre3D_sequence import gre3d


def check(seq, lines):
    assert seq.check_timing()[0]
    with tempfile.TemporaryDirectory() as work:
        path = Path(work) / "test.seq"
        pp.io.write(seq, path)
        ir.convert(path, pp.Opts())
        seq = pp.io.read(path)
    assert seq.check_timing()[0]
    lab = seq.evaluate_labels(evolution="adc")
    assert len(lab["LIN"]) == len(set(zip(lab["LIN"], lab["PAR"]))) == lines
    assert not np.any(lab.get("REF", 0))
    return {"lines": lines, "duration_s": float(seq.duration()[0])}


def main():
    report = {}
    for dummy in [0, 16]:
        g = gre3d(
            pp.Opts(),
            fov_x=0.256,
            fov_y=0.256,
            fov_z=0.176,
            n_x=48,
            n_y=32,
            n_z=24,
            flip_angle_deg=1,
            excitation="nonselective",
            n_dummy=dummy,
            elliptical_sampling=False,
            n_acs_y=0,
            n_acs_z=0,
            readout_oversampling=1,
            readout_bandwidth_hz=250000,
            tr=0.0085,
        )
        report[f"GRE_{dummy}"] = check(g, 768)
        print(report, flush=True)
    for nz, rz, nd, n in [
        (256, 8, 0, 32),
        (256, 8, 3, 32),
        (256, 10, 3, 26),
        (176, 7, 3, 26),
    ]:
        s = mprage3d_shuffling(
            pp.Opts(),
            n_x=256,
            n_y=256,
            n_z=nz,
            fov_x=0.256,
            fov_y=0.256,
            fov_z=nz * 0.001,
            ry=1,
            rz=rz,
            excitation="nonselective",
            n_acs_y=0,
            n_acs_z=0,
            n_dummy=nd,
            esp=0.0084,
            readout_oversampling=1200 / 256,
            readout_bandwidth_hz=250000,
            wave_amplitude=0.027,
            wave_cycles=5,
            tr=2.5,
            ti=0.0248,
            flip_angle_deg=9,
        )
        report[f"MP_{nz}_{rz}_{nd}"] = check(s, n * 256)
        print(report, flush=True)
    Path("timing.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
