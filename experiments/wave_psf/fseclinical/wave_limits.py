"""Measure the designed gradients in serialized Wave MPRAGE blocks."""

import json
import tempfile
from pathlib import Path

import numpy as np
import pypulseqpp as pp
from pulserver_shuffling.apps.mprage3d_shuffling import mprage3d_shuffling


def inspect(s, opts):
    for i in range(1, s.num_blocks + 1):
        block = s.get_block(i)
        if block.adc is not None:
            v = np.array([block.gy.waveform, block.gz.waveform]) / opts.gamma
            return {
                "adc_samples": int(block.adc.num_samples),
                "duration_s": float(s.duration()[0]),
                "peak_mTm": (1000 * abs(v).max(axis=1)).tolist(),
                "slew_Tms": (
                    abs(np.diff(v, axis=1)).max(axis=1) / opts.grad_raster_time
                ).tolist(),
            }
    raise ValueError("Missing ADC")


def main():
    report = {}
    for slew, n in [
        (170, 1200),
        (200, 1200),
        (200, 1220),
        (200, 1240),
        (200, 1250),
        (200, 1260),
        (200, 1280),
    ]:
        key = f"{slew}_{n}"
        opts = pp.Opts() if slew == 170 else pp.Opts(max_slew=slew, slew_unit="T/m/s")
        try:
            s = mprage3d_shuffling(
                opts,
                n_x=256,
                n_y=256,
                n_z=176,
                fov_x=0.256,
                fov_y=0.256,
                fov_z=0.176,
                ry=1,
                rz=7,
                excitation="nonselective",
                n_acs_y=0,
                n_acs_z=0,
                n_dummy=3,
                esp=0.0084,
                readout_oversampling=n / 256,
                readout_bandwidth_hz=250000,
                wave_amplitude=0.027,
                wave_cycles=5,
                tr=2.5,
                ti=0.0248,
                flip_angle_deg=9,
            )
            ok, reason = s.check_timing()
            if not ok:
                raise ValueError(str(reason)[:260])
            with tempfile.TemporaryDirectory() as work:
                path = Path(work) / "amplitude.seq"
                pp.io.write(s, path)
                report[key] = inspect(pp.io.read(path), opts)
        except ValueError as exc:
            report[key] = {"reason": str(exc)}
        print(key, report[key], flush=True)
    ref = np.load("target/results/train2.npz")["wave"]
    derived = (
        abs(np.diff(ref, axis=0)).max(axis=0)[::-1] * 1000 / (4.0e-6 * pp.Opts().gamma)
    )
    np.testing.assert_allclose(report["170_1200"]["peak_mTm"], derived, atol=0.01)
    Path("wave_limits.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
