"""Generate offline sequence timings. These settings have no scanner clearance."""

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from acquisitions import fse3d_shuffling, mprage3d_shuffling, pp


def check(
    kind,
    nz,
    rz,
    acs,
    os=2,
    esp=None,
    bw=250000.0,
    amp=0.006,
    cyc=8,
    exc="slab",
    dummy=3,
):
    meta = locals().copy()
    opts = dict(
        n_x=256,
        n_y=256,
        n_z=nz,
        fov_x=0.256,
        fov_y=0.256,
        fov_z=0.001 * nz,
        ry=1,
        rz=rz,
        excitation=exc,
        n_acs_y=acs,
        n_acs_z=24 if acs else 0,
        n_dummy=dummy,
        esp=esp,
        readout_oversampling=float(os),
        readout_bandwidth_hz=bw,
        wave_amplitude=amp,
        wave_cycles=cyc,
    )
    original = pp.make_wave_gradients

    def track(*args, **kwargs):
        v = original(*args, **kwargs)
        meta["peak_mTm"] = [
            float(np.max(abs(np.asarray(g.waveform))) * 1000 / pp.Opts().gamma)
            for g in v[:2]
        ]
        return v

    try:
        with patch.object(pp, "make_wave_gradients", track):
            if kind == "f":
                s = fse3d_shuffling(
                    pp.Opts(), **opts, etl=256, tr=3.2, te=None, flip_modulation="busse"
                )
            else:
                s = mprage3d_shuffling(
                    pp.Opts(), **opts, tr=2.5, ti=0.0248, flip_angle_deg=9
                )
        lab = s.evaluate_labels(evolution="adc")
        n = len(lab["LIN"])
        ref = int(np.sum(lab.get("REF", 0)))
        dur = float(s.duration()[0])
        D = {k: np.asarray(v).ravel()[0] for k, v in s.definitions.items()}
        adc = s.adc_times()[0]
        meta.update(
            timing_ok=bool(s.check_timing()[0]),
            imaging=n - ref,
            reference=ref,
            imaging_trains=(n - ref) / 256,
            R=256 * nz / (n - ref),
            esp_ms=float(D["EchoSpacing"]) * 1000,
            te_ms=float(D["TE"]) * 1000,
            duration_s=dur,
            dwell_us=float(adc[1] - adc[0]) * 1e6,
        )
        for k in ["TI", "StartupEchoes", "EffectiveEchoTime"]:
            if k in D:
                meta[k] = float(D[k])
    except Exception as e:
        meta["error"] = repr(e)[:320]
    print(meta, flush=True)
    return meta


if __name__ == "__main__":
    out = Path("results")
    out.mkdir(exist_ok=True)
    rows = []
    candidates = [
        ("m", 256, 8, 0, 6, 0.0084, 303030.0, 0.027, 5, "nonselective"),
        ("f", 256, 5, 0, 2, 0.00432, 303030.0, 0.022, 2, "nonselective"),
        ("m", 256, 8, 0, 2, 0.0084, 100000.0, 0.027, 5, "nonselective"),
        ("m", 256, 8, 0),
        ("f", 256, 4, 0),
    ]
    for nz, width in [(256, 0), (176, 0), (176, 32)]:
        candidates += [
            ("m", nz, 8, width, 2, 0.0084, 125000.0, 0.027, 5, "nonselective"),
            ("f", nz, 5, width, 2, None, 250000.0, 0.022, 2, "nonselective"),
        ]
    for args in candidates:
        rows.append(check(*args))
        (out / "timing.json").write_text(json.dumps(rows, indent=2))
