"""Generate the actual sequence. Keep metadata and trajectories small for replay."""

import json
from pathlib import Path

import basis
import numpy as np
from acquisitions import fse3d_shuffling, pp
from pulserver import ir
from pulserver.proxy import SequenceTable

R = Path("results")
R.mkdir(exist_ok=True)


def generate(cycles=2, amp=0.022):
    s = fse3d_shuffling(
        pp.Opts(),
        n_x=256,
        n_y=256,
        n_z=176,
        fov_x=0.256,
        fov_y=0.256,
        fov_z=0.176,
        ry=1,
        rz=5,
        excitation="nonselective",
        n_acs_y=0,
        n_acs_z=0,
        n_dummy=3,
        esp=0.00432,
        readout_oversampling=420 / 256,
        readout_bandwidth_hz=250000.0,
        wave_amplitude=amp,
        wave_cycles=cycles,
        etl=256,
        tr=3.2,
        te=None,
        flip_modulation="busse",
    )
    assert s.check_timing()[0]
    p = Path(f"fixture{cycles}.seq")
    pp.io.write(s, p)
    ir.convert(p, pp.Opts())
    tab = SequenceTable.read(p)
    s = pp.io.read(p)
    lab = s.evaluate_labels(evolution="adc")
    t, z, y = [np.asarray(lab[k], int) for k in ["ECO", "PAR", "LIN"]]
    assert len(t) == 9216 and len(set(zip(z, y))) == len(t)
    np.testing.assert_array_equal(t, np.tile(np.arange(256), 36))
    assert not np.any(lab.get("REF", 0))
    k = np.empty((len(t), 3, 420), dtype=float)
    for i in range(len(t)):
        k[i] = tab.readout_k(i)
    k[:, 1] -= (y[:, None] - 128) / 0.256
    k[:, 2] -= (z[:, None] - 88) / 0.176
    k[:, 0] -= (np.arange(420) - 210) / 0.420
    dev = float(np.ptp(k, axis=0).max())
    k0 = float(k[:, 0].mean())
    print(
        "deviation",
        np.ptp(k, axis=0).max(1),
        np.ptp(k[:, 0]),
        k[0, 0, ::50],
        k[-1, 0, ::50],
        flush=True,
    )
    assert dev < 0.02 and np.ptp(k[:, 0]) < 0.02
    kx_echo = k[:256, 0].mean(1)
    assert np.max(abs(k[:, 0] - kx_echo[t, None])) < 0.0002
    wave = k[:, [2, 1]].mean(axis=0).T
    pulses, echoes, startup, tr = basis._train("fse", s)
    flips, phases = np.array([basis._rotation(rf) for _, rf in pulses]).T
    times = np.array([v[0] for v in pulses])
    te, rx = np.array(echoes).T
    first = np.asarray(s.adc_times()[0]).reshape(len(t), 420)
    rf = s.rf_times()[0]
    np.testing.assert_allclose(np.diff(rf), 3.2, atol=2.0e-8)
    np.testing.assert_allclose(
        first[:, 210] - np.repeat(rf[3:], 256), te[startup:][t], atol=2.0e-8
    )
    meta = dict(
        cycles=cycles,
        amp=amp,
        lines=len(t),
        k0=k0,
        scatter=dev,
        peak=np.max(abs(wave), axis=0).tolist(),
        duration=s.duration()[0],
        tr=tr,
        startup=startup,
        times_ms=(1000 * te[[startup, startup + 127, -1]]).tolist(),
        flips_deg=np.rad2deg(flips[[0, 1, 7, 134, 262]]).tolist(),
    )
    print(meta, flush=True)
    np.savez(
        R / f"train{cycles}.npz",
        t=t,
        z=z,
        y=y,
        wave=wave,
        k0=k0,
        kx_echo=kx_echo,
        flips=flips,
        phases=phases,
        times=times,
        te=te,
        rx=rx,
        tr=tr,
        startup=startup,
    )
    return meta


if __name__ == "__main__":
    rows = []
    for c in [2, 5, 8]:
        rows.append(generate(c))
        (R / "protocol.json").write_text(json.dumps(rows, indent=2))
