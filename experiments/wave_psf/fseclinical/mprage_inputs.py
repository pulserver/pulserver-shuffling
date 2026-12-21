"""Generate and inspect the serialized clinical MPRAGE fixture."""

import json
from pathlib import Path

import numpy as np
import pypulseqpp as pp
from pulserver import ir
from pulserver.proxy import SequenceTable

import basis
import spoiled


def training_points():
    return [
        (t1, t2) for t1 in [0.65, 0.8, 1.0, 1.2, 1.4, 1.6] for t2 in [0.05, 0.075, 0.1]
    ] + [(t1, t2) for t1 in [3.5, 4.0, 4.5, 5.0] for t2 in [1.5, 2.0, 2.5]]


def build(*, rz=8, shots=22, cube=False):
    from pulserver_shuffling.apps.mprage3d_shuffling import mprage3d_shuffling

    nz, nx = (256, 1260) if cube else (176, 1200)
    opts = pp.Opts(max_slew=200, slew_unit="T/m/s") if cube else pp.Opts()
    s = mprage3d_shuffling(
        opts,
        n_x=256,
        n_y=256,
        n_z=nz,
        fov_x=0.256,
        fov_y=0.256,
        fov_z=(nz * 0.001),
        ry=1,
        rz=rz,
        excitation="nonselective",
        n_acs_y=0,
        n_acs_z=0,
        n_dummy=3,
        esp=0.0084,
        readout_oversampling=nx / 256,
        readout_bandwidth_hz=250000.0,
        wave_amplitude=0.027,
        wave_cycles=5,
        tr=2.5,
        ti=0.0248,
        flip_angle_deg=9,
    )
    assert s.check_timing()[0]
    p = Path("mp.seq")
    pp.io.write(s, p)
    ir.convert(p, opts)
    s = pp.io.read(p)
    tab = SequenceTable.read(p)
    labels = s.evaluate_labels(evolution="adc")
    t, z, y = [np.asarray(labels[k], int) for k in ("ECO", "PAR", "LIN")]
    print(len(t), s.duration()[0], s.definitions, flush=True)
    assert np.isclose(s.duration()[0], 2.5 * (3 + shots))
    assert len(set(zip(z, y))) == len(t) == 256 * shots
    np.testing.assert_array_equal(t, np.tile(np.arange(256), shots))
    assert not np.any(labels.get("REF", 0))
    k = np.stack([tab.readout_k(j) for j in range(len(t))]).astype("d")
    k[:, 1] -= (y[:, None] - 128) / 0.256
    k[:, 2] -= (z[:, None] - nz // 2) / (nz * 0.001)
    k[:, 0] -= (np.arange(nx) - nx // 2) / (nx * 0.001)
    print(
        "motion", np.ptp(k, axis=0).max(1), np.ptp(k[:, 0]), k[:, 0].mean(), flush=True
    )
    assert np.ptp(k, axis=0).max() < 0.005 and np.ptp(k[:, 0]) < 0.005
    wave = k[:, [2, 1]].mean(0).T
    k0 = k[:, 0].mean()
    if cube:
        from check_grad import check
        from wave_limits import inspect

        assert s.check_timing()[0]
        info = inspect(s, opts)
        first = s.get_block(1).rf
        assert first.use == "inversion"
        info["inversion_center_s"] = float(first.delay + first.center)
        derived = abs(np.diff(wave, axis=0)).max(0)[::-1] * 1000 / (4.0e-6 * opts.gamma)
        info["integral"] = check(s, wave)
        assert max(a["max_error"] for a in info["integral"]) < 1.0e-5
        np.testing.assert_allclose(
            [a["max_gradient"] for a in info["integral"]][::-1],
            derived * opts.gamma / 1000,
            rtol=1e-7,
        )
        info["adc_peak"] = derived.tolist()
        Path("results/limits.json").write_text(json.dumps(info, indent=2))
    pulses, echoes, _start, tr = basis._train("mprage", s)
    flips, ph = np.array([basis._rotation(r) for _, r in pulses[1:]]).T
    tx = np.array([t for t, r in pulses[1:]])
    adc, rx = np.array(echoes).T
    te = adc - tx
    np.testing.assert_allclose(np.exp(1j * ph), np.exp(1j * rx), atol=2.0e-5)
    np.testing.assert_allclose(
        np.exp(1j * np.diff(ph, 2)), np.exp(1j * np.deg2rad(117)), atol=2.0e-5
    )
    print(
        "rf",
        ph[:8],
        rx[:8],
        "TE",
        te.min(),
        te.max(),
        "train",
        tr,
        tx[[0, 128, -1]],
        flush=True,
    )
    np.testing.assert_allclose(np.diff(tx), 0.0084, atol=2.0e-8)
    np.testing.assert_allclose(te, te[0], atol=1.0e-8)
    np.testing.assert_allclose(flips, np.deg2rad(9.0), atol=1.0e-6)
    np.savez(
        "results/train2.npz",
        z=z,
        y=y,
        t=t,
        k0=k0,
        wave=wave,
        tx=tx,
        adc=adc,
        ph=ph,
        rx=rx,
        tr=tr,
        flips=flips,
    )
    points = np.array(
        [[4.3, 2.0], [1.2953240042049061, 0.076], [0.887010731267775, 0.071]]
    )
    train = training_points()
    signals = spoiled.signals(s, np.array(train + points.tolist()))
    bank = signals[:, : len(train)]
    _u, sv, _ = np.linalg.svd(bank / np.linalg.norm(bank, axis=0), full_matrices=False)
    print("sv", sv[:6], signals[[0, 64, 128, -1], -3:], flush=True)
    np.savez(
        "results/signals.npz", points=points, bank=bank, epg=signals[:, -3:], sv=sv
    )
    Path("results/mprage.json").write_text(
        json.dumps(
            {
                "tr": tr,
                "duration": s.duration()[0],
                "TI": tx[0],
                "te": te[0],
                "k0": k0,
                "scatter": np.ptp(k, axis=0).max(1).tolist(),
                "lines": len(t),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    build()
