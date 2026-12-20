"""Generate and play offline Wave readouts. Apply gain only to Wave lobes and physical delays through the scanner GIRF."""

import sys
from contextlib import nullcontext
from functools import partial
from pathlib import Path
from unittest.mock import patch

import ismrmrd
import numpy as np
import pypulseqpp as pp
from brain import phantom
from interval_test import account_for_unsampled_echoes
from pulserver import ir
from pulserver.proxy import SequenceTable, enrich_acquisition
from pulserver_shuffling.apps.fse3d_shuffling import fse3d_shuffling
from pulserver_shuffling.apps.mprage3d_shuffling import mprage3d_shuffling
from pulserver_virtual_scanner import Girf
from pulserver_virtual_scanner import _fourier as engine

P = Path("out")
P.mkdir(exist_ok=True)
GAIN = {"y": 1.04, "z": 0.96}
DELAY = {"y": 8, "z": 14}


def prescribed(name, ny=48, clinical=False, cycles=2, amp=0.0015):
    x, y, z, dx, bw = (
        (256, 256, 176, 0.001, 250000.0) if clinical else (64, 64, 12, 0.004, 25000.0)
    )
    opts = dict(
        n_x=x,
        n_y=y,
        n_z=z,
        fov_x=x * dx,
        fov_y=y * dx,
        fov_z=z * dx,
        n_dummy=3,
        excitation="slab" if clinical else "nonselective",
        n_acs_y=ny,
        n_acs_z=24 if clinical else 12,
        readout_bandwidth_hz=bw,
        wave_amplitude=amp,
        wave_cycles=cycles,
        readout_oversampling=2.0,
    )
    if name == "g":
        return pp.sequences.gre3D_sequence(
            pp.Opts(),
            **opts,
            ry=y,
            rz=z,
            flip_angle_deg=1.0,
            elliptical_sampling=False,
            tr=None if clinical else 0.010,
        )
    if name == "f":
        return fse3d_shuffling(
            pp.Opts(),
            **opts,
            ry=2 if clinical else 1,
            rz=2,
            etl=60 if clinical else 12,
            te=None,
            tr=2.5,
            flip_modulation="busse",
        )
    return mprage3d_shuffling(
        pp.Opts(),
        **opts,
        ry=2 if clinical else 1,
        rz=2,
        ti=0.90 if clinical else 0.55,
        tr=2.5,
        flip_angle_deg=9 if clinical else 12,
    )


def build(key):
    name = key[0]
    original = pp.make_wave_gradients

    def injected(*args, **kw):
        a, b, peak = original(*args, **kw)
        return (
            pp.scale_grad(a, GAIN[a.channel]),
            pp.scale_grad(b, GAIN[b.channel]),
            peak,
        )

    with (
        patch.object(pp, "make_wave_gradients", injected)
        if key.endswith("1")
        else nullcontext()
    ):
        s = prescribed("g" if name == "p" else name, 48 if name == "g" else 32)
    assert s.check_timing()[0]
    p = P / (key + ".seq")
    pp.io.write(s, p)
    ir.convert(p, pp.Opts())
    table = SequenceTable.read(p)
    lab = s.evaluate_labels(evolution="adc")
    mask = lab["REF"].astype(bool)
    rows = np.stack(
        (lab.get("ECO", np.zeros(len(mask), int)), lab["PAR"], lab["LIN"]), axis=1
    )
    ks = np.stack([table.readout_k(i).T for i in range(len(rows))])
    dur = s.duration()[0]
    dwell = np.diff(s.adc_times()[0][:2])[0] * 1.0e6
    print(
        key,
        "dwell us",
        dwell,
        "time",
        dur,
        "ref",
        mask.sum(),
        "main",
        (~mask).sum(),
        "origin",
        table.grid_offset_m(0),
        flush=True,
    )
    wave = ks[:, :, [2, 1]] - (rows[:, None, 1:] - [6, 32]) / [0.048, 0.256]
    assert abs(wave[mask]).max() < 0.005
    assert np.ptp(wave[~mask], axis=0).max() < 0.005
    return p, table, rows, ks, mask, wave[~mask].mean(0), dur, dwell


def run(key, t):
    p, table, rows, ks, mask, wave, dur, dwell = build(key)
    impulse = np.zeros((15, 3))
    impulse[0, 0] = impulse[DELAY["y"], 1] = impulse[DELAY["z"], 2] = 1.0e6
    girf = Girf(impulse, dt_s=1.0e-6) if key.endswith("1") else None
    with (
        patch.object(
            engine, "FourierPlayer", partial(engine.FourierPlayer, tolerance=1.0e-4)
        ),
        account_for_unsampled_echoes() if key[0] == "f" else nullcontext(),
    ):
        raw = np.array(engine.simulate(p, t, device="cpu", girf=girf))
    assert len(raw) == len(rows)
    for i, line in enumerate(raw):
        a = ismrmrd.Acquisition.from_array(line.copy())
        enrich_acquisition(a, table, i)
        assert (
            a.idx.contrast,
            a.idx.kspace_encode_step_2,
            a.idx.kspace_encode_step_1,
        ) == tuple(rows[i])
        assert bool(a.isFlagSet(ismrmrd.ACQ_IS_PARALLEL_CALIBRATION)) == mask[i]
    np.savez(
        P / (key + ".npz"),
        rows=rows,
        k=ks,
        mask=mask,
        wave=wave,
        data=raw,
        dur=dur,
        dwell=dwell,
    )


if __name__ == "__main__":
    t, _ = phantom()
    for key in sys.argv[1:] or ["g0", "g1", "p0", "p1", "f0", "f1", "m0", "m1"]:
        run(key, t)
