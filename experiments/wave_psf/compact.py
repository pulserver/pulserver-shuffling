"""Generate two independent GRE scans with only eligible wave-on lines."""

import json
from functools import partial
from unittest.mock import patch

import numpy as np
import pypulseqpp as pp
from acquisitions import DELAY, GAIN, Girf, P, engine, ismrmrd, phantom
from fit import estimate
from phases import correction
from pulserver import ir
from pulserver.proxy import SequenceTable, enrich_acquisition


def scan(clinical, on, perturb=False):
    nx, ny, nz, dx, bw = (
        (256, 256, 176, 0.001, 250000.0) if clinical else (64, 64, 12, 0.004, 25000.0)
    )
    width, depth = (8, 8) if on else (32, 24 if clinical else 12)
    views = [
        (y, z)
        for y in range((ny - width) // 2, (ny + width) // 2)
        for z in range((nz - depth) // 2, (nz + depth) // 2)
    ]
    original = pp.make_wave_gradients

    def gradients(*args, **kw):
        a, b, peak = original(*args, **kw)
        if perturb and on:
            a, b = pp.scale_grad(a, GAIN[a.channel]), pp.scale_grad(b, GAIN[b.channel])
        return a, b, peak

    with (
        patch.object(pp, "make_cartesian_plane_sampling", return_value=([], views)),
        patch.object(pp, "make_wave_gradients", gradients),
    ):
        s = pp.sequences.gre3D_sequence(
            pp.Opts(),
            n_x=nx,
            n_y=ny,
            n_z=nz,
            fov_x=dx * nx,
            fov_y=dx * ny,
            fov_z=dx * nz,
            n_dummy=3,
            flip_angle_deg=1.0,
            excitation="slab" if clinical else "nonselective",
            n_acs_y=0,
            n_acs_z=0,
            readout_bandwidth_hz=bw,
            wave_amplitude=(0.006 if clinical else 0.0015) if on else 0.0,
            wave_cycles=8 if clinical else 2,
            readout_oversampling=2.0,
            tr=None if clinical else 0.010,
        )
    assert s.check_timing()[0]
    p = P / f"compact_{int(clinical)}_{int(on)}_{int(perturb)}.seq"
    pp.io.write(s, p)
    ir.convert(p, pp.Opts())
    tab = SequenceTable.read(p)
    lab = s.evaluate_labels(evolution="adc")
    assert list(zip(lab["LIN"], lab["PAR"])) == views
    return p, tab, views, float(s.duration()[0]), float(s.definitions["TE"][0])


def main():
    t, _ = phantom()
    results = {}
    for clinical in [True, False]:
        off, on = scan(clinical, False), scan(clinical, True)
        assert abs(off[4] - on[4]) < 1.0e-7
        index = {p: i for i, p in enumerate(off[2])}
        diff = np.stack(
            [
                (on[1].readout_k(i) - off[1].readout_k(index[p])).T
                for i, p in enumerate(on[2])
            ]
        )
        assert np.max(abs(diff[:, :, 0])) < 0.005 and np.ptp(diff, axis=0).max() < 0.005
        nom = diff.mean(0)[:, [2, 1]]
        expected = (
            np.load(P / "clinical_g8_32.npy")
            if clinical
            else np.load(P / "p0.npz")["wave"]
        )
        np.testing.assert_allclose(nom, expected, atol=0.005)
        print(
            "clinical", clinical, "duration", off[3] + on[3], "TE", off[4], flush=True
        )
        results["1mm" if clinical else "4mm"] = dict(
            duration=off[3] + on[3], te=off[4], off=len(off[2]), on=len(on[2])
        )
        if clinical:
            continue
        taps = np.zeros((15, 3))
        taps[0, 0] = taps[DELAY["y"], 1] = taps[DELAY["z"], 2] = 1.0e6
        for mode in [0, 1]:
            vols = []
            for flag, program in enumerate([off, on]):
                path = scan(False, True, True)[0] if flag and mode else program[0]
                with patch.object(
                    engine,
                    "FourierPlayer",
                    partial(engine.FourierPlayer, tolerance=1.0e-4),
                ):
                    raw = engine.simulate(
                        path,
                        t,
                        device="cpu",
                        girf=Girf(taps, dt_s=1.0e-6) if mode else None,
                    )
                v = np.zeros((12, 12, 64, 128), "F")
                for i, ((y, z), line) in enumerate(zip(program[2], raw, strict=True)):
                    a = ismrmrd.Acquisition.from_array(line.copy())
                    enrich_acquisition(a, program[1], i)
                    v[:, z, y] = a.data
                vols.append(v)
            r = estimate(*vols, nom, (0.048, 0.256))
            for _ in range(2):
                r = estimate(vols[0], vols[1] * correction(nom, r), nom, (0.048, 0.256))
            results[str(mode)] = r
            np.save(P / f"compact_mapsource{mode}.npy", vols[0])
            print(mode, r, flush=True)
    (P / "compact.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
