"""Generate and validate the calibration schedule used before the 256-cube experiment."""

from pathlib import Path

import numpy as np

from basis import _rotation


def build():
    import pypulseqpp as pp
    from pulserver import ir
    from pulserver.proxy import SequenceTable
    from pypulseqpp.sequences.sequence.gre3D_sequence import gre3d

    opts = pp.Opts(max_slew=200, slew_unit="T/m/s")
    g = gre3d(
        opts,
        n_x=48,
        n_y=32,
        n_z=32,
        fov_x=0.256,
        fov_y=0.256,
        fov_z=0.256,
        tr=0.0019,
        flip_angle_deg=1,
        excitation="nonselective",
        n_dummy=16,
        elliptical_sampling=False,
        n_acs_y=0,
        n_acs_z=0,
        readout_oversampling=1,
        readout_bandwidth_hz=250000,
    )
    assert g.check_timing()[0]
    p = Path("gre.seq")
    pp.io.write(g, p)
    ir.convert(p, opts)
    g = pp.io.read(p)
    assert g.check_timing()[0]
    tab = SequenceTable.read(p)
    l = g.evaluate_labels(evolution="adc")
    z, y = l["PAR"], l["LIN"]
    assert len(set(zip(z, y))) == len(z) == 1024
    k = np.stack([tab.readout_k(j) for j in range(len(z))]) * 0.256
    coords = np.stack(
        np.broadcast_arrays(np.arange(48) - 23.5, y[:, None] - 16, z[:, None] - 16),
        axis=1,
    )
    np.testing.assert_allclose(k, coords, atol=0.0001)
    t = 0
    tx = []
    delta = []
    flip = []
    phases = []
    for i in range(1, g.num_blocks + 1):
        b = g.get_block(i)
        if b.rf:
            tx.append(t + b.rf.delay + b.rf.center)
            a, phi = _rotation(b.rf)
            flip.append(a)
        if b.adc is not None:
            delta.append(t + b.adc.delay + (np.arange(48) + 0.5) * b.adc.dwell - tx[-1])
            phases.append(phi - b.adc.phase_offset)
        t += b.block_duration
    assert len(tx) == 1040 and len(delta) == 1024
    np.testing.assert_allclose(np.exp(1j * np.array(phases)), 1, atol=2e-5)
    np.testing.assert_allclose(flip, np.deg2rad(1), atol=1.0e-7)
    np.testing.assert_allclose(np.diff(tx), 0.0019, atol=1.0e-9)
    np.testing.assert_allclose(
        delta, np.broadcast_to(delta[0], (1024, 48)), atol=1.0e-9
    )
    np.testing.assert_allclose(t, 1.976)
    np.savez(
        "results/gre.npz",
        z=z,
        y=y,
        te=delta[0],
        tx=tx,
        flip=flip,
        phase=phases,
        duration=t,
        kx=k[0, 0],
    )
    print(t, delta[0][24], k[0, 0, 24])


def evolution(pts):
    g = np.load("results/gre.npz")
    t1, t2 = pts.T
    z = np.ones_like(t1)
    seq = []
    for theta, dt in zip(g["flip"], np.diff(np.r_[g["tx"], g["duration"]])):
        seq.append(z * np.sin(theta))
        z = 1 + (z * np.cos(theta) - 1) * np.exp(-dt / t1)
    # Ideal transverse spoiling, including dummy excitations. Return Z at sequence end.
    s = np.array(seq)[-len(g["y"]) :, None, :] * np.exp(-g["te"][None, :, None] / t2)
    return s * np.exp(-1j * g["phase"][:, None, None]), z


if __name__ == "__main__":
    build()
