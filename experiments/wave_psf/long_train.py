"""Signal-only projections under the two faster 256-readout prescriptions."""

import json
import tempfile
from pathlib import Path

import numpy as np
from pulserver import ir
from pulserver.proxy import SequenceTable
from pulserver_virtual_scanner import BrainWeb

from acquisitions import fse3d_shuffling, mprage3d_shuffling, pp
from attribution import P, R, nrmse, signal, train, wide


def prepare(name):
    isf = name == "fse"
    n = 420 if isf else 1200
    opts = dict(
        n_x=256,
        n_y=256,
        n_z=256,
        fov_x=0.256,
        fov_y=0.256,
        fov_z=0.256,
        ry=1,
        rz=5 if isf else 8,
        excitation="nonselective",
        n_acs_y=0,
        n_acs_z=0,
        n_dummy=3,
        esp=0.00432 if isf else 0.0084,
        readout_oversampling=n / 256,
        readout_bandwidth_hz=250000.0,
        wave_amplitude=0.022 if isf else 0.027,
        wave_cycles=2 if isf else 5,
    )
    if isf:
        s = fse3d_shuffling(
            pp.Opts(), **opts, etl=256, tr=3.2, te=None, flip_modulation="busse"
        )
    else:
        s = mprage3d_shuffling(pp.Opts(), **opts, tr=2.5, ti=0.0248, flip_angle_deg=9)
    assert s.check_timing()[0]
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "study.seq"
        pp.io.write(s, path)
        ir.convert(path, pp.Opts())
        tab = SequenceTable.read(path)
        lab = s.evaluate_labels(evolution="adc")
        assert len(lab["LIN"]) == (13312 if isf else 8192)
        k = []
        for i in np.linspace(0, len(lab["LIN"]) - 1, 15).astype(int):
            z, y = lab["PAR"][i], lab["LIN"][i]
            k.append(
                tab.readout_k(int(i)).T[:, [2, 1]] - (np.array([z, y]) - 128) / 0.256
            )
        assert np.ptp(k, axis=0).max() < 0.005
        k = np.mean(k, axis=0)
        assert len(k) == n
        margin = np.ceil(abs(k).max(0) * 0.256).astype(int)
        s = pp.io.read(path)
    return s, n, k, margin


def run(name):
    s, n, k, margin = prepare(name)
    o = np.load(P / "object.npz")
    t = signal(name, s, o["pairs"])
    b = BrainWeb(directory=Path("data"), susceptibility=False)
    slab = b.fractions[110, ::-1, ::-1, 1:4].copy()
    slab[..., 1] += b.fractions[110, ::-1, ::-1, 8]
    f = slab * np.array([1.0, 0.86, 0.77])
    result = dict(n=n, margin_zy=margin.tolist())
    for method, points in [("original", train), ("extended", wide)]:
        bank = signal(name, s, points)
        U, sv, _ = np.linalg.svd(
            bank / np.linalg.norm(bank, axis=0), full_matrices=False
        )
        U = U[:, :4]
        target = np.einsum("rt,yxt->ryx", U.conj().T @ t, f)
        stat = []
        for r in range(1, 5):
            proj = U[:, :r] @ (U[:, :r].conj().T @ t)
            stat.append(
                dict(
                    tissue=[nrmse(u, v) for u, v in zip(proj.T, t.T)],
                    slice=nrmse(proj @ f.reshape(-1, 3).T, t @ f.reshape(-1, 3).T),
                )
            )
        result[method] = stat
        np.savez_compressed(
            R / f"{name}_{method}_long.npz", target=target, U=U, S=t, sv=sv, k=k
        )
    print(name, result, flush=True)
    (R / f"{name}_long.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    run("fse")
    run("mprage")
