"""Measure the effect of replacing only CSF by its rank-two projection on A* y.

This diagnostic ends before inversion. It does not bound the error of ADMM.
"""

import json
from pathlib import Path

import numpy as np
from scipy import fft
from scipy.ndimage import distance_transform_edt

from volume import phase
from wave_rx import Wave


def rows(img, seq, z, y):
    # Transform nonempty readout rows and process only 32 kx samples at a time.
    nz = img.shape[0]
    active = np.nonzero(np.any(img != 0, axis=-1))
    w = seq["wave"]
    n = len(w)
    k0 = seq["k0"]
    x = np.arange(256) - 128
    pad = (n - 256) // 2
    ramp = np.exp(-2j * np.pi * k0 * x * 0.001).astype("F")
    b = np.pad(img[active] * ramp, ((0, 0), (pad, pad)))
    a = fft.fftshift(
        fft.fft(
            fft.ifftshift(b, axes=-1),
            axis=-1,
            norm="ortho",
            workers=3,
            overwrite_x=True,
        ),
        axes=-1,
    )
    del b
    out = np.empty((len(z), n), "F")
    for q in range(0, n, 32):
        sl = slice(q, q + 32)
        h = np.zeros((len(w[sl]), nz, 256), "F")
        h[:, active[0], active[1]] = a[:, sl].T
        h *= phase(w[sl], nz)
        data = fft.fftn(
            fft.ifftshift(h, axes=(1, 2)),
            axes=(1, 2),
            norm="ortho",
            workers=3,
            overwrite_x=True,
        )
        out[:, sl] = data[:, z, y].T
        del h, data
    return out


def changes(op, fields, maps):
    mask = op.mask
    seq = op.seq
    z, y = seq["z"] - 128, seq["y"] - 128
    tr = np.load("results/aligned.npz")["carry"][:, :, 0]
    # Replace shot-dependent CSF by a single representable time course.
    mean = tr.mean(0)
    pred = op.U @ (op.U.conj().T @ mean)
    delay = (np.arange(op.N) - op.N // 2) * 4.0e-6
    csfT2 = np.load("results/signals.npz")["points"][0, 1]
    delta = (tr.reshape(-1, 1) * np.exp(-delay / csfT2) - pred[seq["t"], None]).astype(
        "F"
    )
    m = np.zeros(mask.shape, "F")
    for row in maps:
        m[mask] = row
        yield rows(m * fields[0], seq, z, y) * delta


def replace_csf(op, data):
    fields = np.load("fields.npy", mmap_mode="r")
    maps = np.load("rx/32_16_0_true.npy", mmap_mode="r")
    assert len(maps) == op.nc == len(data) == 16
    num = den = 0.0
    for i, change in enumerate(changes(op, fields, maps)):
        num += np.sum(abs(change) ** 2, dtype="d")
        den += np.sum(abs(data[i]) ** 2, dtype="d")
        data[i] -= np.fft.ifftshift(change.T, axes=0)
    value = 100 * np.sqrt(num / den)
    print("Counterfactual raw change (%)", value, flush=True)
    ref = json.loads(Path("../full/csf_drive.json").read_text())
    np.testing.assert_allclose(value, ref["data_change_pct"], rtol=1.0e-5)
    return data


def run():
    if np.load("mask.npy", mmap_mode="r").shape != (256, 256, 256):
        raise ValueError("This control requires the 256-cube experiment")
    mask = np.load("mask.npy")
    fields = np.load("fields.npy", mmap_mode="r")
    tissue = fields[1][mask] + fields[2][mask] > 0.5
    far = (distance_transform_edt(fields[0] < 0.2)[mask] > 3) & tissue
    fluid = fields[0][mask] > 0.8
    fit = np.load("rx/32_16_0_fit.npy", mmap_mode="r")
    maps = np.load("rx/32_16_0_true.npy", mmap_mode="r")
    data = np.load("rx/32_16_0_data.npy", mmap_mode="r")
    sm = np.empty_like(fit[:1])
    sm[:] = fit[:1]
    op = Wave(sm, 2)
    assert np.shares_memory(sm, op.args[-1])
    b = np.zeros((2, op.p), "F")
    db = np.zeros_like(b)

    def energy(x):
        return float(np.sum(abs(x) ** 2, dtype="d"))

    num = den = 0.0
    for i, change in enumerate(changes(op, fields, maps)):
        sm[0] = fit[i]
        num += energy(change)
        den += energy(data[i])
        for x, d in [(b, data[i]), (db, change)]:
            v = np.ascontiguousarray(np.fft.ifftshift(d.T, axes=0)[None])
            x += op.apply(1, y=v)
            del v
        print(i, flush=True)
    stats = {"data_change_pct": 100 * np.sqrt(num / den), "far_count": int(far.sum())}
    for name, ids in [("all", slice(None)), ("far", far), ("csf", fluid)]:
        stats[name] = {
            "rhs_change_pct": 100 * np.sqrt(energy(db[:, ids]) / energy(b[:, ids])),
            "fraction_of_change_energy": energy(db[:, ids]) / energy(db),
        }
    print(stats)
    Path("csf_drive.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    run()
