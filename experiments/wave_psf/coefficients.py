"""Reconstruct the same raw data while varying only the source of the Wave PSF."""

import json
import sys
import time

import bartorch as bt
import numpy as np
import pypulseqpp as pp
import torch
from bartorch.apps._calibration import _upsampled
from blochsim import Subspace
from fit import P, WaveCalibration, grids
from phases import correction, refine
from profiles import signal, train
from pulserver.recon.handlers.pics import nlinv_estimate
from reconstruct import assemble, ct, makeop, nrmse


def estimate_maps(v):
    low = bt.resize(bt.ifft(ct(v), (1,), unitary=True), (12, 12, 16, 32))
    maps = []
    for i in range(12):
        m = nlinv_estimate(low[:, i].contiguous(), sobolev=5).reshape(12, 16, 32)
        maps.append(_upsampled(m, (64, 128)).numpy())
    return np.stack(maps, axis=1)[:, :, :, 32:96].copy()


def solve(key, methods):
    start = time.time()
    kind = "fse" if key[0] == "f" else "mprage"
    obj = np.load(P / "object.npz")
    d = np.load(P / (key + ".npz"))
    seq = pp.io.read(P / (key + ".seq"))
    bank = signal(kind, seq, train)
    U = Subspace.fit(
        torch.from_numpy(np.ascontiguousarray((bank / np.linalg.norm(bank, axis=0)).T)),
        2,
    ).basis.numpy()
    frames = signal(kind, seq, obj["pairs"]) @ obj["fields"].reshape(3, -1)
    shape = (12, 64, 64)
    target = (U.conj().T @ frames).reshape(2, *shape)
    g = np.load(P / ("p" + key[1] + ".npz"))
    maps = estimate_maps(grids(g, "p" + key[1])[0])
    use = ~d["mask"]
    ref = np.load(P / (key[0] + "0.npz"))
    np.testing.assert_array_equal(ref["rows"], d["rows"])
    y, pos, nom, k0, _ = assemble(
        d["rows"][use],
        np.load(P / (key + "_mrd.npy"))[use],
        ref["k"][use],
        shape,
        0.004,
    )
    y = y / float(np.sqrt(2 * np.prod(shape)))
    np.testing.assert_allclose(nom, np.load(P / "g0.npz")["wave"], atol=0.0002)
    fits = json.loads((P / ("p" + key[1] + "_fit.json")).read_text())
    fits["stock"] = json.loads((P / (key + "_fit.json")).read_text())["32"]
    fits["nominal"] = dict(scale=[1.0, 1.0], delay=[0.0, 0.0])
    fits["injected"] = (
        dict(
            scale=[0.96, 1.04],
            delay=[14.0 / float(d["dwell"]), 8.0 / float(d["dwell"])],
        )
        if key.endswith("1")
        else fits["nominal"]
    )
    fits["refined"] = refine("p" + key[1], fits["32"])
    print(key, "refined", fits["refined"], flush=True)
    (P / ("p" + key[1] + "_refined.json")).write_text(
        json.dumps(fits["refined"], indent=2)
    )
    if "mixed_refined" in methods:
        fits["mixed_refined"] = refine(key, fits["stock"])
        (P / (key + "_refined.json")).write_text(
            json.dumps(fits["mixed_refined"], indent=2)
        )
    fits["compact"] = json.loads((P / "compact.json").read_text())[key[1]]
    for method in methods:
        actual_maps = (
            estimate_maps(np.load(P / ("compact_mapsource" + key[1] + ".npy")))
            if method == "compact"
            else maps
        )
        rec = fits[method]
        cal = WaveCalibration.from_trajectory(
            nom, shape, (0.048, 0.256), scale=rec["scale"], delay=rec["delay"]
        )
        op = makeop(actual_maps, U, 0.004, pos, nom, k0, calibration=cal)
        measured = (
            y * ct(correction(nom, rec))
            if method in ("refined", "injected", "compact", "mixed_refined")
            else y
        )
        sol = bt.optim.cg(measured, op, lambda_=1.0e-5, maxiter=70, tol=1.0e-7)
        c = sol.numpy()
        errs = [nrmse(abs(a), abs(b)) for a, b in zip(c, target)]
        series = nrmse(abs(U @ c.reshape(2, -1)), abs(frames))
        residual = nrmse(op(sol).numpy(), measured.numpy())
        print(
            key,
            method,
            "coeff",
            np.round(errs, 5),
            "series",
            round(series, 5),
            "residual",
            round(residual, 5),
            round(time.time() - start, 1),
            flush=True,
        )
        np.savez_compressed(
            P / f"coeff_{key}_{method}.npz",
            c=c,
            target=target,
            U=U,
            err=errs,
            series=series,
            residual=residual,
        )


if __name__ == "__main__":
    for key in sys.argv[1:] or ["f1", "m1", "f0", "m0"]:
        solve(
            key,
            [
                "mixed_refined",
                "compact",
                "refined",
                "32",
                "injected",
                "nominal",
                "stock",
            ]
            if key.endswith("1")
            else ["mixed_refined", "compact", "refined", "32", "nominal", "stock"],
        )
