import numpy as np
import torch
from bartorch import linop


def ct(a):
    return torch.as_tensor(np.ascontiguousarray(a), dtype=torch.complex64)


def assemble(rows, data, k, shape, dx):
    n = np.bincount(rows[:, 0])
    assert n.min() > 0
    ix = np.full((len(n), n.max()), -1, dtype=int)
    for i in range(len(n)):
        ids = np.flatnonzero(rows[:, 0] == i)
        ix[i, : len(ids)] = ids
    ordered = data[ix.clip(min=0)].transpose(2, 0, 1, 3).copy()
    ordered[:, ix < 0] = 0
    positions = rows[ix, 1:].copy()
    positions[ix < 0] = -1
    fov = np.array(shape) * dx
    ky = (rows[:, None, 1:] - np.array(shape[:2]) // 2) / fov[:2]
    waves = k[:, :, [2, 1]] - ky
    wave = waves.mean(axis=0)
    err = abs(waves - wave).max()
    nx = k.shape[1]
    k0 = k[:, :, 0] - (np.arange(nx) - nx // 2) / (nx * dx)
    assert err < 0.005 and np.ptp(k0) < 0.005, (err, np.ptp(k0))
    return ct(ordered), positions, wave, float(k0.mean()), ix


def makeop(
    maps, U, dx, positions, wave, k0, toeplitz=True, device="cpu", calibration=None
):
    shape = maps.shape[1:]
    ramp = np.exp(-2j * np.pi * k0 * dx * (np.arange(shape[-1]) - shape[-1] // 2))
    cal = calibration or linop.WaveCalibration.from_trajectory(
        wave, shape, tuple(np.array(shape[:2]) * dx)
    )
    return linop.WaveSense(
        ct(maps * ramp).to(device),
        (U.shape[1], *shape),
        readout=len(wave),
        centred=True,
        calibration=cal,
        positions=torch.as_tensor(positions),
        basis=ct(U.T),
        ndim=3,
        device=device,
        coil_batch=3,
        toeplitz=toeplitz,
    )


def nrmse(x, y):
    return float(np.linalg.norm(x - y) / np.linalg.norm(y))
