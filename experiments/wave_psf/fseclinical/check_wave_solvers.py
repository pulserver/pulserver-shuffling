"""Small complex-basis BARTorch forward and normal checks against explicit Fourier sums."""

import bartorch as bt
import numpy as np
import torch

from llr_solver import iterate


def run(rank):
    rng = np.random.default_rng(42)

    def rand(*shape):
        return (rng.normal(size=shape) + 1j * rng.normal(size=shape)).astype("F")

    shape = (8, 8, 8)
    readout = 24
    q = np.arange(readout) - readout // 2
    wave = np.stack(
        [23 * np.sin(2 * np.pi * q / 12), 36 * np.cos(2 * np.pi * q / 12)], 1
    )
    cal = bt.linop.WaveCalibration.from_trajectory(wave, shape, (0.008, 0.008))
    sm = rand(2, *shape)
    sm /= np.linalg.norm(sm, axis=0)
    U = np.linalg.qr(rand(8, rank))[0]
    pos = np.array(list(np.ndindex(8, 8)))[rng.permutation(64)[:32]].reshape(8, 4, 2)
    a = rand(rank, *shape)
    # Independent Fourier reference, spatial coordinates in metres.
    x = np.stack(np.indices(shape), axis=-1).reshape(-1, 3) * 0.001 - 0.004
    k = np.empty((8, 4, readout, 3))
    k[..., :2] = (pos[:, :, None, :] - 4) / 0.008 + wave
    k[..., 2] = q / 0.024
    F = np.exp(-2j * np.pi * (k @ x.T)) / np.sqrt(64 * readout)
    E = np.einsum("cf,tqnf,tj->ctqnjf", sm.reshape(2, -1), F, U).reshape(-1, a.size)
    y = (E @ a.ravel()).reshape(2, 8, 4, readout)
    for use_gram in (False, True):
        op = bt.linop.WaveSense(
            torch.from_numpy(sm),
            (rank, *shape),
            readout=readout,
            centred=True,
            calibration=cal,
            positions=torch.from_numpy(pos),
            basis=torch.from_numpy(U.T.copy()),
            ndim=3,
            device="cpu",
            coil_batch=1,
            toeplitz=use_gram,
        )

        def check(actual, expected, use_gram=use_gram):
            er = np.linalg.norm(
                actual.numpy().ravel() - expected.ravel()
            ) / np.linalg.norm(expected)
            print(use_gram, er, flush=True)
            assert er < 5e-5

        check(op(torch.from_numpy(a)), y)
        expected = (E.conj().T @ y.ravel()).reshape(a.shape)
        b = op.adjoint(torch.from_numpy(y.astype("F")))
        check(b, expected)
        check(op.normal(torch.from_numpy(a)), expected)
        for solver in ("admm", "fista"):

            def solve(b, H, solver=solver):
                for z, _, _, _ in iterate(
                    b, H, lambda v, t: v / (1 + t), step=0.7, rho=0.06, solver=solver
                ):
                    pass
                return z

            check(
                solve(b, op.normal),
                solve(
                    expected, lambda v: (E.conj().T @ (E @ v.ravel())).reshape(v.shape)
                ),
            )


if __name__ == "__main__":
    run(2)
    run(3)
