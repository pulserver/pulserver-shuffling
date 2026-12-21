"""Exercise the actual benchmark driver and LLR on a small noiseless phantom."""

import json
import os
import tempfile
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch

import bench_rx as driver
from llr_solver import configure
from native_prior import build_prior


def run():
    old_shape = driver.shape
    cwd = Path.cwd()
    try:
        with tempfile.TemporaryDirectory() as work:
            os.chdir(work)
            Path("rx").mkdir()
            Path("results").mkdir()
            driver.shape = (16, 16, 16)
            rng = np.random.default_rng(42)

            def rand(*shape):
                return (rng.normal(size=shape) + 1j * rng.normal(size=shape)).astype(
                    "F"
                )

            mask = np.ones(driver.shape, bool)
            np.save("mask.npy", mask)
            a = rand(3, *driver.shape)
            # Direct block SVD verifies the native BART threshold normalization.
            expected = np.empty_like(a)
            for i, j, k in np.ndindex(2, 2, 2):
                block = np.s_[
                    :, 8 * i : 8 * i + 8, 8 * j : 8 * j + 8, 8 * k : 8 * k + 8
                ]
                u, s, v = np.linalg.svd(a[block].reshape(3, -1), full_matrices=False)
                expected[block] = ((u * np.maximum(s - 1.2, 0)) @ v).reshape(3, 8, 8, 8)
            measured = (
                build_prior(a.shape, 1.2, "fixed")
                .prox(torch.from_numpy(a.copy()))
                .numpy()
            )
            assert (
                np.linalg.norm(measured - expected) / np.linalg.norm(expected) < 1.0e-5
            )
            seq = rng.permutation(np.array(list(np.ndindex(16, 16))))[:64]
            U = np.linalg.qr(rand(8, 3))[0]
            np.save("results/basis.npy", U)
            np.savez(
                "results/train2.npz",
                z=seq[:, 0],
                y=seq[:, 1],
                t=np.tile(np.arange(8), 8),
                k0=0.0,
                wave=rand(24, 2).real,
            )
            np.save("rx/32_8_0_fit.npy", np.ones((1, mask.sum()), "F"))
            np.save("rx/32_8_0_data.npy", rand(1, 64, 24))
            np.savez("results/aligned.npz", carry=U[None])
            np.save("fields.npy", a)
            np.save("rx/32_16_0_fit.npy", np.ones((16, mask.sum()), "F") / 4)
            np.save("rx/32_16_0_data.npy", rand(16, 64, 24))
            for solver, rank, prior, coils in [
                ("admm", 2, "shift", 1),
                ("admm", 2, "shift", 16),
                ("admm", 3, "shift", 16),
                ("fista", 3, "fixed", 1),
                ("admm", 2, "wavelet", 1),
            ]:
                args = configure(
                    Namespace(
                        device="cpu",
                        rank=rank,
                        prior=prior,
                        weight=8.0e-5,
                        batch=1,
                        channels=32,
                        coils=coils,
                        maps="fit",
                        solver=solver,
                        steps=None,
                        cg_steps=4,
                        rho=None,
                        reuse_residual=rank == 3 and coils == 16,
                        explicit=False,
                        repeat=0,
                        output="stats.json",
                    )
                )
                driver.run(args)
                record = json.loads(Path(args.output).read_text())
                assert (
                    record["normal_calls"] == (32 if args.reuse_residual else 39)
                    and np.isfinite(record["coefficients_nrmse"]).all()
                )
    finally:
        os.chdir(cwd)
        driver.shape = old_shape


if __name__ == "__main__":
    run()
