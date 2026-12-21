"""Small deterministic tests. No BrainWeb data, FFTW or scanner needed."""

import argparse
import unittest

import numpy as np

from llr_solver import configure, iterate, options, settings


class TestSolvers(unittest.TestCase):
    def test_budget(self):
        p = argparse.ArgumentParser()
        options(p)
        for args, solver, count in [
            ([], "admm", 8),
            (["--solver", "fista"], "fista", 40),
        ]:
            a = configure(p.parse_args(args))
            self.assertEqual((a.solver, a.steps), (solver, count))
            calls = []

            def normal(x, calls=calls):
                calls.append(1)
                return x.copy()

            for z, _, used, _ in iterate(
                np.zeros(4, "F"),
                normal,
                lambda x, t: x.copy(),
                step=1.0,
                rho=1.0,
                solver=solver,
            ):
                np.testing.assert_array_equal(z, 0)
            self.assertEqual(len(calls), 39)
            self.assertEqual(used, 39)
        for args in [
            ["--rho", "nan"],
            ["--rho", "0"],
            ["--cg-steps", "0"],
            ["--steps", "0"],
            ["--solver", "fista", "--rho", "1"],
        ]:
            with self.assertRaises(ValueError):
                configure(p.parse_args(args))
        self.assertEqual(
            configure(p.parse_args(["--steps", "0"]), parity=True).steps, 0
        )

    def test_scale(self):
        rng = np.random.default_rng(42)
        U = np.linalg.qr(rng.normal(size=(256, 3)) + 1j * rng.normal(size=(256, 3)))[0]
        for shots in [22, 36]:
            seq = {"t": np.tile(np.arange(256), shots)}
            step, rho = settings(U, seq, np.array([[0.5j]]), 176 * 256)
            self.assertAlmostEqual(rho, shots * 0.25 / (176 * 256))
            self.assertLess(step * np.max(np.sum(abs(U) ** 2, axis=1)), 1.0)

    def test_direct_oracle(self):
        rng = np.random.default_rng(173)
        A = rng.normal(size=(7, 3)) + 1j * rng.normal(size=(7, 3))
        b = (rng.normal(size=(3, 11)) + 1j * rng.normal(size=(3, 11))).astype("F")
        H = A.conj().T @ A
        rho, weight = 4.0, 0.23
        ref = np.linalg.solve(H + rho * np.eye(3), b)

        def svt(a, t):
            u, s, v = np.linalg.svd(a, full_matrices=False)
            return (u * np.maximum(s - t, 0)) @ v

        z, x, calls, _ = next(
            iterate(
                b,
                lambda v: H.astype("F") @ v,
                svt,
                step=0.01,
                rho=rho,
                steps=1,
                cg_steps=3,
                weight=weight,
            )
        )
        self.assertEqual(calls, 3)
        self.assertLess(np.linalg.norm(x - ref) / np.linalg.norm(ref), 2e-6)
        np.testing.assert_allclose(z, svt(ref, weight / rho), atol=2e-6)
        for solver in ["admm", "fista"]:
            for z, _, _, _ in iterate(
                b,
                lambda v: v.copy(),
                svt,
                step=1.0,
                rho=1.0,
                solver=solver,
                steps=32,
                weight=weight,
            ):
                pass
            np.testing.assert_allclose(z, svt(b, weight), atol=2e-5)

    def test_torch(self):
        import torch

        rng = np.random.default_rng(123)
        H = np.diag(np.linspace(0.1, 1, 6).astype("F"))
        b = (rng.normal(size=6) + 1j * rng.normal(size=6)).astype("F")
        for solver in ["admm", "fista"]:
            for start in [b, np.zeros_like(b)]:

                def run(v, m, solver=solver):
                    for z, _, _, _ in iterate(
                        v,
                        lambda x: m @ x,
                        lambda x, t: x / (1 + t),
                        step=0.95,
                        rho=0.4,
                        solver=solver,
                    ):
                        pass
                    return z

                np.testing.assert_allclose(
                    run(torch.from_numpy(start), torch.from_numpy(H)).numpy(),
                    run(start, H),
                    atol=2e-5,
                )


if __name__ == "__main__":
    unittest.main()
