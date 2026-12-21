"""Check the algebra in complex single and double precision, on both solver backends."""

import numpy as np

from llr_solver import iterate


def test_reuse():
    import torch

    rng = np.random.default_rng(815)

    def rand(*shape):
        return rng.standard_normal(shape) + 1j * rng.standard_normal(shape)

    A = rand(75, 64)
    H = A.conj().T @ A / 150
    b = rand(64, 5)
    for dtype, tol in [("F", 5.0e-5), ("D", 1.0e-10)]:
        for lib in [np, torch]:
            h, rhs = [lib.asarray(t.astype(dtype)) for t in (H, b)]

            def run(reuse):
                def soft(x, t):
                    return x * (1 - t / (abs(x) + t))

                return [
                    (np.asarray(z).copy(), n)
                    for z, x, n, _ in iterate(
                        rhs,
                        lambda x: h @ x,
                        soft,
                        step=0.1,
                        rho=0.21,
                        steps=12,
                        cg_steps=4,
                        weight=0.014,
                        reuse_residual=reuse,
                    )
                ]

            direct = run(False)
            carry = run(True)
            delta = max(
                np.linalg.norm(x - y) / np.linalg.norm(x)
                for (x, _), (y, _) in zip(direct, carry)
            )
            print(dtype, lib.__name__, delta)
            assert delta < tol and direct[-1][1] == 59 and carry[-1][1] == 48


if __name__ == "__main__":
    test_reuse()
