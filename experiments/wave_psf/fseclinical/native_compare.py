"""Cross-check the CPU experiment against BARTorch ADMMBlock at equal CG budgets."""

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np


def simulation(method, path):
    import bartorch as bt
    import torch

    from llr_solver import iterate
    from native_prior import build_prior

    torch.manual_seed(7)
    shape = (2, 16, 16, 16)
    y = torch.randn(*shape, dtype=torch.complex64)
    w = torch.rand(*shape) * 0.98 + 0.02

    def A(v):
        return w * v

    def H(v):
        return w.square() * v

    op = bt.linop.LinearOperator.from_callbacks(shape, shape, A, A, H)
    rho, weight = 0.02, 0.05
    out = []
    for kind in ("fixed", "shift"):
        term = build_prior(shape, weight, kind)
        if method == "native":
            solver = bt.optim.ADMMBlock(term, rho=rho, cg_maxiter=4, alpha=1.0)
            state = solver.start(y, op)
            for _ in range(8):
                state = solver(state, op)
                out.append(state.z[0].numpy().copy())
            assert state.invokes == 32
        else:

            def apply(x, tau, prior=term):
                return prior.prox(x, gamma=tau / weight)

            for z, _, _, _ in iterate(A(y), H, apply, rho=rho, step=0.5, weight=weight):
                out.append(z.numpy().copy())
    np.save(path, out)


def check():
    # Separate processes give identical draws with BARTorch 0.0.62 on CPU.
    with tempfile.TemporaryDirectory() as work:
        ref = []
        for method in ["native", "control"]:
            path = Path(work) / f"{method}.npy"
            subprocess.run([sys.executable, __file__, method, str(path)], check=True)
            ref.append(np.load(path).reshape(16, -1))
        rel = np.linalg.norm(ref[0] - ref[1], axis=1) / np.linalg.norm(ref[0], axis=1)
        print("Maximum relative differences", rel[:8].max(), rel[8:].max())
        assert rel.max() < 2.0e-5


if __name__ == "__main__":
    if len(sys.argv) > 1:
        simulation(*sys.argv[1:])
    else:
        check()
