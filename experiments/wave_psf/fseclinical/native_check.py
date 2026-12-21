"""Analytic checks of BARTorch's joint rank-two blocks and shift sequence."""

import json

import numpy as np
import torch

from native_prior import build_prior


def check(shape=(2, 16, 16, 16)):
    # Two orthogonal unit-norm coefficient vectors in one block.
    # Plus two identical voxels straddling a boundary in a disjoint row.
    x = torch.zeros(shape, dtype=torch.complex64)
    x[0, 1, 1, 1] = 1.0
    x[1, 2, 2, 2] = 1j
    x[0, 12, 12, 7:9] = 1.0
    term = build_prior(shape, 0.2, "fixed")
    z = term.prox(x)
    torch.testing.assert_close(z, x * 0.8, atol=2.0e-6, rtol=2.0e-6)
    x.zero_()
    x[0, 1, 1, 1:3] = 1.0
    x[1, 1, 1, 1:3] = 1j
    torch.testing.assert_close(term.prox(x), x * 0.9, atol=2.0e-6, rtol=2.0e-6)
    if shape[-1] > 16:
        return
    # A line of length nine identifies the position of each split.
    seq = []
    for axis in (1, 2, 3):
        x.zero_()
        sl = [0] * 4
        sl[axis] = slice(0, 9)
        x[tuple(sl)] = 1
        prior = build_prior(shape, 0.2, "shift")
        positions = []
        for _ in range(8):
            line = prior.prox(x)[tuple(sl)].real.numpy()
            k = int(np.abs(np.diff(line)).argmax() + 1)
            np.testing.assert_allclose(line[:k], 1 - 0.2 / np.sqrt(k), atol=2.0e-6)
            np.testing.assert_allclose(line[k:], 1 - 0.2 / np.sqrt(9 - k), atol=2.0e-6)
            positions.append(k)
        assert len(set(positions)) > 1
        seq.append(positions)
    torch.manual_seed(2026)
    x = torch.randn(*shape, dtype=torch.complex64)
    term = build_prior(shape, 1.0, "shift")
    term.rewind(shape)
    before = term.prox(x)
    term.rewind(shape)
    after = term.prox(x)
    # Diagnostic only. Pinned BARTorch 0.0.62 does not reset LLR offsets.
    print(
        json.dumps(
            {
                "split_positions": seq,
                "rewind_difference": float((before - after).norm() / before.norm()),
            }
        )
    )


if __name__ == "__main__":
    import sys

    check()
    if "--full" in sys.argv:
        check((2, 176, 256, 256))
