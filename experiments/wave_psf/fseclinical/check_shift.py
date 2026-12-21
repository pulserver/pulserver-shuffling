"""Small independent-process check that shifted BART LLR draws vary reproducibly."""

import hashlib
import json
import subprocess
import sys

import numpy as np


def draws():
    import torch

    from native_prior import build_prior

    a = (
        np.random.default_rng(413)
        .normal(size=(2, 24, 24, 24, 2))
        .astype("f")
        .view("F")[..., 0]
    )
    prior = build_prior(a.shape, 1.0, "shift")
    for _ in range(12):
        out = prior.prox(torch.from_numpy(a.copy()), gamma=7.0).numpy()
        print(hashlib.sha256(out.tobytes()).hexdigest())


if __name__ == "__main__":
    if len(sys.argv) > 1:
        draws()
    else:

        def series():
            return subprocess.check_output(
                [sys.executable, __file__, "draw"], text=True
            ).splitlines()

        a, b = series(), series()
        assert a == b and len(set(a)) > 1 and len(a) == 12
        print(
            json.dumps(
                {"identical_runs": True, "steps": len(a), "distinct": len(set(a))}
            )
        )
