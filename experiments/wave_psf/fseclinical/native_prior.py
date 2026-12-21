"""Use BART's proximal operators via BARTorch, with a threshold in image units."""

import math

from bartorch import priors

SPATIAL = (-3, -2, -1)


def gwidth(shape, block=8):
    rank, z, y, x = shape
    if any(n % block for n in (z, y, x)):
        raise ValueError("This control requires a whole number of spatial blocks")
    m = block**3
    return (
        math.sqrt(m)
        + math.sqrt(rank)
        + math.sqrt(math.log((z * y * x // m) * min(m, rank)))
    )


def build_prior(shape, weight, kind="shift", block=8):
    if kind == "wavelet":
        return priors.Wavelet(SPATIAL, weight, family="dau2", randshift=True)
    if kind not in ("fixed", "shift"):
        raise ValueError(kind)
    # BART xflags select matrix rows, jflags select blocked axes.
    # All coefficient images stay together in each 8 x 8 x 8 spatial block.
    return priors.LocallyLowRank(
        SPATIAL,
        weight / gwidth(shape, block),
        joint_axes=SPATIAL,
        block=block,
        randshift=kind == "shift",
    )


def add_options(p):
    p.add_argument("--rank", type=int, choices=[2, 3], default=2)
    p.add_argument("--prior", choices=["shift", "fixed", "wavelet"], default="shift")
    p.add_argument(
        "--weight",
        type=float,
        default=8e-5,
        help="Effective regularization weight before the step or inverse penalty",
    )


def result_stem(label, arm, solver, rank, prior, weight):
    from pathlib import Path

    if not math.isfinite(weight) or weight < 0:
        raise ValueError("Require a finite, nonnegative weight")
    if rank == 3 and prior == "fixed" and weight == 8e-5:
        return Path("rx") / (f"{label}_{arm}" + ("_admm" if solver == "admm" else ""))
    suffix = (
        ""
        if (label, arm, solver) == ("32_8_0", "fit", "admm")
        else f"_{label}_{arm}_{solver}"
    )
    return Path(f"r{rank}") / f"{prior}_{weight * 1e5:.10g}{suffix}"
