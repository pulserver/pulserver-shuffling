"""Shared fixed-budget LLR iterations for the clinical Wave experiments."""

import math

import numpy as np

WEIGHT = 8.0e-5
DEFAULT = "admm"
STEPS = {"admm": 8, "fista": 40}
CG_STEPS = 4


def options(p):
    p.add_argument("--solver", choices=list(STEPS), default=DEFAULT)
    p.add_argument(
        "--steps", type=int, help="Outer iterations (8 for ADMM or 40 for FISTA)"
    )
    p.add_argument("--cg-steps", type=int, default=CG_STEPS)
    p.add_argument(
        "--rho", type=float, help="ADMM penalty (default uses the mean diagonal)"
    )


def configure(a, *, parity=False):
    if a.steps is None:
        a.steps = STEPS[a.solver]
    if a.steps < (0 if parity else 1) or a.cg_steps < 1:
        raise ValueError("Invalid outer or inner iteration count")
    if a.rho is not None and (
        a.solver != "admm" or not math.isfinite(a.rho) or a.rho <= 0
    ):
        raise ValueError("rho must be positive, finite and used with ADMM")
    return a


def settings(U, seq, maps, nphase, rho=None):
    counts = np.bincount(seq["t"], minlength=len(U))
    if not np.all(counts == counts[0]) or len(counts) != len(U) or counts[0] == 0:
        raise ValueError("Expected the same number of samples per train position")
    np.testing.assert_allclose(U.conj().T @ U, np.eye(U.shape[1]), atol=2e-6)
    rss2 = np.sum(abs(maps) ** 2, axis=0)
    if not np.max(rss2) <= 1.0001:
        raise ValueError("Expected RSS-normalized maps before contractive compression")
    # One visit at most per phase location. All FFTs are unitary.
    step = float(np.float32(0.98 / (np.sum(abs(U) ** 2, axis=1).max() * 1.0001)))
    if rho is None:
        rho = float(int(counts[0]) / nphase * np.mean(rss2, dtype="d"))
    if not math.isfinite(rho) or rho <= 0:
        raise ValueError("Nonpositive or nonfinite mean diagonal")
    return step, rho


def iterate(
    b,
    normal,
    prox,
    *,
    step,
    rho,
    inner=None,
    solver=DEFAULT,
    steps=None,
    cg_steps=CG_STEPS,
    weight=WEIGHT,
    reuse_residual=False,
):
    """Yield (estimate, primal, normal calls, diagnostics). Consume before advancing.

    Normal returns a fresh buffer. Both operators preserve the image support.
    A torch input keeps all scalar reductions on the input device.
    """
    if steps is None:
        steps = STEPS[solver]
    if (
        solver not in STEPS
        or steps < 1
        or cg_steps < 1
        or not (math.isfinite(rho) and rho > 0)
    ):
        raise ValueError("Invalid solver settings")
    if isinstance(b, np.ndarray):
        if inner is None:

            def inner(a, b):
                return np.vdot(a, b).real

        clone = np.copy

        def divide(a, d):
            return np.float32(a / d) if d > 0 else np.float32(0)
    else:
        import torch

        clone = torch.clone

        def inner(a, b):
            return torch.vdot(a.reshape(-1), b.reshape(-1)).real

        def divide(a, d):
            return torch.where(d > 0, a / d, 0.0)

    x = b * 0.0
    z = clone(x)
    calls = 0
    if solver == "fista":
        t = 1.0
        for i in range(steps):
            if i:
                z += step * (b - normal(z))
                calls += 1
            else:
                z += step * b
            new = prox(z, weight * step)
            nxt = 0.5 * (1 + math.sqrt(1 + 4 * t * t))
            z = new + ((t - 1) / nxt) * (new - x)
            x, t = new, nxt
            yield x, x, calls, {}
        return
    u = clone(x)
    for i in range(steps):
        if not i or not reuse_residual:
            r = b + rho * (z - u)
        if i and not reuse_residual:
            r -= normal(x)
            r -= rho * x
            calls += 1
        p = clone(r)
        rr = initial = inner(r, r)
        for _ in range(cg_steps):
            Ap = normal(p)
            calls += 1
            Ap += rho * p
            alpha = divide(rr, inner(p, Ap))
            x += alpha * p
            r -= alpha * Ap
            old, rr = rr, inner(r, r)
            p *= divide(rr, old)
            p += r
            del Ap
        del p
        if not reuse_residual:
            del r
        last = z
        z = prox(x + u, weight / rho)
        u += x - z
        diag = {"previous": last, "cg_squared_ratio": divide(rr, initial)}
        if reuse_residual:
            # At fixed rho, only the RHS changes. CG already holds the
            # residual of the old linear system evaluated at the next x.
            r += rho * ((z - last) + (z - x))
            if i == steps - 1:
                diag.update(next_residual=r, dual=u)
        yield z, x, calls, diag
        del last
