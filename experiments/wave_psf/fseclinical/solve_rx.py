"""Full 1 mm rank-three solve. Sparse support storage, dense block proximal map."""

import argparse
import json
import time

import numpy as np
from llr import shrink
from receive import R
from volume import inner

from llr_solver import (
    CG_STEPS,
    DEFAULT,
    STEPS,
    WEIGHT,
    configure,
    iterate,
    options,
    settings,
)
from wave_rx import Wave


def solve(
    label, arm, steps=None, lam=WEIGHT, *, solver=DEFAULT, cg_steps=CG_STEPS, rho=None
):
    steps = STEPS[solver] if steps is None else steps
    tag = f"{label}_{arm}"
    maps = np.load(R / f"{tag}.npy", mmap_mode="r")
    op = Wave(maps)
    step, rho = settings(op.U, op.seq, maps, np.prod(op.mask.shape[:2]).item(), rho)
    if solver == "admm":
        tag += "_admm"
    t0 = time.perf_counter()
    y = op.load(label)
    y2 = np.linalg.norm(y.astype("D"))
    b = op.apply(1, y=y)
    del y
    buf = np.zeros((3, *op.mask.shape), "F")
    ij = np.flatnonzero(op.mask)

    def prox(v, tau):
        buf.reshape(3, -1)[:, ij] = v
        f = shrink(buf, tau)
        return np.ascontiguousarray(f.reshape(3, -1)[:, ij])

    info = {
        "solver": solver,
        "weight": lam,
        "seconds_rhs": time.perf_counter() - t0,
        "steps": {},
        "L": op.L,
    }
    if solver == "admm":
        info.update(rho=rho, cg=cg_steps, history=[])
    else:
        info.update(step=step)
    print(tag, info, flush=True)
    stream = iterate(
        b,
        lambda v: op.apply(0, x=v),
        prox,
        inner=inner,
        step=step,
        rho=rho,
        solver=solver,
        steps=steps,
        cg_steps=cg_steps,
        weight=lam,
    )
    for i, (z, x, calls, diag) in enumerate(stream, 1):
        dt = time.perf_counter() - t0
        record = {"outer": i, "calls": calls, "seconds": dt}
        if solver == "admm":
            record.update(
                primal_relative=float(
                    np.linalg.norm(x - z) / max(np.linalg.norm(z), 1.0e-30)
                ),
                dual_relative=float(
                    rho
                    * np.linalg.norm(z - diag["previous"])
                    / max(np.linalg.norm(b), 1.0e-30)
                ),
                cg_residual_ratio=float(np.sqrt(diag["cg_squared_ratio"])),
            )
            info["history"].append(record)
        print(tag, record, flush=True)
        if i % (2 if solver == "admm" else 10) == 0 or i == steps:
            np.save(R / f"{tag}_c{i}.npy", z)
            info["steps"][i] = dt
    if solver == "admm":
        np.save(R / f"{tag}_primal_c{steps}.npy", x)
    resid = op.apply(2, x=z) - op.load(label)
    info["residual_pct"] = float(
        100 * np.linalg.norm(resid.astype("D")) / max(y2, 1.0e-30)
    )
    info["normal_calls"] = calls
    (R / f"{tag}_solver.json").write_text(json.dumps(info, indent=2))
    print(info, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("label")
    p.add_argument("arms", nargs="*")
    options(p)
    a = configure(p.parse_args())
    for arm in a.arms or ["true", "fit"]:
        solve(a.label, arm, a.steps, solver=a.solver, cg_steps=a.cg_steps, rho=a.rho)
