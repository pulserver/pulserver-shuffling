"""Full 1 mm solve with native BART priors. Sparse support storage, dense block proximal map."""

import argparse
import json
import time

import bartorch
import numpy as np
import torch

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
from native_prior import add_options, build_prior, result_stem
from receive import R
from volume import inner
from wave_rx import Wave


def solve(
    label,
    arm,
    steps=None,
    lam=WEIGHT,
    *,
    solver=DEFAULT,
    cg_steps=CG_STEPS,
    rho=None,
    rank=2,
    prior="shift",
    reuse_residual=False,
    transform_data=None,
):
    steps = STEPS[solver] if steps is None else steps
    tag = f"{label}_{arm}"
    maps = np.load(R / f"{tag}.npy", mmap_mode="r")
    op = Wave(maps, rank)
    step, rho = settings(op.U, op.seq, maps, np.prod(op.mask.shape[:2]).item(), rho)
    tag = result_stem(label, arm, solver, rank, prior, lam)
    tag.parent.mkdir(exist_ok=True)
    t0 = time.perf_counter()

    def load():
        data = op.load(label)
        return data if transform_data is None else transform_data(op, data)

    y = load()
    y2 = inner(y, y)
    b = op.apply(1, y=y)
    del y
    buf = np.zeros((rank, *op.mask.shape), "F")
    term = build_prior(buf.shape, lam, prior)
    ij = np.flatnonzero(op.mask)

    def prox(v, tau):
        if lam == 0:
            return v
        buf.reshape(rank, -1)[:, ij] = v
        out = term.prox(torch.from_numpy(buf), gamma=tau / lam)
        return np.ascontiguousarray(out.numpy().reshape(rank, -1)[:, ij])

    info = {
        "solver": solver,
        "rank": rank,
        "kind": prior,
        "bart_weight": term.weight,
        "bartorch": bartorch.__version__,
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
        reuse_residual=reuse_residual,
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
        if i == steps or (
            i % (8 if reuse_residual else 2) == 0 if solver == "admm" else i % 10 == 0
        ):
            np.save(f"{tag}_c{i}.npy", z)
            info["steps"][i] = dt
    if solver == "admm":
        np.save(f"{tag}_primal_c{steps}.npy", x)
    if reuse_residual and solver == "admm":
        exact = b + rho * (z - diag["dual"] - x) - op.apply(0, x=x)
        info["residual_drift_over_rhs"] = float(
            np.linalg.norm(exact - diag["next_residual"]) / np.linalg.norm(b)
        )
        info["extra_validation_calls"] = 1
        print("Residual drift", info["residual_drift_over_rhs"], flush=True)
        assert info["residual_drift_over_rhs"] < 5.0e-5
    resid = op.apply(2, x=z)
    resid -= load()
    info["residual_pct"] = float(100 * np.sqrt(inner(resid, resid) / max(y2, 1.0e-30)))
    info["normal_calls"] = calls
    tag.with_name(tag.name + "_solver.json").write_text(json.dumps(info, indent=2))
    print(info, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("label")
    p.add_argument("arms", nargs="*")
    p.add_argument("--reuse-residual", action="store_true")
    options(p)
    add_options(p)
    a = configure(p.parse_args())
    for arm in a.arms or ["true", "fit"]:
        solve(
            a.label,
            arm,
            a.steps,
            solver=a.solver,
            cg_steps=a.cg_steps,
            rho=a.rho,
            rank=a.rank,
            prior=a.prior,
            lam=a.weight,
            reuse_residual=a.reuse_residual,
        )
