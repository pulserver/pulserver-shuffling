"""Optional local BARTorch WaveSense benchmark with complex parity and LLR-ADMM or LLR-FISTA."""

import argparse
import json
import os
import threading
import time
from pathlib import Path

import bartorch as bt
import numpy as np
import torch
from receive import R, shape

from llr_solver import STEPS, WEIGHT, configure, iterate, options, settings

D = Path("results")


def prox(x, tau):
    nz, ny, nx = shape
    a = (
        x.reshape(3, nz // 8, 8, ny // 8, 8, nx // 8, 8)
        .permute(1, 3, 5, 0, 2, 4, 6)
        .reshape(-1, 3, 512)
    )
    for block in a.split(1024):
        d, v = torch.linalg.eigh(block @ block.mH)
        w = (1 - tau * d.clamp_min(1.0e-14).rsqrt()).clamp_min(0)
        block.copy_(((v * w[:, None, :]) @ v.mH) @ block)
    return (
        a.reshape(nz // 8, ny // 8, nx // 8, 3, 8, 8, 8)
        .permute(3, 0, 4, 1, 5, 2, 6)
        .reshape_as(x)
    )


class Memory:
    def __init__(self, device):
        self.stop = threading.Event()
        self.device = device
        self.gpu = device.type == "cuda"
        self.stats = {}
        if self.gpu:
            torch.cuda.set_device(device)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats(device)
            self.stats["free_begin_bytes"] = torch.cuda.mem_get_info(device)[0]
            self.stats["gpu"] = torch.cuda.get_device_name(device)
            self.thread = threading.Thread(target=self.sample, daemon=True)
            self.thread.start()

    def sample(self):
        try:
            import pynvml as nv

            nv.nvmlInit()
            peak = 0
            handles = [
                nv.nvmlDeviceGetHandleByIndex(i) for i in range(nv.nvmlDeviceGetCount())
            ]
            while not self.stop.is_set():
                used = sum(
                    p.usedGpuMemory or 0
                    for h in handles
                    for p in nv.nvmlDeviceGetComputeRunningProcesses(h)
                    if p.pid == os.getpid()
                )
                peak = max(used, peak)
                self.stop.wait(0.04)
            if peak:
                self.stats["sampled_process_peak_bytes"] = int(peak)
            nv.nvmlShutdown()
        except Exception as e:  # noqa: BLE001 - optional NVML must not abort reconstruction
            self.stats["nvml_error"] = str(e)

    def finish(self):
        if self.gpu:
            self.stop.set()
            self.thread.join()
            self.stats.update(
                free_end_bytes=torch.cuda.mem_get_info(self.device)[0],
                torch_peak_allocated_bytes=torch.cuda.max_memory_allocated(self.device),
                torch_peak_reserved_bytes=torch.cuda.max_memory_reserved(self.device),
            )
        return self.stats


@torch.no_grad()
def run(a):
    dev = torch.device(a.device)
    gpu = dev.type == "cuda"
    if gpu:
        if dev.index is None:
            dev = torch.device("cuda:0")
        torch.backends.cuda.matmul.allow_tf32 = False

    def timer():
        if gpu:
            torch.cuda.synchronize(dev)
        return time.perf_counter()

    if a.channels is None:
        a.channels = 32 if (D / "mprage.json").exists() else 16
    label = f"{a.channels}_8_0"
    stats = {
        "args": vars(a),
        "torch": str(torch.__version__),
        "bartorch": str(getattr(bt, "__version__", "unknown")),
    }
    t = timer()
    mask = np.load("mask.npy")
    seq = np.load(D / "train2.npz")
    sm = np.load(R / f"{label}_{a.maps}.npy", mmap_mode="r")[: a.coils]
    v = np.zeros((len(sm), *shape), "F")
    v[:, mask] = sm
    U = np.load(D / "basis.npy")
    y0 = np.load(R / f"{label}_data.npy", mmap_mode="r")[: a.coils]
    shots = len(seq["t"]) // len(U)
    readout = len(seq["wave"])
    np.testing.assert_array_equal(seq["t"], np.tile(np.arange(len(U)), shots))
    if len(np.unique(seq["z"] * shape[1] + seq["y"])) != shots * len(U):
        raise ValueError("This benchmark requires unique phase locations")
    step, rho = settings(U, seq, sm, shape[0] * shape[1], a.rho)
    stats.update(weight=WEIGHT, shots=shots, readout=readout)
    if a.solver == "admm":
        stats["rho"] = rho
    else:
        stats["step"] = step
    pos = (
        np.stack([seq["z"], seq["y"]], -1)
        .reshape(shots, len(U), 2)
        .transpose(1, 0, 2)
        .copy()
    )
    y0 = np.ascontiguousarray(
        y0.reshape(len(sm), shots, len(U), readout).transpose(0, 2, 1, 3)
    )
    ramp = np.exp(
        -2j * np.pi * seq["k0"] * 0.001 * (np.arange(shape[-1]) - shape[-1] // 2)
    ).astype("F")
    v *= ramp
    stats["host_prepare_s"] = timer() - t
    mon = Memory(dev)
    t0 = timer()
    y = torch.from_numpy(y0).to(dev)
    maps = torch.from_numpy(v).to(dev)
    support = torch.from_numpy(mask).to(dev)
    cal = bt.linop.WaveCalibration.from_trajectory(
        seq["wave"], shape, (shape[0] * 0.001, shape[1] * 0.001)
    )
    op = bt.linop.WaveSense(
        maps,
        (3, *shape),
        readout=readout,
        centred=True,
        calibration=cal,
        positions=torch.as_tensor(pos),
        basis=torch.as_tensor(U.T.copy(), dtype=torch.complex64),
        ndim=3,
        device=str(dev),
        coil_batch=a.batch,
        toeplitz=not a.explicit,
    )
    stats["setup_and_transfer_s"] = timer() - t0
    start = timer()
    b = op.adjoint(y)
    stats["adjoint_s"] = timer() - start
    t = timer()
    normal = op.normal(b)
    stats["normal_first_s"] = timer() - t

    def rel(x, r):
        return float(torch.linalg.vector_norm(x - r) / torch.linalg.vector_norm(r))

    fwd = op(b)
    ref = op.adjoint(fwd)
    stats["normal_relative"] = rel(normal, ref)
    del normal, ref
    lhs = (fwd.conj() * y).sum(dtype=torch.complex128)
    rhs = (b.conj() * b).sum(dtype=torch.complex128)
    stats["adjoint_relative"] = float((lhs - rhs).abs() / rhs.abs())
    del fwd
    if not all(
        np.isfinite(stats[k]) and stats[k] <= 5e-5
        for k in ("adjoint_relative", "normal_relative")
    ):
        raise ValueError(stats)
    times = []
    for _ in range(a.repeat):
        t = timer()
        q = op.normal(b)
        times.append(timer() - t)
        del q
    stats["normal_warm_s"] = times
    b *= support
    start = timer()
    calls = 0
    if a.steps:

        def masked_normal(v):
            return op.normal(v).mul_(support)

        stream = iterate(
            b.contiguous(),
            masked_normal,
            prox,
            step=step,
            rho=rho,
            solver=a.solver,
            steps=a.steps,
            cg_steps=a.cg_steps,
        )
        for x, primal, calls, diag in stream:
            del primal, diag
    stats["normal_calls"] = calls
    stats["iterations_s"] = timer() - start
    if a.steps:
        stats["data_residual"] = rel(op(x), y)
        t = timer()
        c = x.cpu().numpy()[:, mask]
        stats["return_and_pack_s"] = timer() - t
        S = np.load(D / "aligned.npz")["carry"].astype("F").mean(0)
        fields = np.load("fields.npy", mmap_mode="r")[:, mask]
        target = (U.conj().T @ S) @ fields
        stats["coefficients_nrmse"] = [
            float(np.linalg.norm(abs(v) - abs(r)) / np.linalg.norm(r))
            for v, r in zip(c, target)
        ]
        tag = f"{label}_{a.maps}" + ("_admm" if a.solver == "admm" else "")
        ref_path = R / f"{tag}_c{a.steps}.npy"
        archive = R / f"{tag}_planes.npz"
        compatible = a.solver == "fista" or (a.cg_steps == 4 and a.rho is None)
        if (
            compatible
            and a.coils == 8
            and a.steps == STEPS[a.solver]
            and archive.exists()
        ):
            packed = np.zeros((3, *shape), "F")
            packed[:, mask] = c
            sections = np.load(archive)
            errors = {}
            for key, plane in [
                ("axc", packed[:, 72]),
                ("corc", packed[:, ::-1, 124, :]),
                ("sagc", packed[:, ::-1, :, 128]),
            ]:
                errors[key] = float(
                    np.linalg.norm(sections[key] - plane)
                    / np.linalg.norm(sections[key])
                )
            stats["cpu_plane_relative"] = errors
        if compatible and a.coils == 8 and ref_path.exists():
            ref = np.load(ref_path, mmap_mode="r")
            stats["cpu_relative"] = float(np.linalg.norm(c - ref) / np.linalg.norm(ref))
    stats.update(mon.finish())
    print(json.dumps(stats, indent=2), flush=True)
    Path(a.output).write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--channels", type=int, choices=[16, 32])
    p.add_argument("--coils", type=int, choices=range(1, 9), default=8)
    p.add_argument("--maps", choices=["true", "fit"], default="fit")
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--explicit", action="store_true")
    options(p)
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument("--output", default="rx/benchmark.json")
    run(configure(p.parse_args(), parity=True))
