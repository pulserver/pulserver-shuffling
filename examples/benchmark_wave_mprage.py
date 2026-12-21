"""Measure the 256 cubed BrainWeb MPRAGE reconstruction on prepared fixture data."""

import argparse
import json
import os
import threading
import time
from pathlib import Path

import bartorch as bt
import numpy as np
import torch

from pulserver_shuffling.reconstruction import pack_views, reconstruct


def score(folder, mask, basis, coefficients):
    fields = np.load(folder / "fields.npy", mmap_mode="r")[:, mask]
    s = np.load(folder / "results/aligned.npz")["carry"].astype(np.complex64).mean(0)
    target = basis.conj().T @ s @ fields
    gm = fields[1] > 0.95 * 0.86
    wm = fields[2] > 0.95 * 0.77

    def error(a, b):
        return float(
            100
            * np.sqrt(
                np.sum((a - b) ** 2, dtype=np.float64) / np.sum(b**2, dtype=np.float64)
            )
        )

    def contrast(x):
        return x[gm].mean(dtype=np.float64) - x[wm].mean(dtype=np.float64)

    metrics = {
        "coefficient_nrmse_pct": [
            error(abs(a), abs(b)) for a, b in zip(coefficients, target, strict=True)
        ]
    }
    frames = {}
    for j in (2, 31, 48, 56, 64, 128):
        ref = abs(s[j] @ fields)
        image = abs(basis[j] @ coefficients)
        frames[str(j)] = {
            "nrmse": error(image, ref),
            "contrast_recovery_pct": float(100 * contrast(image) / contrast(ref)),
        }
    metrics["frames"] = frames
    return metrics


def sample_memory(stop, record):
    # Include native library allocations. Run with only the target GPU in use by this process.
    try:
        import pynvml as nv

        nv.nvmlInit()
        try:
            handles = [
                nv.nvmlDeviceGetHandleByIndex(i) for i in range(nv.nvmlDeviceGetCount())
            ]
            peak = 0
            while not stop.is_set():
                peak = max(
                    peak,
                    sum(
                        p.usedGpuMemory or 0
                        for h in handles
                        for p in nv.nvmlDeviceGetComputeRunningProcesses(h)
                        if p.pid == os.getpid()
                    ),
                )
                stop.wait(0.04)
            if peak:
                record["sampled_process_peak_bytes"] = int(peak)
        finally:
            nv.nvmlShutdown()
    except Exception as exc:  # NVML is optional, record driver errors too.
        record["nvml_error"] = str(exc)


@torch.no_grad()
def run(args):
    folder = args.fixture / ("psf_nom" if args.stress else "fullmid")
    device = torch.device(args.device)
    gpu = device.type == "cuda"
    if gpu:
        torch.cuda.set_device(device.index or 0)
        torch.backends.cuda.matmul.allow_tf32 = False

    def now():
        if gpu:
            torch.cuda.synchronize(device)
        return time.perf_counter()

    stats = {
        "device": str(device),
        "torch": str(torch.__version__),
        "bartorch": str(bt.__version__),
        "iterations": args.steps,
        "stress": args.stress,
    }
    if gpu:
        stats["gpu"] = torch.cuda.get_device_name(device)
        stats["free_begin_bytes"] = torch.cuda.mem_get_info(device)[0]
        torch.cuda.reset_peak_memory_stats(device)
        stop = threading.Event()
        sampler = threading.Thread(
            target=sample_memory, args=(stop, stats), daemon=True
        )
        sampler.start()
    start = now()
    try:
        mask = np.load(folder / "mask.npy")
        u = np.load(folder / "results/basis.npy")
        seq = np.load(folder / "results/train2.npz")
        raw = np.load(folder / "rx/32_16_0_data.npy", mmap_mode="c")
        fitted = np.load(folder / "rx/32_16_0_fit.npy", mmap_mode="c")
        packed, pos = pack_views(torch.from_numpy(raw), seq["t"], seq["z"], seq["y"])
        prepared = now()
        samples = packed.to(device)
        del packed
        support = torch.tensor(mask, device=device)
        maps = samples.new_zeros((len(fitted), *mask.shape))
        maps[:, support] = torch.as_tensor(fitted, device=device)
        ready = now()
        c, cal = reconstruct(
            samples,
            maps,
            u,
            pos,
            seq["wave"],
            (0.256,) * 3,
            support=support,
            readout_offset=float(seq["k0"]),
            iterations=args.steps,
            calibration_passes=2 if args.stress else 0,
        )
        solved = now()
        coefficients = c[:, support].cpu().numpy()
        end = now()
        stats.update(
            host_s=prepared - start,
            transfer_and_maps_s=ready - prepared,
            reconstruction_s=solved - ready,
            return_s=end - solved,
            total_s=end - start,
        )
        if args.stress:
            stats.update(delay_us=(4 * cal.delay).tolist(), gain=cal.scale.tolist())
    finally:
        if gpu:
            stop.set()
            sampler.join()
            stats.update(
                torch_peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                torch_peak_reserved_bytes=torch.cuda.max_memory_reserved(device),
                free_end_bytes=torch.cuda.mem_get_info(device)[0],
            )
    stats.update(score(folder, mask, u, coefficients))
    if args.steps == 12:
        source = args.fixture / "psf_refine" if args.stress else folder
        ref = json.loads((source / "r2/early12.json").read_text())
        stats["max_coefficient_delta_pp"] = float(
            np.max(abs(np.array(stats["coefficient_nrmse_pct"]) - ref["coefficients"]))
        )
        for key in ("nrmse", "contrast_recovery_pct"):
            stats["max_" + key + "_delta_pp"] = max(
                abs(v[key] - ref["frames"][j][key]) for j, v in stats["frames"].items()
            )
    print(json.dumps(stats, indent=2, allow_nan=False))
    if args.steps == 12 and (
        stats["max_coefficient_delta_pp"] > 0.2
        or stats["max_nrmse_delta_pp"] > 0.2
        or stats["max_contrast_recovery_pct_delta_pp"] > 1.0
    ):
        raise SystemExit("Outside the proposed CPU replay tolerances")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--stress", action="store_true")
    run(parser.parse_args())
