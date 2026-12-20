"""Signal-only train-boundary ablation on the 1 mm FSE fixture."""

import argparse
import json
from pathlib import Path

import numpy as np
import pypulseqpp as pp
from fse_history import replay, scanner_stream
from profiles import signal
from pulserver_virtual_scanner import _fourier as scanner
from reconstruct import nrmse


def metrics(candidate, carry):
    phase_deg = np.rad2deg(np.angle(candidate * carry.conj()))
    return {
        "complex_nrmse": nrmse(candidate, carry),
        "magnitude_nrmse": nrmse(abs(candidate), abs(carry)),
        "phase_deg_rms_weighted_by_carry_mag_sq": float(
            np.sqrt(np.average(phase_deg**2, weights=abs(carry) ** 2))
        ),
        "phase_deg_peak_above_1pct_of_max_carry": float(
            abs(phase_deg[abs(carry) > 0.01 * abs(carry).max()]).max()
        ),
    }


def run(seq_path, tissue_path, result_dir):
    timeline, events, stream, _ = scanner_stream(seq_path, 0.001)
    pairs = np.load(tissue_path)["pairs"]
    elapsed = stream.time_us - stream.time_us[0]
    exc = np.flatnonzero((stream.kind == 1) & (stream.use == scanner._EXCITATION))
    read = np.flatnonzero(stream.kind == 2)
    shots = np.searchsorted(exc, read, side="right") - 1
    counts = np.bincount(shots, minlength=len(exc))
    imaging = np.flatnonzero(counts)
    assert np.all(counts[imaging] == 256)
    variants = {}
    for boundary in ["carry", "spoil_transverse", "spoil_all"]:
        sig = replay(stream, pairs, boundary, phases=4097)
        variants[boundary] = sig.reshape(len(imaging), 256, len(pairs))
    dense = replay(stream, pairs, "carry", phases=8193)
    np.testing.assert_allclose(dense, variants["carry"].reshape(dense.shape), atol=2e-6)
    sequence = pp.io.read(seq_path)
    variants["basis_fixed_point"] = np.broadcast_to(
        signal("fse", sequence, pairs), variants["carry"].shape
    )
    carry = variants["carry"]
    order, count = np.unique(stream.orders[exc[1:] - 1], return_counts=True)
    names = ["csf", "grey_matter", "white_matter"]
    regions = {"first_imaging": 0, "last_imaging": -1, "all_imaging": slice(None)}
    stats = {
        label: {
            region: {
                name: metrics(candidate[shot, ..., i], carry[shot, ..., i])
                for i, name in enumerate(names)
            }
            for region, shot in regions.items()
        }
        for label, candidate in variants.items()
        if label != "carry"
    }
    moment = timeline.moment(
        events.block, events.time_us - timeline.starts_us[events.block]
    )
    boundary_cycles = np.diff(moment, axis=0)[exc[1:] - 1] * 0.001
    result = {
        "total_shots": len(exc),
        "first_imaging_zero_based_shot": int(imaging[0]),
        "imaging_shots": len(imaging),
        "n_readouts_per_shot": int(counts[imaging[0]]),
        "spacing_s": np.unique(np.diff(elapsed[exc]) * 1.0e-6).tolist(),
        "boundary_orders_and_counts": dict(
            zip(order.astype(str).tolist(), count.tolist())
        ),
        "boundary_moment_cycles_across_1mm_range_xyz": [
            boundary_cycles.min(axis=0).tolist(),
            boundary_cycles.max(axis=0).tolist(),
        ],
        "controls_to_full_carry": stats,
        "max_difference_4097_vs_8193_grid": float(
            abs(dense - carry.reshape(dense.shape)).max()
        ),
    }
    result_dir.mkdir(parents=True, exist_ok=True)
    (result_dir / "fse_clinical_history.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    np.savez_compressed(
        result_dir / "fse_clinical_history.npz",
        **variants,
        imaging_shot=imaging,
        pairs=pairs,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sequence", type=Path, default=Path("../fseclinical/fixture8.seq")
    )
    parser.add_argument("--tissues", type=Path, default=Path("../out/object.npz"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    run(args.sequence, args.tissues, args.results_dir)
