"""Recheck the 256 cubed MPRAGE sequence, signal bank and BrainWeb plane fits."""

import argparse
import json
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pypulseqpp as pp
import torch
from bartorch.linop import WaveCalibration
from pulserver import ir
from pulserver.proxy import SequenceTable

from pulserver_shuffling.apps.mprage3d_shuffling import mprage3d_shuffling
from pulserver_shuffling.basis import mprage_signals, temporal_basis


def check_sequence(ref):
    opts = pp.Opts(max_slew=200, slew_unit="T/m/s")
    seq = mprage3d_shuffling(
        opts,
        n_x=256,
        n_y=256,
        n_z=256,
        fov_x=0.256,
        fov_y=0.256,
        fov_z=0.256,
        ry=1,
        rz=9,
        excitation="nonselective",
        n_acs_y=0,
        n_acs_z=0,
        n_dummy=3,
        esp=0.0084,
        readout_oversampling=1260 / 256,
        readout_bandwidth_hz=250000.0,
        wave_amplitude=0.027,
        wave_cycles=5,
        tr=2.5,
        ti=0.0248,
        flip_angle_deg=9,
    )
    if not seq.check_timing()[0]:
        raise ValueError("MPRAGE timing failed")
    with TemporaryDirectory() as work:
        path = Path(work) / "mprage.seq"
        pp.io.write(seq, path)
        ir.convert(path, opts)
        written = pp.io.read(path)
        np.testing.assert_allclose(written.duration()[0], 80.0, atol=1e-6, rtol=0.0)
        labels = written.evaluate_labels(evolution="adc")
        for key, col in zip(("ECO", "PAR", "LIN"), ("t", "z", "y"), strict=True):
            np.testing.assert_array_equal(labels[key], ref[col])
        table = SequenceTable.read(path)
        kx = (np.arange(1260) - 630) / 1.26 + ref["k0"]
        # Compare absolute ADC coordinates on every view, including the readout offset.
        peak = np.zeros(3)
        for j, (z, y) in enumerate(zip(ref["z"], ref["y"], strict=True)):
            expected = np.stack(
                (
                    kx,
                    (y - 128) / 0.256 + ref["wave"][:, 1],
                    (z - 128) / 0.256 + ref["wave"][:, 0],
                )
            )
            peak = np.maximum(peak, abs(table.readout_k(j) - expected).max(axis=1))
        np.testing.assert_allclose(peak, 0.0, atol=0.005)
        print("Maximum ADC discrepancies in cycles/m", peak, flush=True)


def check_basis(root, ref):
    points = np.array(
        [(a, b) for a in [0.65, 0.8, 1.0, 1.2, 1.4, 1.6] for b in [0.05, 0.075, 0.1]]
        + [(a, b) for a in [3.5, 4, 4.5, 5] for b in [1.5, 2.0, 2.5]]
    )
    gre = np.load(root / "full/results/gre.npz")
    z = np.ones(len(points))
    for angle, dt in zip(
        gre["flip"], np.diff(np.r_[gre["tx"], gre["duration"]]), strict=True
    ):
        z = 1 + (z * np.cos(angle) - 1) * np.exp(-dt / points[:, 0])
    # Time between the end of the GRE calibration and the first inversion centre.
    z = 1 + (z - 1) * np.exp(-0.005001 / points[:, 0])
    v = mprage_signals(
        np.rad2deg(ref["flips"]),
        np.diff(ref["tx"]).mean() * 1000,
        (ref["adc"] - ref["tx"]).mean() * 1000,
        ref["tx"][0] * 1000,
        float(ref["tr"]) * 1000,
        t1=points[:, 0] * 1000,
        t2=points[:, 1] * 1000,
        shots=29,
        initial=z,
    )
    old = np.load(root / "full/bank.npy")
    err = np.linalg.norm(v.numpy().T - old) / np.linalg.norm(old)
    u = temporal_basis(v, weights=torch.tensor([1] * 18 + [0.3] * 12))
    delta = np.linalg.norm(u.numpy() - np.load(root / "fullmid/results/basis.npy"))
    print(
        "Relative dictionary error and basis Frobenius difference",
        err,
        delta,
        flush=True,
    )
    np.testing.assert_allclose([err, delta], 0.0, atol=2e-5)


def check_fit(root, ref, device):
    planes = np.load(root / "volume_psf_cpu.npz")
    expected = json.loads((root / "volume_psf_cpu.json").read_text())
    k = torch.tensor(ref["wave"], device=device)
    for name in ("fullmid", "psf_nom"):
        image = torch.zeros((256,) * 3, dtype=torch.complex64, device=device)
        image[:, 128] = torch.tensor(planes[name + "_0"], device=device)
        image[128] = torch.tensor(planes[name + "_1"], device=device)
        if image.is_cuda:
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()
        cal = WaveCalibration.from_shuffling(
            image, k, 0.256, readout_offset=float(ref["k0"])
        )
        if image.is_cuda:
            torch.cuda.synchronize(device)
            print(
                "Peak Torch allocation in bytes",
                torch.cuda.max_memory_allocated(device),
            )
        elapsed = time.perf_counter() - start
        result = torch.stack([(cal.scale - 1) * 100, cal.delay], 1).cpu().numpy()
        print(
            name, elapsed, "s, gain change (%) and delay (samples)", result, flush=True
        )
        np.testing.assert_allclose(
            result,
            [a["parameters"] for a in expected[name]["shape"]],
            atol=1e-3,
            rtol=0,
        )
        del cal, image


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("--device", default="cpu", help="Device for the PSF fit")
    args = parser.parse_args()
    ref = np.load(args.fixture / "full/results/train2.npz")
    check_sequence(ref)
    check_basis(args.fixture, ref)
    check_fit(args.fixture, ref, args.device)
