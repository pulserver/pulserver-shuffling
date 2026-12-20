"""Replay nominal FSE across all shots and evaluate on held-out BrainWeb coils."""

import argparse
import json
from pathlib import Path

import numpy as np
import pypulseqpp as pp
import torch
from basis import _definition
from blochsim.sequence import EpgEngine, TissueProperties
from interval_test import account_for_unsampled_echoes
from profiles import signal
from pulserver_virtual_scanner import _fourier as scanner
from reconstruct import assemble, nrmse
from scipy import fft


def centered_fft(a, axes):
    return fft.fftshift(
        fft.fftn(fft.ifftshift(a, axes=axes), axes=axes, norm="ortho"), axes=axes
    )


def scanner_stream(seq_path, dx):
    timeline = scanner.Timeline(seq_path)
    events = scanner._events(timeline)
    voxel = np.full(3, dx)
    spanned = np.eye(3)
    winds = np.linalg.norm(timeline.readouts.winding * voxel, axis=1)
    timeline.read_free_induction(np.flatnonzero(~scanner._dephases(winds)))
    with account_for_unsampled_echoes():
        orders = scanner._shifted(timeline, events, voxel, spanned)
    pulses = timeline.pulses
    selector_of, selectors = scanner._selectors(
        pulses, scanner._Selection.from_pulses(pulses)
    )
    # This fixture is nonselective and entirely on resonance. Its one active
    # tissue group is at nominal transmit magnitude for every selector.
    assert not np.any(pulses.gradient) and np.all(pulses.waveform == -1)
    assert np.all(timeline.played["rf_freq_hz"][pulses.block] == 0)
    active = np.ones(len(selectors), dtype=bool)
    stream = scanner._stream(
        timeline,
        events,
        orders,
        selector_of,
        active,
        np.arange(len(timeline.readouts)),
        scanner._framed(timeline, None),
    )
    assert np.array_equal(
        stream.readout[stream.kind == 2], np.arange(len(timeline.readouts))
    )
    return timeline, events, stream, len(selectors)


def replay(stream, pairs, boundary, phases=1025):
    """Use real Bloch rotations and phase-grid dephasing at the cached events."""
    t1, t2 = pairs.T
    orders = stream.orders
    # Play the complete cached chronology. Check the phase-grid resolution
    # against a denser grid to rule out coherence-order aliasing.
    theta = 2 * np.pi * np.arange(phases) / phases
    turn = np.exp(1j * theta[:, None])
    shifts = [turn**i for i in range(int(np.max(orders)) + 1)]
    xy = np.zeros((phases, len(pairs)), dtype=np.complex128)
    z = np.ones(xy.shape)
    out = []
    previous_us = stream.time_us[0]
    for i, when_us in enumerate(stream.time_us):
        # There is no diffusion or off-resonance. Shifts commute with free
        # relaxation between RF/ADC events here.
        dt = (when_us - previous_us) * 1e-6
        xy *= np.exp(-dt / t2)
        z = 1 + (z - 1) * np.exp(-dt / t1)
        if stream.kind[i] == 1:
            if stream.use[i] == scanner._EXCITATION:
                if boundary in {"spoil_transverse", "spoil_all"}:
                    xy.fill(0)
                if boundary in {"spoil_longitudinal", "spoil_all"}:
                    z[:] = z.mean(axis=0)
            flip = stream.flip[i]
            axis = np.exp(1j * stream.phase[i])
            local = xy * axis.conjugate()
            z, imag = (
                local.imag * np.sin(flip) + z * np.cos(flip),
                local.imag * np.cos(flip) - z * np.sin(flip),
            )
            xy = (local.real + 1j * imag) * axis
        else:
            out.append((xy.mean(axis=0) * np.exp(-1j * stream.phase[i])).conj())
        if orders[i]:
            xy *= shifts[orders[i]]
        previous_us = when_us
    return np.asarray(out)


def epg_signatures(timeline, stream, selectors, pairs, periodic):
    """Replay the same RF/shift stream using the scanner's BlochSim engine."""
    if periodic:
        settle = min(
            1e6 * pairs[:, 0].max() * np.log(1 / scanner._SETTLED),
            timeline.starts_us[-1],
        )
        played, column = scanner._periodic(stream, settle)
    else:
        played = stream
        column = np.arange(np.count_nonzero(stream.kind == 2))
    b1_index = np.flatnonzero(np.isclose(scanner._LEVELS, 1.0)).item()
    groups = np.full((1, selectors), b1_index)
    description = scanner._description(played, groups, "cpu")
    result = EpgEngine().simulate(
        description,
        TissueProperties(t1_ms=1e3 * pairs[:, 0], t2_ms=1e3 * pairs[:, 1]),
        record="all",
        device=torch.device("cpu"),
    )
    return result.signal.numpy().conj().T[column], len(played.kind)


def fit_data(input_path, data, obj, predictions, independent, dx):
    coils = obj["maps"]
    fields = obj["fields"]
    shape = fields.shape[1:]
    main = ~data["mask"]
    rows, k = data["rows"][main], data["k"][main]
    raw = np.load(input_path / "f0_mrd.npy")[main]
    y, pos, wave, k0, ix = assemble(rows, raw, k, shape, dx)
    y = y.numpy() / np.sqrt(2 * np.prod(shape))
    z, yy, x = [(np.arange(n) - n // 2) * dx for n in shape]
    ramp = np.exp(-2j * np.pi * k0 * x)
    wz, wy = wave.T
    wave_phase = np.exp(-2j * np.pi * (z[:, None, None] * wz + yy[:, None] * wy))
    zi, yi = pos.transpose(2, 0, 1)
    tau = float(data["dwell"]) * 1e-6 * (np.arange(raw.shape[-1]) - raw.shape[-1] // 2)
    raw_tissues = []
    for field, t2 in zip(fields, obj["pairs"][:, 1], strict=True):
        image = coils * ramp * field
        mixed = centered_fft(np.pad(image, [(0, 0)] * 3 + [(32, 32)]), (-1,))
        mixed = centered_fft(mixed * wave_phase, (1, 2))[:, zi, yi, :]
        raw_tissues.append(mixed * (zi >= 0)[None, :, :, None] * np.exp(-tau / t2))
    encoded = np.stack(raw_tissues)
    signature_fit = np.stack(
        [
            np.linalg.lstsq(
                encoded[:, ::2, j].reshape(3, -1).T, y[::2, j].ravel(), rcond=None
            )[0]
            for j in range(len(independent))
        ]
    )

    def assess(s):
        ypred = np.einsum("tbc,catbx->atbx", s, encoded)
        return {
            "held_out_coil_nrmse": nrmse(ypred[1::2], y[1::2]),
            "all_coil_nrmse": nrmse(ypred, y),
        }

    compare = {"fit_per_echo": assess(signature_fit[:, None, :].repeat(ix.shape[1], 1))}
    for name, sig in predictions.items():
        sig = sig[main]
        mean_sig = np.stack(
            [sig[rows[:, 0] == j].mean(axis=0) for j in range(len(independent))]
        )
        compare[name] = {
            **assess(sig[ix]),
            "complex_nrmse_to_fitted_echo_means": [
                nrmse(s, fit)
                for s, fit in zip(mean_sig.T, signature_fit.T, strict=True)
            ],
            "complex_nrmse_to_baseline_echo_means": [
                nrmse(s, ref) for s, ref in zip(mean_sig.T, independent.T, strict=True)
            ],
        }
    return compare, signature_fit


def run(input_path, results):
    seq_path = input_path / "f0.seq"
    obj = np.load(input_path / "object.npz")
    data = np.load(input_path / "f0.npz")
    tr, events, stream, selectors = scanner_stream(seq_path, 0.004)
    pairs = obj["pairs"]
    rows = data["rows"]
    seq = pp.io.read(seq_path)
    independent = signal("fse", seq, pairs)
    epg, played = epg_signatures(tr, stream, selectors, pairs, False)
    epg_periodic, n_periodic = epg_signatures(tr, stream, selectors, pairs, True)
    variants = {
        "basis_fixed_point": independent[rows[:, 0]],
        "scanner_epg": epg,
        "scanner_epg_periodic": epg_periodic,
    }
    for model in ["carry", "spoil_transverse", "spoil_longitudinal", "spoil_all"]:
        variants[model] = replay(stream, pairs, model)
    high = replay(stream, pairs, "carry", phases=2049)
    np.testing.assert_allclose(high, variants["carry"], atol=1e-10)
    moment = tr.moment(events.block, events.time_us - tr.starts_us[events.block])
    excitation = np.flatnonzero(
        (stream.kind == 1) & (stream.use == scanner._EXCITATION)
    )
    read = np.flatnonzero(stream.kind == 2)
    before = excitation[1:] - 1
    assert np.array_equal(stream.kind, events.kind)
    at_shot = np.searchsorted(excitation, read, side="right") - 1
    # The scanner chooses an echo sample by its modeled pathway. For direct
    # encoding we convert its echo weight to the declared center sample, the
    # time origin used by the independent sample-by-sample T2 factors.
    center = int(_definition(seq, "kSpaceCenterSample"))
    dwell_s = float(data["dwell"]) * 1.0e-6
    factor = np.exp(-(center - tr.readouts.echo[:, None]) * dwell_s / pairs[:, 1])
    controls, fit = fit_data(
        input_path,
        data,
        obj,
        {
            **variants,
            **{
                name + "_adc_aligned": v * factor
                for name, v in variants.items()
                if name != "basis_fixed_point"
            },
        },
        independent,
        0.004,
    )
    result = {
        "shot_count": len(excitation),
        "first_imaging_zero_based_shot": int(at_shot[~data["mask"]].min()),
        "event_count_full": played,
        "event_count_periodic": n_periodic,
        "excitation_period_s": np.unique(
            np.diff(stream.time_us[excitation]) * 1e-6
        ).tolist(),
        "boundary_orders": np.unique(stream.orders[before]).tolist(),
        "scanner_echo_offset_from_declared_center_us": np.unique(
            (tr.readouts.echo[~data["mask"]] - center) * dwell_s * 1e6
        ).tolist(),
        "fitted_echo_means_nrmse_to_baseline": [
            nrmse(f, ref) for f, ref in zip(fit.T, independent.T, strict=True)
        ],
        "boundary_moment_cycles_across_4mm_range_xyz": [
            v.tolist()
            for v in [
                np.min(np.diff(moment, axis=0)[before] * 0.004, axis=0),
                np.max(np.diff(moment, axis=0)[before] * 0.004, axis=0),
            ]
        ],
        "complex_nrmse_to_scanner_epg": {
            name: [nrmse(s, ref) for s, ref in zip(sig.T, epg.T, strict=True)]
            for name, sig in variants.items()
        },
        "replay_controls": controls,
    }
    results.mkdir(parents=True, exist_ok=True)
    (results / "fse_history.json").write_text(json.dumps(result, indent=2) + "\n")
    np.savez_compressed(
        results / "fse_history.npz",
        **variants,
        fitted=fit,
        rows=rows,
        imaging_mask=~data["mask"],
        shot=at_shot,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("out"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    run(args.input_dir, args.results_dir)
