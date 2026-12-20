"""Read-only preflight for a single Cartesian volume, optionally repeated at multiple echo times.
The default assumes one volume per ECO. Use --train for a shuffled single volume.
"""

import argparse
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pypulseqpp as pp
from pulserver import ir
from pulserver.proxy import SequenceTable
from scipy.ndimage import binary_erosion


def check(source, train=False):
    """Count eligible nonzero support assuming every ADC line has signal."""
    s = pp.io.read(source)
    lab = s.evaluate_labels(evolution="adc")
    pos = np.stack([lab["PAR"], lab["LIN"]], 1)
    ref = np.asarray(lab.get("REF", np.zeros(len(pos))), bool)
    eco = np.asarray(lab.get("ECO", np.zeros(len(pos))), int)
    dims = np.array(s.definitions["Matrix"], int)[[2, 1]]
    fov = np.array(s.definitions["FOV"], float)[[2, 1]]
    if np.any(pos < 0) or np.any(pos >= dims):
        raise ValueError("labels outside encoded volume")
    if not ref.any():
        return [dict(status="No REF samples. Paired Wave calibration does not apply.")]
    groups = np.zeros_like(eco) if train else eco
    tr = np.asarray(s.definitions["TR"], float).ravel()
    if len(tr) != 1:
        raise ValueError("one constant shot TR is required")
    tr = float(tr[0])
    rows = []
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "copy.seq"
        shutil.copyfile(source, p)
        ir.convert(p, pp.Opts())
        tab = SequenceTable.read(p)
        adc = np.asarray(s.adc_times()[0])
        if len(adc) != len(pos) * tab.readout_k(0).shape[1]:
            raise ValueError("one ADC length is required")
        start = adc.reshape(len(pos), -1)[:, 0]
        anchor = None
        if train:
            pulses = s.rf_times(compat=False)
            anchor = np.asarray(pulses.of("inversion").tfp[0])
            if not len(anchor):
                anchor = np.asarray(pulses.of("excitation").tfp[0])
            previous = np.searchsorted(anchor, start, side="right") - 1
            if previous.min() < 0:
                raise ValueError("no RF before ADC")
            phase = start - anchor[previous]
        for group in np.unique(groups):
            same = groups == group
            r = np.flatnonzero(same & ref)
            w = np.flatnonzero(same & ~ref)
            lut = {tuple(pos[i]): i for i in r}
            pairs = [(i, lut[tuple(pos[i])]) for i in w if tuple(pos[i]) in lut]
            if not pairs:
                rows.append(dict(group=int(group), pairs=0, eligible=0))
                continue

            def wave(i, j):
                return (tab.readout_k(int(i)) - tab.readout_k(int(j))).T[:, [2, 1]]

            v = wave(*pairs[0])
            total = np.zeros_like(v, dtype=float)
            worst = 0.0
            for i, j in pairs:
                diff = wave(i, j)
                worst = max(worst, float(abs(diff - v).max()))
                total += diff
            if worst > 0.005:
                raise ValueError("multiple trajectories within one group")
            k = total / len(pairs)
            margin = np.ceil(abs(k).max(0) * fov).astype(int)
            mask, image = np.zeros((2, *dims), bool)
            mask[tuple(pos[r].T)] = True
            image[tuple(pos[w].T)] = True
            keep = binary_erosion(mask, np.ones(2 * margin + 1, bool)) & image
            dt = np.array([start[i] - start[j] for i, j in pairs])
            gap = (
                np.array([phase[i] - phase[j] for i, j in pairs])
                if train
                else dt - tr * np.rint(dt / tr)
            )
            same_slot = np.abs(gap) < 2.0e-6
            result = dict(
                group=int(group),
                same_slot=int(same_slot.sum()),
                ref_unique=len(lut),
                pairs=len(pairs),
                min_gap_us=float(np.min(abs(gap))) * 1e6,
                margin_zy=margin.tolist(),
                eligible=int(keep.sum()),
            )
            if "ECO" in lab:
                result["matched_ECO"] = sum(int(eco[i] == eco[j]) for i, j in pairs)
            if train:
                esp = float(np.asarray(s.definitions["EchoSpacing"]).ravel()[0])
                slots = np.rint(gap / esp)
                result["max_slot_rounding_error_us"] = (
                    float(np.max(abs(gap - slots * esp))) * 1e6
                )
                result["eligible_same_slot"] = sum(
                    int(keep[tuple(pos[i])] and yes)
                    for (i, _), yes in zip(pairs, same_slot)
                )
            rows.append(result)
    return rows


def examples():
    # Fixed physical geometry, sparse lattice outside the central rectangle.
    result = {}
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "case.seq"
        for name, fn, opts in [
            (
                "MEGRE",
                pp.sequences.gre_multiecho3D_sequence,
                dict(n_echoes=3, echo_shift=1),
            ),
            ("FSE", pp.sequences.fse3D_sequence, dict(etl=60, te=None, tr=2.5)),
            ("MPRAGE", pp.sequences.mprage3D_sequence, {}),
        ]:
            for y, z in [(24, 16), (32, 24)]:
                s = fn(
                    pp.Opts(),
                    n_x=256,
                    n_y=256,
                    n_z=176,
                    fov_x=0.256,
                    fov_y=0.256,
                    fov_z=0.176,
                    n_acs_y=y,
                    n_acs_z=z,
                    ry=4,
                    rz=4,
                    n_dummy=3,
                    wave_amplitude=0.006,
                    wave_cycles=8,
                    readout_oversampling=2.0,
                    readout_bandwidth_hz=250000.0,
                    **opts,
                )
                assert s.check_timing()[0]
                pp.io.write(s, p)
                r = check(p, train=name != "MEGRE")
                print(name, y, z, r, flush=True)
                result[f"{name}_{y}_{z}"] = r
                Path("results").mkdir(exist_ok=True)
                Path("results/support.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sequence", type=Path, nargs="?")
    parser.add_argument("--train", action="store_true")
    args = parser.parse_args()
    if args.sequence:
        print(json.dumps(check(args.sequence, args.train), indent=2))
    else:
        examples()
