"""Count usable calibration lines from the serialized Wave gradients and phase-encode labels."""

import json

import numpy as np
import pypulseqpp as pp
from acquisitions import P, prescribed
from pulserver import ir
from pulserver.proxy import SequenceTable
from scipy.ndimage import binary_erosion


def shot(name, width, cycles):
    amp = {2: 0.0015, 8: 0.006}[cycles]
    s = prescribed(name, width, True, cycles, amp)
    assert s.check_timing()[0]
    p = P / "coverage.seq"
    pp.io.write(s, p)
    ir.convert(p, pp.Opts())
    tab = SequenceTable.read(p)
    lab = s.evaluate_labels(evolution="adc")
    ref = lab["REF"].astype(bool)
    pos = np.stack([lab["PAR"], lab["LIN"]], 1)
    index = {tuple(pos[i]): i for i in np.flatnonzero(ref)}
    k = []
    for i in np.flatnonzero(~ref):
        j = index.get(tuple(pos[i]))
        if j is not None:
            k.append((tab.readout_k(int(i)) - tab.readout_k(int(j))).T[:, [2, 1]])
    assert np.ptp(k, axis=0).max() < 0.005
    k = np.mean(np.array(k, dtype=float), axis=0)
    np.save(P / f"clinical_{name}{cycles}_{width}.npy", k)
    mask, imaging = np.zeros((2, 176, 256), bool)
    for keep, v in [(ref, mask), (~ref, imaging)]:
        v[tuple(pos[keep].T)] = True
    margin = np.ceil(abs(k).max(0) * [0.176, 0.256]).astype(int)
    eligible = binary_erosion(mask, np.ones(2 * margin + 1)) & imaging
    result = dict(
        seq=name,
        cycles=cycles,
        ny=width,
        nz=24,
        margin=margin.tolist(),
        eligible=int(eligible.sum()),
        acq_s=float(s.duration()[0]),
        dwell_us=float(np.diff(s.adc_times()[0][:2])[0] * 1.0e6),
        ref=int(ref.sum()),
        encoded=int((~ref).sum()),
    )
    print(result, flush=True)
    return k, result


if __name__ == "__main__":
    results = []
    for cycles in [8, 2]:
        target = None
        for name in ["g", "f", "m"]:
            k, r = shot(name, 32, cycles)
            if target is None:
                target = k
            r["diff_from_GRE"] = float(abs(k - target).max())
            results.append(r)
            (P / "coverage.json").write_text(json.dumps(results, indent=2))
