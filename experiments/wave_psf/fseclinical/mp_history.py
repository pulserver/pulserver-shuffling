"""Isolate longitudinal order memory between inversion cycles in the signal check."""

import json
from pathlib import Path

import numpy as np
from spoiled import _InversionCycle

D = Path("results")


def check_history():
    seq = np.load(D / "train2.npz")
    inp = np.load(D / "signals.npz")
    t1, t2 = inp["points"].T
    tx, adc = seq["tx"], seq["adc"]
    spacing = np.mean(np.diff(tx))
    model = _InversionCycle(
        flip=np.rad2deg(seq["flips"]),
        TR=spacing * 1000,
        TE=(adc - tx).mean() * 1000,
        nshots=len(tx),
        pulse_duration=0.0,
        inversion="ideal",
        spoiler=tx[0] * 1000,
        rf_spoiling=117.0,
        recovery=(float(seq["tr"]) - tx[0] - len(tx) * spacing) * 1000,
        T1=t1 * 1000,
        T2=t2 * 1000,
    )
    S = np.asarray(model(repetitions=1)).T.conj()
    R = inp["epg"]
    phase = np.arange(1025)[:, None] * 2 * np.pi / 1025

    def run(carry):
        z = np.ones((len(phase), len(t1)))
        for k in range(12):
            z = -z
            f = np.zeros_like(z, dtype=complex)
            last = 0.0
            history = []
            for j, ti in enumerate(tx):
                dt = ti - last
                z = 1 + (z - 1) * np.exp(-dt / t1)
                f *= np.exp(-dt / t2 + 1j * phase)
                ax = np.exp(1j * np.deg2rad(117.0) * j * (j + 1) / 2)
                c, s = np.cos(seq["flips"][j]), np.sin(seq["flips"][j])
                v = f * ax.conjugate()
                f = (v.real + 1j * (v.imag * c - z * s)) * ax
                z = v.imag * s + z * c
                history.append(
                    (f.mean(0) * np.exp(-(adc[j] - ti) / t2) * ax.conjugate()).conj()
                )
                last = ti
            z = 1 + (z - 1) * np.exp(-(seq["tr"] - last) / t1)
            if not carry:
                z[:] = z.mean(axis=0)
            if k == 0:
                first = np.array(history)
        return first, np.array(history)

    first, full = run(True)
    _, avg = run(False)

    def rel(a, b):
        return (np.linalg.norm(a - b, axis=0) / np.linalg.norm(b, axis=0)).tolist()

    report = {
        "single": rel(S, first),
        "cycle12_all_z": rel(R, full),
        "cycle12_uniform_z": rel(R, avg),
        "uniform_vs_fixture": rel(avg, np.load(D / "aligned.npz")["carry"].mean(0)),
    }
    for n in (64, 128, 256):
        first_epg = np.asarray(model(repetitions=1, states=n)).T.conj()
        last_epg = np.asarray(model(repetitions=12, states=n)).T.conj()
        report[str(n)] = {
            "single": rel(first_epg, first),
            "cycle12_all_z": rel(last_epg, full),
            "cycle12_uniform_z": rel(last_epg, avg),
        }
    # High-order EPG must agree with the matched isochromat boundary condition.
    assert max(report["128"]["single"]) < 1.0e-5
    assert max(report["256"]["cycle12_all_z"]) < 5.0e-4
    print(report)
    (D / "history.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    check_history()
