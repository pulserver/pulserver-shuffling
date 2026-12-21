"""Diagnostic MPRAGE basis for an ideal inter-train spoiler using BlochSim 0.0.34."""

import json
from pathlib import Path

import numpy as np
from blochsim.sequence import excitation, sample, spoil_transverse

from early_metrics import FRAMES as ix
from mprage_inputs import training_points
from spoiled import _InversionCycle


class Probe(_InversionCycle):
    def layout(self, **kw):
        # Read Z0 only after the cycle. This diagnostic pulse never enters the sequence.
        return [
            *super().layout(**kw),
            spoil_transverse(),
            excitation(np.pi / 2),
            sample(),
        ]


def model_for(seq, pts, cls):
    tx = seq["tx"]
    esp = np.diff(tx).mean()
    return cls(
        flip=np.rad2deg(seq["flips"]),
        TR=esp * 1000,
        TE=(seq["adc"] - tx).mean() * 1000,
        nshots=len(tx),
        pulse_duration=0.0,
        inversion="ideal",
        spoiler=tx[0] * 1000,
        rf_spoiling=117.0,
        recovery=(float(seq["tr"]) - tx[0] - len(tx) * esp) * 1000,
        T1=pts[:, 0] * 1000,
        T2=pts[:, 1] * 1000,
    )


def dictionary(seq, pts, shots, dummies=3, initial=1.0):
    model = model_for(seq, pts, Probe)
    # The signal and final Z0 are affine in initial Z0. Obtain both endpoints from the engine.
    zero, one = [
        np.asarray(model(repetitions=1, states=256, inv_efficiency=v)).T.conj()
        for v in (0.0, 1.0)
    ]
    z = initial
    keep = []
    for j in range(dummies + shots):
        state = zero + (one - zero) * z
        z = state[-1].imag
        if j >= dummies:
            keep.append(state[:-1])
    return np.stack(keep)


def bank(seq, pts, states):
    model = model_for(seq, pts, _InversionCycle)
    return np.asarray(model(repetitions=12, states=states)).T.conj()


def study():
    tr = np.load("results/train2.npz")
    inp = np.load("results/signals.npz")
    s = np.load("results/aligned.npz")["carry"]
    truth = s.mean(0)
    params = np.asarray(training_points())
    probe = dictionary(tr, inp["points"], len(s))
    err = np.linalg.norm(probe - s, axis=(0, 1)) / np.linalg.norm(s, axis=(0, 1))
    out = {"epg_vs_isochromats": err.tolist()}
    # Time saved by skipping startup trains has a cost in signal consistency.
    # This applies to the uniform-Z model at thermal equilibrium only.
    h = dictionary(tr, inp["points"], 35, dummies=0)
    np.testing.assert_allclose(h[3 : 3 + len(s)], probe, atol=2e-6)
    out["first_vs_final_train_pct"] = (
        100 * np.linalg.norm(h[:4] - h[-1], axis=1) / np.linalg.norm(h[-1], axis=0)
    ).tolist()
    assert max(err) < 1.0e-5
    mask = np.load("mask.npy")
    f = np.load("fields.npy", mmap_mode="r")[:, mask]
    gram = f.astype("d") @ f.T
    np.save("field_gram.npy", gram)
    z0 = dictionary(tr, params, len(s)).mean(0)
    np.save("bank.npy", z0)
    full = bank(tr, params, 256)
    np.testing.assert_allclose(
        bank(tr, params, 64), inp["bank"], rtol=1.0e-5, atol=1.0e-6
    )
    stats = {}
    for name, b in [("original", inp["bank"]), ("carry256", full), ("uniform256", z0)]:
        u = np.linalg.svd(
            b.astype("D") / np.linalg.norm(b, axis=0), full_matrices=False
        )[0]
        for k in (2, 3, 4):
            q = u[:, :k]
            P = q @ (q.conj().T @ truth)
            residual = P - truth

            frame_num = np.zeros(len(ix))
            frame_den = np.zeros(len(ix))
            for j in range(0, f.shape[1], 65536):
                a = f[:, j : j + 65536]
                ref = abs(truth[ix] @ a)
                diff = abs(P[ix] @ a) - ref
                frame_num += np.sum(diff**2, axis=1)
                frame_den += np.sum(ref**2, axis=1)
            key = name + "_" + str(k)
            stats[key] = {
                "frames_pct": (100 * np.sqrt(frame_num / frame_den)).tolist(),
                "tissue_complex_pct": (
                    100
                    * np.linalg.norm(residual, axis=0)
                    / np.linalg.norm(truth, axis=0)
                ).tolist(),
                "pooled_complex_pct": float(
                    100
                    * np.sqrt(
                        np.trace(residual.conj().T @ residual @ gram).real
                        / np.trace(truth.conj().T @ truth @ gram).real
                    )
                ),
            }
            print(key, np.round(stats[key]["frames_pct"], 2), flush=True)
    out.update(ix=ix, projection=stats)
    Path("study.json").write_text(json.dumps(out, indent=2))


def build():
    D = np.load("bank.npy")
    assert D.shape == (256, 30)
    u, s, _ = np.linalg.svd(D / np.linalg.norm(D, axis=0), full_matrices=False)
    for v in u.T:
        v *= np.exp(-1j * np.angle(v[abs(v).argmax()]))
    print("singular values", s[:6], flush=True)
    np.save("results/basis.npy", u[:, :2].astype("F"))


if __name__ == "__main__":
    import sys

    if sys.argv[1:] == ["study"]:
        study()
    elif sys.argv[1:] == ["build"]:
        build()
    else:
        raise SystemExit("Use study in target, then build in matched")
