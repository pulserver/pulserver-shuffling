"""Cross-check BlochSim FSE signatures against independently rotated isochromats."""

import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from basis import _fse
from blochsim.models import FSEModel
from pulserver_virtual_scanner import BrainWeb

R = Path("results")
points = np.array([[4.3, 2.0], [1.2953240042049061, 0.076], [0.887010731267775, 0.071]])


def reference(seq, points, b1=1.0):
    # Synthetic RF records hold the integrated angles read from the generated sequence.
    rf = [
        (
            t,
            SimpleNamespace(
                signal=np.full(3, a * b1 / (2 * np.pi)), shape_dur=1.0, phase_offset=p
            ),
        )
        for t, a, p in zip(seq["times"], seq["flips"], seq["phases"])
    ]
    return _fse(
        rf, list(zip(seq["te"], seq["rx"])), float(seq["tr"]), *np.array(points).T, None
    )[6:].conj()


def epg(seq, samples, states=96, reps=10):
    t1, t2, b1 = np.array(samples, dtype="f").T
    m = FSEModel(
        flip=np.rad2deg(seq["flips"][1:]).astype("f"),
        ESP=4.32,
        exc_flip=90.0,
        TR=3200.0,
        states=states,
        T1=t1 * 1000,
        T2=t2 * 1000,
        B1=b1,
    )
    return np.asarray(m(repetitions=reps)).reshape(len(t1), -1)[:, 6:].T


def training():
    return [(u, v) for u in [0.7, 1.0, 1.3, 1.6] for v in [0.05, 0.075, 0.1]] + [
        (u, v) for u in [3.5, 4.0, 4.5, 5.0] for v in [1.5, 2.0, 2.5]
    ]


def anatomy():
    b = BrainWeb(directory=Path("data"), susceptibility=False)
    m = b.fractions
    a = m[2:178, ::-1, ::-1, 1:4].copy()
    a[..., 1] += m[2:178, ::-1, ::-1, 8]
    fields = np.zeros((3, 176, 256, 256), "f")
    fields[:, :, 19:236, 37:218] = (a * np.array([1.0, 0.86, 0.77], "f")).transpose(
        3, 0, 1, 2
    )
    np.save("fields.npy", fields)


if __name__ == "__main__":
    seq = np.load(R / "train2.npz")
    t = time.time()
    S = reference(seq, points)
    print("independent", time.time() - t, S[[0, 127, -1]], flush=True)
    b = epg(seq, [(*p, 1.0) for p in points], states=160)
    print(
        "epg",
        time.time() - t,
        b[[0, 127, -1]],
        np.linalg.norm(abs(b) - abs(S), axis=0) / np.linalg.norm(S, axis=0),
        flush=True,
    )
    bank = epg(seq, [(*p, 1.0) for p in training()], states=160)
    U = np.linalg.svd(bank / np.linalg.norm(bank, axis=0), full_matrices=False)[0][
        :, :5
    ]
    print(
        "projection",
        np.linalg.norm(U[:, :3] @ (U[:, :3].conj().T @ S) - S, axis=0)
        / np.linalg.norm(S, axis=0),
        flush=True,
    )
    np.savez(R / "signals.npz", S=S, U=U, epg=b, bank=bank, points=points)
    anatomy()
