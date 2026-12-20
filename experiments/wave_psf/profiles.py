import basis
import spoiled

train = [
    (t, u) for t in [0.55, 0.85, 1.25, 1.55, 2.0] for u in [0.03, 0.06, 0.12, 0.19]
]


def signal(name, s, points):
    if name == "fse":
        # Receiver sign of the virtual scanner for this CPMG protocol
        import numpy as np

        pulses, echoes, startup, tr = basis._train(name, s)
        return basis._fse(pulses, echoes, tr, *np.asarray(points).T, None)[
            startup:
        ].conj()
    return spoiled.signals(s, points)
