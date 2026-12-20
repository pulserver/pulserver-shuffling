"""RF-spoiled MPRAGE temporal profiles from BlochSim's SPGR train model."""

import numpy as np
from basis import _rotation, _train
from blochsim.models import SPGRTrainModel
from blochsim.sequence import wait


class _InversionCycle(SPGRTrainModel):
    """Include recovery up to the next inversion in each modeled repetition."""

    def layout(self, *, recovery, **sequence):
        return [*super().layout(**sequence), wait(recovery * 1e-3)]


def signals(seq, tissues):
    """Return repeated-cycle MPRAGE signatures, time by tissue.

    On-resonance, uniform B1, ideal adiabatic inversion, idealized instantaneous
    excitation, and one EPG order of gradient spoiling per excitation. A cycle
    begins at the inversion center and ends at the next inversion center.
    """
    pulses, echoes, _, cycle_s = _train("mprage", seq)
    excitation_times = np.array([time for time, _ in pulses[1:]])
    flips = np.rad2deg([_rotation(rf)[0] for _, rf in pulses[1:]])
    sample_times = np.array([time for time, _ in echoes])
    spacing = float(np.diff(excitation_times).mean())
    te = float((sample_times - excitation_times).mean())
    ti = float(excitation_times[0])
    count = len(excitation_times)
    if not np.allclose(excitation_times, ti + np.arange(count) * spacing, atol=1e-8):
        raise ValueError("Repeated excitation spacing must be uniform")
    if not np.allclose(sample_times - excitation_times, te, atol=1e-8):
        raise ValueError("Echo time must be uniform")
    t1, t2 = 1000 * np.asarray(tissues).T
    model = _InversionCycle(
        flip=flips,
        TR=spacing * 1000,
        TE=te * 1000,
        nshots=count,
        pulse_duration=0.0,
        inversion="ideal",
        spoiler=ti * 1000,
        rf_spoiling=117.0,
        recovery=(cycle_s - ti - count * spacing) * 1000,
        T1=t1,
        T2=t2,
    )
    # The scanner Fourier convention uses the conjugate of BlochSim's EPG
    # receive signal. Apply the same convention before the basis is fitted.
    return np.asarray(model(repetitions=12)).T.conj()
