"""Signal dictionaries for RF-spoiled MPRAGE and refocused echo trains."""

from __future__ import annotations

import torch
from blochsim import Subspace
from blochsim.models import FSEModel, SPGRTrainModel
from blochsim.operators import Excitation, Sample, SpoilTransverse, Wait


class _InversionCycle(SPGRTrainModel):
    def layout(self, *, recovery, **sequence):
        # The terminal probe measures the longitudinal state just before inversion.
        # It never enters the scanner sequence or the temporal basis.
        return [
            *super().layout(**sequence),
            Wait(recovery * 1e-3),
            SpoilTransverse(),
            Excitation(torch.pi / 2),
            Sample(),
        ]


def mprage_signals(
    flip, spacing, te, ti, tr, *, t1, t2, shots, dummies=3, initial=1.0, states=256
):
    """Return mean RF-spoiled MPRAGE signals, tissue by time, in scanner phase.

    Parameters
    ----------
    flip : array_like
        Excitation flip train in degrees.
    spacing, te, ti, tr : float
        Excitation spacing, echo time, first excitation time after ideal
        inversion and inversion spacing in ms. All times are centre to centre.
    t1, t2 : array_like
        Tissue relaxation times in ms. Tensor inputs set the simulation device.
    shots, dummies : int
        Recorded and discarded trains. Only recorded trains contribute to the mean.
    initial : array_like
        Longitudinal magnetization relative to equilibrium before the first
        dummy inversion. Include any preceding GRE history here.
    states : int
        EPG states retained within each train. The model uses a 117 degree
        RF spoiling increment and ideal inter-train transverse spoiling.
    """
    t1 = torch.as_tensor(t1)
    t2 = torch.as_tensor(t2, device=t1.device)
    flip = torch.as_tensor(flip, device=t1.device)
    recovery = tr - ti - spacing * flip.numel()
    if (
        flip.ndim != 1
        or not flip.numel()
        or recovery < 0
        or not 0 <= te <= spacing
        or ti < 0
        or spacing <= 0
    ):
        raise ValueError("Invalid inversion timing or flip train")
    if shots < 1 or dummies < 0:
        raise ValueError("Expected recorded trains and a nonnegative dummy count")
    model = _InversionCycle(
        flip=flip,
        TR=spacing,
        TE=te,
        nshots=flip.numel(),
        pulse_duration=0.0,
        inversion="ideal",
        spoiler=ti,
        rf_spoiling=117.0,
        recovery=recovery,
        states=states,
    )
    # At fixed tissue properties the entire response is affine in initial Z0.
    zero, one = [model(T1=t1, T2=t2, inv_efficiency=v).conj() for v in (0.0, 1.0)]
    z = torch.as_tensor(initial, device=t1.device)
    total = torch.zeros_like(zero[..., :-1])
    for i in range(dummies + shots):
        state = zero + (one - zero) * z[..., None]
        z = state[..., -1].imag
        if i >= dummies:
            total = total + state[..., :-1]
    return total / shots


def fse_signals(flip, spacing, tr, *, t1, t2, startup=0, states=None, repetitions=2):
    """Simulate a CPMG echo train and retain the acquired echoes.

    Parameters
    ----------
    flip : array_like
        Actual refocusing angles in degrees, including startup pulses.
    spacing, tr : float
        Echo spacing and excitation repetition time in ms.
    t1, t2 : array_like
        Tissue relaxation times in ms.
    startup : int
        Unacquired echoes at the start of the train.
    states : int, optional
        Retained EPG orders. Defaults to one more than the number of pulses.
    repetitions : int
        Train repetitions. BlochSim records the final train.
    """
    t1 = torch.as_tensor(t1)
    flip = torch.as_tensor(flip, device=t1.device)
    if flip.ndim != 1 or not 0 <= startup < flip.numel():
        raise ValueError("Expected at least one acquired echo")
    model = FSEModel(
        flip=flip,
        ESP=spacing,
        TR=tr,
        states=flip.numel() + 1 if states is None else states,
        repetitions=repetitions,
    )
    return model(T1=t1, T2=torch.as_tensor(t2, device=t1.device))[..., startup:]


def temporal_basis(signals, rank=2, *, weights=None):
    """Return an orthonormal complex basis of shape (time, rank).

    Parameters
    ----------
    signals : torch.Tensor
        Tissue by time dictionary in scanner phase. Each row is normalized.
    rank : int
        Number of retained principal components.
    weights : torch.Tensor, optional
        Positive multiplier per normalized tissue signal before the SVD.
    """
    if signals.ndim != 2:
        raise ValueError("Expected a tissue by time dictionary")
    if not isinstance(rank, int) or not 1 <= rank <= min(signals.shape):
        raise ValueError("Rank must fit the dictionary dimensions")
    x = signals.to(torch.complex128)
    norm = torch.linalg.vector_norm(x, dim=1, keepdim=True)
    if not bool(torch.isfinite(norm).all() & (norm > 0).all()):
        raise ValueError("Dictionary rows must be finite and nonzero")
    x = x / norm
    if weights is not None:
        w = torch.as_tensor(weights, device=x.device)
        if w.shape != (len(x),) or not bool(torch.isfinite(w).all() & (w > 0).all()):
            raise ValueError("Expected one finite positive weight per tissue")
        x = x * w[:, None]
    u = Subspace(x, rank=rank).basis
    peak = u.gather(0, u.abs().argmax(dim=0, keepdim=True))
    return (u * torch.exp(-1j * peak.angle())).to(torch.complex64)
