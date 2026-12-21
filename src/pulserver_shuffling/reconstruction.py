"""Wave Shuffling reconstruction from phase-corrected Cartesian readouts."""

from __future__ import annotations

import math

import bartorch as bt
import torch

_SPATIAL = (-3, -2, -1)


def pack_views(data, eco, par, lin):
    """Group readouts by zero-based ECO, preserving order within each frame.

    Parameters
    ----------
    data : torch.Tensor
        Phase-corrected imaging data (coil, view, readout). Exclude reference
        and dummy scans before packing.
    eco, par, lin : array_like
        Train index, partition and line from the same ADC events, respectively.
        Each train index must have the same number of views.

    Returns
    -------
    samples, positions : tuple of torch.Tensor
        Samples (coil, time, view, readout) and host indices (time, view, 2)
        in (z, y) order.
    """
    if data.ndim != 3 or data.shape[1] == 0:
        raise ValueError("Expected (coil, view, readout) imaging data")
    labels = []
    for a in (eco, par, lin):
        v = torch.as_tensor(a, device="cpu")
        if (
            v.shape != (data.shape[1],)
            or v.dtype == torch.bool
            or v.is_complex()
            or v.is_floating_point()
        ):
            raise ValueError("Expected one integer label per view")
        labels.append(v.long())
    t, z, y = labels
    if t.min() < 0 or t.max() >= len(t):
        raise ValueError("Invalid ECO")
    counts = t.bincount()
    if not (counts == counts[0]).all():
        raise ValueError("Require equal counts from ECO zero through the last frame")
    order = t.argsort(stable=True)
    pos = torch.stack((z, y), -1)[order].reshape(len(counts), -1, 2)
    return data.index_select(1, order.to(data.device)).unflatten(1, pos.shape[:2]), pos


@torch.no_grad()
def receive_maps(gre, shape, coils):
    """Fit NLINV on a dedicated GRE centre and compress after RSS normalization.

    Parameters
    ----------
    gre : torch.Tensor
        Complex64 Cartesian k-space centre (coil, z, y, x), e.g. 32 cubed,
        cropped to the same FOV as the imaging scan.
    shape : tuple of int
        Reconstruction grid (z, y, x).
    coils : int
        Number of retained virtual coils.

    Returns
    -------
    maps, compression : tuple of torch.Tensor
        Virtual coil maps and a (virtual, physical) matrix. Apply the same
        matrix to the coil axis of the imaging data before reconstruction.
    """
    if gre.ndim != 4 or gre.dtype != torch.complex64 or not 1 <= coils <= len(gre):
        raise ValueError("Expected complex64 GRE data and a valid virtual coil count")
    if len(shape) != 3 or any(n < m for n, m in zip(shape, gre.shape[1:], strict=True)):
        raise ValueError("GRE centre must fit inside the reconstruction grid")
    low = bt.apps.nlinv_maps(
        gre.contiguous(), size=max(gre.shape[1:]), sobolev=5, phase_pole=6
    )
    w = gre.flatten(1)
    q = (
        torch.linalg.eigh(w @ w.mH)
        .eigenvectors.flip(1)
        .mH[:coils]
        .resolve_conj()
        .contiguous()
    )
    # Stream physical coils. Compressing first would lose the norm of discarded modes.
    rss = gre.real.new_zeros(shape)
    maps = gre.new_zeros((coils, *shape))
    for j, m in enumerate(low):
        a = bt.ifft(bt.resize(bt.fft(m.contiguous(), _SPATIAL), tuple(shape)), _SPATIAL)
        rss.add_(a.abs().square_())
        maps.flatten(1).addmm_(q[:, j : j + 1], a.reshape(1, -1))
    maps.div_(rss.sqrt_().clamp_min_(1e-12))
    return maps, q


def _solve(
    data,
    sensitivities,
    basis,
    positions,
    calibration,
    support,
    coil_batch,
    rho,
    weight,
    iterations,
):
    shape = sensitivities.shape[1:]
    rank = basis.shape[1]
    op = bt.linop.WaveSense(
        sensitivities,
        (rank, *shape),
        readout=data.shape[-1],
        centred=True,
        calibration=calibration,
        positions=positions,
        basis=basis.T.contiguous(),
        ndim=3,
        device=str(data.device),
        coil_batch=coil_batch,
        toeplitz=True,
    )
    # Undo BART's Gaussian width factor so weight is in coefficient units.
    m = 8**3
    width = (
        math.sqrt(m)
        + math.sqrt(rank)
        + math.sqrt(math.log(math.prod(shape) // m * min(m, rank)))
    )
    prior = bt.priors.LocallyLowRank(
        _SPATIAL, weight / width, joint_axes=_SPATIAL, block=8, randshift=True
    )
    solver = bt.optim.ADMMBlock(
        [prior], rho=rho, alpha=1.0, cg_maxiter=4, cg_tol=0.0, fast=True
    )
    state = solver.start(data, op)
    for _ in range(iterations):
        state = solver(state, op)
        if support is not None:
            state.z[0].mul_(support)
            state.u[0].mul_(support)
    return state.z[0]


@torch.no_grad()
def reconstruct(
    data,
    maps,
    basis,
    positions,
    trajectory,
    fov,
    *,
    support=None,
    readout_offset=0.0,
    iterations=32,
    weight=2e-5,
    calibration_passes=0,
    coil_batch=1,
):
    """Return complex coefficient volumes and the Wave calibration used.

    Parameters
    ----------
    data : torch.Tensor
        Complex64 samples (coil, time, view, readout) in centred unitary FFT units.
    maps : torch.Tensor
        Complex64 sensitivities (coil, z, y, x) on the data device. Normalize
        before compression. Each spatial size must be divisible by eight.
    basis : torch.Tensor
        Orthonormal temporal basis (time, rank), e.g. from temporal_basis.
    positions : torch.Tensor
        Zero-based phase locations (time, view, 2) ordered as z, y.
        The current protocol visits each sampled phase location once.
    trajectory : array_like
        Common residual (kz, ky) at each ADC sample in cycles/m, after
        removal of the nominal phase-encode grid.
    fov : tuple of float
        Image field of view (z, y, x) in metres.
    support : torch.Tensor, optional
        Boolean spatial mask on the data device. The penalty uses its mean map power.
    readout_offset : float
        Constant shift from the centred readout grid in cycles/m.
    iterations : int
        Outer iterations of shifted 8 cubed LLR-ADMM, up to four CG steps each.
    weight : float
        Effective LLR weight for unitary data in the calibration study's units.
    calibration_passes : int
        Zero uses the prescribed trajectory. One or two runs a 12-step solve
        before each blind fit of the first coefficient.
    coil_batch : int
        Number of coils processed together by WaveSense.
    """
    if (
        data.ndim != 4
        or maps.ndim != 4
        or data.shape[0] != maps.shape[0]
        or min(data.shape) < 1
    ):
        raise ValueError("Expected matching coil-first data and maps")
    if (
        data.device != maps.device
        or data.dtype != torch.complex64
        or maps.dtype != torch.complex64
    ):
        raise ValueError("Expected complex64 data and maps on one device")
    shape = maps.shape[1:]
    if any(n < 8 or n % 8 for n in shape):
        raise ValueError("Require whole 8 x 8 x 8 spatial blocks")
    if (
        len(fov) != 3
        or not all(math.isfinite(v) and v > 0 for v in fov)
        or not math.isfinite(readout_offset)
    ):
        raise ValueError("Invalid FOV or readout offset")
    if (
        iterations < 1
        or calibration_passes not in (0, 1, 2)
        or not math.isfinite(weight)
        or weight < 0
        or coil_batch < 1
    ):
        raise ValueError("Invalid reconstruction settings")
    pos = torch.as_tensor(positions, device="cpu")
    if (
        pos.shape != (*data.shape[1:3], 2)
        or pos.is_complex()
        or pos.is_floating_point()
        or pos.dtype == torch.bool
    ):
        raise ValueError("Expected integer (time, view, 2) positions")
    pos = pos.long()
    if (
        (pos < 0).any()
        or (pos >= torch.tensor(shape[:2])).any()
        or pos.reshape(-1, 2).unique(dim=0).shape[0] != pos.numel() // 2
    ):
        raise ValueError("Require unique in-grid imaging positions")
    u = torch.as_tensor(basis, dtype=data.dtype, device=data.device)
    if (
        u.ndim != 2
        or len(u) != data.shape[1]
        or u.shape[1] < 1
        or not torch.allclose(
            u.mH @ u,
            torch.eye(u.shape[1], dtype=u.dtype, device=u.device),
            atol=2e-6,
            rtol=0,
        )
    ):
        raise ValueError("Require an orthonormal time by rank basis")
    k = torch.as_tensor(trajectory, device=data.device)
    if k.shape != (data.shape[-1], 2) or k.is_complex() or not torch.isfinite(k).all():
        raise ValueError("Invalid residual Wave trajectory")
    if support is not None and (
        support.device != data.device
        or support.shape != shape
        or support.dtype != torch.bool
    ):
        raise ValueError("Expected a boolean support mask on the image grid")
    power = maps.real.new_zeros(shape)
    for a in maps:
        power.add_(a.abs().square_())
    sensitivities = maps
    if support is not None:
        if bool(power.masked_fill(support, 0).any()):
            sensitivities = maps.masked_fill(~support, 0)
        power = power[support]
    rho = float(power.mean(dtype=torch.float64)) * data.shape[2] / math.prod(shape[:2])
    if not math.isfinite(rho) or rho <= 0 or power.max() > 1.0001:
        raise ValueError(
            "Require nonzero sensitivity power and RSS normalization before compression"
        )
    del power
    x = (
        torch.arange(shape[-1], device=data.device, dtype=torch.float64)
        - shape[-1] // 2
    )
    # Solve for the coefficients including the common readout phase.
    # This unitary diagonal preserves each patch's singular values and
    # saves a second coil volume when maps already vanish off support.
    undo = torch.exp(2j * torch.pi * readout_offset * x * fov[-1] / shape[-1]).to(
        data.dtype
    )
    cls = bt.linop.WaveCalibration
    if not hasattr(cls, "from_shuffling"):
        raise RuntimeError(
            "Install the BARTorch build with ShflPSF and ADMMBlock(cg_tol=...)"
        )
    cal = cls.from_trajectory(k, shape, tuple(fov[:2]), dtype=data.dtype)
    for i in range(calibration_passes):
        c = _solve(
            data, sensitivities, u, pos, cal, support, coil_batch, rho, weight, 12
        )
        cal = cls.from_shuffling(
            c[0].mul_(undo),
            k if i == 0 else cal,
            tuple(fov),
            support=support,
            readout_offset=readout_offset,
        )
        del c
    result = _solve(
        data, sensitivities, u, pos, cal, support, coil_batch, rho, weight, iterations
    )
    return result.mul_(undo), cal
