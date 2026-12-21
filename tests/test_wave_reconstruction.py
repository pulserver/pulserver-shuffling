"""Small analytic controls for the optional reconstruction path."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
bt = pytest.importorskip("bartorch")
pytest.importorskip("blochsim")

from pulserver_shuffling.basis import fse_signals, mprage_signals, temporal_basis  # noqa: E402
from pulserver_shuffling.reconstruction import pack_views, receive_maps, reconstruct  # noqa: E402


def test_echoes():
    v = fse_signals(
        [180.0] * 5, 10.0, 5000.0, t1=[1000.0], t2=[80.0], repetitions=1, startup=1
    )
    np.testing.assert_allclose(v[0], np.exp(-np.arange(2, 6) * 10 / 80), atol=2e-6)


def test_inversion_and_recovery():
    v = mprage_signals(
        [10.0],
        10.0,
        2.0,
        50.0,
        500.0,
        t1=[1000.0],
        t2=[80.0],
        shots=2,
        dummies=1,
        initial=0.72,
    )
    z = 0.72
    signals = []
    for _ in range(3):
        z = 1 - (1 + z) * np.exp(-50 / 1000)
        signals.append(1j * z * np.sin(np.deg2rad(10)) * np.exp(-2 / 80))
        z = 1 + (z * np.cos(np.deg2rad(10)) - 1) * np.exp(-450 / 1000)
    np.testing.assert_allclose(v[0], np.mean(signals[1:]), atol=2e-6)


def test_subspace():
    bank = fse_signals(
        [135.0, 130.0, 121.0, 111.0],
        7.0,
        2500.0,
        t1=[800.0, 1200.0, 3800.0],
        t2=[70.0, 90.0, 1800.0],
    )
    u = temporal_basis(bank, weights=[1.0, 1.0, 0.3])
    x = bank.numpy()
    _, _, vh = np.linalg.svd(
        x / np.linalg.norm(x, axis=1, keepdims=True) * np.array([[1], [1], [0.3]])
    )
    # Rows are time series without conjugation.
    ref = vh[:2].T
    np.testing.assert_allclose(u @ u.mH, ref @ ref.conj().T, atol=2e-6)


def _fft(x, axes):
    return np.fft.fftshift(
        np.fft.fftn(np.fft.ifftshift(x, axes=axes), axes=axes, norm="ortho"), axes=axes
    )


def _fixture(k=None):
    n = 16
    z, y, x = np.mgrid[-8:8, -8:8, -8:8]
    truth = np.stack(
        [
            (z**2 + y**2 + x**2 < 40) * (1 + 0.2j),
            ((z - 2) ** 2 + (y + 2) ** 2 + x**2 < 14) * (0.2 - 0.5j),
        ]
    )
    basis = np.array([[1, 1j], [1j, 1]]) / np.sqrt(2)
    # A one-line shift in the second sensitivity interleaves the missing y lines.
    maps = np.stack([np.ones_like(x), np.exp(2j * np.pi * y / n)]) / np.sqrt(2)
    if k is None:
        t = np.arange(24)
        k = np.stack([7 * np.sin(t * np.pi / 6), 9 * np.cos(t * np.pi / 4)], -1)
    pad = (len(k) - n) // 2
    fov = (0.16, 0.144, 0.128)
    frames = np.einsum("tr,rzyx->tzyx", basis, truth)
    frames *= np.exp(-2j * np.pi * 0.43 * x * 0.008)
    spec = _fft(
        np.pad(maps[:, None] * frames, ((0, 0), (0, 0), (0, 0), (0, 0), (pad, pad))),
        (-1,),
    )
    spec *= np.exp(
        -2j * np.pi * (z[..., :1] * 0.010 * k[:, 0] + y[..., :1] * 0.009 * k[:, 1])
    )
    grid = _fft(spec, (-3, -2))
    par, lin = np.indices((n, n)).reshape(2, -1)
    eco = lin % 2
    raw = grid[:, eco, par, lin]
    return truth, raw, maps, basis, k, fov, eco, par, lin


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not bt.cuda_available(), reason="CUDA BARTorch unavailable"
            ),
        ),
    ],
)
@pytest.mark.parametrize("passes", [0, 2])
def test_interleaved_rank_two(device, passes):
    truth, raw, maps, basis, k, fov, eco, par, lin = _fixture()
    y, p = pack_views(
        torch.tensor(raw, dtype=torch.complex64, device=device), eco, par, lin
    )
    m = torch.tensor(maps, dtype=torch.complex64, device=device)
    before = m.clone()
    c, cal = reconstruct(
        y,
        m,
        basis,
        p,
        k,
        fov,
        readout_offset=0.43,
        iterations=20,
        calibration_passes=passes,
    )
    torch.testing.assert_close(m, before)
    if passes:
        torch.testing.assert_close(
            cal.delay, torch.zeros_like(cal.delay), atol=0.001, rtol=0
        )
    assert cal.psf.shape == (16, 16, 24)
    estimate = c.cpu().numpy()
    for a, b in zip(estimate, truth, strict=True):
        assert np.linalg.norm(a - b) / np.linalg.norm(b) < 1e-4
    with pytest.raises(ValueError, match="unique"):
        reconstruct(y, m, basis, p * 0, k, fov)
    with pytest.raises(ValueError, match="orthonormal"):
        reconstruct(y, m, basis * 2, p, k, fov)
    with pytest.raises(ValueError, match="counts"):
        pack_views(torch.tensor(raw[:, :-1]), eco[:-1], par[:-1], lin[:-1])


def test_nlinv_compression():
    z, y, x = np.mgrid[-6:6, -6:6, -6:6]
    density = x**2 + y**2 + z**2 < 25
    gre = _fft(np.stack([density, density * (1 + 0.1j * y)]), (-3, -2, -1))
    v = torch.tensor(gre, dtype=torch.complex64)
    m, q = receive_maps(v, (16, 16, 16), 2)
    torch.testing.assert_close(q @ q.mH, torch.eye(2, dtype=v.dtype), atol=2e-6, rtol=0)
    torch.testing.assert_close(
        m.abs().square().sum(0), torch.ones_like(m[0].real), atol=2e-5, rtol=0
    )


def test_blind_recovery_from_interleaved_samples():
    # Simulate the delayed wave analytically. Neither the PSF nor the first
    # coefficient used by the fitter comes from the ground truth.
    def wave(t):
        env = np.sin(np.pi * np.clip((t - 4) / 119, 0, 1)) ** 2
        return env * np.stack(
            (16 * np.sin(4 * np.pi * t / 128), 14 * np.cos(6 * np.pi * t / 128))
        )

    t = np.arange(128, dtype=float)
    k = wave(t).T
    played = np.stack([0.96 * wave(t - 2)[0], 1.04 * wave(t + 1)[1]]).T
    truth, raw, maps, basis, _, fov, eco, par, lin = _fixture(played)
    data, pos = pack_views(torch.tensor(raw, dtype=torch.complex64), eco, par, lin)
    m = torch.tensor(maps, dtype=torch.complex64)

    def solve(passes):
        c, cal = reconstruct(
            data,
            m,
            basis,
            pos,
            k,
            fov,
            readout_offset=0.43,
            iterations=20,
            calibration_passes=passes,
        )
        return np.linalg.norm(c.numpy() - truth) / np.linalg.norm(truth), cal

    before, _ = solve(0)
    after, cal = solve(2)
    assert before > 0.2
    assert after < 0.001
    np.testing.assert_allclose(cal.scale, [0.96, 1.04], atol=0.001)
    np.testing.assert_allclose(cal.delay, [2.0, -1.0], atol=0.01)
