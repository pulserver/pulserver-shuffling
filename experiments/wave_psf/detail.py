"""Fully sampled 1 mm coefficient-image diagnostic, isolated from the accelerated solve."""

import json
from pathlib import Path

import numpy as np
import torch
from acquisitions import P, prescribed
from bartorch.linop import WaveCalibration
from blochsim import Subspace
from native import shift, spectrum
from profiles import signal, train
from pulserver_virtual_scanner import BrainWeb
from scipy import fft


def main():
    b = BrainWeb(directory=Path("data"), susceptibility=False)
    index = 108
    a = b.fractions[index + 2, ::-1, ::-1, 1:4].copy()
    a[..., 1] += b.fractions[index + 2, ::-1, ::-1, 8]
    obj = np.zeros((256, 256, 3), "f")
    obj[19:236, 37:218] = a * np.array([1.0, 0.86, 0.77], "f")
    pairs = np.load(P / "object.npz")["pairs"]
    results = json.loads((P / "native.json").read_text())
    fit = next(
        r
        for r in results
        if r["cycles"] == 8 and r["ny"] == 32 and r["target_scale"][0] != 1.0
    )
    k = np.load(P / "clinical_g8_32.npy")
    actual = shift(k, fit["target_delay"]) * fit["target_scale"]
    coords = np.stack([np.full(256, index - 88), np.arange(256) - 128], 1) * 0.001
    phase = np.exp(-2j * np.pi * (coords @ actual.T))

    def psf(scale, delay):
        cal = WaveCalibration.from_trajectory(
            k, (176, 256, 256), (0.176, 0.256), scale=scale, delay=delay
        )
        return cal.psf[index].numpy().copy()

    nominal = psf([1.0, 1.0], [0.0, 0.0])
    measured = psf(fit["scale"], fit["delay"])
    for name in ["fse", "mprage"]:
        s = prescribed(name[0], 32, True, 8, 0.006)
        bank = signal(name, s, train)
        U = Subspace.fit(
            torch.from_numpy(
                np.ascontiguousarray((bank / np.linalg.norm(bank, axis=0)).T)
            ),
            2,
        ).basis.numpy()
        target = np.einsum("kt,yxt->kyx", U.conj().T @ signal(name, s, pairs), obj)
        data = spectrum(target) * phase

        def invert(model):
            return fft.fftshift(
                fft.ifft(fft.ifftshift(data * model.conj(), axes=-1), axis=-1), axes=-1
            )[:, :, 128:384]

        est = invert(measured)
        wrong = invert(nominal)
        np.testing.assert_allclose(invert(phase), target, atol=2.0e-6)
        np.savez_compressed(
            P / (name + "_detail.npz"), target=target, nominal=wrong, fit=est
        )
        for v in (wrong, est):
            print(
                name,
                [
                    np.linalg.norm(abs(x) - abs(y)) / np.linalg.norm(y)
                    for x, y in zip(v, target)
                ],
                flush=True,
            )


if __name__ == "__main__":
    main()
