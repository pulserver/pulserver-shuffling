"""Small regressions independent of the raw BrainWeb download."""

import unittest

import numpy as np

from a40_parity import compare
from grid_check import ft, synthesize
from grid_data import common
from psf_fit import fit, inj, spread


class Controls(unittest.TestCase):
    def test_parity_units_and_flags(self):
        frames = ("2", "31", "48", "56", "64", "128")
        ref = {"frames": {k: {"nrmse": 5, "contrast_recovery_pct": 93} for k in frames}}
        gpu = {"frames": {k: {"nrmse": 0.05, "contrast_ratio": 0.93} for k in frames}}
        self.assertTrue(all(v["passed"] for v in compare(ref, gpu).values()))
        gpu["frames"]["2"]["nrmse"] += 0.003
        gpu["frames"]["31"]["contrast_ratio"] += 0.02
        self.assertFalse(any(v["passed"] for v in compare(ref, gpu).values()))
        gpu["frames"]["31"]["contrast_ratio"] = np.nan
        with self.assertRaises(ValueError):
            compare(ref, gpu)

    def test_padding(self):
        # A low complex harmonic must have the same phase, amplitude and
        # coefficient norm before and after the common-band extraction.
        n = 360

        def harmonic(n):
            x = (np.arange(n) - n // 2) / n
            return np.exp(2j * np.pi * (53 * x[:, None] - 37 * x[None, :])) * (256 / n)

        block = np.broadcast_to(harmonic(n).astype("F")[:, :, None], (n, n, 256))
        result = common(block)
        for i in [0, 103, 255]:
            np.testing.assert_allclose(result[:, :, i], harmonic(256), atol=2e-6)

    def test_integer_phase(self):
        f = np.random.default_rng(103).normal(size=(256, 256))
        index = np.array([[0, 40, -37, 127], [-128, 16, 2, -5]])
        keep = np.sinc(index / 256).prod(0)
        ref = ft(f)[tuple(index + 128)] * keep
        for n in (256, 360, 416):
            pred = synthesize(ft(f), n, np.zeros(2), index, 256)
            np.testing.assert_allclose(pred, ref, rtol=2e-6)

    def test_null_and_direction(self):
        seq = np.load("full/results/train2.npz")
        x = np.zeros((80, 256))
        x[7:70, 51:195] = 0.5
        x[23:64, 89:187] = 1
        for k in seq["wave"].T:
            q, info = fit(x, k, float(seq["k0"]))
            self.assertLess(float(q.std()), 0.01)
            self.assertLess(abs(info["parameters"][1]), 0.02)
            true = inj(k, 1.005, -3) - k
            a = spread(x, true, seq["k0"])
            est, _ = fit(a, k, seq["k0"])
            self.assertLess((est - true).std(), 0.05)

    def test_actual_grid_limits(self):
        seq = np.load("full/results/train2.npz")
        loc = np.stack([seq["z"] - 128, seq["y"] - 128])
        k = seq["wave"] * 0.256
        peak = max((loc.max(1) + k.max(0)).max(), -(loc.min(1) + k.min(0)).min())
        self.assertGreater(peak, 180)
        self.assertLess(peak, 208)


if __name__ == "__main__":
    unittest.main()
