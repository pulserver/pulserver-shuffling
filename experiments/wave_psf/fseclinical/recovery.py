"""Rank comparison on the same measurement set. The signal model can include inter-train pathway carry."""

import sys

from scipy import fft
from scipy.ndimage import binary_dilation, binary_fill_holes

from volume import D, Encoding, R, data, np, solve


def lowres(fields):
    t1 = D["points"][:, 0]
    E = np.exp(-0.0085 / t1)
    w = (1 - E) / (1 - E * np.cos(np.deg2rad(1.0)))
    pd = np.einsum("j,jzyx->zyx", w.astype("f"), fields)
    v = fft.fftn(pd, axes=(0, 1), workers=4)
    v[12:-12] = 0
    v[:, 16:-16] = 0
    rss = abs(fft.ifftn(v, axes=(0, 1), workers=4, overwrite_x=True))
    return binary_dilation(
        np.stack([binary_fill_holes(r) for r in rss > 0.06 * np.percentile(rss, 99)]),
        iterations=2,
    )


class Masked(Encoding):
    def __init__(self, seq, U, support):
        super().__init__(seq, U)
        self.mask = support

    def normal(self, x):
        # CG starts at zero and the masked RHS keeps its iterates supported.
        return super().normal(x) * self.mask

    def rhs(self, y):
        return super().rhs(y) * self.mask


def run(tag="carry", ranks=(3, 2), steps=24, ridge=3.0e-6, mask=True):
    seq = np.load(R / "train2.npz")
    fields = np.load("fields.npy", mmap_mode="r")
    modes = np.load(R / "basis.npy")
    if tag == "carry":
        history = np.load(R / "aligned.npz")["carry"].astype("F")
        S = history.mean(0)
        assert history.shape == (36, 256, 3)
        trace = history.reshape(-1, 3)
        y = data(seq, fields, trace, Encoding(seq, modes).ids)
        np.save("carry_data.npy", y)
    else:
        S = D["S"].astype("F")
        y = np.load("measurements.npy", mmap_mode="r")
    support = lowres(fields) if mask else np.ones(fields.shape[1:], bool)
    print(
        tag,
        "mask",
        support.mean(),
        "fraction energy excluded",
        np.linalg.norm(fields[:, ~support]) / np.linalg.norm(fields),
        flush=True,
    )
    np.save("mask.npy", support)
    for r in ranks:
        op = Masked(seq, modes[:, :r], support)
        label = tag + str(r)
        solve(op, y, fields, S, label, steps=steps, ridge=ridge)


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else "carry")
