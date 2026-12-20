"""Wave Shuffling error controls. Simulated noiseless data only."""

import json
import sys
from pathlib import Path

import bartorch as bt
import numpy as np
import pypulseqpp as pp
import torch
from blochsim import Subspace
from scipy import fft

from coefficients import (
    P,
    assemble,
    ct,
    estimate_maps,
    grids,
    makeop,
    nrmse,
    signal,
    train,
)

R = Path("results")
R.mkdir(exist_ok=True)
shape = (12, 64, 64)
dx = 0.004
wide = [
    (a, b)
    for a in [0.2, 0.6, 1.0, 1.5, 2.5, 4.0]
    for b in [0.02, 0.04, 0.06, 0.08, 0.12, 0.2, 0.4, 0.8, 1.2, 2.0]
    if b <= a
]


def centered(x, axes, inverse=False):
    return fft.fftshift(
        (fft.ifftn if inverse else fft.fftn)(
            fft.ifftshift(x, axes=axes), axes=axes, norm="ortho"
        ),
        axes=axes,
    )


class Case:
    def __init__(self, key):
        self.key = key
        self.kind = "fse" if key.startswith("f") else "mprage"
        o = np.load(P / "object.npz")
        self.F = o["fields"].reshape(3, -1)
        self.truth = o["maps"]
        self.seq = pp.io.read(P / (key + ".seq"))
        self.S = signal(self.kind, self.seq, o["pairs"])
        self.frames = self.S @ self.F
        self.base = self.basis(train)
        self.broad = self.basis(wide)
        self.c0 = self.base.conj().T @ self.frames
        d = np.load(P / (key + ".npz"))
        ref = np.load(P / (key[0] + "0.npz"))
        u = ~d["mask"]
        np.testing.assert_array_equal(d["rows"], ref["rows"])
        y, self.pos, self.nom, self.k0, _ = assemble(
            d["rows"][u], np.load(P / (key + "_mrd.npy"))[u], ref["k"][u], shape, dx
        )
        self.y = y / float(np.sqrt(2 * np.prod(shape)))
        p = "p" + key[-1]
        self.maps = estimate_maps(grids(np.load(P / (p + ".npz")), p)[0])

    def basis(self, points):
        b = signal(self.kind, self.seq, points)
        return Subspace.fit(
            torch.from_numpy(np.ascontiguousarray((b / np.linalg.norm(b, axis=0)).T)), 4
        ).basis.numpy()

    def independent(self):
        z, y, x = [(np.arange(n) - n // 2) * dx for n in shape]
        ramp = np.exp(-2j * np.pi * self.k0 * x)
        wz, wy = self.nom.T
        phase = np.exp(-2j * np.pi * (z[:, None, None] * wz + y[:, None] * wy))
        iz, iy = self.pos.transpose(2, 0, 1)
        for f in self.F:
            v = self.truth * ramp * f.reshape(shape)
            k = centered(np.pad(v, [(0, 0)] * 3 + [(32, 32)]), (-1,))
            yield (
                centered(k * phase, (1, 2))[:, iz, iy, :] * (iz >= 0)[None, :, :, None]
            )

    def run(self):
        raw = np.stack(list(self.independent()))

        def mix(s):
            return ct(np.einsum("tc,catbx->atbx", s, raw))

        def met(x, y):
            return [nrmse(abs(a), abs(b)) for a, b in zip(x, y)]

        full = mix(self.S)
        rows = []
        for label, B, r, source, m, it, reg in [
            ("projected", self.base, 2, "matched", False, 70, 1e-5),
            ("full", self.base, 2, "full", False, 70, 1e-5),
            ("scanner", self.base, 2, "scanner", False, 70, 1e-5),
            ("nlinv", self.base, 2, "scanner", True, 70, 1e-5),
            ("wide", self.broad, 2, "scanner", True, 70, 1e-5),
            ("wide3", self.broad, 3, "scanner", True, 70, 1e-5),
            ("original4", self.base, 4, "scanner", True, 70, 1e-5),
            ("wide4", self.broad, 4, "scanner", True, 70, 1e-5),
            ("projected_long", self.base, 2, "matched", False, 300, 1e-5),
            ("full_long", self.base, 2, "full", False, 300, 1e-5),
            ("scanner_long", self.base, 2, "scanner", False, 300, 1e-5),
            ("nlinv_long", self.base, 2, "scanner", True, 300, 1e-5),
            ("projected_lowridge", self.base, 2, "matched", False, 500, 1e-8),
        ]:
            U = B[:, :r]
            target = U.conj().T @ self.frames
            op = makeop(
                self.maps if m else self.truth, U, dx, self.pos, self.nom, self.k0
            )
            match = mix(U @ (U.conj().T @ self.S))
            measured = dict(full=full, matched=match, scanner=self.y)[source]
            if label == "projected":
                pred = op(ct(target.reshape(r, *shape))).numpy()
                print(
                    "direct vs op",
                    nrmse(pred, match.numpy()),
                    "full vs scanner",
                    nrmse(full.numpy(), self.y.numpy()),
                    "ratio",
                    np.vdot(full.numpy(), self.y.numpy())
                    / np.vdot(full.numpy(), full.numpy()),
                    flush=True,
                )
            sol = bt.optim.cg(measured, op, lambda_=reg, maxiter=it, tol=1.0e-7)
            c = sol.numpy().reshape(r, -1)
            rec = U @ c
            row = dict(
                case=label,
                rank=r,
                iterations=it,
                ridge=reg,
                coeff=met(c, target),
                energy=[
                    float(np.linalg.norm(t) / np.linalg.norm(self.frames))
                    for t in target
                ],
                original=met(self.base[:, :2].conj().T @ rec, self.c0[:2]),
                series=nrmse(abs(rec), abs(self.frames)),
                truncation=nrmse(U @ target, self.frames),
                data=nrmse(op(sol).numpy(), measured.numpy()),
                independent=nrmse(full.numpy(), self.y.numpy()),
                forward=nrmse(pred, match.numpy()) if label == "projected" else None,
            )
            print(
                label,
                np.round(row["coeff"], 5),
                np.round(row["original"], 5),
                np.round([row["series"], row["truncation"], row["data"]], 5),
                flush=True,
            )
            rows.append(row)
            (R / (self.key + ".json")).write_text(json.dumps(rows, indent=2))
            if label in ["nlinv", "original4", "wide4", "wide", "wide3", "nlinv_long"]:
                np.savez_compressed(
                    R / (self.key + "_" + label + ".npz"),
                    U=U,
                    target=target.reshape(r, *shape),
                    c=sol.numpy(),
                )


if __name__ == "__main__":
    Case(sys.argv[1]).run()
