"""Prepare the 4 mm BrainWeb water phantom on the scanner voxel grid."""

import hashlib
import json
from pathlib import Path

import numpy as np
from pulserver_virtual_scanner import BrainWeb
from pulserver_virtual_scanner._brainweb import TISSUES
from pulserver_virtual_scanner._tissue import Tissue

ROOT = Path("out")
SHAPE = (12, 64, 64)
DX = 0.004
NAMES = ["CSF", "grey matter", "white matter"]


def receive(p):
    x, y, z = ((p / DX - 0.5) / np.array(SHAPE[::-1])).T
    maps = []
    for w in [-0.36, 0.36]:
        for q in np.arange(6) * np.pi / 3:
            d = (x - 0.49 * np.cos(q)) ** 2 + (y - 0.49 * np.sin(q)) ** 2 + (z - w) ** 2
            maps.append(
                np.exp(2j * (x * np.sin(q) - y * np.cos(q) + w * z)) / (d + 0.055)
            )
    C = np.stack(maps, axis=1)
    return C / np.linalg.norm(C, axis=1, keepdims=True)


def phantom():
    import brainweb_dl._brainweb as b

    b.BASE_URL = b.BASE_URL.replace("http:", "https:")
    brain = BrainWeb(directory=Path("data"), susceptibility=False)
    m = brain.fractions
    assert m.shape == (181, 217, 181, 10) and m.max() <= 1 and m.min() >= 0
    # Crop + pad source mm samples. Physical axes run left, posterior, superior.
    # Grey and glial matter have the same T1,T2 and PD here.
    water = m[72:120, ::-1, ::-1, 1:4].copy()
    water[..., 1] += m[72:120, ::-1, ::-1, 8]
    block = np.pad(water, [(0, 0), (37, 2), (37, 38), (0, 0)])
    fractions = (
        block.reshape(12, 4, 64, 4, 64, 4, 3).mean(axis=(1, 3, 5)).transpose(3, 0, 1, 2)
    )
    tissue = brain.relaxation(3.0)
    pairs = np.asarray([tissue[n][:2] for n in NAMES])
    pd = np.array([TISSUES[n][3] for n in NAMES])
    fields = fractions * pd[:, None, None, None]
    print("BrainWeb", pairs, pd, fields.sum(axis=(1, 2, 3)), flush=True)
    loc = (
        np.indices(SHAPE).reshape(3, -1).T[:, ::-1] - np.array(SHAPE[::-1]) // 2 + 0.5
    ) * DX
    maps = receive(loc).T.reshape(-1, *SHAPE)
    label, index = np.nonzero(fields.reshape(3, -1) > 0)
    # Zero-density corners define the entire FOV, including the air margin.
    label = np.r_[label, 0, 0]
    index = np.r_[index, 0, len(loc) - 1]
    density = fields.reshape(3, -1)[label, index]
    assert np.all(density[-2:] == 0)
    t = Tissue(
        loc[index],
        density,
        pairs[label, 0],
        pairs[label, 1],
        np.full(len(label), np.inf),
        np.zeros(len(label)),
        DX,
        np.empty((0, 3)),
        None,
        receive,
        len(maps),
    )
    np.savez(
        ROOT / "object.npz", pairs=pairs, fields=fields, maps=maps, fractions=fractions
    )
    (ROOT / "subject.json").write_text(
        json.dumps(
            dict(
                shape=m.shape,
                hash_f32=hashlib.sha256(m.tobytes()).hexdigest(),
                names=NAMES,
                t1_t2_s=pairs.tolist(),
                pd=pd.tolist(),
            ),
            indent=2,
        )
    )
    return t, pairs
