"""Lossless sparse export of the full complex coefficient volume."""

from pathlib import Path

import numpy as np

if __name__ == "__main__":
    root = Path("results")
    a = np.load("llr.npy", mmap_mode="r")
    i = np.flatnonzero(np.any(a != 0, axis=0)).astype(np.int32)
    seq = np.load(root / "train2.npz")
    out = Path("BrainWeb-FSE-volume.npz")
    np.savez_compressed(
        out,
        indices=i,
        c=a.reshape(3, -1)[:, i],
        U=np.load(root / "basis.npy"),
        te_ms=1000 * seq["te"][6:],
        shape=a.shape[1:],
        axes="z,y,x",
        voxel_mm=[1.0, 1.0, 1.0],
        description="Noiseless Wave FSE simulation. CG 24 then LLR 16. Zero-based echoes 0..255. U @ c for occupied voxels, fill indices into flattened C-order z,y,x. Outside support zero.",
    )
    d = np.load(out)
    x = np.zeros_like(a)
    x.reshape(3, -1)[:, d["indices"]] = d["c"]
    np.testing.assert_array_equal(x, a)
    print(out.stat().st_size)
