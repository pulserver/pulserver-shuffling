"""Check regenerated fixtures and summarize the three baseline CPU/GPU pairs."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(Path(path).read_text())


def fixture(save=False):
    d = Path("full")
    path = Path("cloud_samples.npz")
    m = np.load(d / "mask.npy")
    digest = hashlib.sha256(m.tobytes()).hexdigest()
    a = np.load(d / "rx/32_16_0_data.npy", mmap_mode="r")
    rng = np.random.default_rng(20261221)
    picks = np.asarray(read(d / "direct.json")["indices"]).T
    i, j = np.column_stack(
        (picks, np.stack([rng.integers(n, size=8192) for n in a.shape[1:]]))
    )
    v = a[:, i, j]
    if save:
        if path.exists():
            raise FileExistsError(path)
        np.savez_compressed(path, mask=digest, y=v, i=i, j=j)
    f = np.load(path)
    if digest != f["mask"].item():
        raise ValueError("BrainWeb support differs from the cloud reference")
    np.testing.assert_array_equal(i, f["i"])
    np.testing.assert_array_equal(j, f["j"])
    e = np.linalg.norm(v - f["y"]) / np.linalg.norm(f["y"])
    print("Cloud data sample relative norm", float(e), v.size)
    if not np.isfinite(e) or e > 5e-6:
        raise ValueError("Regenerated data differ from the CPU fixture")


def compare(cpu, gpu):
    if set(gpu["frames"]) != {"2", "31", "48", "56", "64", "128"}:
        raise ValueError("Missing or unexpected frames")
    metrics = {}
    for prop, name, scale, tolerance in [
        ("nrmse", "nrmse", 100, 0.2),
        ("contrast_ratio", "contrast_recovery_pct", 100, 1.0),
    ]:
        diff = {
            k: scale * row[prop] - cpu["frames"][k][name]
            for k, row in gpu["frames"].items()
        }
        if not np.isfinite(list(diff.values())).all():
            raise ValueError("Nonfinite frame result")
        metrics[prop] = {
            "delta_pp": diff,
            "passed": max(map(abs, diff.values())) < tolerance,
        }
    return metrics


def parity():
    results = {}
    for name in ["full", "fullmid", "fullthree"]:
        d = Path(name)
        rank = "r3" if name == "fullthree" else "r2"
        results[name] = compare(
            read(d / rank / "early12.json"), read(d / "rx/gpu_12.json")
        )
    Path("gpu_parity.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))
    if not all(m["passed"] for d in results.values() for m in d.values()):
        raise ValueError("Review CPU/GPU differences before proceeding")


if __name__ == "__main__":
    if sys.argv[1:] == ["fixture"]:
        fixture()
    else:
        parity()
