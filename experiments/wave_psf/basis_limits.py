"""Illustrate dictionary selection and the oracle bound for one slice. Exploratory."""

from attribution import wide
from long_train import BrainWeb, P, Path, R, json, np, nrmse, prepare, signal


def run(name):
    s, _, _, _ = prepare(name)
    t = signal(name, s, np.load(P / "object.npz")["pairs"])
    points = [(a, b) for a in [0.7, 1.0, 1.3, 1.6] for b in [0.05, 0.075, 0.1]] + [
        (a, b) for a in [3.5, 4.0, 4.5, 5.0] for b in [1.5, 2.0, 2.5]
    ]
    bank = signal(name, s, points)
    broad = signal(name, s, wide)
    b = BrainWeb(directory=Path("data"), susceptibility=False)
    slab = b.fractions[110, ::-1, ::-1, 1:4].copy()
    slab[..., 1] += b.fractions[110, ::-1, ::-1, 8]
    f = slab * np.array([1.0, 0.86, 0.77])
    X = t @ f.reshape(-1, 3).T
    # SVD of just 3 spatial maps gives the exact left singular space cheaply.
    _, sv, vh = np.linalg.svd(f.reshape(-1, 3), full_matrices=False)
    result = {}
    for method, mat in [
        ("unscaled_wide", broad),
        ("two_families", bank / np.linalg.norm(bank, axis=0)),
        ("slice_oracle", (t @ vh.T) * sv),
    ]:
        u = np.linalg.svd(mat, full_matrices=False)[0]
        rows = []
        for r in range(1, min(4, u.shape[1]) + 1):
            a = u[:, :r]
            p = a @ (a.conj().T @ t)
            rows.append(
                dict(
                    slice=nrmse(p @ f.reshape(-1, 3).T, X),
                    tissue=[nrmse(x, y) for x, y in zip(p.T, t.T)],
                )
            )
        result[method] = rows
    print(name, result, flush=True)
    (R / f"{name}_limits.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    run("fse")
    run("mprage")
