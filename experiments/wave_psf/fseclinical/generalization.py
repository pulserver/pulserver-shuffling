"""Rank versus projection error on independently simulated test tissues and transmit scalings."""

import json

from dictionary_fse import R, epg, np, points, reference, training


def err(x, y):
    return np.linalg.norm(x - y, axis=0) / np.linalg.norm(y, axis=0)


def main():
    seq = np.load(R / "train2.npz")
    q = [(*v, 1.0) for v in points]
    ref = np.load(R / "signals.npz")["S"]
    convergence = []
    for s, r in [(24, 10), (80, 10), (160, 10), (300, 10), (540, 10), (540, 2)]:
        b = epg(seq, q, s, r)
        row = dict(states=s, reps=r, relative=err(1j * b, ref).tolist())
        print(row, flush=True)
        convergence.append(row)
        (R / "convergence.json").write_text(json.dumps(convergence, indent=2))
    tissues = [
        (0.78, 0.059),
        (0.95, 0.067),
        (1.15, 0.079),
        (1.42, 0.09),
        (1.52, 0.098),
        (3.75, 1.65),
        (4.25, 1.85),
        (4.75, 2.25),
        (1.8, 0.14),
        (2.3, 0.24),
        (2.9, 0.55),
        (0.6, 0.039),
    ]
    kinds = ["parenchyma"] * 5 + ["fluid"] * 3 + ["outside"] * 4
    beta = [0.75, 0.85, 0.95, 1.0, 1.05, 1.15, 1.25]
    observed = np.concatenate([reference(seq, tissues, h) for h in beta], axis=1)
    bank0 = epg(seq, [(*p, 1.0) for p in training()], states=540, reps=3)
    bank1 = np.column_stack(
        [
            epg(seq, [(*p, b) for p in training()], states=540, reps=6)
            for b in [0.8, 1.0, 1.2]
        ]
    )
    original = np.load(R / "signals.npz")["bank"]
    rows = []
    for model, mat in [("baseline", original), ("nominal", bank0), ("b1_grid", bank1)]:
        u = np.linalg.svd(mat / np.linalg.norm(mat, axis=0), full_matrices=False)[0][
            :, :6
        ]
        np.save(R / (model + "_u.npy"), u)
        for rank in [2, 3, 4, 5, 6]:
            v = u[:, :rank]
            residual = err(v @ (v.conj().T @ observed), observed).reshape(len(beta), -1)
            for i, h in enumerate(beta):
                for j, (a, b) in enumerate(tissues):
                    rows.append(
                        dict(
                            model=model,
                            rank=rank,
                            b1=h,
                            T1=a,
                            T2=b,
                            group=kinds[j],
                            relative=float(residual[i, j]),
                        )
                    )
            cut = residual[1:6, :8]
            print(
                model,
                rank,
                np.round(
                    [
                        np.median(cut),
                        np.max(cut),
                        np.max(residual[3, :8]),
                        np.max(residual[:, :8]),
                        np.max(residual[:, 8:]),
                    ],
                    5,
                ),
                flush=True,
            )
    (R / "generalization.json").write_text(json.dumps(rows, indent=1))
    np.savez_compressed(
        R / "heldout.npz",
        test=observed,
        beta=beta,
        tissues=tissues,
        bank0=bank0,
        bank1=bank1,
    )


if __name__ == "__main__":
    main()
