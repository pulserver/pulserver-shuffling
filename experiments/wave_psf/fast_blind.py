"""One-axis independent blind deconvolution on native anatomy at the fast timings."""

from blind_psf import R, axis, json, np, nrmse, refine_plane, shift, spread, subject


def run():
    a = subject()
    result = []
    for name in ["fse", "mprage"]:
        k = np.load(R / f"{name}_extended_long.npz")["k"]
        real = shift(k, [14 / 4, 8 / 4]) * [0.96, 1.04]
        for i, x in enumerate([a[:, 128], a[88]]):
            coord = axis(len(x), 0.001)
            delta = real[:, i] - k[:, i]
            initial = spread(x, -coord[:, None] * delta)
            est, off, info = refine_plane(initial, coord, k[:, i])
            post = spread(x, coord[:, None] * (est - delta) + off * (k[:, i] + est))
            info.update(
                sequence=name,
                axis="zy"[i],
                before=nrmse(abs(initial), x),
                after=nrmse(abs(post), x),
                rms_before=float(delta.std()),
                rms_after=float((est - delta).std()),
            )
            result.append(info)
            print(name, info, flush=True)
            (R / "blind_fast.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    run()
