import numpy as np
from scipy.interpolate import PPoly


def check(seq, wave):
    for i in range(1, seq.num_blocks + 1):
        block = seq.get_block(i)
        if block.adc is not None:
            break
    adc = block.adc
    tt = adc.delay + (np.arange(adc.num_samples) + 0.5) * adc.dwell
    out = []
    for g, v in zip([block.gz, block.gy], wave.T):
        t = np.r_[0, g.tt, g.tt[-1] + g.tt[0]] + g.delay
        a = np.r_[g.first, g.waveform, g.last]
        p = PPoly(np.array([np.diff(a) / np.diff(t), a[:-1]]), t)
        x = p.antiderivative()(tt)
        d = x - v
        out.append(
            dict(
                max_error=float(abs(d).max()),
                offset=float(d.mean()),
                range=float(np.ptp(d)),
                centered_error=float(abs(d - d.mean()).max()),
                max_gradient=float(abs(np.diff(x)).max() / adc.dwell),
            )
        )
    return out
