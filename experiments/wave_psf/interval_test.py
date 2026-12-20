"""One controlled EPG ablation for the simulated CPMG experiment only."""

from contextlib import contextmanager
from unittest.mock import patch

import numpy as np
from pulserver_virtual_scanner import _fourier as f


@contextmanager
def account_for_unsampled_echoes():
    # Test the hypothesis only in these isolated simulated FSE trains.
    # This is not a generally valid rule for arbitrary gradients.
    original = f._shifted

    def changed(timeline, events, voxel, spanned):
        sh = original(timeline, events, voxel, spanned).copy()
        pulse = np.nonzero(events.kind == 1)[0]
        ref = pulse[timeline.pulses.use[events.index[pulse]] == f._REFOCUSING]
        moments = timeline.moment(
            events.block, events.time_us - timeline.starts_us[events.block]
        )
        ids = ref[:-1][np.diff(ref) == 1]
        split = ref[:-1][np.diff(ref) == 2]
        split = split[events.kind[split + 1] == 2]
        assert len(split) > 0 and len(ids) > 0
        direction = (moments[split + 2] - moments[split]) * voxel
        simple = (moments[ids + 1] - moments[ids]) * voxel
        assert np.all(sh[split] + sh[split + 1] == 2) and np.all(sh[ids] == 1)
        assert np.max(abs(simple - direction.mean(0))) < 0.002
        assert np.max(abs(direction - direction.mean(0))) < 0.002
        sh[ids] = 2
        return sh

    with patch.object(f, "_shifted", changed):
        yield
