"""The shuffled 3D FSE and MPRAGE sequence functions: support, echo labels and view order."""

import numpy as np
import pypulseqpp as pp
from pypulseqpp import sequences

from pulserver_shuffling.apps.fse3d_shuffling import SHUFFLE_SEED, fse3d_shuffling
from pulserver_shuffling.apps.mprage3d_shuffling import mprage3d_shuffling

FSE = {
    "n_x": 32,
    "n_y": 16,
    "n_z": 8,
    "etl": 8,
    "te": 10e-3,
    "tr": 300e-3,
    "n_dummy": 0,
}
MPRAGE = {
    "n_x": 32,
    "n_y": 16,
    "n_z": 8,
    "ti": 100e-3,
    "tr": 300e-3,
    "n_dummy": 0,
}
ACCELERATED = {"ry": 2, "rz": 2, "n_acs_y": 4, "n_acs_z": 2}


def labels(seq, *names):
    """Each label's value at every acquisition, as an int array per name."""
    found = seq.evaluate_labels(evolution="adc")
    return [np.atleast_1d(found.get(name, 0)) for name in names]


def blocks(seq):
    return [seq.get_block(i) for i in range(1, len(seq.block_events) + 1)]


def poisson_support(n_y, n_z, train_length, ry=1, rz=1, n_acs_y=24, n_acs_z=16):
    """Calibration and imaging views of the seed-0 Poisson-disc sampling the sequences draw."""
    return pp.make_cartesian_plane_sampling(
        (n_y, n_z),
        (ry, rz),
        (n_acs_y, n_acs_z),
        elliptical=True,
        sampling="poisson",
        seed=SHUFFLE_SEED,
        train_length=train_length,
    )


def fse_trains(seq):
    """The acquisitions of each train as ``(line, partition, echo)``, in play order."""
    found = iter(zip(*labels(seq, "LIN", "PAR"), strict=True))
    played, echo = [], -1
    for block in blocks(seq):
        rf = getattr(block, "rf", None)
        if rf is not None and rf.use == "excitation":
            played.append([])
            echo = -1
        if rf is not None and rf.use == "refocusing":
            echo += 1
        if block.adc is not None:
            played[-1].append((*(int(v) for v in next(found)), echo))
    return played


def mprage_trains(seq):
    """The views each MPRAGE shot acquires, in the order it acquires them."""
    lin, par = labels(seq, "LIN", "PAR")
    length = int(np.atleast_1d(seq.definitions["EchoTrainLength"])[0])
    views = list(zip(lin.tolist(), par.tolist(), strict=True))
    return [views[i : i + length] for i in range(0, len(views), length)]


def test_every_fse_view_is_read_once_and_the_support_is_poisson_with_seed_zero():
    seq = fse3d_shuffling(pp.Opts(), **FSE, **ACCELERATED)
    calibrating, imaging = poisson_support(
        FSE["n_y"], FSE["n_z"], FSE["etl"], **ACCELERATED
    )
    views = [
        (line, partition) for train in fse_trains(seq) for line, partition, _ in train
    ]

    assert len(set(views)) == len(views)
    assert set(views) == {*calibrating, *imaging}


def test_every_fse_train_acquires_one_view_per_echo_at_increasing_places():
    seq = fse3d_shuffling(pp.Opts(), **FSE, **ACCELERATED)

    for train in fse_trains(seq):
        places = [place for *_, place in train]
        assert len(train) == FSE["etl"]
        assert places == sorted(set(places))


def test_a_shuffled_fse_train_counts_its_echoes_in_the_eco_label():
    seq = fse3d_shuffling(pp.Opts(), **FSE)
    place = np.array([echo for train in fse_trains(seq) for *_, echo in train])
    (eco,) = labels(seq, "ECO")

    assert list(eco) == list(place)
    assert len(set(eco)) > 1


def test_shuffled_fse_trains_read_the_views_in_another_order_than_radial():
    shuffled = fse3d_shuffling(pp.Opts(), **FSE)
    radial = sequences.fse3D_sequence.main(pp.Opts(), **FSE)
    views = {
        name: [view for train in fse_trains(seq) for view in train]
        for name, seq in (("shuffled", shuffled), ("radial", radial))
    }

    assert views["shuffled"] != views["radial"]


def test_every_mprage_view_is_read_once_and_the_support_is_poisson_with_seed_zero():
    seq = mprage3d_shuffling(pp.Opts(), **MPRAGE, **ACCELERATED)
    length = -(-MPRAGE["n_y"] // ACCELERATED["ry"])
    calibrating, imaging = poisson_support(
        MPRAGE["n_y"], MPRAGE["n_z"], length, **ACCELERATED
    )
    lin, par = labels(seq, "LIN", "PAR")
    views = list(zip(lin.tolist(), par.tolist(), strict=True))

    assert len(set(views)) == len(views)
    assert set(views) == {*calibrating, *imaging}


def test_a_shuffled_mprage_train_counts_its_place_in_the_eco_label():
    seq = mprage3d_shuffling(pp.Opts(), **MPRAGE)
    (eco,) = labels(seq, "ECO")
    length = MPRAGE["n_y"]

    assert list(eco) == list(np.tile(np.arange(length), len(eco) // length))


def test_shuffled_mprage_shots_read_the_views_in_another_order_than_radial():
    shuffled = mprage_trains(mprage3d_shuffling(pp.Opts(), **MPRAGE))
    radial = mprage_trains(sequences.mprage3D_sequence.main(pp.Opts(), **MPRAGE))

    calibrating, imaging = poisson_support(MPRAGE["n_y"], MPRAGE["n_z"], MPRAGE["n_y"])

    assert sorted(v for t in shuffled for v in t) == sorted({*calibrating, *imaging})
    assert shuffled != radial


def late_centre(build):
    """Whether the wave-free reference shots read the calibration centre in the second half of a train."""
    seq = build(
        pp.Opts(),
        **MPRAGE,
        wave_amplitude=8e-3,
        wave_cycles=2,
        ry=2,
        n_acs_y=8,
        n_acs_z=6,
    )
    ref, lin, par = labels(seq, "REF", "LIN", "PAR")
    length = int(np.atleast_1d(seq.definitions["EchoTrainLength"])[0])
    radius = np.hypot(lin - MPRAGE["n_y"] // 2, par - MPRAGE["n_z"] // 2)[ref == 1]
    position = np.arange(radius.size) % length
    centre = radius <= np.quantile(radius, 0.25)
    return bool((position[centre] >= length // 2).any())


def test_shuffled_wave_free_reference_shots_read_the_calibration_centre_late_in_the_train_too():
    assert late_centre(mprage3d_shuffling)
    assert not late_centre(sequences.mprage3D_sequence.main)
