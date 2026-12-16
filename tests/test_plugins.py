import pathlib

import pypulseqpp as pp
import pytest
from pulserver.design import Protocol, load_sequence_plugin

SEQUENCES = pathlib.Path(__file__).parents[1] / "sequences"
SYSTEM = pp.Opts(
    max_grad=40.0,
    grad_unit="mT/m",
    max_slew=150.0,
    slew_unit="T/m/s",
    rf_ringdown_time=20e-6,
    rf_dead_time=100e-6,
    adc_dead_time=10e-6,
)


def _excitations(sequence):
    instances = sequence.rf_instances()
    return sum(
        instances.definitions[number].use == "excitation"
        for number in instances.definition
    )


def _protocol(plugin, changes):
    wire = {
        key: entry.value for key, entry in plugin.listing().items() if entry.editable
    }
    wire.update(changes)
    return Protocol.from_wire(plugin.protocol, wire, SYSTEM)


@pytest.mark.parametrize(
    ("name", "changes"),
    [
        (
            "fse3d_shuffling",
            {"nslices": 32, "etl": 10, "nx": 64, "ny": 64, "Ry": 2, "Rz": 2},
        ),
        ("mprage3d_shuffling", {"nslices": 32, "nx": 64, "ny": 64, "Ry": 2, "Rz": 2}),
    ],
)
def test_the_evaluation_states_the_scan_time_the_generated_chain_plays(name, changes):
    # Every block rounds up to the block raster, at most once per excitation.
    plugin = load_sequence_plugin(SEQUENCES / f"{name}.py")
    protocol = _protocol(plugin, changes)

    evaluation = plugin.evaluate(SYSTEM, protocol)
    chain = plugin.generate(SYSTEM, protocol)
    played = sum(sequence.duration()[0] for sequence in chain)
    excitations = sum(map(_excitations, chain))

    assert chain[0].definitions["Name"] == "noise"
    assert (
        abs(evaluation.duration - played) <= SYSTEM.block_duration_raster * excitations
    )
