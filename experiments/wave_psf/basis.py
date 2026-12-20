"""Independent temporal signal models for Cartesian FSE and MPRAGE shuffling."""

import numpy as np


def _definition(seq, key, default=None):
    value = seq.definitions.get(key, default)
    return value[0] if isinstance(value, (list, tuple, np.ndarray)) else value


def _train(kind, seq):
    """Read one imaging train and infer missing ADC times from its repeated readout."""
    etl = int(_definition(seq, "EchoTrainLength"))
    startup = int(_definition(seq, "StartupEchoes", 0))
    center = int(_definition(seq, "kSpaceCenterSample"))
    start_use = "excitation" if kind == "fse" else "inversion"
    sample_use = "refocusing" if kind == "fse" else "excitation"
    start, clock = None, 0.0
    pulses, adc = [], {}
    echo = None
    tr = float(_definition(seq, "TR"))
    for number in range(1, seq.num_blocks + 1):
        block = seq.get_block(number)
        rf = block.rf
        if rf is not None:
            rf_time = clock + rf.delay + rf.center
            if rf.use == start_use:
                if adc:
                    tr = rf_time - start
                    break
                start = rf_time
                pulses = [(0.0, rf)]
            elif start is not None and rf.use == sample_use:
                pulses.append((rf_time - start, rf))
        if start is not None and block.adc is not None:
            slot = len(pulses) - 2
            if startup <= slot < startup + etl:
                for label in block.label:
                    if label.label == "ECO":
                        echo = (
                            (echo or 0) + label.value
                            if label.type == "labelinc"
                            else label.value
                        )
                if echo is not None and echo != slot - startup:
                    raise ValueError(f"ECO {echo} does not match RF slot {slot}")
                readout = block.adc
                sample = clock + readout.delay + (center + 0.5) * readout.dwell
                adc[slot] = sample - start, readout.phase_offset
        clock += block.block_duration

    if not adc or len(pulses) != etl + startup + 1:
        raise ValueError("Could not identify a complete imaging RF train")
    pulse_times = np.array([time for time, _ in pulses])
    measured = {slot: time - pulse_times[slot + 1] for slot, (time, _) in adc.items()}
    last_offset = measured[max(measured)]
    first_extra = 0.0
    if kind == "fse":
        first_extra = 0.5 * (
            float(_definition(seq, "FirstEchoSpacing"))
            - float(_definition(seq, "EchoSpacing"))
        )
    echoes = [
        adc.get(
            slot,
            (
                pulse_times[slot + 1]
                + last_offset
                + (first_extra if slot == 0 else 0.0),
                adc[min(adc)][1] if kind == "fse" else pulses[slot + 1][1].phase_offset,
            ),
        )
        for slot in range(etl + startup)
    ]
    return pulses, echoes, startup, tr


def _rotation(rf):
    """Instantaneous B1=1 rotation at the measured RF centre (interior, on resonance)."""
    envelope = np.asarray(rf.signal)
    if envelope.size > 2:
        area = envelope.sum() * rf.shape_dur / envelope.size
    else:
        area = np.trapezoid(envelope, rf.t)
    return 2 * np.pi * abs(area), rf.phase_offset + np.angle(area)


def _starting_state(affine, history_shots):
    """Use the exact fixed point or evolve from equilibrium for a finite shot history."""
    offset = affine(0.0)
    slope = affine(1.0) - offset
    steady = offset / (1.0 - slope)
    return (
        steady
        if history_shots is None
        else steady + (1.0 - steady) * slope**history_shots
    )


def _fse(pulses, echoes, tr, t1, t2, history_shots):
    """CPMG with one crusher order per half echo, using a uniform phase grid."""
    # The grid resolves all coherence orders reachable during one train without
    # wraparound. Doubling the grid also leaves room for stored longitudinal states.
    phases = 2 * np.pi * np.arange(8 * len(echoes) + 1) / (8 * len(echoes) + 1)
    crusher = np.exp(1j * phases)[:, None]
    rotations = [(time, *_rotation(rf)) for time, rf in pulses]

    def train(initial):
        transverse = np.zeros((phases.size, t1.size), dtype=np.complex128)
        mz = np.broadcast_to(initial, transverse.shape).copy()
        time_before = rotations[0][0]
        signal = []
        for slot, (time, flip, phase) in enumerate(rotations):
            dt = time - time_before
            transverse = transverse * np.exp(-dt / t2)
            mz = 1.0 + (mz - 1.0) * np.exp(-dt / t1)
            if slot:
                transverse = transverse * crusher
            # Rotate about the RF axis by transforming to that axis first.
            ax = np.exp(1j * phase)
            local = transverse * ax.conjugate()
            sine, cosine = np.sin(flip), np.cos(flip)
            imaginary = local.imag * cosine - mz * sine
            mz = local.imag * sine + mz * cosine
            transverse = (local.real + 1j * imaginary) * ax
            time_before = time
            if slot:
                adc_time, adc_phase = echoes[slot - 1]
                dt = adc_time - time
                transverse = transverse * crusher * np.exp(-dt / t2)
                mz = 1.0 + (mz - 1.0) * np.exp(-dt / t1)
                signal.append(transverse.mean(axis=0) * np.exp(-1j * adc_phase))
                time_before = adc_time
        return np.asarray(signal), 1.0 + (mz.mean(axis=0) - 1.0) * np.exp(
            -(tr - time_before) / t1
        )

    initial = _starting_state(lambda state: train(state)[1], history_shots)
    return train(initial)[0]
