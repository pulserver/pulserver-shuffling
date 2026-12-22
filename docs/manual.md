# Shuffled 3D FSE and MPRAGE

Acquisition plugins for variable-refocusing 3D FSE and MPRAGE with shuffled
sampling, with optional Wave encoding. Every imaging readout has an `ECO` label
identifying its echo or train position.

| Plugin | Acquisition |
| --- | --- |
| `fse3d_shuffling` | Variable-refocusing FSE with shuffled echoes |
| `mprage3d_shuffling` | MPRAGE with shuffled train positions |

Both entries install sequences only. The package's temporal-basis and Wave
reconstruction functions are an offline Python interface.

## FSE shuffling acquisition

The `fse3d_shuffling` sequence excites a slab and acquires a variable-refocusing
echo train. Complementary subsets of the phase/partition plane are assigned
to different echoes. Each readout's `ECO` label identifies its echo position,
so reconstruction can model the changing signal through the train instead of
treating every view as having one contrast.

Prescribe the volume, echo-train length and refocusing train before selecting
acceleration. Use the actual refocusing angles, startup echoes and echo spacing
to build the BlochSim signal dictionary. A low-rank basis represents those
echo signals; reconstruction estimates coefficient volumes, from which the
chosen echo contrasts are synthesized. A coefficient image is not itself a
T2-weighted image or a quantitative T2 map.

The FSE example is a small volume with ordinary encoding. Its Wave variant
adds oscillating readout gradients. Use the matching trajectory and calibration
for that variant and retain the calibration/reference readouts separately
from imaging samples.

## MPRAGE shuffling acquisition

The `mprage3d_shuffling` sequence repeats inversion preparation, a spoiled
gradient-echo train and recovery. Complementary views are assigned to positions
within the train, with `ECO` identifying that position. The signal depends on
inversion timing, flip history, dummy inversions and recovery between shots.
Prescribe those together with the volume and sampling pattern.

Build the temporal dictionary from that acquisition history, including any
preceding preparation whose longitudinal state is carried into the scan.
Reconstruct coefficient volumes and synthesize the desired inversion-time
contrasts from the same basis. Early inversion-time images can have weak or
sign-changing tissue signal; inspect those images alongside coefficient
residuals and calibration rather than interpreting a coefficient as a contrast.

The ordinary and Wave MPRAGE examples use separate prescriptions. A Wave
acquisition requires its played waveform and delay/gain calibration, not just
the nominal amplitude and number of cycles.

## Reconstruction inputs and outputs

Keep complex coil data, receive calibration, trajectory and the `ECO`, `PAR`
and `LIN` labels from the same acquisition. Remove dummies and reference scans
before `pack_views`; it expects phase-corrected imaging data in centred,
unitary-FFT units. Use NLINV receive maps and the selected temporal basis with
the BARTorch encoding and LLR-regularized ADMM solve. The result is a set of
complex coefficient volumes plus any synthesized contrast volumes.

The package provides this reconstruction as an offline Python interface.
The installer supplies no streaming reconstruction entry. On the scanner,
retain raw data for the offline workflow or configure a separately validated
streaming implementation. The reconstruction note contains the full array
conventions and the replay commands for the archived study.

## Installation

Install between exams, using the account that owns the Pulserver interpreter.
The scanner must already have the core package versions listed in the release
manifest. The bundle installs the application wheel and plugin files; it uses
the existing core libraries without downloading dependencies or compiling code.

Download the installer and `SHA256SUMS` into the same directory. Check the
download, then select an unused plugin index of 50 or higher. For example:

```bash
sha256sum --ignore-missing -c SHA256SUMS
bash {{archive}} \
    --plugin fse3d_shuffling --index 50
```

This installs the selected acquisition as PSD `pulserver50`. A different index
changes the suffix. The installer checks package versions and imports before
linking the plugin. It stops the design service; the next prescription starts
it again. Restart any separately managed reconstruction service after installation.

An occupied index is refused. Choose another index, or add `--replace` to replace
its sequence/reconstruction pairing. For a sequence-only entry, replacement also
removes the old reconstruction link: configure the required reconstruction before
using that slot.

## Example protocols

The bundle includes small-matrix starting prescriptions for each sequence.
Their source is in `examples/protocols/`; the build resolves the complete
parameter listing and records its units. The installed copy is
`BASE/plugins/{{package}}/{{version}}/example-protocols.json`.

With an interpreter that includes `install_plugin_protocols.py`, installation
adds the selected sequence's examples to the scanner protocol library at the
chosen index and runs the protocol-registration command. The examples appear
in the same category as the interpreter's Pulserver-Example protocol, with
their acquisition name and index in the title. Open the example, select the
site's coil and prescribe its position and coverage before Save Rx and prescan.

An older interpreter still receives the portable prescriptions; update its
protocol-import helper to add them to the native library. `--protocol-template`
selects another compatible site-exported template. Site protocols without the
installer's ownership marker are preserved. Replacing a slot retires its old
managed examples, keeping a recoverable backup.

These are starting prescriptions for functional checks, not clinical protocols.
The scanner evaluates the timing and hardware limits when the series is opened
and when Save Rx prepares the acquisition.

## Use on the scanner

Select PSD `pulserver50` for the example FSE installation above. To install MPRAGE
instead, use `--plugin mprage3d_shuffling`. To retain both acquisitions, install
the second plugin at a different free index and select its corresponding PSD.

Prescribe the volume and sampling, then set the echo-train length, timing,
acceleration and calibration region. For MPRAGE, also set the inversion timing
and dummy scans. Enabling Wave exposes its amplitude and cycle controls.

Configure a reconstruction that handles the acquisition's `ECO` labels,
temporal basis and encoding before scanning, or retain the raw data for offline
reconstruction. The installer does not add a streaming reconstruction entry.
Complete the site's prescan and acquisition workflow for the chosen protocol.

## Offline reconstruction

In a source checkout, install the reconstruction dependencies with
`python -m pip install '.[reconstruction]'`. Use BlochSim to build the temporal
dictionary and BARTorch for receive-map estimation, Wave encoding and
LLR-regularized ADMM reconstruction. Keep the acquisition history, basis,
sample labels and trajectory conventions consistent through contrast synthesis.

The [reconstruction note](https://github.com/pulserver/pulserver-shuffling/blob/v{{version}}/notes/wave-reconstruction.md)
describes the inputs, units and BrainWeb replay. Measure runtime and memory on
the intended reconstruction hardware before inline deployment.

## Installation reference

To inspect the bundle without installing it:

```bash
bash {{archive}} --extract extracted-plugin
```

The extraction directory must not already exist. On the scanner, the default
installation base is `/export/home/sdc/pulserver`; `--base-dir` selects another
base, and `--root` prefixes the scanner filesystem for a staged installation.
The installed manual and manifest are under `BASE/plugins/{{package}}/{{version}}`.
The manifest records the source commit, package versions and file checksums.

| Problem | Action |
| --- | --- |
| Index occupied | Choose another index or use `--replace` deliberately. |
| Core version mismatch | Use a bundle built for the installed interpreter environment. |
| Import check fails | Correct the site library before retrying. Plugin links stay unchanged, but the wheel may already have been updated. |
| Interpreter or PSD missing | Check the interpreter installation and selected base directory. |
| Data acquired without images | Check the reconstruction assigned to the index and its calibration. |

Software tests check packaging and plugin behaviour. Validate timing, scanner
playback and reconstruction for the prescribed protocol at the site; a successful
installation is not a scanner acceptance test.

