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

MIT licence. Third-party software and datasets retain their own terms.
