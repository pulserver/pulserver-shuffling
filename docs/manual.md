# Pulserver Shuffling

Shuffled 3D FSE and MPRAGE acquisition plugins, with optional Wave-CAIPI
encoding. ECO labels associate every imaging readout with its echo or
train-position index.

## Plugin selection

| Plugin name | Acquisition | Bundled reconstruction |
| --- | --- | --- |
| fse3d_shuffling | Variable-refocusing FSE with shuffled echoes | None |
| mprage3d_shuffling | MPRAGE with shuffled train positions | None |

The archive installs sequence plugins. The package's temporal-basis and Wave
reconstruction functions are an offline Python interface; it does not supply
a streaming reconstruction entry for scanner deployment.

## Installation

The release contains a Linux self-extracting installer, the package wheel,
this PDF, a manifest and SHA256SUMS. Check the release checksums after download.
Install between exams using the account that owns the installed interpreter.

The archive requires an existing Pulserver interpreter and the core package
versions in requirements-release.txt. It carries the application wheel; core
packages, native libraries and optional model weights are prerequisites.
No compiler or dependency download is needed on the scanner.

Choose a free plugin index of at least 50. Indices below 50 belong to the
interpreter's shipped plugins. Select the sequence by the name in the table:

```bash
bash PACKAGE-VERSION.run --plugin PLUGIN_NAME --index 50
```

The installer verifies the payload and dependency versions, stops the matching
design service, installs the wheel into the site library and checks imports
before linking plugin files. An import failure leaves plugin links unchanged;
the site library may already contain the new wheel. Resolve that failure before
opening another prescription. The next prescription starts the design service.

An occupied sequence or reconstruction index is refused. Choose another index,
or use --replace when intentionally replacing that slot. This removes a previous
sequence/reconstruction pairing at the selected index. A plugin that has no
reconstruction entry does not retain a previous slot's reconstruction.

For inspection without installation, extract into a directory that does not
exist:

```bash
bash PACKAGE-VERSION.run --extract extracted-plugin
```

The installed manual and manifest are under
BASE/plugins/PACKAGE/VERSION. The default BASE is
/export/home/sdc/pulserver. --base-dir selects another installed base;
--root prefixes the scanner filesystem for a staged installation.
## Prescription

Inspect the protocol in a source checkout:

```bash
pulserver design list --plugins sequences --plugin fse3d_shuffling
```

| Controls | Meaning |
| --- | --- |
| FOV, matrix, partitions, thickness | Acquired volume and sampling |
| TE, TR, and MPRAGE preparation time | Timing of the acquisition |
| Echo train length for FSE | Readouts assigned to one refocusing train |
| Acceleration and ACS extent | Sampling and calibration |
| Wave option, amplitude and cycles | Wave encoding during readout |
| Dummy scans | Preparation of the acquisition's signal history |

The available controls depend on plugin options. Use the same acquisition
history, temporal basis, sample labels and trajectory convention in simulation
and reconstruction.

## Offline reconstruction

Install the reconstruction extra in a separate research environment:

```bash
python -m pip install '.[reconstruction]'
```

The note notes/wave-reconstruction.md describes the numerical inputs, units,
BARTorch operators and the archived BrainWeb replay. It includes a pinned
study environment for reproduction.

The standard workflow builds a temporal dictionary with BlochSim, constructs
a low-rank basis, estimates receive sensitivities with BARTorch NLINV,
reconstructs coefficient images with Wave encoding and LLR-regularized ADMM,
and synthesizes contrasts from those coefficients. Reconstruction requires
the matching data and calibration; the installer does not create them.

## Compatibility and validation

The release manifest records source commit, file checksums and the CI package
versions. The dependency lock describes the build environment. Match it to
the interpreter environment before installing; this archive does not upgrade
that environment.

Package tests and plugin import checks cover software behaviour. They do not
establish scanner playback, RF/gradient limits, GPU performance or image quality
for a site's acquisition. Record the prescribed protocol, scanner limits,
reconstruction settings and dependency versions with each acceptance run.

Restart any independently managed reconstruction service after changing its
packages. A failure during wheel installation or import requires correction in
the site library before the plugin is used.

## Troubleshooting

| Message or symptom | Action |
| --- | --- |
| Index is occupied | Choose another index; use --replace only for an intentional replacement |
| Needs a different core package version | Select a compatible interpreter release and plugin bundle |
| Import or ABI failure | Check the installed Python, native libraries and package versions |
| No PSD directory | Install the scanner interpreter first or select its root/base directory |
| Acquisition without images | Check the reconstruction pairing and its dependencies |
| Slow or memory-limited reconstruction | Measure the intended protocol on the reconstruction hardware |

## License

The application and release tools are distributed under the repository's MIT
licence. Third-party dependencies and datasets retain their own terms.
