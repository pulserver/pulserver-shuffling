# pulserver-shuffling

[Pulserver](https://github.com/pulserver/pulserver) sequence plugins for
T2-shuffling 3D FSE and shuffled 3D MPRAGE, with optional Wave-CAIPI encoding.

| Plugin | Acquisition |
| --- | --- |
| `sequences/fse3d_shuffling.py` | Variable-refocusing 3D FSE with complementary shuffled echo sampling |
| `sequences/mprage3d_shuffling.py` | 3D MPRAGE with complementary shuffled train-position sampling |

Each imaging readout carries its echo or train-position index as `ECO`.
The reconstruction uses that index to associate samples with a temporal basis.

## Installation and sequence design

Use Python 3.10 or later. Retain the checkout for plugin directory discovery.

```bash
git clone https://github.com/pulserver/pulserver-shuffling.git
cd pulserver-shuffling
python -m pip install .
pulserver design list --plugins sequences --plugin fse3d_shuffling
```

Generate a design using the site's scanner limits and a protocol value block:

```bash
pulserver design generate --plugins sequences --plugin fse3d_shuffling \
    --limits /path/to/limits.txt --store ./designs --scan shuffling \
    < /path/to/protocol.txt
```

Use `mprage3d_shuffling` to select the MPRAGE plugin. Parameter listings depend
on the selected options, including Wave encoding.

## Reconstruction

The optional reconstruction uses BlochSim temporal dictionaries and BARTorch
NLINV, Wave encoding, shifted locally low-rank regularization and ADMM:

```bash
python -m pip install '.[reconstruction]'
```

[notes/wave-reconstruction.md](notes/wave-reconstruction.md) documents inputs,
units, a reconstruction example and the pinned BrainWeb replay study. The
historical source-overlay instructions in that study reproduce its environment;
the package requirements in [pyproject.toml](pyproject.toml) select the
reconstruction extra for a released installation.

The reconstruction functions are an offline Python interface. This checkout
does not contain a streaming reconstruction-plugin entry directory.

## Validation and development

```bash
python -m pip install '.[dev,reconstruction]'
python -m pytest -q
```

The tests cover plugin evaluation, shuffled sampling and reconstruction
components. The BrainWeb replay uses a separate study archive, named in the
reconstruction note. GPU timing, peak memory and measured-data image quality
must be evaluated for the intended protocol and hardware.

## References

Tamir JI, et al. T2 Shuffling: Sharp, multicontrast, volumetric fast spin-echo
imaging. *Magnetic Resonance in Medicine*. 2017;77:180-195.
[doi:10.1002/mrm.26102](https://doi.org/10.1002/mrm.26102).

## Release bundles

The release workflow packages the sequence plugins as a self-extracting Linux
installer with a wheel, short PDF manual, manifest and checksums. The site selects
the plugin and an unused index of at least 50. The installer does not add a
streaming reconstruction entry. See [docs/manual.md](docs/manual.md).

## License

[MIT](LICENSE). Third-party software and datasets retain their own terms.
