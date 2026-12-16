# pulserver-shuffling

Pulserver plugins for shuffled 3D acquisitions: T2-shuffling fast spin echo and
MPRAGE with shuffled trains.

| Plugin | Sequence function | Scan |
|---|---|---|
| `sequences/fse3d_shuffling.py` | `pulserver_shuffling.apps.fse3d_shuffling.fse3d_shuffling` | 3D FSE, Busse train at its prescribed controls, Poisson-disc views dealt to echoes in complementary patterns (Tamir et al., MRM 2017;77:180-195) |
| `sequences/mprage3d_shuffling.py` | `pulserver_shuffling.apps.mprage3d_shuffling.mprage3d_shuffling` | 3D MPRAGE, Poisson-disc views dealt to train positions in complementary patterns |

Every readout carries its echo or train position as `ECO`, for an
echo-resolved or time-resolved reconstruction. Both scans support wave-CAIPI as
the core plugins do.

## Install and use

```bash
pip install git+https://github.com/pulserver/pulserver-shuffling
pulserver design --plugins path/to/pulserver-shuffling/sequences ...
```

A protocol names a plugin here by its file name, as it names a core plugin.
