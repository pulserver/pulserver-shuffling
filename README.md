# pulserver-shuffling

Pulserver plugins for shuffled 3D acquisitions: T2-shuffling fast spin echo and
MPRAGE with shuffled trains.

| Plugin | Sequence function | Scan |
|---|---|---|
| `sequences/fse3d_shuffling.py` | `pulserver_shuffling.apps.fse3d_shuffling.fse3d_shuffling` | 3D FSE, variable refocusing train at its prescribed controls, Poisson-disc views dealt to echoes in complementary patterns (Tamir et al., MRM 2017;77:180-195) |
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

## Wave reconstruction

The optional reconstruction uses BlochSim for the temporal dictionary and
BARTorch for NLINV, WaveSense, shifted locally low-rank regularization and
ADMM. The sequence plugins have no additional dependencies.

The reconstruction extra requires a BARTorch release containing
[ShflPSF and the ADMM inner tolerance](https://github.com/pulserver/bartorch/pull/242).
With that release, install `python -m pip install -e '.[dev,reconstruction]'`
and the matching BARTorch CUDA extra for GPU use.

### Testing before the BARTorch release

The calibration changes use the native ABI of v0.0.62. For a reproducible
pre-release test, use that version's binary wheels with the pinned Python
sources below. Use a clean Linux environment with CUDA-enabled PyTorch.
Run from the Shuffling checkout. Select the CUDA extra matching the major
version of PyTorch's CUDA runtime.

```bash
python -m pip install -e '.[dev]' 'bartorch[cu12]==0.0.62' \
    blochsim==0.0.36 pulserver==0.4.81 pypulseqpp==0.0.109 nvidia-ml-py
git clone https://github.com/pulserver/bartorch.git ../bartorch-shfl
git -C ../bartorch-shfl checkout --detach 0dec022988479bfe12cbb507932d73a1720229ed
export PYTHONPATH="$(realpath ../bartorch-shfl/src):$(pwd)/src${PYTHONPATH:+:$PYTHONPATH}"
python -c 'import bartorch as b; print(b.__file__, b.cuda_available(), b.linop.WaveCalibration.from_shuffling)'
python -m pytest -q tests/test_wave_reconstruction.py ../bartorch-shfl/tests/test_shflpsf.py ../bartorch-shfl/tests/test_admm_cg_tol.py
```

For a CPU run install `bartorch==0.0.62` without the CUDA extra. Before
changing PYTHONPATH, tell the source checkout where to find the native
library from the installed wheel.

```bash
export BARTORCH_LIBRARY="$(python -c 'import bartorch, pathlib; print(pathlib.Path(bartorch.__file__).with_name("libbartorch.so"))')"
```

Use a fresh shell when switching back to a released installation.

### Inputs and conventions

Use the played refocusing train including startup pulses for
`pulserver_shuffling.basis.fse_signals`. The output excludes the specified
startup echoes. For MPRAGE, `mprage_signals` models the mean of recorded trains
after dummy inversions with ideal inversion, inter-train transverse spoiling
and a 117 degree RF phase increment. Pass the longitudinal state after any
preceding GRE. Both functions take milliseconds and degrees. The rank-two
default of `temporal_basis` is a study setting. Keep the same basis for
reconstruction and contrast synthesis.

Supply phase-corrected imaging samples in centred unitary FFT units. Remove
reference scans and dummies first. The current model needs a common Wave
trajectory and a constant offset from the centred readout grid. It cannot
absorb polarity-dependent offsets or per-view trajectory errors.
The following example assumes a dedicated GRE centre and a common scanner
coordinate frame. Here `raw` has shape (physical coil, view, readout).

```python
import torch
from pulserver_shuffling.basis import temporal_basis
from pulserver_shuffling.reconstruction import pack_views, receive_maps, reconstruct

u = temporal_basis(signals, rank=2)
maps, q = receive_maps(gre_center, shape, coils=16)
samples, positions = pack_views(
    torch.einsum("vc,cnx->vnx", q, raw), eco, par, lin
)
c, calibration = reconstruct(
    samples, maps, u, positions, wave_zy, fov_zyx,
    support=mask, readout_offset=k0, calibration_passes=2,
)
contrast = torch.einsum("r,rzyx->zyx", u[frame].to(c.device), c)
```

PAR and LIN are zero-based grid indices. ECO starts at zero and each frame
has the same number of views. For each ADC, subtract the phase grid
`(index - size // 2) / fov` from physical kz and ky to get `wave_zy` in
cycles/m. The readout offset `k0` is also in cycles/m. FOV is in metres.
The supplied maps are normalized before virtual coil compression.
With a calibrated trajectory use zero calibration passes. Each requested
blind pass adds a 12-iteration reconstruction and a gain and delay fit from
the first coefficient. The final estimate is the proximal split after 32
ADMM iterations with up to four CG steps per iteration. The effective
weight of 2e-5 assumes the signal scaling of the simulation. Reassess
weight, support and iteration count on measured data.

### BrainWeb replay

Use a fresh extraction of the 21 December 2026 study archive
`Wave-MPRAGE-Cloud.zip`. The validation command reads the small archived
arrays and regenerates the 80 s imaging sequence, including three dummies.
It checks all view labels and ADC coordinates against the saved trajectory,
the GRE-conditioned dictionary, the weighted rank-two basis and two fits
on stored coefficient planes. This is a regression against the simulation.
The small tests separately check an analytic forward model.

```bash
fixture=/absolute/path/to/extracted/archive
python examples/validate_wave_mprage.py "$fixture" --device cuda:0
```

For the 256 cubed volume, prepare the independent BrainWeb data once
in that disposable extraction. Preparation needs curl, network access to
BrainWeb, about 15 GB free disk and at least 16 GB host RAM. The optional
stress command generates separate data with known Wave delays of 14 and
8 microseconds and gain factors 0.96 and 1.04 on z and y, respectively.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
(cd "$fixture" && bash a40_next.sh prepare)
python examples/benchmark_wave_mprage.py "$fixture" --steps 12
python examples/benchmark_wave_mprage.py "$fixture" --steps 32
(cd "$fixture" && WAVE_NZ=256 python psf_inputs.py)
python examples/benchmark_wave_mprage.py "$fixture" --stress --steps 12
python examples/benchmark_wave_mprage.py "$fixture" --stress --steps 32
```

The benchmark uses frozen NLINV factors and compressed data to isolate
reconstruction. The 12-iteration runs check magnitude NRMSE for both
coefficients and six contrasts, including TI 285.2 ms, within 0.2 percentage
points of the CPU study. Gray–white contrast recovery must agree within
1 percentage point. These proposed tolerances measure replay consistency.
The 32-iteration runs report the same metrics for convergence review.
Accurate Wave delays alone do not guarantee accurate second coefficients.

Run three fresh processes on the A40 and record package versions. Profile
plan creation, including the native host PSF copy, before considering fused
kernels. Timing includes loading, transfers, solver setup and return of the
supported coefficients. It excludes acquisition, GRE fitting, basis training,
contrast scoring and scanner export. Process memory sampled every 40 ms
can miss short peaks. Verify the peak with a GPU profiler before testing
the T4 against the provisional 12 GB budget and actual free memory.
