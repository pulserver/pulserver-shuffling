# Wave trajectory calibration on BrainWeb

Offline experiment, 20 December 2026. Run from this directory using the pinned research environment below. The scripts do not install plugins or change core packages. Generated sequences are simulation fixtures and have no scanner safety clearance.

## What to take forward

Use paired low-flip GRE as a control for Wave Shuffling. The wave-free acquisition supplies both the NLINV coil estimate and the reference for the PSF fit. Only a central subset of the Wave-on measurements enters the current fit. Retain the full pair as a control until the shorter pair has been tested with a continuous magnetization history, hardware response and noise.

A 24 × 16 block has zero usable lines in the 1 mm fixture. The BARTorch fitter uses a rectangular erosion, with margin ceil(max |k| × FOV) on each side per axis. The eight-cycle trajectory requires 12 lines on each side in y and 8 in z. At 32 × 24 the remaining 8 × 8 region contains 64 fit lines. The two-cycle case needs 12 and 6, leaving 96. This depends on the played trajectory and actual sampling mask. A fixed ACS width is not a general solution. The 26 × 18 block passed the ideal single-channel test on four lines at eight cycles, which provides little redundancy.

### Controlled coefficient comparison

All percentages below are full-volume magnitude NRMSE for the 4 mm study, with 4% scale perturbations of opposite sign and 14 and 8 µs delays in z and y. Both acquisitions keep the same temporal positions and imaging lines across the reconstructions. The mixed and paired fits use identical GRE-derived NLINV maps and the same two phase updates. The independent compact pair uses its own wave-free data for NLINV.

| Wave model | FSE c1 | FSE c2 | MPRAGE c1 | MPRAGE c2 |
|---|---:|---:|---:|---:|
| Nominal | 8.14% | 42.48% | 9.59% | 21.42% |
| Mixed reference, phase updated | 4.55% | 32.18% | 26.92% | 46.05% |
| Full GRE pair, phase updated | 4.28% | 31.21% | 6.39% | 17.68% |
| Compact GRE pair, phase updated | 4.29% | 31.07% | 6.39% | 17.68% |
| Known gains and delays | 4.29% | 31.20% | 6.39% | 17.68% |

The full pair estimated gains of 0.96015 and 1.03988 and delays of 13.985 and 8.029 µs. Without updating the phase, it estimated gains of 0.96149 and 1.04238 and delays of 13.34 and 8.58 µs. The correction accounts for the difference between the programmed trajectory used in the MRD grid-origin phase and the fitted trajectory at the 2 mm half-voxel offset. Each iteration starts from the original MRD samples and a newly estimated offset phase. The fit itself is BARTorch WaveCalibration throughout. Two updates are an experimental choice. This implementation assumes a centered, axis-aligned prescription.

Even with zero hardware perturbation the mixed MPRAGE reference returned a y gain near 1.26. The mixed signals do not describe one common static object. That discrepancy cannot be interpreted as measured hardware response. Residual FSE c2 error near 31% with the known trajectory still requires a conditioning and signal-model study. In particular these results do not establish quantitative parameter accuracy.

### Acquisition cost

| Fixture | GRE pair | Short GRE pair | Wave-off / Wave-on lines in short pair |
|---|---:|---:|---:|
| 4 mm, two cycles | 7.710 s | 4.540 s | 384 / 64 |
| 1 mm, eight cycles | 17.083 s | 9.302 s | 768 / 64 |

These are generated calibration durations, excluding scanner preparation and reconstruction. The compact sequence uses two separate scans with three dummy excitations each. Its Wave-on center uses a scoped sampling override in compact.py. The regular pair uses the stock GRE generator and three dummies total. Every generated pair was checked for matching TE where separate and the same Wave excursion as the imaging readout. Independent 4 mm runs start from equilibrium. The clinical short pair was timed and compared geometrically. The 1 mm numerical fit used static synthetic data.

For 1 mm Shuffling with 32 × 24 ACS, the generated FSE and MPRAGE scans took 497.5 and 237.5 s, including their stock reference trains. Removing 13 FSE or 6 MPRAGE reference trains at 2.5 s each and adding the compact pair projects to 474.30 and 231.80 s. These are conditional estimates. No integrated acquisition was changed or tested at those projected times. Do not remove the reference in production on this evidence.

## Methods and limits

- **Virtual scanner.** 64 × 64 × 12 at 4 mm. Normal BrainWeb subject 0, water compartments at 3 T, 12 synthetic complex normalized coils. Separate VFA FSE and MPRAGE Wave Shuffling generators with 32 × 12 calibration, 2 cycles, 1.5 mT/m requested, 128 ADC samples, 40 µs dwell. Imaging has 408 and 448 views, respectively. This differs from the earlier 24 × 8 fixture. Sequence timing, nominal IR trajectories, MRD counters and reference flags are checked. Actual gradient gains are imposed on the Wave gradients only. Physical-axis delays are imposed through the scanner impulse response with 1 µs taps. No BARTorch PSF generates these measurements. The solver receives the programmed trajectory. The injected arm alone is given the prescribed perturbations.
- **FSE diagnostic.** The scoped interval_test.py diagnostic assigns two coherence shifts to an unobserved echo interval after matching its gradient moments to those of a sampled interval. This is a protocol-specific experimental assumption. The FSE evidence is conditional on this diagnostic. The scanner compression tolerance is 0.0001 for both sequences.
- **Reconstruction.** Central 16 × 32 plane-wise NLINV after inverse partition FFT, Sobolev parameter 5, Fourier interpolation and readout crop. Rank-two reference coefficients are the projection of tissue frames into a normalized 20-pair training basis. FSE uses independent isochromats and MPRAGE uses a repeated BlochSim inversion cycle with RF spoiling. Signal assumptions can overlap with the scanner model. WaveSense uses coil batches of 3, ridge 1e-5 and at most 70 CG iterations. No gain fit is used. Absolute phase fidelity is outside the magnitude test.
- **Noise.** stress.py applies three seeded draws of complex white noise at 10% of each acquired block's RMS amplitude to the paired GRE data. This tests calibration only. For the 32 × 12 block the maximum absolute gain and delay errors were 0.00022 and 0.105 µs or less. At 26 × 12, the maximum delay error rose to 0.54 µs. The test also checks that discarding unused Wave-on lines gives the same fit. This is a small synthetic stress test.
- **1 mm independent reference.** native.py uses the complete 256 × 256 × 176 water-density volume with one smooth complex receive field, 512 samples at 10 µs intervals and a direct spatial phase multiplication with centered FFTs. Delays use cubic interpolation with the initial moment held before the first sample. The estimator uses a periodic Fourier shift. The 1 mm figure uses an axial plane of projected coefficients from the same anatomy, encoded one at a time with complete sampling. Inverting the PSF after exact phase-axis inversion isolates the Wave correction. It does not test accelerated full-volume recovery. The fitted error display uses a 1,000-fold narrower scale. Neither study includes subject motion or general cross-axis gradient response.
- **Deployment.** Validate continuous scan history, B0 and B1 variation, receiver phase and gain, obliquity and calibration transfer before hardware use. Compare measured scale/delay against a richer waveform response. T4 memory and latency remain unmeasured. Dense reference arrays here are for a CPU experiment.

## Reproduction

The archived results can be checked with NumPy and Matplotlib using the following commands. The Git branch contains scripts only. Its full replay creates the required outputs.

~~~bash
python verify.py
python render.py
~~~

For a full replay use a fresh directory, a Linux CPU environment with C++17 and BrainWeb access. The scanner and Shuffling Git snapshots must be available locally. Run the scripts as regular Python without optimization. Intermediate data under out/ are overwritten. Use a disposable working copy. Installed dependencies are pinned to the original experiment, before the BlochSim #87 migration.

~~~bash
export SCAN=/absolute/path/to/pulserver-virtual-scanner
export SHUFFLE=/absolute/path/to/pulserver-shuffling
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy==2.3.5 scipy==1.17.0 matplotlib==3.10.8 ismrmrd==1.15.0 pydicom==3.0.2
work=$(mktemp -d)
mkdir "$work/scan" "$work/shuffle"
git -C "$SCAN" archive b41cb41402d7e8a93c2c67d776f72427a4ecd7a8 | tar -x -C "$work/scan"
git -C "$SHUFFLE" archive c42b7c5495807bc022dfcbf28477b6ea8918f8c0 | tar -x -C "$work/shuffle"
SETUPTOOLS_SCM_PRETEND_VERSION=0.0.0 python -m pip install "$work/scan"
export PYTHONPATH="$work/shuffle/src:$PYTHONPATH"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pip install brainweb-dl==0.4.6 cloudpickle pulserver==0.4.81 pypulseqpp==0.0.109 blochsim==0.0.34 bartorch==0.0.62
bash replay.sh
~~~

The CPU study ran in stages with locally compiled scanner sources. Clean installation from the example shell commands has not been tested. The check script verifies 26 comparisons, including basis consistency, numeric agreement with saved results and a tolerance of 0.5 percentage points to the known-trajectory control for each coefficient. This is a calibration regression threshold on one fixture.

In results.csv, f and m are FSE and MPRAGE. Suffix 0 means no perturbations and 1 means injected perturbations. The methods stock and mixed_refined use the sequence reference before and after the origin updates. Method 32 is the full GRE pair before updates, refined is the same pair with updates, and compact is the two-scan experiment. The separate g sweep crops an acquired 48 × 12 GRE region retrospectively. Inputs and outputs are in z,y order for the fitted axes. JSON delay values are in ADC samples.

## Scientific context

[Iyer et al., Wave-encoding and Shuffling](https://arxiv.org/abs/2103.15881) describe calibration from the shuffled acquisition itself with ShflPSF. [Cauley et al., autocalibrated Wave-CAIPI](https://doi.org/10.1002/mrm.26499) describe joint trajectory and image estimation. The GRE reference experiment here is a separate control. Comparing against ShflPSF is an important next experiment before committing to additional acquisition time. The original authors provide [code and example data](https://github.com/sidward/wave-shuffling).
