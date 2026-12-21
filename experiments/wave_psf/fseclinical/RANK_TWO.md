# Wave Shuffling at rank two

21 December 2026 · BrainWeb · 256 × 256 × 176 · matched CPU experiments

Use **rank two** for the next Wave FSE and Wave MPRAGE experiments. Both recover the first two coefficients more accurately than the archived rank-three runs at this computational budget. The older runs used an experimental fixed-grid shrinkage routine. The new drivers call native BART regularization via BARTorch. Only the rank-two comparisons isolate block placement and weight. Neither the change of rank nor the change of implementation alone can explain the entire difference from the archive.

For **MPRAGE**, use shifted LLR at an effective λ of 2 × 10⁻⁵ as the next comparison point. At 8 × 10⁻⁵ shifting reduced the periodic error in c₂ while slightly worsening global error. Reducing the weight restored much of the lost gradient strength, with little change in c₂ NRMSE. The 288 ms frame still has about 13% error, and the 2170 ms frame is slightly worse with the lighter penalty. One setting cannot be selected on pooled error alone.

For **FSE**, retain the shifted 8 × 10⁻⁵ control. Fixed blocks gave virtually identical accuracy, with little evidence of a periodic artifact at either weight. The lighter penalty raised c₂ and series errors. A matched rank-two no-penalty run would help separate the effect of shrinkage from the effect of the finite iteration budget.

The experimental default remains shifted LLR at 8 × 10⁻⁵ for continuity. Select the lower setting explicitly with `--weight 2e-5`. The two shifted runs share the same starting process configuration. This comparison covers one anatomy and one shift sequence.

## Reconstruction errors

All columns after the setting give percentages. The two coefficient columns and the series column use whole-volume magnitude NRMSE. Tissue includes voxels with combined parenchymal density above 0.5 more than 3 mm from any voxel with CSF fraction ≥ 0.2. Fluid requires CSF fraction above 0.8. Those two columns pool the series within each region. Distance stratification alone cannot attribute a remote error to CSF. Residual is the relative complex measurement error. Weights in the tables are multiples of 10⁻⁵.

| Sequence | Rank and grid | c₁ | c₂ | Series | Tissue | Fluid | Residual |
|---|---|---:|---:|---:|---:|---:|---:|
| FSE | 3 fixed 8 | 7.86 | 12.67 | 9.50 | 6.33 | 7.44 | 1.37 |
| FSE | 2 fixed 8 | 6.95 | 11.02 | 8.08 | 4.87 | 6.27 | 1.75 |
| FSE | 2 shifted 8 | 6.96 | 11.04 | 8.09 | 4.87 | 6.28 | 1.76 |
| FSE | 2 shifted 2 | 7.04 | 11.29 | 8.21 | 5.06 | 6.28 | 1.75 |
| MPRAGE | 3 fixed 8 | 5.77 | 37.66 | 8.28 | 7.05 | 20.14 | 4.35 |
| MPRAGE | 2 fixed 8 | 3.18 | 15.00 | 5.04 | 3.14 | 14.69 | 5.50 |
| MPRAGE | 2 shifted 8 | 3.33 | 15.80 | 5.16 | 3.29 | 14.80 | 5.66 |
| MPRAGE | 2 shifted 2 | 2.84 | 15.71 | 4.85 | 2.91 | 13.94 | 5.19 |

## Spatial detail in c₂

We compare neighboring voxel pairs with summed density above 0.4 at both ends. Grid excess measures the largest RMS gradient of the magnitude error at one of eight offsets relative to the other seven, minus one, in percent. We pool all three axes. Anatomy and sampling also affect this statistic. Gradient strength is the reconstructed magnitude gradient norm divided by the reference norm in percent. A value near 100 can coexist with misplaced edges. Gradient error measures the norm of the gradient difference relative to the reference, in percent.

| Sequence | Rank and grid | Grid excess | Gradient strength | Gradient error |
|---|---|---:|---:|---:|
| FSE | 3 fixed 8 | 0.45 | 94.68 | 39.58 |
| FSE | 2 fixed 8 | 0.42 | 98.12 | 36.21 |
| FSE | 2 shifted 8 | 0.55 | 98.08 | 36.23 |
| FSE | 2 shifted 2 | 0.51 | 98.53 | 36.66 |
| MPRAGE | 3 fixed 8 | 24.45 | 90.24 | 72.73 |
| MPRAGE | 2 fixed 8 | 39.13 | 85.92 | 54.76 |
| MPRAGE | 2 shifted 8 | 18.70 | 85.48 | 54.34 |
| MPRAGE | 2 shifted 2 | 2.77 | 97.12 | 46.97 |

## FSE contrast errors in percent

| Rank and grid | Series | 30 ms | 130 ms | 302 ms | 579 ms | 1132 ms |
|---|---:|---:|---:|---:|---:|---:|
| 2 projection | 1.79 | 3.39 | 0.68 | 1.59 | 1.96 | 2.14 |
| 3 fixed 8 | 9.50 | 7.41 | 5.42 | 6.63 | 10.03 | 15.15 |
| 2 fixed 8 | 8.08 | 6.21 | 5.11 | 5.94 | 8.76 | 11.57 |
| 2 shifted 8 | 8.09 | 6.20 | 5.11 | 5.95 | 8.77 | 11.59 |
| 2 shifted 2 | 8.21 | 6.46 | 5.30 | 6.04 | 8.86 | 11.73 |

## MPRAGE contrast errors in percent

| Rank and grid | Series | 28 ms | 288 ms | 557 ms | 1103 ms | 2170 ms |
|---|---:|---:|---:|---:|---:|---:|
| 2 projection | 3.47 | 1.79 | 2.06 | 9.57 | 2.44 | 2.92 |
| 3 fixed 8 | 8.28 | 12.08 | 29.73 | 14.84 | 8.02 | 5.83 |
| 2 fixed 8 | 5.04 | 4.03 | 12.80 | 10.45 | 3.75 | 3.86 |
| 2 shifted 8 | 5.16 | 4.28 | 13.55 | 10.49 | 3.85 | 3.95 |
| 2 shifted 2 | 4.85 | 4.28 | 12.91 | 10.04 | 3.47 | 4.05 |

## What was held constant

Both studies used 256 × 256 × 176 BrainWeb volumes at 1 mm isotropic, the original off-grid readout correction, nominal Wave trajectory, the same GRE NLINV fit and compression of 32 physical receive channels to eight virtual channels. The anatomical support is favorable and the simulated data are noiseless. FSE used 36 × 256 lines, 420 ADC samples, two Wave cycles and 124.8 s. MPRAGE used 22 × 256 lines, 1,200 ADC samples, five Wave cycles and 62.5 s. These durations include three dummy trains and exclude calibration, scanner overhead and reconstruction.

The two basis vectors are the first two columns of the original orthonormal training basis. We reused the full unprojected measurements. The coefficient targets are the complex projections of the shot-mean signals, including conjugation of the basis. Contrast targets come directly from the independent signals. Full-volume magnitude NRMSE uses each target's norm. The series metric pools numerator and denominator energies over 256 frames before taking the square root. Direct projection isolates basis mismatch with no acquisition or recovery error. It gives a reference for interpretation and cannot bound magnitude error at a particular time.

The solver starts at zero and performs one adjoint, then eight ADMM updates with four CG steps per update, warm starting the quadratic solve. The first residual at x = 0 costs no normal product. This yields 39 nonzero normal evaluations. We score the proximal variable. The penalty ρ uses the mean diagonal estimate from the prior experiment. These are finite-budget comparisons. Random offsets change the block penalty between iterations, so they do not minimize the same single fixed-grid objective. Every native comparison uses a fresh process. One shift schedule per configuration was tested.

### Native BART regularization

The earlier rank-three rows are archived fixed-grid controls. The new rank-two rows all call BARTorch 0.0.62 `priors.LocallyLowRank.prox`. The current clinical CPU and GPU drivers and the historical fixed-grid helper use native priors. Direct SVD is reserved for tests and objective evaluation. The independent FFTW operator and fixed-budget ADMM loop remain the full-volume CPU control. The local GPU script uses BARTorch WaveSense. Neither implementation changes the acquisition plugins or core packages.

On the pinned version, the public constructor forwards axes as BART xflags, which select the matrix rows. It forwards joint_axes as jflags, which select the tiled dimensions. Both must select z, y and x here. Leaving jflags empty can silently produce a global matrix. Each 8³ block contains both coefficients and has a 512 × 2 matrix. The unit test verifies that samples on either side of a block boundary stay separate and samples inside a block couple across the coefficient dimension.

BART multiplies its supplied weight by GWIDTH in the singular-value threshold. For 22,528 blocks this is √512 + √2 + √log(22,528 × 2) = 27.315109. The CLI weight λ specifies the effective multiplier of the block nuclear norm, preserving the old convention. Thus λ = 8 × 10⁻⁵ is passed to native BART as 2.928782 × 10⁻⁶, followed by gamma = 1/ρ in each ADMM update. The native wavelet option takes its own scalar weight directly. Its numerical weight cannot be compared to LLR without calibration.

See [BART low-rank thresholds](https://github.com/mrirecon/bart/blob/master/src/lowrank/lrthresh.c), [the GWIDTH expression](https://github.com/mrirecon/bart/blob/master/src/lowrank/lrthresh.h), [flag binding](https://github.com/mrirecon/bart/blob/master/src/grecon/optreg.c) and [the BARTorch wrapper](https://github.com/pulserver/bartorch/blob/6e212c0a402a64d1dbc3b7968d28be1dc5f17f47/src/csrc/ops/iter.c#L308). At that revision `rewind()` resets the wavelet generator only. Two same-process LLR calls separated by rewind differed on a deterministic input. Two fresh CPU processes reproduced the same grid splits. This observation is version-specific. Do not rely on a PyTorch seed to reset BART's LLR draws.

### Checks and scope

Each FFTW build passed the independent full-grid forward, adjoint and normal checks on two coils with errors below 2 × 10⁻⁶. The small direct Fourier matrix check runs BARTorch WaveSense at both ranks, in explicit and accelerated modes. With matched inner iteration counts and offsets, the independent ADMM control and BARTorch ADMMBlock agreed to below 5 × 10⁻⁷ relative on a small diagonal problem. Full-grid BARTorch parity remains to be measured. The block tests use analytical examples and a separate direct SVD. Clinical T4 latency, GPU memory, calibration errors, noise sensitivity, true gradient response, virtual scanner replay and in vivo validation remain open.

The [released MPRAGE script](https://github.com/sidward/wave-shuffling/blob/ef39aaef3b760a26f62f1e7c3716203e6b4d79ec/script.m) uses rank two and wavelet regularization. The [revised Iyer manuscript](https://arxiv.org/pdf/2103.15881v2) uses two vectors for PSF analysis, identifies rank four in the subspace study and describes LLR-FISTA for image reconstruction. The [early MPRAGE experiments](MPRAGE_TI.md) distinguish these references and report the effect of matching the signal model at the boundary between inversions.

## Reproduction

The source baseline is pulserver/pulserver-shuffling a1fd5aa786bcd5474510aba932186eaf3b73e145 on codex/wave-psf-validation. The packaged fixtures preserve the original training signals, acquisition labels, fitted maps at calibration resolution and compression matrix. The acquired data and dense arrays are regenerated locally. The source branch needs the earlier clinical fixture and saved GRE calibration before the rank-two replay. Use the focused archive for a standalone run. Work in a disposable Linux directory with Python 3.12, NumPy 2.3.5, SciPy 1.17.0, Matplotlib 3.10.8, PyTorch 2.16.0 and BARTorch 0.0.62. The CPU harness also needs g++, OpenMP, single-precision FFTW, curl and [BrainWeb](https://brainweb.bic.mni.mcgill.ca/brainweb/) access. Allow at least 12 GB of available RAM and 12 GB of free disk.

Verify the stored scores and redraw the figures from the archive root without downloading or reconstructing data.

~~~bash
python verify_rank_two.py
python show_rank_two.py
(cd mprage && python ../verify_rank_two.py && python ../show_rank_two.py)
~~~

Run the tests and full CPU experiment in a fresh copy. The scripts overwrite their working results.

~~~bash
bash check_native.sh
bash replay_rank_two.sh prepare
bash replay_rank_two.sh cpu
~~~

The CPU comparison was executed in stages. The assembled replay was syntax checked. The extended mode runs the remaining shifted weights 0, 10⁻⁵ and 4 × 10⁻⁵ plus a native dau2 wavelet control with a provisional weight of 3 × 10⁻⁶. Run it with `bash replay_rank_two.sh extended` after preparation. These are additional experiments outside the reported six full-volume reconstructions. The wavelet arm crops to support after the native proximal update, an approximation for this nonlocal transform.

### A40 and T4

Install compatible CUDA builds of PyTorch and BARTorch plus nvidia-ml-py for optional process sampling. Use the same prepared inputs as the CPU run. Use fresh processes and keep coil batching at one until memory headroom is measured.

~~~bash
set -euo pipefail
nvidia-smi
python -m pip freeze > environment.txt
driver="$PWD/bench_rx.py"
for path in . mprage; do
  (
    cd "$path"
    for setting in 'fixed 8e-5' 'shift 8e-5' 'shift 2e-5'; do
      set -- $setting
      python "$driver" --device cuda:0 --channels 32 --batch 1 --rank 2 \
          --prior "$1" --weight "$2" --output "rx/gpu-$1-$2.json"
    done
  )
done
~~~

Inspect normal and adjoint errors before accepting times. The benchmark gates these at 5 × 10⁻⁵. Check fixed-grid complex plane differences first and investigate errors over 10⁻³. A different random schedule can change shifted results. The benchmark reports fractional errors. Use the full process high-water mark with an external profiler in addition to PyTorch and sampled NVML counters. Record initialization, transfers and calibration separately. Actual T4 availability determines the usable ceiling under the provisional 12 GB target.
