# Wave MPRAGE • validation update

21 December 2026. All new full-volume solves use the existing 80 s imaging prescription and 1.976 s separate calibration. The clinical matrix is 256³ with 1 mm isotropic output. The sequence and all five core packages are unchanged. This experiment extends the validation branch of pulserver-shuffling at d3af97a94c5f1ef25175f72f65bd99a8e4bda33b. The application main branch inspected was c42b7c5495807bc022dfcbf28477b6ea8918f8c0. The installed BARTorch release was 0.0.62, with main at 6e212c0a402a64d1dbc3b7968d28be1dc5f17f47. The expanded CPU harness and first A40 scripts are at 08195acde89ca432bd6373205a2eeca097743e0e.

## Decisions for the next run

- Keep rank two and compare long-T₁ dictionary weights 0.20 and 0.30. The former better preserves late gray–white contrast. The latter reduces sensitivity to remote CSF errors.
- Test the two-pass, support-masked waveform calibration on the A40. In this synthetic stress test pooled magnitude error went from 41.14% to 5.28% to 4.33%. With no perturbation it was 3.19%. The three solves are expensive. The known-response control gives 4.32% pooled error and leaves the same 17.04% error at 285.2 ms. Prioritize convergence and acquisition robustness before promotion to BARTorch.
- Keep the 256 phase grid as a reference. A 360 grid helped c₂ and some intermediate TIs at 2.16 times the CPU iteration time. Establish GPU memory, timing and robustness on other data before choosing it.

The code that adds the second calibration fit is at 6ab088a4cae79e00122777a41b740cbbfb5ad6a5. Commit 0cd561f24602070421607748402192d9165e7d95 adds A40 checks for input agreement and frame-level parity. The archive includes the acquisition fixtures, compact CPU results, scripts and five figures. The source branch omits the binary fixtures.

See A40_NEXT.md for local commands and CPU_REFERENCE.md for the previous protocol, hardware estimates, original comparisons and outstanding precision flag. The same 32-to-16 coil compression, dedicated GRE NLINV, favorable support, physical train history, independent isochromats and scanner-free assumptions apply here. All fits use native BART randomly shifted LLR through BARTorch, 8 × 8 × 8 blocks, 12 ADMM updates with four CG iterations each, and a mean-diagonal penalty. CPU encoding uses FFTW. Scoring uses magnitude unless stated otherwise.

## Which rank-two basis?

The weights below multiply the twelve normalized long-T₁ dictionary entries before the SVD. The 0.30 fit is an additional exploratory result on this anatomy. All reconstructions in this section use identical acquired data with nominal waveforms. The reference for the reconstructed contrasts is the magnitude of the shot-mean physical signal before sampling. The reference changes with the basis for coefficients only.

| Long-T₁ weight | c₁ error | c₂ error | All TIs | Distant tissue | CSF | GM–WM recovery at 1,100 ms |
|---|---:|---:|---:|---:|---:|---:|
| 1.00 | 2.25% | 9.81% | 3.50% | 2.28% | 6.98% | 72.91% |
| 0.30 | 2.24% | 16.25% | 3.19% | 1.75% | 11.31% | 83.38% |
| 0.20 | 2.30% | 16.11% | 3.44% | 1.61% | 14.58% | 90.07% |
| Unweighted rank three | 2.71% | 11.67% | 3.54% | 2.77% | 8.59% | 94.40% |

[Iyer et al., Figure 2 and Methods](https://arxiv.org/pdf/2103.15881v2) selected rank four using a 2.5% maximum projection NRMSE criterion and a broader training dictionary. They used LLR with FISTA. Our rank-two ADMM runs test the trade-off at a limited iteration budget. With weight 0.30, the maximum complex projection errors in our short/intermediate and long T₁ groups were 4.17% and 11.70%. The independent mean CSF, GM and WM trains had 10.16%, 2.13% and 0.80% projection error. Neither candidate rank-two fit passes the dictionary criterion. Unweighted rank three passes on our narrower dictionary. Projection accuracy alone does not determine the rank with the lowest reconstruction error.

At 285.2 ms, whole-volume error fell from 8.03% at 0.20 to 6.97% at 0.30. At 428 ms it rose from 7.36% to 8.84%. At 1,100 ms NRMSE improved from 3.67% to 3.22% despite worse gray–white contrast. All of these differences need confirmation at convergence, on separate anatomies and in noise. No clinical acceptance threshold follows from the numerical rankings.

### Isolating nonlocal CSF effects

In each pair only the CSF contribution to the acquired data changes. The control replaces it with the projection of the mean train onto the fitted basis. This removes shot differences, out-of-basis signal and readout decay together. The local physical signal is identical in the selected tissue. We use 668,122 zero-CSF voxels more than 3 mm from the nearest voxel with at least 20% CSF and with combined GM and WM signal-pool weights above 0.5. The paired change is the norm of the difference of the two reconstructed magnitudes relative to the regional reference norm. It measures sensitivity to the perturbation, and cannot be subtracted from the original error to estimate other sources.

| TI | Paired change 0.20 | Paired change 0.30 | Original error 0.20 | Original error 0.30 | Control error 0.30 |
|---|---:|---:|---:|---:|---:|
| All | 0.619% | 0.421% | 1.614% | 1.746% | 1.619% |
| 41.6 ms | 0.60% | 0.43% | 1.50% | 1.62% | 1.44% |
| 285.2 ms | 2.79% | 1.73% | 5.67% | 6.29% | 5.76% |
| 428 ms | 2.16% | 1.25% | 4.52% | 5.21% | 4.94% |
| 495.2 ms | 1.53% | 0.90% | 3.09% | 3.34% | 3.19% |
| 1,100 ms | 0.50% | 0.35% | 1.60% | 1.81% | 1.70% |

At 285.2 ms the 99th percentile of the voxelwise change fell from 7.43% to 4.59% of regional reference RMS. The tissue error after replacing CSF remained substantial. A single weighting does not maximize every objective. Keep 0.20 for the tissue-priority reference and 0.30 for the pooled-error and CSF controls.

## Gradient response and ShflPSF

The reference is [Iyer et al., Eqs. 11–14 and the in-vivo methods](https://arxiv.org/pdf/2103.15881v2). The previous branch used a dominant harmonic with a separate offset fit on an earlier geometry. Here we retain the central-plane factorization, deconvolution, Nelder–Mead search and sigmoid derivative cost with slope 100. In the new integer-centered geometry there is no half-voxel origin parameter. The two fits differ only in how they parameterize the residual waveform. One fits sine and cosine components at the fifth harmonic. The other fits gain and delay of the complete nominal trajectory, including its non-sinusoidal parts. Both use a two-variable bounded search per axis, every third active row of a normalized central plane and padded readout. A static trajectory offset is invisible to this edge cost. Any inferred DC term is therefore conditional on the response model.

We use the first coefficient of a rank-two ADMM solution as the starting image. Iyer used a 50-iteration single-vector initialization. We inject known synthetic perturbations before physical signal encoding using cubic splines of the nominal trajectory with natural boundary conditions. The fit instead shifts the nominal curve by linear interpolation with tangent extension. The stress case uses −4% and +4% gain changes with 14 and 8 µs delay in z and y. These values reproduce a previous stress test and are not measurements of scanner errors. They exercise a limited model of gradient response. There is no vendor gradient impulse response, eddy-current field map or measured k-space in this test.

### Fully sampled plane controls

The stressed single-axis inputs are the ideal first coefficient on the two orthogonal planes with the added readout convolution only. We measure magnitude NRMSE after applying the fitted inverse phase. These controls deliberately share the separability assumption with ShflPSF. They test recovery under favorable conditions and do not predict the final 3D inversion.

| Plane varies along | Uncorrected | Fifth harmonic | Waveform gain and delay |
|---|---:|---:|---:|
| z | 32.47% | 5.38% | 0.011% |
| y | 41.86% | 0.97% | 0.001% or less |

The null estimates were zero on both axes. The same script includes smaller perturbations of opposite delay signs and a mixture of two delayed waveforms. See planes_psf.json for parameters, residual trajectory standard deviations in cycles/m, objective changes and the known-response control.

### Accelerated 3D experiment

We simulated the stressed trajectory with the original 7,424 unique phase encodes and complete magnetization history. A direct DFT on 240 complex measurements agrees with the independent FFT simulation to a relative norm of 4.87 × 10⁻⁸. Only the signal simulation and scoring have access to the perturbed trajectory. For inference the zero and stressed cases each use their own reconstructed first coefficient and the nominal trajectory.

**A failed control matters here.** At eight updates, minimizing the edge cost across the entire padded line returned zero correction for both axes despite the large stress. Limiting the cost to the 256-sample crop gave the same result. We tried masking the objective to locations where the initial reconstructed coefficient was nonzero. This modification recovered both injected delays and was retained for the 12-update experiment. The change was prompted by this anatomy, so the final solve is an exploratory evaluation on the same case. We preserved both failed objective variants. A plausible explanation is the hard support constraint. The derivative cost penalizes the signal introduced by a trial deconvolution in locations forced to zero by the solver. This test does not establish a general failure of the original method.

| Fit at 12 steps | Estimated gain change z, y | Estimated delay z, y | Residual trajectory SD z, y |
|---|---|---|---|
| No perturbation, masked | −0.014%, −0.001% | −0.017, −0.008 µs | 0.023, 0.007 cycles/m |
| Stress, padded or FOV crop | 0%, 0% | 0, 0 µs | 11.962, 8.275 cycles/m |
| Stress, masked waveform fit | −4.276%, +3.754% | 13.718, 8.030 µs | 0.442, 0.316 cycles/m |

The residual SD omits a constant offset. The fitted y waveform retained 0.321 cycles/m of mean error. The masked fifth-harmonic estimate reached the search boundary in z and produced 23.44 cycles/m of residual SD despite improving its own objective. Do not select a calibration by edge cost alone. Repeating the waveform fit with row strides 1, 2, 4 and 5 gave maximum residual SD of 0.453 cycles/m under stress and 0.038 cycles/m under the null. The default stride was 3.

We also predicted an independent set of complex samples from 2,048 random spins with random phases, one new phase location at every readout position. This deliberately phase-sensitive stress test measures transfer of the waveform to another object with a fixed complex gauge. It does not represent image NRMSE in brain tissue. The relative complex error was 133.43% with the nominal waveform, 140.85% with the main harmonic and 19.94% with the masked waveform fit. The null waveform fit introduced 0.79% complex error. A small delay error alone cannot certify PSF accuracy.

### Blind refit and reconstruction

For the second pass we estimated the residual on the first corrected c₁, multiplied the two gain factors and added the delays. We applied the composite correction once to the original nominal trajectory. The final estimates in z and y were −4.004% and +3.995% with delays of 14.032 and 7.999 µs. Residual trajectory SD fell to 0.028 and 0.006 cycles/m. The independent random-spin complex error fell to 0.95%. The null control covers the first fit. A repeat-fit null and a wider range of responses remain to be tested.

| Input and model | c₁ | c₂ | All TIs | 24.8 ms | 41.6 ms | 285.2 ms | 428 ms | 1,100 ms | Data residual | CPU iterations |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| No perturbation | 2.24% | 16.25% | 3.19% | 2.91% | 2.94% | 6.97% | 8.84% | 3.22% | 2.97% | 349 s |
| Stress, nominal trajectory | 40.31% | 118.74% | 41.14% | 39.29% | 39.32% | 51.90% | 68.68% | 40.01% | 28.80% | 330 s |
| Stress, first fit | 4.07% | 38.15% | 5.28% | 5.54% | 5.77% | 17.34% | 17.88% | 4.55% | 3.55% | 323 s |
| Stress, second fit | 2.76% | 38.14% | 4.33% | 4.74% | 5.01% | 17.04% | 17.37% | 3.58% | 3.44% | 354 s |
| Stress, known trajectory | 2.75% | 38.15% | 4.32% | 4.74% | 5.01% | 17.04% | 17.37% | 3.58% | 3.44% | 401 s |

The first eight numerical columns report magnitude NRMSE within the support. All TIs pools the squared errors and reference energies across the train. The data residual is relative to the measured complex data norm. These are separate 12-update solves from zero. The stressed protocol required 1007 s of CPU iteration time for all three solves. This excludes setup, right-hand sides, waveform fitting, calibration and output. There are no additional imaging views or changes in scan duration. The exact-trajectory control on the same stressed measurements gives nearly identical results to the second fit. The magnitude difference between the two reconstructions, normalized by the exact-trajectory reconstruction, is 0.14% for c₁, 0.37% for c₂ and 0.21% at 285.2 ms. The remaining large frame error persists with perfect knowledge of this perturbation. Further refinement of the PSF has low priority here.

The gain and delay model is closely matched to this synthetic stress. The transferable result is a candidate calibration strategy and a set of failure checks. Before considering a BARTorch implementation, test mismatched impulse responses with cross-axis effects, a realistic support estimate, noise, different anatomies and repeated null fits. Compare shorter initializations with the full three-solve control and measure total GPU latency and peak memory including workspaces. Do not select settings by a single pooled error or the edge objective.

### Why short TIs still need attention

We measured the spatial spectrum of the signed magnitude error, with zero outside the common support. At 285.2 ms, 24.0% of its squared norm was within a sphere of radius two cycles per field of view without perturbation. After two fits on the stressed data this rose to 60.1%. At 428 ms the corresponding values were 21.3% and 49.0%. This is a broad error pattern. It cannot be attributed specifically to CSF from this experiment.

Two tests show how the gain and delay change affected the acquisition even though the view table stayed fixed.

1. The nearest sampled physical k-space point moved from 0.444 to 1.106 cycles per field of view. Within radius two we found 17 versus 18 samples in eight views each. We summed the outer products of their temporal basis rows. The smaller eigenvalue fell from 0.0501 to 0.0179. By radius three the values were 0.220 and 0.197. The result depends on the selected radius. This count-based diagnostic ignores spatial phase and coil profiles.
2. We restricted the actual multicoil normal operator to a two-dimensional space spanned by the same unit-norm proton density template in each of c₁ and c₂. This test uses all measurements and the true compressed receive maps. The smaller eigenvalue fell from 0.000377 to 0.000264, a 30% reduction. The condition number rose from 1.37 to 1.70. This measures a loss of sensitivity to one combination of smooth coefficient changes. It does not estimate the full condition number or prove the cause of the image error.

The next discriminating comparisons are 12 versus 24 and 48 updates with the known trajectory, then estimated versus exact maps on both data sets. The A40 stress stage includes these controls. If the discrepancy remains, test a signal exactly in the fitted subspace against the physical train on both trajectories, then evaluate view orders robust to measured waveform variation at the same acquisition time. The current evidence does not justify changing core sequence code.

## Synthetic phase resolution

[Iyer et al.](https://arxiv.org/pdf/2103.15881v2) used about 0.71 mm along the two phase directions. For a fixed 256 mm field of view, 360 samples give 0.711 mm. The played trajectory reaches about 768 and 808 cycles/m in the two phase directions. The table counts coordinates strictly beyond the nominal positive or negative Nyquist limits. The fraction outside the grid says nothing about the energy of those samples by itself.

| Phase samples per axis | Nominal phase spacing | Out-of-range sample pairs |
|---|---:|---:|
| 256 | 1.000 mm | 10.602% |
| 360 | 0.711 mm | 0.738% |
| 416 | 0.615 mm | 0.000% |

### Independent forward calculation

We selected 67 readout indices, including extra points near the center, for all 7,424 views and 16 virtual coils. The weighting therefore differs from an all-sample data NRMSE. For a source with fixed signal and coil field inside each 1 mm cube, the exact measurement is the point-sampled signal times three analytic sinc factors at the actual frequencies. The alternative calculation constructs a finite Fourier series of that source at each selected readout frequency, samples it at several phase resolutions, applies the Wave phase, and uses an FFT to predict acquired data. The readout sinc is common. A zero-width voxel control against the stored measurements differed by 1.65 × 10⁻⁷ in relative norm.

| Phase grid | Fourier modes retained per axis | Selected complex sample error |
|---|---:|---:|
| 256 | 256 | 0.353% |
| 360 | 256 | 0.350% |
| 416 | 256 | 0.350% |
| 360 | 360 | 0.193% |
| 416 | 416 | 0.0046% |

Holding the spectrum fixed and interpolating it barely helped in this calculation. Extra spatial frequencies were useful when their correct coefficients were supplied. Recovering those coefficients from the undersampled measurements is a separate inverse problem. These assumptions about one piecewise-constant anatomy do not establish the true scanner voxel response.

### Matched reconstruction

To isolate the phase directions, the inverse experiment uses the analytic voxel integrals only along z and y. It retains the existing point-sampled x readout in both arms. We multiply the measurements by the two phase sinc factors before solving. Both arms read the identical resulting file. This is a separate measurement fixture from the basis and stress experiments.

The FFTW solver uses the same FOV, ADC, number and ordering of views, temporal basis (weight 0.30) and 16 virtual coils. Phase indices shift by 52 when moving from 256 to 360. The 360 arm re-expands the original 32 NLINV maps from the same calibration, normalizes them, and applies the same compression. We sample the same support at new voxel centers by nearest neighbor. The FFT normalization is unitary. A given smooth object therefore has coefficient amplitudes scaled by 256/N at phase size N. The LLR weight is scaled by 256/N to approximately compensate the increase in the number of fixed-size blocks. The physical patch width changes, as do the mean-diagonal ADMM penalty, the number of degrees of freedom and the convergence rate. The trial evaluates a fixed computational budget in iterations. It cannot isolate the asymptotic benefit of padding alone.

We reduce both complex coefficient estimates to their central 256 × 256 phase spectrum before magnitude synthesis. The reference uses the same bandwidth applied analytically to the source voxel integrals. Scores cover the entire output FOV, including any leakage outside the support. The apparent precision of rounded values should not be read as a repeatability estimate.

| Phase grid | c₁ | c₂ | 24.8 ms | 41.6 ms | 285.2 ms | 428 ms | 495.2 ms | 562.4 ms | 1,100 ms | CPU iterations |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 256² | 1.92% | 15.58% | 2.59% | 2.61% | 6.53% | 8.49% | 5.60% | 3.64% | 2.94% | 338 s |
| 360² | 2.13% | 13.29% | 2.66% | 2.66% | 5.54% | 7.65% | 5.17% | 3.53% | 3.08% | 729 s |

Errors are magnitude NRMSE. At 285.2 ms in the distant, zero-CSF region the error fell from 6.15% to 4.51%. GM–WM contrast recovery at 1,100 ms changed little, from 84.02% to 84.39%. The larger grid improved c₂ and several intermediate TIs, but c₁ and the earliest and late frames were slightly worse. The relative data residuals were 2.90% and 2.88%. The reported inner CG residual ratio after the last update was 0.27 and 0.48 respectively. Increasing the grid nearly doubled the unknowns and took 2.16 times the CPU iteration time. Retain the 256 grid for routine checks. Compare both grids at longer budgets before selecting the larger grid. The 416 case remains a forward calculation only.

## Replay and limitations

Run from the root of a fresh extraction. Read A40_NEXT.md before GPU use. To check the stored results and regenerate figures without the multigigabyte volumes, use the following commands.

~~~bash
sha256sum --quiet -c SHA256SUMS
python verify_next.py
python -m unittest test_next
python show_next.py
~~~

For a CPU rerun, use a second disposable extraction. The scripts write the results in place. The pinned CPU environment and FFTW requirements are in CPU_REFERENCE.md. These commands recreate the new experiments in stages and require the frozen fixture files and access to BrainWeb.

~~~bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 WAVE_NZ=256
bash replay_cube.sh frozen
bash prepare_mid.sh
bash replay_cube.sh cpu fullmid
bash pair_mid.sh
python grid_check.py
python psf_fit.py
python psf_inputs.py
bash replay_cube.sh cpu psf_nom
python psf_volume.py
python psf_diagnostic.py
python psf_transfer.py
bash replay_cube.sh cpu psf_shape
python psf_refine.py
bash replay_cube.sh cpu psf_refine
bash replay_cube.sh cpu psf_truth
for d in fullmid psf_truth; do (cd "$d" && python ../central_modes.py central mode errors); done
(cd psf_refine && python ../central_modes.py errors)
(cd psf_truth && python ../central_modes.py paired)
python grid_data.py 256 360
bash run_grid.sh cpu 256
bash run_grid.sh cpu 360
python verify_next.py
python show_next.py
~~~

The parent archive's older numerical checks remain in replay_cube.sh check. Use a fresh extraction before repeating a frozen or calibration run. The GPU scripts separate the fixed 12-step benchmark from 24 and 48 steps, score stored coefficients and preserve three planes per solve. They include the known-trajectory reconstruction as a control. Set HARMONIC_CONTROL=1 to run the optional fifth-harmonic negative control. CUDA, peak device memory, patient motion, real coil noise, B₀ and B₁ variations, physical scanner behavior, and comparison against the published raw measurements remain open. No result here establishes in-vivo equivalence to the publication or authorizes a scan.
