# Clinical-size Wave FSE on BrainWeb

**Rank-two update, 21 December 2026.** The clinical drivers now use BARTorch LocallyLowRank with randomized 8³ blocks and two coefficients. See [the full-volume controls](RANK_TWO.md) for effective weight conventions, fixed-grid baselines, replay and the limitations of random shifts. The previous rank-three experiment remains available below.

**Prior solver comparison.** The clinical receive-array drivers for Wave FSE and Wave MPRAGE default to LLR-ADMM. The earlier FSE results below describe the historical controls. See [the matched comparison and replay instructions](ADMM.md) and [local GPU measurements](A40.md). The acquisition plugins are unchanged.

20 December 2026 · Simulation study, 1 mm isotropic · Pulserver Shuffling

A full accelerated reconstruction succeeded at 256 × 256 × 176. Use rank two as the current control for the first two coefficients. Keep rank three for early contrast and greater tissue coverage. The third coefficient still has 40.94% relative magnitude error. The results establish a numerical baseline under favorable conditions. Calibration, physical spoiling and deployment remain open.

## Acquisition and reference

The serialized nonselective sequence passed its timing check. There are six unacquired startup echoes, then 256 acquired echoes per train at 4.32 ms spacing. Each line contains 420 samples at 4 µs dwell. The protocol requests two Wave cycles and 22 mT/m, uses the generated variable flip schedule and has no ACS or reference lines. The 36 imaging trains contain 9,216 distinct lines. The rectangular acceleration is 45,056 / 9,216 = 4.89 relative to one complete Cartesian volume. Counting three dummy trains gives 39 × 3.2 s = **124.8 s**. This excludes separate calibration, scanner preparation and reconstruction. Adding the earlier 6.55 s GRE estimate gives about 131.35 s before scanner overhead. No such acquisition was used to estimate coils here.

The virtual scanner supplies the event timeline, RF history and coherence shifts. The scoped startup-echo control in the parent experiment assigns two shifts between adjacent refocusing pulses without ADC after checking equivalent moments against sampled intervals. This assumption remains under test. An independent isochromat calculation carries state across the 39 trains. The reference uses the shot-specific full signals, aligns to ADC index 210, and models intra-readout T₂ decay. The simulated readout offsets alternate between 1.18654 and 1.19447 cycles/m. Reconstruction uses the mean. Both arms share the nominal Wave trajectory averaged after removal of phase encoding, line labels and receiver convention. This is a hybrid simulation. It does not exercise a complete scanner raw-data and calibration pipeline.

The phantom uses CSF, gray and white matter with T₁/T₂ in seconds of 4.3/2, 1.2953/0.076 and 0.8870/0.071. Their density weights are 1, 0.86 and 0.77. B₁ is uniform, off-resonance is zero and there is no noise or motion. A simulated low-resolution GRE-like support from a 32 × 24 central phase-encode region, thresholding, filling and two dilations retains 23.36% of voxels and all reference signal. This favorable prior comes from the same anatomy.

The 16 known receive fields are weighted Fourier modes along the two phase axes, constant along readout. This idealization allows a shift of the sampling mask per mode and exact summation of the normal operators in Fourier space. It avoids materializing a coil-by-rank grid. One dense complex64 420 × 256 × 176 grid takes 144.4 MiB. Holding 16 × 3 such grids takes 6.77 GiB before solver buffers, FFT work areas and calibration. General coil profiles require a separate benchmark with coil batching. These are storage calculations. The CPU timing fields exclude parts of the pipeline and cannot predict T4 latency or peak VRAM.

## Reconstruction results

The 24-pair training bank has parenchymal and long-T₂ families. BlochSim FSEModel uses 160 states and 10 repetitions for the training bank. The SVD uses column-normalized signals, with shared first axes across ranks. Prior wider dictionaries have different coefficient definitions. The simulated k-space uses the full signal without projection. For scoring, project the shot-mean signal onto each basis to obtain the target coefficients. Images show magnitudes with matched windows within each comparison. All errors are relative L₂ over the entire 3D volume, without fitted gain. Series error uses complex signals across all 256 times, evaluated by orthogonal decomposition. Data error uses the explicit forward residual. Values are percentages.

| Solve | c₁ | c₂ | c₃ | c₄ | Complex series | Complex data |
|---|---:|---:|---:|---:|---:|---:|
| Rank 2 CG | 5.64 | 7.76 | — | — | 6.98 | 1.535 |
| Rank 2 CG + LLR | 5.53 | 7.53 | — | — | 6.84 | 1.537 |
| Rank 3 CG | 5.87 | 8.15 | 65.60 | — | 7.18 | 0.537 |
| Rank 3 CG + unpenalized continuation | 5.83 | 8.06 | 62.46 | — | 7.11 | 0.509 |
| Rank 3 CG + LLR | 5.76 | 7.91 | 40.94 | — | 6.93 | 0.531 |
| Rank 4 CG | 6.09 | 8.71 | 80.63 | 554.81 | 7.73 | 0.511 |

All CG runs use 24 steps with ridge 3 × 10⁻⁶. The continuation uses 16 FISTA steps with either zero penalty or local low-rank (LLR) nuclear norm weight 8 × 10⁻⁵ on fixed disjoint 8³ blocks followed by support masking. These are fixed-budget comparisons. Convergence and optimal regularization remain untested. The c₃ and c₄ norms are only 1.77% and 0.277% of the full series norm. The smaller rank-four data residual coexists with poorer coefficient recovery.

| Acquired echo | Physical time after excitation | Rank 2 + LLR | Rank 3 + LLR |
|---|---:|---:|---:|
| 1 | 30.242 ms | 4.56% | 3.28% |
| 24 | 129.602 ms | 3.43% | 3.46% |
| 64 | 302.402 ms | 4.72% | 4.73% |
| 128 | 578.882 ms | 7.08% | 7.18% |
| 256 | 1,131.842 ms | 8.73% | 8.92% |

These times identify sampled echoes. Variable refocusing changes the effective contrast. At the final echo the rank-three gray matter mean magnitude is 0.00550 against 0.00095 in the reference, so late tissue intensities are biased even where CSF looks plausible. The bottom row of the contrast figure is the rank-three magnitude difference multiplied by five. Each column has a separate display window.

The projection-only complex error on the shot-mean phantom is 1.89% at rank two and 0.65% at rank three. Across eight held-out in-family relaxation pairs and five B₁ scalings from 0.85 to 1.15, the worst errors for the reconstruction dictionary are 12.23%, 2.10% and 1.32% at ranks two, three and four. A separate B₁-augmented bank gives 12.41%, 1.77% and 0.74%. On the four outside-family pairs and broader B₁ sweep the augmented rank-three worst error reaches 8.62%. These are signal-only tests with a spoiled reference. The augmented dictionary was not used for reconstruction.

## CSF discrepancy

1. **Inter-train history.** On the earlier 4 mm fixture, preserving both transverse and spatially varying longitudinal states and aligning timing reduced the held-out coil residual from 1.785% to 0.382%. Resetting both states reproduced the original spoiled model. The fitted CSF signature discrepancy fell from 6.648% to 0.305%. See the adjacent csfcheck/CSF_HISTORY.md for isolated resets and an eight-cycle tissue control.
2. **Clinical-length carry.** On the actual two-cycle 1 mm schedule, resetting both terms while retaining mean longitudinal recovery changes the complex CSF signature by 2.886%, gray matter by 0.077% and white matter by 0.041%. A transverse-only reset changes CSF by 1.365%. Increasing the isochromat count from 4,097 to 8,193 changes the maximum absolute signal by less than 10⁻⁹.
3. **Numerical truncation.** With the same scanner stream and carry model, the EPG CSF error versus isochromats is 1.136%, 1.037%, 0.707%, 0.00684% and 0.000150% at 64, 160, 320, 540 and 1,080 states. Both periodic settings give the same 19,473 events and errors. The 64-state result reproduces the pinned default here. This test is specific to the whole stream. The separate dictionary model compared with a spoiled fixed point changes CSF error from 1.62% at 160 states to 2.72% at 540 with 10 repetitions, so increasing a global state limit would leave a model mismatch.
4. **Physical uncertainty.** The two-cycle boundary readout-axis moments span 1.324–3.060 cycles per 1 mm voxel, with variable transverse-axis moments. All 38 boundaries are represented by one shift. The isochromat control shares those shifts. Physical survival of coherence needs a signed waveform replay with intravoxel position, diffusion and field variation, then a long-T₂ phantom. These discrepancies cannot be added or attributed directly to the c₂ error.

## Checks and next decisions

Analytic point-source DFT error was 1.37 × 10⁻⁷ on five lines. Complex adjoint and normal-operator errors were 7.99 × 10⁻⁶ and 2.14 × 10⁻⁷. A separate full-grid single-channel test including readout dependence agreed with BARTorch WaveSense to 1.62 × 10⁻⁷. These checks use the supplied trajectories. At the central impulse, the actual two-cycle encoding lowers peak cross-coefficient leakage from 2.61% to 0.696% relative to disabling Wave on the same sampling pattern. The largest same-mode sidelobe remains 35.4% versus 39.2%. This diagnostic alone cannot establish whole-volume improvement.

Next, hold this schedule fixed and replace the idealized modes with spatially varying receive fields. Compare known maps against NLINV from synthetic GRE, then compare known trajectories, paired GRE and ShflPSF under seeded noise and gradient errors. Track held-out complex residuals, tissue bias and per-coefficient errors at both ranks. Keep the 12 GB working ceiling and measure T4 peak process memory, free memory, calibration and cold/warm reconstruction latency locally. No core changes or promotion to production follow from this run.

Method references include [Iyer et al., Wave-encoding and Shuffling](https://arxiv.org/abs/2103.15881) and [Tamir et al., T₂ Shuffling](https://doi.org/10.1002/mrm.26102). The sampling, coils and numerical results here belong to this experiment.

## Reproduction and files

Use the fseclinical directory in the archive or under experiments/wave_psf. The archive contains four PNG figures, selected complex planes, basis, timing, results and scripts. The separate BrainWeb-FSE-volume.npz file is the full rank-three CG + LLR reconstruction. Its c array has dimensions 3 × 2,693,397. Scatter into zero-filled C-order flattened z,y,x at zero-based indices. U has shape 256 × 3. Multiply one row by c for a complex echo. The example uses one-based echo and slice numbers.

~~~bash
python verify_clinical.py
python show_fse.py
python show_physics.py
# With the separate volume in the current directory
python verify_clinical.py BrainWeb-FSE-volume.npz
python view_echo.py BrainWeb-FSE-volume.npz --echo 24 --slice 109
~~~

These checks require NumPy and rendering uses Matplotlib. For a full simulation use a disposable Linux working copy, the pinned environment in the parent README and BrainWeb access. From the parent directory run bash replay.sh, then bash fseclinical/replay_clinical.sh. Leave Python assertions enabled. Results are overwritten. Individual stages ran on CPU. The assembled shell replay has been syntax checked, with saved-result checks run separately. A clean installation and uninterrupted replay remain untested.

The run used Pulserver 0.4.81, pypulseqpp 0.0.109, BlochSim 0.0.34, BARTorch 0.0.62, virtual scanner b41cb414 and Shuffling c42b7c54. The parent experiment is 0375e327. Revision checks during the audit recorded Pulserver 58a2e82d, pypulseqpp 40eae4f2, BlochSim 278b7fa7, BARTorch 6e212c0a, virtual scanner cc862164 and Shuffling c42b7c54. Recheck the state-count finding on the migrated versions before changing defaults.
