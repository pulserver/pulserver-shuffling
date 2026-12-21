# Wave MPRAGE at 1 mm and an 81-second imaging budget

**21 December 2026 · Pulserver Shuffling · BrainWeb validation**

The generated 256³ protocol fits the nominal imaging budget with 80.000 s for imaging including three dummy inversions, plus 1.976 s for the dedicated GRE calibration. The corresponding reference is Iyer et al., 81 s for imaging with a separate 2 s GRE scan. The result establishes sequence duration and simulated recovery on one anatomy. Image-quality equivalence on measured data remains open.

### Decision

Retain rank two as the working reconstruction and test reduced long-T₁ dictionary weighting as a candidate. Keep the unweighted model as the control. The change to the training weights is exploratory. It is not a recommendation to change the default in a core package.

- At 285.2 ms the tissue-weighted model recovered essentially all the mean gray–white difference, yet whole-volume NRMSE was 8.03%. Its distant tissue error was 5.67%, compared with 1.18% for noiseless projection alone. Averaged tissue contrast conceals local error.
- At 1,100 ms the same model recovered 90.07% of the gray–white difference. Projection alone gave 90.41%. Some loss at this TI is already present in the two-vector model.
- Rank three gave very accurate temporal projection, including 0.47% whole-volume projection error at 285.2 ms. Reconstructed error there was 9.50%. The third coefficient had 64.54% relative error. A longer run on the A40 should separate finite-iteration effects from persistent errors before we select a higher rank.
- The full acquisition and the smaller fixture have different sampling and calibration. The basis ranking at 256 × 256 × 176 does not predict every result at 256³.

The ZIP includes seven BrainWeb figures, a replay script and the numerical results. Start with the side-by-side comparison and the paired CSF figure. Compare coefficients within a basis and physical contrasts across bases.

### What the earliest frames show

The shortest displayed TI in the paper is 41.6 ms. At that TI, TI-weighted rank two had lower whole-volume error than tissue-weighted rank two (2.60% versus 3.47%). Its contrast recovery fell to 68.54% at 428 ms and 73.70% at 1,100 ms. Tissue weighting brought these to 92.98% and 90.07%. At 428 ms, the whole-frame error fell from 15.27% to 7.36%. This trade-off favors tissue weighting for a multi-contrast series, with the early frame and CSF leakage retained as explicit checks. A blanket claim of better performance at every TI would be inaccurate.

The unweighted rank-two control had 2.64% whole-volume error at 41.6 ms and 15.20% at 428 ms. Weighting individual TIs changed neither result by a full percentage point. Downweighting long T₁ reduced pooled distant-tissue error from 2.28% to 1.61% while increasing pooled fluid error from 6.98% to 14.58%. Even at 41.6 ms, distant tissue improved from 1.72% to 1.50%. The choice depends on the application and on how much of the fluid error spreads.

### Nonlocal error

Changing only CSF altered the reconstructed magnitude by 0.62% across all TIs in 668,122 zero-CSF tissue voxels more than 3 mm from fluid. At 285.2 ms this rose to 2.79%, with a 99th percentile voxel change of 7.43% relative to the regional reference RMS. The paired change remained 2.95% more than 10 mm from fluid. Replacing CSF with a representable signal lowered distant-tissue error from 5.67% to 4.71% at that TI. The visible residual therefore has additional causes. At 41.6 and 1,100 ms, paired changes were 0.60% and 0.50%. The control establishes nonlocal effects without establishing whether they are acceptable in vivo.

Before changing the rank or solver, check convergence. From eight to twelve updates, pooled error fell from 6.50% to 3.54% for rank three and from 4.26% to 3.44% for tissue-weighted rank two. Their 12-update gap is much smaller than the changes with solver budget. Then compare a moderate long-T₁ weight and the current 0.2 weight on independent, noisy data with the same paired CSF test. Reserve the generalization claim for that experiment.

## Methods and comparability

All errors are percentages except ratios explicitly labeled otherwise. Each reconstruction uses 12 ADMM updates with four CG iterations per image subproblem, one 8 × 8 × 8 shifted BART locally low-rank proximal step per update via BARTorch, effective weight 0.00002, and the original mean-diagonal penalty rule. The CPU forward model uses FFTW. NLINV and the LLR proximal map use BARTorch. The simulator uses isochromats followed by a separate SciPy FFT encoder. These experiments isolate the sequence, signal and reconstruction components. The extracted virtual scanner, hardware gradient response, scanner interpreter, noise, off-resonance, motion, inversion inefficiency, relaxation during the RF pulse, transmit variation and prospective scanner operation remain untested here.

| Folder | Matrix | Basis | Preparation and readout |
|---|---|---|---|
| base | 256 × 256 × 176 | Normalized two-vector SVD | Previous 26-train scan |
| weighted | Same | TI-weighted rank two | Same measurements as base |
| three | Same | Normalized rank three | Same measurements as base |
| fullbase | 256³ | Normalized rank two | 29-train full scan |
| fullti | 256³ | TI-weighted rank two | Same measurements as fullbase |
| full | 256³ | Rank two with reduced long-T₁ weight | Same measurements as fullbase |
| fullthree | 256³ | Normalized rank three | Same measurements as fullbase |

Within each geometry the fits share the stored multicoil data, receive maps, phantom, sample ordering and train history. The 176-partition series uses the previous dedicated GRE calibration and starts at equilibrium before three dummy trains. In the 256-partition series we propagate the final GRE longitudinal state through to the first inversion, with the modeled 5.001 ms start-to-inversion delay. All 32 simulated receive channels are compressed to 16. The experiment uses one noiseless BrainWeb anatomy, three signal pools with partial volume, and favorable spatial support estimated from a filtered proton density image. These support masks cover the simulated brain. The axial planes are anatomically aligned at indices 72 and 112, respectively, using zero-based indexing. The 256³ fixture includes the complete 181-slice BrainWeb phantom, embedded at 1 mm isotropic spacing. The smaller fixture crops the outer five slices. Cross-geometry differences also include calibration, timing, sampling and gradient changes. Only within-geometry comparisons isolate the basis.

### What the scores mean

The reference is the magnitude of the complex signal averaged across the acquired trains, computed before undersampling. Coefficient references are the projections onto each basis, so a change of basis changes the coefficient reference itself. The principal comparisons are the reconstructed time courses and regional contrast. Whole-volume NRMSE uses the frame's own L₂ norm. Pooled NRMSE is the square root of the total squared error divided by total reference energy over 256 TIs. Peak normalization uses the largest frame norm. An isolated large percentage near a null can correspond to a small absolute error. All TIs refer to the inversion center to excitation center. The sampled echo center follows by 3.322 ms in the full scan. The first excitation is at 24.8 ms. The displayed TIs include the four in Iyer’s Figure 8 (41.6, 495.2, 562.4 and 1,100 ms) and two additional stress tests (285.2 and 428.0 ms).

Contrast recovery is the signed difference of gray and white mean magnitudes divided by its reference, using tissue fractions above 95%. A ratio of 100% can coexist with local artifacts. Fluid scores use CSF fraction above 80%. Distant tissue requires combined gray and white signal-pool weights above 0.5 and Euclidean distance greater than 3 mm to the nearest voxel with at least 20% CSF. Those regional masks only enter evaluation.

### Temporal and spatial controls

All dictionaries use BlochSim on 30 independent T₁/T₂ training pairs, normalized by each complex time course's norm, with 256 EPG states and the mean longitudinal component carried between inversions. The independent physical simulation uses three different tissue pairs. The TI-weighted model multiplies training rows by the inverse relative row norm, capped at five, computes the leading left singular vectors, removes the row weighting and orthonormalizes. The resulting inverse problem still uses the original data fidelity. The tissue-weighted model instead multiplies the twelve normalized long-T₁ columns by 0.2 before SVD, equivalent to a factor of 0.04 in their covariance contribution. We chose this value after an exploratory sweep on this phantom. Its accuracy needs replication on other tissue distributions and noise realizations. No reference tissue masks were supplied to the optimizer.

The full-cube isochromat comparison between 513 and 1,025 phase samples differed by less than 2 × 10⁻¹⁵ in absolute signal. The independent signed-order calculation in double precision agreed with the 1,025-point calculation to within 1.81 × 10⁻¹⁴ relative. The BlochSim CSF result missed the original 10⁻⁵ relative criterion at 1.091 × 10⁻⁵. Peak absolute signal error was 2.92 × 10⁻⁷. The corresponding signed-order calculation in single precision differed from the double-precision reference by 1.120 × 10⁻⁵ for CSF. This is consistent with floating-point accumulation. The flag is preserved. No change to BlochSim is inferred. Ideal and serialized RF phase trains are compared separately in precision.json.

To isolate the influence of CSF, we replace only its shot-specific signal, including its readout decay, by the rank-two projection of the mean CSF signal, holding all other pools and maps fixed in the tissue-weighted full case. The perturbation is 3.02% of the measured data norm and 1.29% of the backprojected data norm. Among 670,484 distant tissue voxels the local norm ratio is 1.08%. This is evidence of nonlocal propagation at the adjoint step. It does not isolate a causal fraction of the final ADMM error. The final distant tissue metric combines every source of error. We therefore repeated the entire tissue-weighted ADMM solve with this one input change. We also verified on a small fixed input that the shifted native prior gave 12 distinct outputs in 12 calls, with the same sequence of outputs in a second process. That check does not capture the actual block offsets during the large solves.

The full GRE forward operator uses the 1,040 actual RF times, 16 dummy pulses, a 1° flip, ideal transverse spoiling, T₂ decay to each sample and measured half-sample readout offset, with a rectangular 48 × 32 × 32 matrix. Direct Fourier evaluation at four samples agreed within 1.4 × 10⁻⁸ of peak magnitude. GRE-derived SVD compression retained 99.203% of calibration energy. Using the earlier study's signal weighting, the phase-invariant receive-direction mismatch was 1.053%. NLINV used the central 32 readout frequencies, Sobolev parameter five and phase pole six. This reference omits scanner switching delays and actual GRE spoiling errors.

For Wave MPRAGE, direct Fourier summation over the full object at 15 selected readout locations across all 16 virtual coils agreed with the simulated data to 8.02 × 10⁻⁸ relative. This checks ordering, density, phase and scale against a direct sum using the extracted trajectory. Independent piecewise-linear integration of the serialized Wave gradients matched the trajectory deviations within 4.5 × 10⁻⁶ cycles/m. The compact CPU operator was checked on two coils against a separate FFT forward model, explicit forward followed by adjoint, and an inner-product test. We repeated those checks on the earlier 3D FSE fixture for ranks two and three.

### What differs from Iyer

[The revised manuscript, Table 1 and Figures 5 and 8](https://arxiv.org/pdf/2103.15881v2) reports 81 s for five-cycle 27 mT/m Wave MPRAGE at 1 mm isotropic on a 256³ matrix and describes a separate 2 s GRE calibration. The authors used a variable-density Poisson-disc sampling mask. We verified uniqueness of the played views but did not replicate their specific mask. The authors report 16 virtual channels from 32, ESPIRiT, ShflPSF, a synthetic phase and partition grid around 0.71 mm, and 500 LLR-FISTA iterations. Their regularization weight of 0.002 applies to data normalized to unit norm and their implementation. Direct comparison with the effective ADMM weight here would require matching both signal normalization and prior scaling. The [public demonstration](https://github.com/sidward/wave-shuffling/blob/ef39aaef3b760a26f62f1e7c3716203e6b4d79ec/script.m) is a different implementation with 8,192 lines, two vectors and wavelet regularization. The manuscript selects four vectors to satisfy its dictionary error criterion. Neither source defines a quantitative BrainWeb equivalence threshold. The [authors' dataset](https://zenodo.org/records/4601488) returned HTTP 403 to this environment. No in-vivo comparison was completed.

The generated full-coverage sequence uses 7,424 distinct views plus three full startup trains. The rectangular acceleration is 65,536 / 7,424 = 8.83. Imaging lasts 80.000 s, including startup, and the calibration lasts 1.976 s. These are serialized sequence durations. Clinical wall time also includes prescan, switching, safety interventions, data transfer and reconstruction. The nominal imaging TR is 2.5 s, echo spacing 8.4 ms, excitation flip 9°, center TI 1,099.999 ms and TE 3.322 ms. The ADC uses 1,260 samples at 4 µs, equivalent to 198.41 Hz per pixel. The 200 T/m/s design limit permits Wave peaks of 27.00 and 28.16 mT/m, with respective sampled slew peaks of 198.06 and 168.19 T/m/s. Scanner-specific safety, acoustic, PNS, gradient fidelity and SAR acceptance remain open. No waveform here is prescribed for scanner use.

The native 1 mm point-sample grid is a favorable modeling assumption. With Wave offsets, 10.60% of sample coordinates exceed ±500 cycles/m in at least one phase direction. These account for only 0.0424% of simulated data energy. Replacing point samples by exact Fourier integration over piecewise-constant 1 mm cubes changes the noiseless data norm by 2.46% relative to the point-sample data, measured as the norm of the difference. This quantifies sensitivity to one alternative model. It does not establish a scanner bias. Test a finer forward grid, the synthetic reconstruction grid used by Iyer and the measured Wave PSF before claiming equivalence.

### How much error comes from the temporal basis?

Iyer et al. chose the smallest rank with less than 2.5% relative projection error for every signal in their dictionary. We applied the same diagnostic to our narrower, fixed-flip-angle dictionary. The first two columns are group maxima for its 18 short and intermediate T₁ entries and 12 long T₁ entries. The final three columns use the independently simulated mean train for each distinct BrainWeb signal pool. All entries use complex signal NRMSE over the entire train in percent. Rank four is a projection-only control.

| Model | Max 0.65–1.6 s | Max 3.5–5 s | CSF | GM | WM |
|---|---:|---:|---:|---:|---:|
| fullbase | 6.823 | 3.245 | 1.431 | 3.671 | 1.510 |
| fullti | 6.933 | 3.542 | 1.743 | 3.848 | 1.200 |
| full | 2.676 | 15.950 | 14.360 | 1.227 | 0.487 |
| fullthree | 0.710 | 0.704 | 0.052 | 0.124 | 0.119 |
| rank4 | 0.265 | 0.521 | 0.038 | 0.108 | 0.115 |

The 2.5% criterion fails for all three two-vector fits and passes for rank three here. Weighting long-T₁ entries by 0.2 shifts the error toward CSF. The reduction in tissue projection error is useful only if the spatial leakage stays acceptable. The Iyer dictionary covers a much wider range of flip angles and short T₁ values, so the ranks required by the two dictionaries need not coincide.

## Reconstruction results

| Experiment | c₁ | c₂ | c₃ | All TIs | Distant tissue | Fluid | Data residual |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| base | 2.08 | 7.89 | — | 3.32 | 2.07 | 6.65 | 2.76 |
| weighted | 2.09 | 7.99 | — | 3.35 | 1.97 | 6.73 | 2.77 |
| three | 2.70 | 8.34 | 53.29 | 3.25 | 2.48 | 7.86 | 1.56 |
| fullbase | 2.25 | 9.81 | — | 3.50 | 2.28 | 6.98 | 3.24 |
| fullti | 2.23 | 9.96 | — | 3.52 | 2.18 | 6.99 | 3.26 |
| full | 2.30 | 16.11 | — | 3.44 | 1.61 | 14.58 | 3.26 |
| fullthree | 2.71 | 11.67 | 64.54 | 3.54 | 2.77 | 8.59 | 2.05 |

### Frame NRMSE (%)

| Experiment | 41.6 ms | 285.2 ms | 428.0 ms | 495.2 ms | 562.4 ms | 1100.0 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| base | 2.48 | 7.14 | 14.42 | 8.26 | 5.60 | 3.34 |
| weighted | 2.51 | 6.93 | 14.53 | 8.32 | 5.58 | 3.42 |
| three | 3.66 | 6.97 | 8.02 | 5.29 | 3.92 | 4.18 |
| fullbase | 2.64 | 8.77 | 15.20 | 8.63 | 5.97 | 3.17 |
| fullti | 2.60 | 8.58 | 15.27 | 8.67 | 5.91 | 3.18 |
| full | 3.47 | 8.03 | 7.36 | 6.42 | 3.80 | 3.67 |
| fullthree | 4.00 | 9.50 | 9.92 | 7.36 | 4.93 | 4.35 |

### Gray–white difference recovered (%)

| Experiment | 41.6 ms | 285.2 ms | 428.0 ms | 495.2 ms | 562.4 ms | 1100.0 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| base | 82.59 | 80.41 | 67.70 | 76.07 | 81.44 | 71.78 |
| weighted | 82.33 | 82.25 | 69.38 | 77.31 | 82.61 | 72.74 |
| three | 97.96 | 96.32 | 96.88 | 97.69 | 96.65 | 96.08 |
| fullbase | 86.94 | 77.73 | 66.82 | 76.03 | 81.06 | 72.91 |
| fullti | 86.15 | 79.81 | 68.54 | 77.29 | 82.24 | 73.70 |
| full | 88.47 | 99.98 | 92.98 | 95.49 | 96.28 | 90.07 |
| fullthree | 96.26 | 95.71 | 94.66 | 96.31 | 95.77 | 94.40 |

### Frame NRMSE in tissue more than 3 mm from fluid (%)

| Experiment | 41.6 ms | 285.2 ms | 428.0 ms | 495.2 ms | 562.4 ms | 1100.0 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| base | 1.31 | 6.31 | 8.28 | 4.96 | 3.48 | 2.18 |
| weighted | 1.27 | 6.10 | 7.87 | 4.79 | 3.33 | 2.03 |
| three | 2.92 | 6.79 | 5.76 | 3.48 | 2.88 | 3.58 |
| fullbase | 1.72 | 8.10 | 8.88 | 5.42 | 3.88 | 2.41 |
| fullti | 1.64 | 7.99 | 8.48 | 5.24 | 3.72 | 2.21 |
| full | 1.50 | 5.67 | 4.53 | 3.09 | 2.50 | 1.60 |
| fullthree | 3.35 | 10.02 | 6.45 | 5.14 | 3.28 | 3.78 |

### Projection NRMSE before sampling or inversion (%)

| Experiment | 41.6 ms | 285.2 ms | 428.0 ms | 495.2 ms | 562.4 ms | 1100.0 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| base | 0.97 | 2.98 | 12.69 | 6.27 | 3.91 | 2.73 |
| weighted | 1.04 | 2.83 | 12.80 | 6.27 | 3.86 | 2.79 |
| three | 0.20 | 0.47 | 0.63 | 0.12 | 0.06 | 0.03 |
| fullbase | 0.97 | 2.98 | 12.69 | 6.28 | 3.92 | 2.73 |
| fullti | 1.05 | 2.83 | 12.80 | 6.27 | 3.86 | 2.79 |
| full | 1.98 | 2.98 | 4.05 | 3.81 | 0.75 | 2.84 |
| fullthree | 0.20 | 0.47 | 0.63 | 0.12 | 0.06 | 0.03 |

### Gray–white difference after projection (%)

| Experiment | 41.6 ms | 285.2 ms | 428.0 ms | 495.2 ms | 562.4 ms | 1100.0 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| base | 79.07 | 84.26 | 68.78 | 77.85 | 82.87 | 71.20 |
| weighted | 78.73 | 86.09 | 70.46 | 79.06 | 84.01 | 72.14 |
| three | 100.15 | 99.60 | 101.70 | 100.45 | 99.73 | 100.00 |
| fullbase | 78.95 | 84.25 | 68.77 | 77.84 | 82.85 | 71.20 |
| fullti | 78.61 | 86.08 | 70.45 | 79.04 | 83.98 | 72.14 |
| full | 84.70 | 105.26 | 96.18 | 97.93 | 98.66 | 90.41 |
| fullthree | 100.15 | 99.60 | 101.70 | 100.45 | 99.73 | 100.00 |

### First excitation and grid checks

| Experiment | 24.8 ms NRMSE (%) | 24.8 ms contrast recovered (%) | 285.2 ms boundary ratio | 1,100 ms boundary ratio | 12 updates in seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| base | 2.50 | 81.16 | 0.991 | 0.994 | 724.35 |
| weighted | 2.54 | 81.15 | 0.991 | 0.994 | 691.80 |
| three | 3.63 | 98.01 | 0.988 | 0.993 | 1267.60 |
| fullbase | 2.58 | 84.82 | 0.990 | 0.993 | 323.91 |
| fullti | 2.56 | 84.36 | 0.989 | 0.993 | 331.69 |
| full | 3.43 | 89.48 | 0.992 | 0.993 | 318.67 |
| fullthree | 3.94 | 96.32 | 0.984 | 0.991 | 477.07 |

The boundary ratio compares the RMS jump in magnitude error across the original 8-voxel block boundaries with the RMS jump elsewhere. One means no excess jumps on that particular lattice. The diagnostic cannot exclude smoothing or other artifacts. The CPU timings begin after operator creation, include the adjoint, and end at update 12 before final scoring or residual checks.


### Error near the signal minimum

| Experiment | Worst whole-frame NRMSE (%) | TI (ms) | Error at this TI / peak norm (%) | Worst error / peak norm (%) |
| --- | ---: | ---: | ---: | ---: |
| base | 18.64 | 360.80 | 1.57 | 3.43 |
| weighted | 18.34 | 360.80 | 1.54 | 3.53 |
| three | 14.03 | 369.20 | 1.12 | 3.63 |
| fullbase | 21.45 | 360.80 | 1.81 | 3.39 |
| fullti | 21.21 | 360.80 | 1.79 | 3.47 |
| full | 17.39 | 369.20 | 1.39 | 3.43 |
| fullthree | 20.30 | 369.20 | 1.62 | 3.94 |

### Fixed solver budgets

| Experiment | 8 updates, pooled (%) | 12 updates, pooled (%) | 12 updates, c₃ (%) | Outer normal calls | Final CG residual ratio | Residual drift / RHS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| base | 3.82 | 3.32 | — | 59 | 0.29 | — |
| weighted | 3.82 | 3.35 | — | 59 | 0.29 | — |
| three | 6.69 | 3.25 | 53.29 | 59 | 0.32 | — |
| fullbase | 4.63 | 3.50 | — | 48 | 0.31 | 4.36e-07 |
| fullti | 4.61 | 3.52 | — | 48 | 0.31 | 4.37e-07 |
| full | 4.26 | 3.44 | — | 48 | 0.24 | 4.35e-07 |
| fullthree | 6.50 | 3.54 | 64.54 | 48 | 0.35 | 4.30e-07 |

## Does the CSF mismatch affect other tissue?

We solved twice with the same fitted maps, sampling, rank, penalty and iteration count. In the control, only CSF was changed to a signal that the rank-two forward model can represent. All three columns use the physical reference norm in the indicated region. The paired change compares reconstructed magnitudes directly. The two errors compare each reconstruction against the physical reference. Error norms do not add. A small reduction in total error can coexist with a substantial spatial change.

| Region | Voxels | Paired change (%) | Original error (%) | Control error (%) |
|---|---:|---:|---:|---:|
| Distant tissue over 3 mm | 670,484 | 0.619 | 1.614 | 1.368 |
| Over 3 mm with zero CSF | 668,122 | 0.619 | 1.614 | 1.368 |
| Over 10 mm with zero CSF | 20,598 | 0.666 | 1.630 | 1.323 |

### Frame changes in tissue with zero CSF more than 3 mm from fluid

The last columns summarize the absolute voxelwise change divided by the RMS reference magnitude of the entire region at that TI. Using a common denominator avoids inflating values in individually dark voxels.

| TI (ms) | Paired change (%) | Original error (%) | Control error (%) | Median (%) | 95th (%) | 99th (%) | Over 10 mm paired change (%) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 24.8 | 0.57 | 1.44 | 1.18 | 0.38 | 1.13 | 1.50 | 0.56 |
| 41.6 | 0.60 | 1.50 | 1.23 | 0.40 | 1.18 | 1.57 | 0.58 |
| 285.2 | 2.79 | 5.67 | 4.71 | 1.85 | 5.50 | 7.43 | 2.95 |
| 428.0 | 2.16 | 4.52 | 3.80 | 1.43 | 4.24 | 5.71 | 2.38 |
| 495.2 | 1.53 | 3.09 | 2.59 | 1.02 | 3.01 | 4.02 | 1.70 |
| 562.4 | 1.19 | 2.50 | 2.10 | 0.79 | 2.34 | 3.12 | 1.34 |
| 1100.0 | 0.50 | 1.60 | 1.40 | 0.34 | 0.97 | 1.28 | 0.55 |
| 2166.8 | 0.51 | 1.31 | 1.11 | 0.34 | 0.99 | 1.30 | 0.54 |

In the zero-CSF regions, the local true signal is identical in both experiments. A measurable difference there indicates nonlocal propagation from CSF. This control removes CSF shot variation, intrareadout decay and signal outside the temporal basis together. It cannot separate these three effects. In particular it does not isolate a BlochSim precision error, and it cannot establish a clinical acceptability threshold.

## Computation and replay

[Experimental code on the dedicated validation branch](https://github.com/pulserver/pulserver-shuffling/tree/codex/wave-psf-validation/experiments/wave_psf/fseclinical) uses the unchanged sequence plugin at blob 17e28d01f403a9e624b70490dcb3201626673529. The original 176-partition comparison comes from parent b091c22728b6da655139631e3864349b3b22e28c. The four-basis CPU benchmark is recorded at 43067a95301074481c67bbdc6a9103f72f1fdda5. The paired CSF experiment and this report extend only that experiment. This work does not claim release readiness for any core repository.

With fixed penalty, the next ADMM image subproblem has the same system matrix. The final residual of the previous CG solve can be updated by adding ρ times the sum of the change in the proximal variable and the difference between the new proximal and primal variables. We checked equality against explicit residual recomputation on small complex systems. The largest relative change across 12 updates was below 8 × 10⁻⁷ in single precision with NumPy and PyTorch. The four 256³ solves use this optional update. Each saves eleven normal applications over 12 updates (59 down to 48), with one extra call after reconstruction to quantify actual residual drift. It does not imply the same fractional speedup. The CPU harness stores only nonempty readout rows and plans the large FFTs at startup. The dense phase FFT is unchanged. The earlier solver was used for the 176-partition results. Checkpoints include optimization diagnostics and elapsed CPU times. Other jobs shared the CPU, so these times should not be used to predict scanner latency.

The full-grid geometry with 16 virtual coils uses 2.147 GB for dense complex64 sensitivities and 1.197 GB for the samples. Each coefficient vector requires 0.268 GB at rank two or 0.403 GB at rank three. A single-coil complex64 readout workspace with one plane per coefficient would take 1.321 GB or 1.982 GB. These sizes count individual arrays. They exclude additional solver vectors, normal-operator data, PSFs, FFT workspace, the prior, allocator reservations and native-library allocations. The CPU harness uses 27,745 active readout rows out of 65,536. Do not extrapolate its memory to the GPU. Keep the 12 GB process target provisional and reserve enough for other scanner workloads.

### Recreate checks and images

The ZIP includes the code snapshot, score files, crossed planes, sequence arrays, temporal bases and low-resolution calibration factors. It omits the raw brain files, multi-gigabyte coil and signal volumes, and binaries. Run from the extracted archive root. The plotting path uses Python 3.12 with NumPy 2.3.5, SciPy 1.17.0 and Matplotlib 3.10.8.

~~~bash
sha256sum -c SHA256SUMS --quiet
bash replay_cube.sh check
~~~

For re-simulation use a separate working copy because results will be overwritten. The run used PyTorch 2.16.0 CPU, BARTorch 0.0.62, BlochSim 0.0.34, Pulserver 0.4.81 and pypulseqpp 0.0.109. Add curl, access to the BrainWeb phantom server, and a C++17 compiler with OpenMP and single-precision FFTW for the independent CPU solver. Use one process per solve and allow at least 16 GB of host RAM and 15 GB free disk. For sequence regeneration only, include the matching pulserver-shuffling checkout's src directory on PYTHONPATH. The complete pipeline was run in stages. The reproduction wrapper assembles the stages for local use.

~~~bash
python check_reuse.py
python check_shift.py
python -m unittest test_llr_solver
python smoke_driver.py
# Optional regeneration of the archived schedules
bash replay_cube.sh sequence
# Full calibration, independent signals and measurement generation
bash replay_cube.sh full
for d in fullbase fullti full fullthree; do
    bash replay_cube.sh cpu "$d"
done
bash pair_cube.sh
# Optional earlier geometry, using the archived 176-partition calibration
bash replay_cube.sh matched
for d in base weighted three; do
    bash replay_cube.sh cpu "$d"
done
bash replay_cube.sh check
~~~

The CPU checks also contain a four-sample GRE oracle, a 240-sample MPRAGE direct sum, the single versus double precision probe, and the CSF perturbation measurement in the full arm. The wrapper expects the archived fixtures for the 176-partition control. Rerunning NLINV or compression in a different environment can change the complex phase gauge. For cross-backend numerical parity, use the frozen calibration path below first.

### Local A40 and T4 benchmark

Use compatible CUDA wheels for PyTorch and BARTorch. Install nvidia-ml-py for optional process memory sampling. Run one job at a time. Select a single GPU with CUDA_VISIBLE_DEVICES. The full-volume work here used the CPU. The CUDA path remains unexecuted.

~~~bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=0
nvidia-smi
python -m pip freeze > environment.txt
bash replay_cube.sh frozen
for d in fullbase fullti full fullthree; do
    for run in 1 2 3; do
        OUTPUT="rx/gpu-${run}.json" BATCH=1 bash replay_cube.sh gpu "$d"
    done
done
~~~

The GPU path uses BARTorch WaveSense with compact positions and one coil per batch. It calls the native shifted LLR prior. Each invocation reports setup, transfer, first and repeated normal applications, iterative reconstruction, return, operator checks, coefficient errors, selected-frame errors, gray–white contrast ratios and comparison with stored CPU planes. Machine-readable benchmark ratios are fractions, whereas report tables use percentages. Compare repeated runs in clean processes and inspect random shift reproducibility before interpreting phase-sensitive differences. The operator checks require both relative errors at or below 5 × 10⁻⁵. Check the actual per-process high water mark with an external GPU profiler as short-lived native allocations can escape 40 ms NVML polling. PyTorch statistics alone cannot establish T4 suitability. Repeat on the T4 only after a headroom check on the A40. Record prescan, real calibration, initialization, transfer, reconstruction, frame synthesis and export separately. The benchmark excludes several of those scanner stages.

Once the 12-update comparison passes, check convergence on the A40. Use the same calibration and sampling. Compare the three budgets on the two most informative bases. The longer runs report contrast, frame and coefficient metrics against simulation. The archive has CPU planes for 8 and 12 updates only.

~~~bash
for d in full fullthree; do
    for steps in 24 48; do
        OUTPUT="rx/long-${steps}.json" GPU_STEPS="$steps" BATCH=1 bash replay_cube.sh gpu "$d"
    done
done
~~~

Compare the 24-to-48 change to the between-basis difference before selecting the rank. As provisional engineering checks, use an absolute change below 0.2 percentage points in each displayed frame NRMSE and below one percentage point in contrast recovery. Inspect the error maps for focal artifacts before making a decision. A plateau with a substantial remaining error warrants checking the model or penalty. An improvement at 48 warrants a longer reference run. These checks do not define clinical acceptance.

### External reference and scanner checks

The [authors' download script](https://github.com/sidward/wave-shuffling/blob/ef39aaef3b760a26f62f1e7c3716203e6b4d79ec/data/download.sh) lists the paired CFL and HDR files for raw data, sampling table, noise and calibration. Verify download integrity against Zenodo from an allowed network. Reproduce the authors’ baseline first, inspect dimension order, trajectory calibration, coil whitening, basis normalization and image orientation, then use a shared point spread function and input data to compare reconstructions. The provided BrainWeb driver expects synthetic input and cannot directly consume the authors' CFL files. For phantom and volunteer experiments, measure actual scan times and delays, obtain a calibrated Wave trajectory and compare against a matched slower reference with the same noise scaling, contrast windows and regional analysis.
