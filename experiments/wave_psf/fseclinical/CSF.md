# Does an FSE signal discrepancy in CSF propagate into brain tissue?

21 December 2026 · Follow-up to the 1 mm Wave FSE experiment at Shuffling commit 33ca8d4a.

## Question and design

What changes in reconstructed tissue when the only change in the acquired complex signals is the inter-train CSF history? The first arm retains transverse and longitudinal configuration states across trains. The second drops transverse and spatially varying longitudinal terms at each excitation for CSF alone. It retains mean longitudinal recovery. The CSF signals differ by 2.886% in relative complex L₂ after ADC alignment. The other tissue signals are identical. These scenarios bracket a modeling question. They do not determine actual spoiling or bound all possible CSF mismatches.

Both arms use the clinical experiment's recorded timeline and precomputed independent isochromat signatures, including the scoped startup-echo assumption. Each arm generates fresh 16-channel data from the complete three-compartment BrainWeb grid at 256 × 256 × 176, 1 mm isotropic. The same 36 × 256 imaging lines, two-cycle Wave trajectory, three-mode basis, known synthetic Fourier receive modes and GRE-like support are used throughout. The acquisition has no noise, off-resonance, transmit variation, motion or coil estimation. This paired test therefore captures nonlocal propagation from both encoding and reconstruction, including data-dependent iteration effects. No conclusions about physical CSF motion, the 64-state EPG approximation, ordinary FSE, CUBE or acquired human data follow from it.

## Reconstruction

- **Warm** uses 24 CG steps with ridge 3 × 10⁻⁶ as initialization for 16 LLR-FISTA iterations. The CG checkpoint is also scored separately.
- **Cold** uses 40 LLR-FISTA iterations from zero. Both final results use 40 normal-operator evaluations. They have different numbers of singular-value shrinkage operations. This is a fixed-work comparison by operator count, without a convergence claim.
- FISTA uses the same fixed disjoint 8³ blocks, threshold multiplier 8 × 10⁻⁵ and spectral step estimate. The support restriction applies to the adjoint and gradient before block shrinkage. Columns outside support are zero as the prox is evaluated. Singular value thresholding preserves zero columns. The implementation uses the small coefficient Gram matrix and is tested against direct complex SVD.
- All three saved BrainWeb planes and the 24-CG retained-history estimates matched the prior experiment exactly on this CPU. Correcting the support ordering changed the retained-history final estimate by 0.00359% in complex relative norm over those planes.

## Measurements

Pure tissue requires GM or WM fraction above 95% and exactly zero CSF fraction. Distance is a 3D Euclidean voxel-center distance to the nearest voxel with at least 5% CSF. Near means up to 2 mm, mid means above 2 and below 5 mm, far means at least 5 mm. Deep is a subset at least 10 mm away. Far includes 6,084 GM and 161,474 WM voxels. The combined result is therefore strongly weighted toward WM. The CSVs provide separate tissue estimates.

The main metric is 100 × ‖|recon_reset| − |recon_carry|‖₂ / ‖reference‖₂, with the same pure-tissue reference in both arms. The reference is the independent shot-mean signal or its temporal projection for coefficients. The complex metric takes the difference before magnitude. Each method also has a total magnitude error for each arm against the reference. These are paired sensitivities, so subtracting them from overall error is inappropriate. Whole-train values pool squared errors and reference energies across all 256 echoes before taking a square root. For late echoes, also normalize to the first echo to avoid a vanishing denominator. For coefficients, change_first_echo_pct instead normalizes to c₁.

The local test evaluates 74,973 overlapping 5 × 5 × 5 mm boxes centered on far voxels and containing at least 100 far voxels. Only far voxels contribute to the two norms in each box. The maximum excludes sparse and boundary boxes. These checks cover echoes 1, 24, 64, 128 and 256. Coordinates in local CSVs are zero-based z, y, x.

## Reproduction

The result bundle includes the input timeline-derived arrays, summary CSVs, complex sections, and scripts. The source branch stores the scripts. For source-only replay first run the parent clinical experiment to generate inputs under results/. For the bundle start in the directory containing paired_csf.py.

~~~bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python verify_csf.py
python show_csf.py
python curves_csf.py
# For complete fresh data generation and CPU solves
bash replay_csf.sh
~~~

Use Python 3.12 with NumPy 2.3.5, SciPy 1.17.0 and Matplotlib 3.10.8. Full replay needs curl and access to the [BrainWeb normal phantom](https://brainweb.bic.mni.mcgill.ca/brainweb/). Four compressed tissue volumes are cached locally. Use a disposable directory. Outputs are overwritten. Individual stages ran on CPU. The assembled replay script was syntax checked. The CPU timings were collected with concurrent analysis and are unsuitable for GPU estimates.

- paired_*.csv contains coefficient, selected-echo, tissue and distance breakdowns. p99_abs and p999_abs are absolute signal values.
- echoes_*.csv contains each echo in the far region. local_*.csv reports changes in percent of the corresponding reference for individual voxels and boxes.
- sections_*.npz contains complex volumes sampled at zero-based axial indices 72, 88 and 108. Rerunning the full experiment regenerates dense 3D arrays.

## Whole-volume reconstruction accuracy

For the retained-history acquisition only, global_csf.json contains magnitude NRMSE percentages across the entire 3D grid. Moving from CG initialization plus 16 shrinkage steps to 40 LLR-FISTA steps from zero reduced c₁, c₂ and c₃ errors from 5.76%, 7.91% and 40.94% to 5.59%, 7.69% and 27.04%. All five measured echoes improved. This supports using the zero-start run as a reference at this budget. The weak mode remains poorly recovered. The two schedules differ in both initialization and number of shrinkage steps. These errors are distinct from the distant-tissue changes caused by switching the CSF history.

## Observed changes

All changes in this section are magnitude differences in the far region, as a percentage of the corresponding reference norm. The last two columns give the total error against the tissue signal. All-echo columns pool the complete series.

| Initialization | 30 ms | 130 ms | 302 ms | 579 ms | All echoes | Carry error | Reset error |
|---|---:|---:|---:|---:|---:|---:|---:|
| warm | 0.417% | 0.276% | 0.217% | 0.477% | 0.334% | 2.027% | 1.926% |
| cold | 0.403% | 0.272% | 0.216% | 0.455% | 0.326% | 1.653% | 1.561% |

The perturbation spreads into pure tissue. In the warm run, the maximum box changes were 0.96%, 0.62% and 0.57% for the first three listed echoes. The weak c₃ changes by 14.63% of its own norm and 0.225% of the c₁ norm. At the final echo the warm change is 45.24% of the nearly vanished tissue signal, equivalent to 0.106% of first-echo signal. The experiment does not establish a clinical acceptance threshold. Keep the paired control in future realistic-coil and calibration tests.
