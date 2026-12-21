# Clinical-size Wave FSE with spatially varying receive fields

21 December 2026 · Simulated BrainWeb · 256 × 256 × 176 at 1 mm · No clinical or GPU deployment claim

## Scope

Using the existing 36-train FSE fixture, change the receive fields and compare known maps against a dedicated GRE estimate. Hold the calibration-derived compression, FSE data, support, basis, initialization and iteration budget fixed within each array. Treat the observed errors as finite-iteration results. The 16- and 32-channel physical geometries differ, so their comparison cannot isolate coil count.

The starting point is pulserver/pulserver-shuffling at f25245fb on codex/wave-psf-validation. The parent clinical experiment used Pulserver 0.4.81, pypulseqpp 0.0.109, BlochSim 0.0.34, BARTorch 0.0.62, virtual scanner b41cb414 and Shuffling c42b7c54. We reused the saved labels, trajectory, accelerated flip-train signatures and validated startup-echo control. These runs exercise the pinned libraries and experimental reconstruction controls. Revalidation against current releases remains open.

The two-cycle Wave prescription uses 36 × 256 distinct lines after three dummy shots and six startup echoes per train. Echo spacing is 4.32 ms and TR is 3.2 s. The rectangular acceleration is 4.89. The original duration of 124.8 s plus the earlier 6.5535 s GRE design estimate gives 131.35 s before scanner overhead. Here GRE is a separate synthetic spoiled steady-state signal at 1° and 8.5 ms TR. We did not replay the full GRE sequence, its TE effects, preparation or its transition to FSE. FSE uses the unprojected shot-specific signal, intra-readout T₂ decay and odd/even kx offsets. The solver uses their mean kx offset. The nominal Wave trajectory is known. No ShflPSF or gradient perturbation was used. The same favorable anatomy-derived support is retained as in the paired CSF experiment.

## Receive model and calibration

The cylinder radius is 128 mm. The 16-channel arrangement has two staggered rings at ±45 mm, with eight circular loops of radius 50 mm per ring. The 32-channel arrangement uses four staggered rings at ±69 and ±23 mm, with eight loops of radius 41 mm per ring. Fields use the quasistatic transverse combination Bx − iBy, divided by the pointwise root sum of squares. A vector line-integral control agreed with the analytical loop field to 3.29 × 10⁻⁷. These are geometric test arrays. They omit loading, coupling, dielectric propagation and measured noise covariance. The initialization assumes white receiver noise. BrainWeb represents only CSF, GM and WM. Deep nuclei share the modeled GM parameters.

Use BARTorch 3D NLINV on a centered 24 × 32 × 32 Cartesian GRE block, in z,y,x order, with Sobolev weight 5 and phase-pole correction at step 6. Fourier interpolate to full resolution and normalize jointly before compression. The weighted error is the RMS length of each unit-norm true sensitivity vector projected orthogonally to the estimated vector, weighted by GRE object intensity squared. This removes arbitrary common phase and voxelwise gain. It is not a measurement of absolute phase fidelity. Independent Fourier evaluation agreed with the zero-fill interpolator to 2.82 × 10⁻⁷.

| Native channels | 32 readout bins | 48 readout bins | 32 bins, noisy GRE | GRE energy in 8 modes | GRE energy in 12 modes |
|---|---:|---:|---:|---:|---:|
| 16 | 0.946% | 0.781% | 1.872% | 97.52% | 99.63% |
| 32 | 1.094% | 1.215% | 2.599% | 94.97% | 98.09% |

The noise check is a single seeded draw of circular white complex noise, RMS 0.0069 per k-space sample for the unitary FFT convention. Only the GRE fit is noisy in that diagnostic. Both full FSE pairs use noiseless data and noiseless GRE fits. The 48-bin test retains additional readout samples from the same synthetic GRE. The number of phase encodes is unchanged.

We project the full native maps onto the leading eigenvectors of the GRE channel covariance without a second RSS normalization. This preserves the physical gain loss from compression. The fifth percentile of retained local receive power above combined tissue density 0.5 is 92.4% for 16 → 8 and 87.0% for 32 → 8. With 12 virtual channels these figures become 98.5% and 94.0%. The 12-mode result concerns sensitivity power alone.

## Solver controls

All four arm comparisons use zero-initialized, rank-three LLR-FISTA, 40 iterations, disjoint 8³ patches and weight 8 × 10⁻⁵. The support constraint is applied to the gradient before singular-value thresholding. We used the conservative step 12.755, based on the maximum squared temporal row norm with an RSS-normalized receive array, contractive compression and one acquired line per phase-encoding point. The CPU harness streams a single virtual coil through native FFTW and accumulates the normal operator on the support. The independent synthesis uses separate SciPy transforms. They share the input trajectory and conventions. The forward, complex dot and composed normal checks are in rx/checks.json. A separate BARTorch CPU operator smoke test is in rx/smoke.json.

With the previous ideal 16 Fourier modes and the same earlier data, reducing the step from 78.74 to 12.755 increases c₁, c₂ and c₃ errors from 5.59%, 7.69%, 27.04% to 7.06%, 11.77%, 177.93% at 40 iterations. Seven power iterations for the NLINV normal operators give Rayleigh quotients of 0.02348 and 0.02253 for 16 and 32 channels. These provide lower bounds on the maximum eigenvalues. The old step therefore exceeds the standard reciprocal-Lipschitz bound in both cases. A safeguarded step or a verified bound is needed. The test cannot separate conditioning, coil compression and remaining optimization error in the full-array runs.

Methods and inputs include [Uecker et al. on NLINV](https://doi.org/10.1002/mrm.21691), [Buehrer et al. on array compression](https://pubmed.ncbi.nlm.nih.gov/17534913/), [Tamir et al. on T₂ Shuffling](https://doi.org/10.1002/mrm.26102), [Iyer et al. on Wave Shuffling](https://arxiv.org/abs/2103.15881) and [BrainWeb](https://brainweb.bic.mni.mcgill.ca/brainweb/). The array geometry, reconstruction settings and error measurements belong to this experiment.

## Reconstruction results

Magnitude errors are full-volume relative L₂ against the independently modeled shot mean or its coefficient projection. Series error pools the norms over all 256 times. The change rows compare the two reconstructions directly, using the same denominator. The two absolute errors cannot be subtracted to obtain this paired change.

| Array | Maps | c₁ | c₂ | c₃ | 30 ms | 130 ms | 302 ms | 579 ms | All echoes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 → 8 | Known | 9.24% | 16.37% | 286.90% | 10.97% | 6.96% | 8.25% | 12.53% | 12.21% |
| 16 → 8 | NLINV | 9.27% | 16.42% | 286.95% | 10.98% | 6.98% | 8.28% | 12.59% | 12.24% |
| 16 → 8 | Change | 0.37% | 0.97% | 22.23% | 0.95% | 0.50% | 0.46% | 0.61% | — |
| 32 → 8 | Known | 9.36% | 16.63% | 292.36% | 11.16% | 7.09% | 8.36% | 12.67% | 12.38% |
| 32 → 8 | NLINV | 9.37% | 16.65% | 291.11% | 11.14% | 7.10% | 8.37% | 12.70% | 12.39% |
| 32 → 8 | Change | 0.44% | 1.00% | 21.94% | 0.91% | 0.50% | 0.50% | 0.68% | — |

The third coefficient has only 1.77% of the reference series norm. Its relative error is large enough that quantitative use is unjustified. The known-map controls show that replacing NLINV alone cannot resolve the current recovery problem. Run iteration and step-size studies with the known trajectory before extending to blind PSF estimation. Compare ranks two and three and 8 versus 12 compressed channels. Keep a separate calibration-only control, then test seeded noise in imaging and calibration together.

All four comparison arms and the smaller-step ideal control ran on CPU. The archive includes the convergence snapshots in rx/history.csv, orthogonal complex planes, GRE calibration, figures and scripts. See BENCHMARK.md for reproduction and A40.md for a suggested GPU session. GPU and physical scanner performance are unmeasured.
