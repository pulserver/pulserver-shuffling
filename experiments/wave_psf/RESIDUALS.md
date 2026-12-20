# Wave Shuffling • coefficient error and timing audit

20 December 2026. Reproducible experiments on one BrainWeb anatomy. All sequence builds are for offline analysis. No scanner safety clearance or clinical validation is implied.

## Decision

Keep paired GRE as the reference. Advance image-based PSF calibration with a rank-two starting solve and a separate Wave-free GRE for NLINV. Keep a null-perturbation arm in every test. Use the actual flip schedule and evaluate the temporal model before choosing the reconstruction rank. No changes to the core sequence or reconstruction libraries were needed to run these experiments.

## What limits the second coefficient?

The original 4 mm fixture spans 64 × 64 × 12 voxels with 12 simulated channels. It has 408 FSE lines over 12 acquired echoes after six startup echoes and 448 MPRAGE lines over 64 acquisitions per inversion. The signals model CSF, gray and white matter. Each coefficient error is the L2 norm of the magnitude difference divided by the target magnitude norm over the entire volume. The temporal projection errors below use complex signals. For a fixed basis the reference is Uᴴ times the independently modeled time series. Magnitude does not test the NLINV phase gauge.

| Data and coil model | FSE c₂ at 70 CG steps | FSE c₂ at 300 | MPRAGE c₂ at 70 | MPRAGE c₂ at 300 |
|---|---:|---:|---:|---:|
| Independent projected rank-two signal, exact coils | 23.96% | 22.14% | 16.18% | 15.75% |
| Independent full signal, exact coils | 24.73% | 25.41% | 16.39% | 16.13% |
| Virtual scanner, exact coils | 28.40% | 39.16% | 17.76% | 17.98% |
| Virtual scanner, NLINV | 30.99% | 44.97% | 17.64% | 17.81% |

All rows use nominal hardware, identical sampling per sequence and ridge 10⁻⁵. Rows are controlled replacements. Differences are conditional and should not be added as independent error variances.

- The independent calculation applies the measured readout offset, explicitly padded FFTs, complex Wave phase in physical coordinates, then sampled Fourier lines weighted by each tissue signal. It uses the same sampling labels and nominal trajectory as the operator. Agreement to relative complex error 1.56 × 10⁻⁷ or better tests the implementation given those inputs. It cannot certify the prescribed physical trajectory.
- For matched FSE the 70-step residual is 0.034% of the data norm. The remaining complex coefficient error produces only 0.75% as much data norm per unit image norm as the true coefficients. This is direct evidence of weakly observed directions. At 500 steps and 10⁻⁸ ridge c₂ still has 21.98% error. This experiment provides no proof of an irreducible floor. Restricting the reconstruction to the true object support drops the 70-step error to 13.42%. That mask is an oracle.
- FSE c₂ carries 4.86% of the modeled series norm. Its 30.99% error corresponds to 1.51% of the series norm in absolute magnitude error. Relative errors of weak modes are easy to inflate. With NLINV, FSE data residual falls from 0.745% to 0.743% at 300 steps while coefficient accuracy deteriorates. More iterations alone are a poor stopping rule.
- The independent full signal and scanner data differ by 1.81% for FSE and 3.48% for MPRAGE. Modeling sample-by-sample T₂ decay changes these to 1.78% and 3.46%. With known compartment maps and true coils, fitting three complex tissue weights per time point on alternating coils reduces held-out coil residuals from 1.78% to 0.30% and from 3.46% to 1.03%. FSE discrepancies in the fitted signatures are 7.09% CSF, 0.16% gray and 0.28% white. MPRAGE gives 15.31%, 2.59% and 1.21%. This localizes an important discrepancy to CSF. Probe inter-train coherence, RF phase and finite history next. This diagnostic cannot establish which simulator assumption is responsible.
- FSE uses the scoped startup-echo shift experiment documented in README.md. The independent FSE calculation uses isochromats. MPRAGE uses BlochSim and shares modeling assumptions with the scanner. All results are noiseless and use synthetic sensitivities.

### Higher orders

With the original short-train dictionary, rank-four FSE c₃ and c₄ norms are 0.246% and 0.143% of the time-series norm. Errors reach 411% and 715%. MPRAGE gives 224% and 304% error. The visible structures in these recovered maps cannot support quantitative interpretation. Enlarging the dictionary on the same short acquisition does not cure c₂. Reprojecting the extended rank-two solution onto the original axes gives 32.56% FSE c₂ error. Always compare fixed axes or full time courses when the dictionary changes.

## Image-based Wave calibration

[Iyer et al.](https://arxiv.org/abs/2103.15881) and the [authors' implementation](https://github.com/sidward/wave-shuffling/tree/ef39aaef3b760a26f62f1e7c3716203e6b4d79ec) informed this Python adaptation. It fits the dominant nonzero harmonic on each axis using the central orthogonal planes, padded readout deconvolution, a sigmoid edge cost with slope 100, a mixed-derivative offset fit and a second harmonic update. Each axis is optimized separately. The nominal trajectory retains its DC and other harmonics. The estimated trajectory and offset enter the final forward model and receiver phase. The code adapts the method to rectangular grids and the Pulserver half-voxel convention. It does not duplicate the authors' oversampling, dictionary, coils or final wavelet FISTA solve.

Stress data use 0.96 and 1.04 gain with 14 and 8 µs delay in z and y. Every method uses NLINV estimated from the same Wave-free GRE. The blind fit uses the shuffled imaging measurements for the PSF, without accessing the paired Wave-on calibration. The underlying 4 mm scan still includes central sampling and reference trains. Removing those trains prospectively changes the experiment.

| PSF source | FSE c₁ | FSE c₂ | MPRAGE c₁ | MPRAGE c₂ |
|---|---:|---:|---:|---:|
| Nominal | 8.14% | 42.48% | 9.59% | 21.42% |
| Paired GRE with origin updates | 4.28% | 31.21% | 6.39% | 17.68% |
| ShflPSF from rank-one FISTA | 4.37% | 31.69% | 9.50% | 21.25% |
| ShflPSF from rank-two CG c₁ | 4.39% | 31.83% | 6.46% | 17.80% |
| Same rank-two start with GRE support and 10⁻⁴ ridge | 2.76% | 24.04% | 5.10% | 15.74% |
| Paired GRE with identical support and ridge | 2.52% | 22.93% | 4.99% | 15.57% |

The initializers change rank, regularization and algorithm together. The rank-one arm runs 50 scaled FISTA iterations with wavelet weight 0.005. The alternative uses c₁ from the original 70-step rank-two nominal CG solve. NLINV alone leaves the object unconstrained outside the brain. The experimental support uses 10% of the GRE RSS 99th percentile, fills holes in each plane and dilates by one voxel. It excluded zero target norm on this phantom. At the original 10⁻⁵ ridge with that support, the rank-two start gives 26.85% and 14.90% c₂. The strongest setting varies by sequence. With a wrong nominal trajectory and the support constraint, FSE c₂ worsens to 77.47% at 10⁻⁵. Do not rely on the mask to absorb encoding errors.

On unperturbed data, the rank-two start changes FSE c₂ from 30.99% to 31.25% and MPRAGE from 17.64% to 17.65%. The rank-one initializer increases unperturbed MPRAGE c₂ to 18.37%. The edge criterion can fit anatomy or aliasing. Require agreement with an external control and held-out data before switching on correction.

## Can the acquisition reach Iyer's time scale?

The paper reports 256³, 1 mm, 256 readouts per shot, FSE R ≈ 4.49 in 185 s and MPRAGE R = 8 in 81 s. It describes a separate two-second GRE for ESPIRiT. We account for our GRE separately. Our earlier 176-partition scan used only 60 and 128 readouts per train. The new nonselective builds use 256 each, three dummy shots and zero in-sequence ACS. R is the rectangular phase grid divided by actual acquired imaging views. Timings are sequence durations with no scan handoff, prescan, transfer, recovery between sequences or reconstruction.

| Matrix and application | R | Acquired shots | ESP | Sequence | With one 32 × 24 GRE |
|---|---:|---:|---:|---:|---:|
| 256³ FSE | 4.923 | 52 | 4.32 ms | 176.0 s | 182.55 s |
| 256³ MPRAGE | 8 | 32 | 8.40 ms | 87.5 s | 94.05 s |
| 256 × 256 × 176 FSE | 4.889 | 36 | 4.32 ms | 124.8 s | 131.35 s |
| 256 × 256 × 176 MPRAGE | 8 | 22 | 8.40 ms | 62.5 s | 69.05 s |

The separate 768-line 1° GRE takes 6.5535 s at either matrix. Its transfer to these faster protocols still needs validation. The FSE build retains six startup echoes and the variable refocusing schedule. Its reference TE is 578.88 ms, effective TE about 201 ms. MPRAGE TI to first excitation is 24.799 ms, putting excitation 129 at about 1100 ms. We have no evidence of equal contrast or clinical quality. Nonselective excitation changes coverage and wrap risk.

The 2 µs ADC and 20 µs gradient rasters force 512 samples to a 10 µs dwell at the tested bandwidth. Changing the requested oversampling gives 420 and 1200 ADC samples at 4 µs each. The two-cycle FSE and five-cycle MPRAGE Wave peaks in y,z are about 19.23,21.42 and 22.64,23.66 mT/m after waveform limiting and balancing. We did not reproduce the published hardware. Sequence timing passed. Interpreter acceptance, receiver sample counts, waveform safety, off-center encoding, T4 latency and headroom remain unverified.

The stronger waveforms enlarge the erosion margin to 34,48 lines in z,y for FSE and 57,63 for MPRAGE on the cube. A 32 × 24 GRE may supply coils but cannot serve as a paired Wave-trajectory fit of this width. On 1 mm water-density planes in isolation, the adapted fit reduces magnitude errors from 23.14% to 6.88% in z and 24.61% to 2.69% in y for FSE. MPRAGE goes from 34.26% to 8.00% and 39.32% to 2.07%. These are fully sampled single-axis controls with 4 µs dwell and the same injected delays. The residual z response needs a richer model.

At 16 coils, one dense complex64 readout × 256 × 256 × coils array requires 3.28 GiB for FSE and 9.38 GiB for MPRAGE. Two dense MPRAGE arrays alone exceed the target. Stream coils and use sampled-line storage. The full 256³ rank-two coefficient image occupies 256 MiB. These estimates omit FFT workspaces, normals, maps, simulator, allocator and scanner use.

## Long-train basis selection

The 1 mm figure uses one axial BrainWeb plane, the actual serialized RF trains and the extended normalized dictionary. It shows ideal coefficients. It contains no accelerated recovery. The table gives complex projection NRMSE over that slice and all 256 times. The lower bound uses the exact three water components on that slice.

| Basis | FSE rank 2 | FSE rank 3 | MPRAGE rank 2 | MPRAGE rank 3 |
|---|---:|---:|---:|---:|
| Original normalized grid | 29.12% | 13.15% | 2.44% | 2.20% |
| Extended normalized grid | 14.19% | 3.21% | 2.80% | 1.46% |
| Extended, unnormalized | 5.55% | 2.60% | 2.80% | 0.97% |
| Two tissue families, normalized | 1.89% | 0.35% | 2.67% | 0.15% |
| Best possible on this slice | 1.64% | 0% | 1.84% | 0% |

The original bank stops at T₂ = 190 ms. For the long FSE, its rank-two CSF error reaches 44.49%. The two-family exploratory bank covers T₁ 0.7–1.6 s with T₂ 50–100 ms and T₁ 3.5–5 s with T₂ 1.5–2.5 s. It was chosen after seeing the CSF problem. These values are optimistic for unseen tissue classes. This phantom has a rank-three ceiling by construction. A different train, tissue distribution or metric invalidates any direct comparison with published basis errors. Validate held-out T₁/T₂, B₁ and inversion efficiency, pathology, noise, rotation and motion before adopting rank three.

## Scope of the conventional Wave issue

On stock unshuffled 256 × 256 × 176 builds, 8 cycles and 6 mT/m, a 24 × 16 ACS leaves zero eligible lines in all three families. A 32 × 24 block leaves 64. Timing was measured from actual RF centers and first ADC samples. Of these 64 geometrically eligible pairs only 2 FSE and 22 MPRAGE pairs shared train position. The three-echo flyback MEGRE control with echo shift 1 matched all 64 at each echo. The reference and imaging lattices share the central positions. Equal nominal TE helps, although preparation, steady state and movement still matter. The QSM path estimates the PSF from the first incoming echo and reuses it.

The conventional Wave reference ordering deserves a focused test in pypulseqpp. Pulserver can check eligibility and timing before calling BARTorch. No broad rewrite is supported. Wave-specific findings do not implicate the conventional non-Wave FSE or MPRAGE data. The paper's original MEGRE sequence, reconstruction logs and raw data were unavailable. Its time matching is plausible. Check its actual calibration width, trajectory, successful reconstruction path and phase residuals before certifying it. There is no basis here to request reacquisition.

Separately, a 60-echo, constant-angle slab FSE fixture declares 2.5 s TR but measures 2.500020 s between excitations both before and after serialization, with Wave off or on. All eight builds passed timing. The tested variable-angle and nonselective controls reproduce 2.500000 s. This one-raster discrepancy is outside the Shuffling result and does not establish a problem in existing paper data. Preserve the optimized train. Locate the extra raster before proposing a core change.

## Reproduction and safeguards

Use the pinned environment in README.md. The scanner data remain pinned to b41cb41402d7e8a93c2c67d776f72427a4ecd7a8. The current scanner main cc86216465676f71bb011638db9e0ffd1fdfc6a5 has the same _shifted function. Other changes were not replayed. Inspected main revisions were Shuffling c42b7c54, Pulserver 58a2e82d, pypulseqpp 40eae4f2, BARTorch 6e212c0a and BlochSim 278b7fa7. Numeric runs use the earlier pinned BlochSim wheel.

For the results archive, run these offline checks with NumPy and Matplotlib from its root.

~~~bash
python verify_residual.py
python figures_coeff.py
~~~

For full regeneration from the branch, use a disposable directory and the dependencies specified in README.md. The first script creates the earlier scanner fixtures. The second runs the new controls. The experiments were executed in stages on CPU. A clean-room replay remains to be done.

~~~bash
bash replay.sh
bash replay_residual.sh
~~~

For geometry only, run the following with a single-volume, constant-TR Pulserver sequence. The tool copies the source into temporary storage before IR conversion. It assumes one fixed readout length, positive signal on every labeled line, standard scanner limits and Cartesian labeling. The original source is read only. Use --train for a single train-encoded volume. Complex combined protocols need per-volume extraction first.

~~~bash
python check_wave_support.py /path/to/MEGRE.seq
python check_wave_support.py --train /path/to/FSE.seq
~~~

The CSV reports dimensionless coefficient errors. Files with f and m are FSE and MPRAGE. Suffix 0 is nominal and suffix 1 is the gain/delay stress. Files marked blind and alt use rank-one FISTA and rank-two CG initialization respectively. The JSON field energy stores a norm ratio. The rms trajectory fields are standard deviations after removing DC in cycles/m. Saved output checks test internal consistency and controls. They do not certify deployment.

Next, test a multi-harmonic or physically constrained response model against the single-harmonic implementation. Run prospective, zero-ACS simulations with the new schedules, independently generated sensitivities and randomized perturbations. Require stable held-out trajectory and complex data errors before comparing rank-two and rank-three regularized acceleration. Physical scanner work should start with a phantom and an external calibration control.
