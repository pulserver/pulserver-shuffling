# Wave MPRAGE at early inversion times

21 December 2026 · BrainWeb · 1 mm isotropic · Rank two · Shifted BART LLR with ADMM

**The 176-partition scan fits the time budget. Image quality remains an open question.** The reconstructed 26-train schedule takes a nominal 72.50 s plus an estimated 6.664 s for separate GRE calibration. Iyer and colleagues studied 256 partitions. At that coverage, our 8,192-line timing control takes 87.50 s with three dummy trains before calibration. The current simulated gradients also fall short of the published nominal amplitude. These differences preclude a claim of protocol equivalence.

The early frame previously labeled 288 ms corresponds to TI 285.2 ms. Its magnitude NRMSE fell from 12.91% to 7.14%. Increasing the acquisition budget and virtual coil count together initially made it worse. Matching the basis to the simulated longitudinal history reduced the error from 21.94% to 12.05% on the same data. Four additional updates brought it to 7.14%. At TI 428 ms even projection of the true signal onto the matched rank-two basis gives 12.69% error. The two frames have different limiting factors.

**The pooled 3.32% error hides a loss of tissue contrast.** At TI 1100 ms the measured gray–white difference fell from 84% to 72% of its reference. At 285.2 ms it fell from 93% to 80%. These are noiseless simulations with favorable support. Keep the candidate experimental. Compare TI-weighted rank-two training and a rank-three control on identical data, with gray–white separation and regional residuals as explicit endpoints. Test the final protocol at full coverage and compare with the authors' data before claiming a match.

## BrainWeb results

Each value in the following table is a whole-volume magnitude NRMSE in percent. The two regional columns give pooled magnitude NRMSE within their masks. The 22-train comparison changes both sampling and compression. The two 26-train results with eight updates isolate the change of basis. The last row extends the same matched run.

| Reconstruction | c₁ | c₂ | Pooled | Tissue >3 mm from CSF | CSF >80% |
|---|---:|---:|---:|---:|---:|
| 22 trains, 8 coils, original, 8 updates | 2.84 | 15.71 | 4.85 | 2.91 | 13.94 |
| 26 trains, 16 coils, original, 8 updates | 3.11 | 28.42 | 5.65 | 4.09 | 14.27 |
| 26 trains, 16 coils, matched, 8 updates | 2.43 | 13.95 | 3.82 | 2.51 | 7.74 |
| 26 trains, 16 coils, matched, 12 updates | 2.08 | 7.89 | 3.32 | 2.07 | 6.65 |

### Frame NRMSE in percent

| TI in ms | ADC in ms | 22 trains | 26 original | 26 matched | 26 matched, 12 updates | Matched projection only |
|---:|---:|---:|---:|---:|---:|---:|
| 24.80 | 28.04 | 4.28 | 6.24 | 3.21 | 2.50 | 1.15 |
| 41.60 | 44.84 | 4.43 | 6.62 | 3.35 | 2.48 | 0.97 |
| 285.20 | 288.44 | 12.91 | 21.94 | 12.05 | 7.14 | 2.98 |
| 428.00 | 431.24 | 30.70 | 31.99 | 17.34 | 14.42 | 12.69 |
| 495.20 | 498.44 | 11.72 | 15.19 | 10.57 | 8.26 | 6.27 |
| 562.40 | 565.64 | 11.20 | 12.89 | 7.30 | 5.60 | 3.91 |
| 1100.00 | 1103.24 | 3.47 | 3.56 | 3.40 | 3.34 | 2.73 |
| 2166.80 | 2170.04 | 4.05 | 4.28 | 3.19 | 2.93 | 2.06 |

### Effect of the temporal model before reconstruction

The following results use exact complex coefficient projections followed by magnitude synthesis. No sensitivities, sampling pattern or iterative solver enters these errors. The last two rows are projection controls only. They cannot establish reconstruction quality at those ranks.

| Training model | Rank | TI 285.2 | TI 428.0 | TI 495.2 | TI 562.4 | TI 1100.0 |
|---|---:|---:|---:|---:|---:|---:|
| 64 states, carry orders | 2 | 2.06 | 30.99 | 10.16 | 10.62 | 2.44 |
| 256 states, carry orders | 2 | 3.20 | 27.86 | 10.20 | 11.03 | 2.41 |
| 256 states, mean Z | 2 | 2.98 | 12.69 | 6.27 | 3.91 | 2.73 |
| 256 states, mean Z | 3 | 0.47 | 0.63 | 0.12 | 0.06 | 0.03 |
| 256 states, mean Z | 4 | 0.41 | 0.52 | 0.04 | 0.07 | 0.02 |

### Regional errors for the 12-update matched reconstruction

| TI in ms | Frame NRMSE, % | Error / peak frame norm, % | Tissue >3 mm from CSF, % | Fluid, % | GM–WM difference recovered, % |
|---:|---:|---:|---:|---:|---:|
| 24.80 | 2.50 | 2.50 | 1.31 | 5.55 | 81.16 |
| 41.60 | 2.48 | 2.32 | 1.31 | 5.52 | 82.59 |
| 285.20 | 7.14 | 1.61 | 6.31 | 6.36 | 80.41 |
| 428.00 | 14.42 | 2.02 | 8.28 | 15.38 | 67.70 |
| 495.20 | 8.26 | 1.81 | 4.96 | 17.03 | 76.07 |
| 562.40 | 5.60 | 1.59 | 3.48 | 52.07 | 81.44 |
| 1100.00 | 3.34 | 2.16 | 2.18 | 6.09 | 71.78 |
| 2166.80 | 2.93 | 2.20 | 1.76 | 6.99 | 132.12 |

## Acquisition time and comparison with Iyer

[Table 1 and Figures 4, 5 and 8 of Iyer et al., revised May 2022](https://arxiv.org/pdf/2103.15881v2) are the reference. The authors report 81 s for their five-cycle acquisition and describe a separate 2 s GRE calibration. They use 1 mm isotropic resolution, a 256³ matrix, a 32-channel array compressed to 16, TR 2.5 s, echo spacing 8.4 ms, nominal TI 1100 ms, 9° excitation, 27 mT/m and bandwidth 200 Hz per pixel. Figure 5 explicitly stresses a low-signal time near 430 ms. Figure 8 displays four selected contrasts. The [released example](https://github.com/sidward/wave-shuffling/blob/ef39aaef3b760a26f62f1e7c3716203e6b4d79ec/script.m) specifies 8,192 acquired lines, two basis vectors and 200 iterations with a wavelet penalty. The revised paper uses two vectors in its PSF study, selects four in its dictionary experiment and reports 500 iterations of LLR-FISTA. We used the paper's acquisition and visual comparisons as targets and held our reconstructed rank at two. The published results do not define a numerical BrainWeb quality threshold.

| Geometry | Lines | Image trains | Dummies | Imaging sequence | With our GRE estimate | Evidence |
|---|---:|---:|---:|---:|---:|---|
| 256 × 256 × 176 | 5,632 | 22 | 3 | 62.50 s | 69.16 s | Earlier reconstruction |
| 256 × 256 × 176 | 6,656 | 26 | 3 | 72.50 s | 79.16 s | New reconstructions |
| 256³ | 8,192 | 32 | 3 | 87.50 s | — | Timing only |
| 256³ | 8,192 | 32 | 0 | 80.00 s | — | Timing only |
| 256³ | 6,656 | 26 | 3 | 72.50 s | — | Timing only |

The 26-train scan samples 14.77% of the 176-partition rectangular plane, versus 12.5% for 8,192 lines at 256 partitions. The sequence uses nominal rz = 7 and rounds to complete trains. The 256³ 26-train timing case samples 10.16%. We checked labels, unique views, timing and serialization through Pulserver IR. The 176-partition experiment also uses readout trajectories extracted after serialization. The nominal ADC is 1200 samples at 4 μs dwell, approximately 208.3 Hz per pixel. The GRE timing control uses the 176 mm partition FOV, 48 × 32 × 24 matrix, 8.5 ms TR and 16 assumed dummy excitations. Its duration is 6.664 s including dummies or 6.528 s without. We reused the previous synthetic steady-state GRE NLINV maps and compression. The timing control does not validate finite-startup map quality. Costs exclude prescan, sequence switching, gradient and RF limits specific to a physical scanner, and reconstruction. The timing-only cases have no reconstructed data in this study.

Skipping dummy trains changes the signal. Starting from equilibrium, the model's first train differs from train 35 by 62% for gray matter and 34% for white matter in complex time-course norm. By the fourth train those differences are below 0.001%. CSF still differs by 8.8%. An abbreviated startup requires a separate transient test accounting for the preceding GRE scan.

### Wave amplitude

The request was 27 mT/m. With the default 170 T/m/s slew limit and 1,200 ADC samples the serialized gradients reach 22.64 mT/m on y and 23.66 mT/m on z. Their sampled peak slew rates are 170.0 and 148.4 T/m/s. Finite differences of the stored trajectory at 4 μs intervals independently reproduce both peaks within 0.01 mT/m. These are commanded waveforms. The simulated measurements and forward model use this same extracted trajectory. No measurement of the scanner gradient response was available.

In a **timing-only** sweep at a nominal 200 T/m/s, 1,200 samples reached 26.64 and 27.83 mT/m. With 1,260 samples the corresponding peaks were 27.00 and 28.16 mT/m at 198.4 Hz per pixel, keeping 8.4 ms echo spacing. The two axes have different waveform shapes. A request of 1,250 samples violates the four-sample divisor. The 1,280-sample case exceeded the echo-spacing budget. These exploratory settings have no corresponding reconstructions or physical safety clearance. The next comparison should use the measured PSF and per-axis waveforms at the intended scanner limits.

## What was measured

We use inversion centre to excitation centre for TI. The previous labels used inversion centre to the central ADC sample. At TE 3.242 ms, the previously displayed 288.44 ms is TI 285.20 ms. The first excitation is at 24.80 ms. We include the Figure 8 times, the flagged contrast and the nearest excitation to the paper's 430 ms stress test. Frame NRMSE normalizes magnitude error by the norm of the shot-mean magnitude reference at that time. The pooled number uses the total energy of 256 frames. The early JSON files also normalize to the peak frame norm to make signal cancellation visible. Contrast recovery divides the signed difference of gray and white mean magnitudes by its reference counterpart, using voxels above 95% of the corresponding tissue fraction. This quantity can be insensitive to conspicuous regional artifacts. Tissue masks, including the 3 mm CSF exclusion, are evaluation-only. Every reconstruction uses the earlier favorable anatomical support.

The simulator evolves isochromats independently at 513 and 1,025 phases with an ideal inversion and 117° RF spoiling. It retains only mean longitudinal magnetization between trains. The original BlochSim training bank carries longitudinal orders into the next inversion and used 64 EPG states in this environment. The revised control uses 256 states. It probes the terminal longitudinal zero order with a virtual diagnostic pulse, then propagates only that scalar through three dummy trains and all acquired trains. This pulse exists solely in the dictionary calculation. Two BlochSim runs determine each tissue's affine response to the starting magnetization. The model was verified independently against the simulated train histories, with worst relative complex error below 7 × 10⁻⁶. Only the original 30 training pairs enter the SVD. The three phantom pairs are held out. The same idealization can fail on a scanner, particularly for CSF. A physical spoiler dephases transverse magnetization and does not by itself erase spatial longitudinal modulation.

The measurements come from unprojected signals with shot history and readout decay. Both new runs used identical data, nominal Wave gradient trajectories, 16 virtual coils and the same GRE fit. The control and matched runs differ in their basis. The coefficient targets are obtained by complex projection into each run's own basis. The basis change can rotate the coefficients, so compare contrasts first. We use BARTorch LocallyLowRank.prox, spatial axes for both flags, shifted 8³ blocks and effective λ = 2 × 10⁻⁵ after accounting for BART's dimension factor. Each run starts in a fresh process. The CPU forward operator uses FFTW and the existing fixed-budget ADMM loop performs four CG steps per update. Eight updates cost 39 nonzero normal evaluations and twelve cost 59. These are checkpoints, with no assumption of convergence. The paper's λ uses different data normalization.

The smooth-mode probe uses the same centered 32 mm standard deviation Gaussian in each coefficient, restricted to anatomical support. With a fixed reference Wave trajectory and true virtual sensitivity maps, line energies weight a two-column temporal Gram. Changing from the 22-train to the 26-train mask at eight virtual coils increases column correlation from 0.037 to 0.182. Using 16 coils on the latter gives 0.180. The minimum eigenvalue also increases and the two-column condition number stays below 1.28. This probe cannot establish the conditioning of the full spatial system or assign the reconstruction difference to the mask. The saved probe also includes all 256 cyclic shifts of the train labels.

## Remaining tests

The images are noiseless BrainWeb results. Iyer used in vivo measurements, gradient PSF calibration, different spatial padding and a different reconstruction. The present simulation does not establish equivalent image quality or scanner readiness. The public [data download script](https://github.com/sidward/wave-shuffling/blob/ef39aaef3b760a26f62f1e7c3716203e6b4d79ec/data/download.sh) is the appropriate starting point for a same-data comparison. Preserve whitening, compare both reconstructions with one set of maps and a common calibrated PSF, then separate map and PSF effects. Use the same TI indices, common intensity windows and held-out raw-data consistency. Before a scanner experiment test noise, B₀, B₁, motion, inversion efficiency, diffusion and realistic inter-train history. Validate the actual GRE readout, scanner sequence timing and end-to-end memory separately.

## Reproduction

The source baseline is [pulserver-shuffling at ec01b404](https://github.com/pulserver/pulserver-shuffling/tree/ec01b4048c1c51e8c7a8faa26e2de0900f9bc31c/experiments/wave_psf/fseclinical). The MPRAGE plugin is unchanged at blob 17e28d01f403a9e624b70490dcb3201626673529. No sequence library or interpreter edits were made.

Use the experiment archive in an empty directory on Linux. For figures and score checks use Python 3.12 with NumPy 2.3.5, SciPy 1.17.0 and Matplotlib 3.10.8. The archive includes small serialized inputs, calibration weights, stored planes and metrics. It omits full raw arrays and binaries. Run these commands from its root.

~~~bash
sha256sum -c SHA256SUMS --quiet
python verify_ti.py
python show_ti.py
~~~

For full reconstruction add a C++17 compiler, OpenMP, single-precision FFTW, curl and [BrainWeb](https://brainweb.bic.mni.mcgill.ca/brainweb/) access. Allow at least 12 GB free RAM and 10 GB free disk. The experiment used PyTorch 2.16.0 CPU, BARTorch 0.0.62, BlochSim 0.0.34, Pulserver 0.4.81 and pypulseqpp 0.0.109. Use a disposable working copy because results will be overwritten. Use a clean process for each solve to reproduce BART's initial shift schedule. The full-volume jobs were run in stages. The assembled preparation was checked separately against the generated maps, data and basis. The archived 22-train comparison comes from Wave-Rank-Two.zip.

~~~bash
python smoke_driver.py
bash replay_ti.sh prepare
bash replay_ti.sh cpu
~~~

The source branch also supports regenerating the sequence using its src directory. From the archive root set PYTHONPATH to include the checkout's src directory for this optional check. The replay itself uses saved sequence inputs. The timing check covers three 256³ schedules and both GRE durations. The GRE costs and the imaging durations are recorded separately.

~~~bash
python timing_iyer.py
python wave_limits.py
~~~

### Local 16-channel benchmark

Use compatible CUDA-enabled wheels of PyTorch and BARTorch. Install nvidia-ml-py for optional process sampling. Complete the preparation step above. Start with one virtual channel per batch. Leave all 16 channels selected. The two iteration budgets correspond to separate reference archives. The benchmark compares complex planes and reports relative errors as fractions. A different random schedule can affect shifted LLR. Test operator consistency before interpreting image differences.

~~~bash
set -euo pipefail
nvidia-smi
python -m pip freeze > environment.txt
driver="$PWD/bench_rx.py"
for path in target matched; do
    (
        cd "$path"
        for n in 8 12; do
            if [[ "$path" == target && "$n" == 12 ]]; then continue; fi
            python "$driver" --device cuda:0 --channels 32 --coils 16 --batch 1 \
                --rank 2 --prior shift --weight 2e-5 --steps "$n" \
                --output "rx/gpu-${n}.json"
        done
    )
done
~~~

The benchmark gates normal and adjoint errors at 5 × 10⁻⁵. Check measured process peaks with an external GPU profiler as native allocations can escape PyTorch accounting and sampling may miss transient peaks. Report latency from cold start including calibration, data transfer and image export in addition to kernel timing. The 16 maps and measurement array alone use about 2.50 GB in complex64 before temporary buffers. The T4 goal is ≤12 GB or the actual available allocation if smaller. No GPU timing or memory claims follow from these CPU runs.
