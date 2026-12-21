# Wave MPRAGE • local GPU run

Work from a fresh extraction of the matching experiment ZIP. Its frozen sequence arrays, signals, calibration factors and CPU planes are required. The branch contains the source code. The scripts fetch BrainWeb through curl. Do not mix results across machines, versions or calibration runs. Keep the CPU reference files unchanged in the extracted copy used for GPU tests.

## Start here

Use a Linux environment with a compatible CUDA build of PyTorch and BARTorch, NumPy, SciPy, Matplotlib, curl and nvidia-ml-py. The CPU reference used Python 3.12, PyTorch 2.16.0+cpu, BARTorch 0.0.62, NumPy 2.3.5 and SciPy 1.17.0. The frozen path needs neither the sequence plugin nor scanner software. The expanded grids allocate large arrays on both host and device. Start on the A40, allow about 25 GB of free disk and preferably 32 GB or more of host RAM. The GPU path is unmeasured.

~~~bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=0
nvidia-smi
python -c 'import torch,bartorch; print(torch.__version__, bartorch.__version__); assert torch.cuda.is_available()'
bash a40_next.sh prepare 2>&1 | tee prepare.log
bash a40_next.sh parity 2>&1 | tee parity.log
~~~

Preparation verifies checksums, runs small solver and native prior tests, regenerates the data with frozen GRE calibration, checks sample values by direct Fourier summation and creates the 0.30 basis. The support must match the CPU digest. We compare 131,312 complex samples with the cloud fixture at relative tolerance 5 × 10⁻⁶. The parity stage runs 12 ADMM updates for rank two with weights 0.20 and 0.30 and unweighted rank three. These use the same raw data and NLINV maps, native shifted BART LLR, one coil per batch and four CG steps per outer iteration.

Inspect the GPU reports inside full, fullmid and fullthree. Stop if either adjoint or normal relative error exceeds 5 × 10⁻⁵, if any metric is nonfinite, or if the CPU and GPU data or masks differ. The solver enforces both operator tolerances. Investigate complex plane differences and random shifts before drawing conclusions. The script writes gpu_parity.json and checks for a difference below 0.2 percentage points in each displayed frame NRMSE and below one percentage point in gray–white contrast recovery. The GPU driver stores fractions for these two metrics. The score files use percentages. These are engineering checks only.

## After parity

~~~bash
bash a40_next.sh convergence 2>&1 | tee convergence.log
bash a40_next.sh psf 2>&1 | tee psf.log
bash a40_next.sh stress 2>&1 | tee stress.log
bash a40_next.sh grid 2>&1 | tee grid.log
~~~

Each command starts separate processes in sequence. The convergence study runs 24 and 48 updates from zero. Compare their change with the 12-update gap between ranks and the provisional agreement limits above. Compare frame 31 at 285.2 ms and frame 48 at 428 ms separately from the four published TIs. The scoring pass computes all 256 TIs, regional errors and three orthogonal coefficient planes after GPU timing.

The PSF study regenerates data with 14 and 8 µs delays and −4% and +4% gain changes in z and y. It fits the first coefficient on orthogonal central planes, using the nominal run for the zero-error control. It repeats the inversion with the first waveform estimate, fits the residual response on its new first coefficient, and reconstructs again. The fifth-harmonic estimate reached the search boundary in the CPU study. Set HARMONIC_CONTROL=1 to run that optional negative control. The default comparison finishes with the known injected trajectory. The latter is a simulation-only upper reference. CPU and GPU blind fits have distinct output directories.

Run the stress stage after the PSF stage. It extends the exact stressed-trajectory solve with NLINV maps to 24 and 48 updates. It also runs both the original and stressed acquisitions with known simulated sensitivities at 12 and 48 updates. Compare these with the corresponding NLINV results from parity, convergence and psf. Use the same time and coefficient references. The true-map results have true_ in their filenames and are simulation-only checks. The complex gauge differs between known and estimated maps, so compare magnitudes. These tests help distinguish early stopping and map estimation from the remaining sampling and temporal-model effects.

The grid study generates a separate matched pair with piecewise-constant 1 mm voxels in the two phase directions. It reconstructs the same data at 256 and 360 phase samples per axis and scores the common 256 bandwidth. Run the two grids at the same outer budget. To repeat with more steps use GPU_STEPS=24 or 48. The standalone command after initial preparation is GPU_STEPS=24 bash run_grid.sh gpu 360. Inspect the 256 result before interpreting 360. More unknowns, different physical LLR patch sizes and the penalty rule affect the comparison.

## Return results

Keep the coefficient arrays locally. Return the small files and logs from this command for analysis.

~~~bash
find . -type f \( -name 'gpu_*.json' -o -name 'score_*.json' -o -name 'planes_*.npz' -o -name 'volume_psf_gpu.*' -o -name 'transfer_gpu.json' -o -name 'volume_refined_gpu.json' -o -name 'transfer_refined_gpu.json' -o -name 'grid_gpu_*.json' -o -name 'grid_gpu_*.npz' -o -name '*.log' -o -name 'gpu_packages.txt' \) -print0 | tar -czf wave-gpu-results.tar.gz --null -T -
~~~

The monolithic grid PSF alone uses 1.31 GB in complex64 at 360² × 1,260. A dense set of 16 complex64 maps uses 4.25 GB on this grid. The process also needs the measurements, iterative solver, FFT and native-library workspaces. Treat NVML polling as a lower bound. Confirm peak memory externally before trying the T4. Do not infer the final inline latency from the solver timer. Calibration, initialization, transfer, synthesis and scanner export need separate measurements.
