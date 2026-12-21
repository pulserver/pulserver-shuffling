# Wave Shuffling with LLR-ADMM

21 December 2026 · Matched CPU simulations on BrainWeb at 1 mm isotropic · 256 × 256 × 176

The clinical Wave FSE and Wave MPRAGE receive-array drivers use ADMM by default. Choose `--solver fista` to reproduce the conservative baseline. The scope is solve_rx.py and bench_rx.py in this experiment directory. The plugins generate acquisitions. The scanner configuration, core packages and sequence plugins are unchanged.

## Results

The table gives whole-volume magnitude NRMSE. Each coefficient uses its own reference norm. The series metric pools squared errors over all 256 times before dividing by pooled signal energy and taking the square root. The last two columns give the relative complex data residual and the full penalized objective. Only compare objective values within a sequence.

| Acquisition | Solver | c₁ | c₂ | c₃ | Series | Residual | Objective |
|---|---|---:|---:|---:|---:|---:|---:|
| FSE | FISTA | 9.37% | 16.65% | 291.11% | 12.39% | 3.81% | 33.7294 |
| FSE | ADMM | 7.86% | 12.67% | 172.39% | 9.50% | 1.37% | 19.5324 |
| MPRAGE | FISTA | 4.63% | 72.54% | 146.44% | 10.49% | 7.20% | 4.9950 |
| MPRAGE | ADMM | 5.77% | 37.66% | 106.18% | 8.28% | 4.35% | 4.1558 |

ADMM lowered the pooled series error and the penalized objective for both sequences. In MPRAGE it nearly halved the c₂ error, while FISTA recovered c₁ and the 1.1 s contrast more accurately. Retain the FISTA control when optimizing that contrast. The MPRAGE c₃ error exceeds 100% in both runs. These results support the solver default for continued tests and leave higher-mode recovery open.

### Wave MPRAGE by inversion time

Times run from the centre of inversion to the centre ADC sample. A small reference norm can magnify relative errors near the inversion null. The projection column directly projects the shot-mean truth onto the three basis vectors and synthesizes it again. It is a model check, not a lower bound on magnitude error.

| Time | Reference norm vs peak | Projection | FISTA | ADMM |
|---|---:|---:|---:|---:|
| 28.0 ms | 100.00% | 0.08% | 14.51% | 12.08% |
| 288.4 ms | 22.49% | 2.28% | 45.88% | 29.73% |
| 557.2 ms | 28.00% | 2.38% | 18.87% | 14.84% |
| 1103.2 ms | 64.74% | 2.34% | 6.19% | 8.02% |
| 2170.0 ms | 75.00% | 2.96% | 5.92% | 5.83% |

| MPRAGE region | Voxels | Projection | FISTA | ADMM |
|---|---:|---:|---:|---:|
| CSF fraction > 80% | 269,767 | 10.94% | 22.76% | 20.14% |
| Tissue > 3 mm from CSF | 670,484 | 0.84% | 8.27% | 7.05% |
| Full support | 2,694,440 | 2.12% | 10.49% | 8.28% |

The tissue region requires a combined grey and white matter density above 0.5 and Euclidean distance greater than three voxels from every voxel with at least 20% CSF. This measures spatial distribution. To attribute any nonlocal error to CSF, repeat the reconstruction while changing only the fluid model.

MPRAGE coefficient norms relative to total series norm are 99.16%, 12.33%, 2.99% for c₁ through c₃. Recovery of the weak modes remains inadequate for quantitative use. The FSE c₃ norm is just 1.77% of the full temporal norm.

### MPRAGE checkpoints

| Nonzero normal calls | Solver | c₁ | c₂ | c₃ |
|---:|---|---:|---:|---:|
| 9 | FISTA | 70.15% | 54.95% | 300.76% |
| 9 | ADMM | 29.60% | 56.56% | 402.11% |
| 19 | FISTA | 32.48% | 59.07% | 525.42% |
| 19 | ADMM | 13.23% | 63.31% | 260.20% |
| 29 | FISTA | 10.68% | 86.33% | 355.35% |
| 29 | ADMM | 7.91% | 50.27% | 156.87% |
| 39 | FISTA | 4.63% | 72.54% | 146.44% |
| 39 | ADMM | 5.77% | 37.66% | 106.18% |

## Solver conventions

Both solvers start at zero and use one data adjoint and 39 nonzero normal evaluations. They minimize half the squared complex data residual plus 0.00008 times the sum of nuclear norms over fixed disjoint 8³ blocks, with three coefficients per voxel. A separate direct SVD evaluates the final penalty. Both runs use the same maps, basis, support and data within a sequence. FISTA uses 40 steps, skipping the initial zero product. Its conservative step is 12.755 for FSE and 30.693 for MPRAGE. No line search or parameter sweep was used.

ADMM uses eight outer updates. Four CG steps approximate each quadratic solve, initialized with the preceding x. The equation is (AᴴA + ρI)x = Aᴴy + ρ(z − u). This costs 32 CG products plus seven evaluations to form initial residuals. The block threshold is λ/ρ on x + u, followed by the scaled dual update u ← u + x − z. We report the proximal variable z. The archive also contains scores for x. The penalty uses the average normal diagonal under uniform temporal counts and unitary FFTs, equal to the number of lines per temporal position divided by 176 × 256, multiplied by mean squared RSS after compression. This gives 0.000741 for FSE and 0.000453 for MPRAGE.

The two methods target the same objective. The results describe early iterates with a fixed computational budget. The timings in the logs include differing CPU contention. An equal-wall-time GPU comparison, convergence checks, noise tests and penalty sensitivity remain open. See [Tamir et al., T₂ Shuffling](https://doi.org/10.1002/mrm.26102) for scientific background. The numerical settings and results here belong to this experiment.

## Acquisition and reference

The starting revision of pulserver/pulserver-shuffling was ee0df29f850786d97e064fe924b3dc0023565af0 on codex/wave-psf-validation. The simulations used Pulserver 0.4.81, pypulseqpp 0.0.109, BlochSim 0.0.34 and BARTorch 0.0.62. The FSE reference is the archived 36-train experiment, two Wave cycles, 420 ADC samples, rectangular R = 4.89 and 124.8 s with dummies. The earlier CPU results were retained. With complex-basis support enabled, a replay through the second ADMM update differed from the archived FSE coefficients by 2.44 × 10⁻⁷ relative.

The serialized MPRAGE timing check passed. The nonselective prescription uses 9°, 117° RF spoiling, a 2.5 s inversion cycle, 8.4 ms excitation spacing, 3.242 ms measured TE, five Wave cycles and a requested 27 mT/m amplitude. The first excitation is at 24.799 ms and excitation 129 at 1099.999 ms. There are 22 imaging trains of 256 distinct phase encodes and three dummy trains. This gives rectangular R = 8 and 62.5 s. Adding the previous 6.5535 s GRE design estimate gives about 69.05 s before scanner overhead. Each readout retains 1,200 samples at 4 µs. The common trajectory approximates per-line differences below 0.005 cycles/m. Both studies assume known nominal Wave encoding. There is no blind Wave calibration here.

MPRAGE measurements use independent isochromats, ideal inversion, instantaneous excitation, one spoiler order per TR, uniform longitudinal magnetization between inversion cycles, actual within-train RF and ADC phases, and sample-dependent T₂ decay. The 513 and 1,025 isochromat grids agreed within 2 × 10⁻¹⁵ absolute. The simulation includes the three dummies and finite longitudinal recovery. The temporal reference averages all imaging trains. Independent SciPy transforms synthesize measurements without temporal projection. The complex rank-three basis comes from the normalized BlochSim RF-spoiled dictionary of 30 training pairs. The coefficient target is Uᴴ times the reference. The synthetic GRE NLINV fit and compression from 32 to eight channels are reused across sequences. Imaging and calibration are noiseless and the support uses the anatomy. These assumptions are favorable. Neither a full virtual-scanner replay of the new MPRAGE experiment nor physical scanner validation was performed.

### CSF model control

With the original dictionary, relative complex mismatch against the reference was 15.33% for CSF, 1.35% for grey matter and 1.04% for white matter. mp_history.py independently controls state count and longitudinal history under a repeating RF phase schedule. The single-train CSF error fell from 5.85% at 64 EPG states to 0.00034% at 128. At cycle 12, 256 states matched the isochromat model retaining longitudinal spatial patterns to 0.020% in CSF. The same EPG result differed by 14.43% from the model averaging longitudinal patterns between trains. This identifies a consequential boundary assumption. Establish the appropriate history from the actual spoiling and inter-train phase schedule before changing a core default. Both solvers used the original unchanged dictionary.

## Replay

The focused archive contains the FSE fixture at its root and MPRAGE under mprage/. Both use train2.npz as a fixed input filename. The count of Wave cycles is specified by the prescription. Use Python 3.12, NumPy 2.3.5, SciPy 1.17.0, Matplotlib 3.10.8 and PyTorch. The direct Wave checks also need BARTorch. From the archive root, verify and render the stored results with these commands.

~~~bash
python test_llr_solver.py
python check_wave_solvers.py
python smoke_driver.py
python verify_admm.py
python show_admm.py
(cd mprage && python ../verify_admm.py && python ../show_admm.py)
~~~

For a full CPU rerun, use a disposable Linux directory, curl, g++ with OpenMP, libfftw3f.so.3 and access to the [BrainWeb normal phantom](https://brainweb.bic.mni.mcgill.ca/brainweb/). Allow at least 12 GB available RAM and 12 GB free disk. Leave assertions enabled. Use separate working copies for different settings. The commands overwrite experiment results.

~~~bash
bash replay_admm.sh
bash replay_mprage.sh
~~~

The source branch needs the earlier clinical inputs, the saved GRE fit and compression factors or their generation by replay_rx.sh prepare. The focused archive already includes these inputs. To regenerate the MPRAGE prescription in isolation, install the pinned sequence plugin and dependencies, create an empty results directory and run mprage_inputs.py with basis.py and spoiled.py on the Python path. To repeat the history control, run python ../mp_history.py from mprage/ after preparing the fixture with the archive root on PYTHONPATH. The experiment ran in stages. The assembled scripts were syntax checked. Clean uninterrupted replay remains untested.

See [A40.md](A40.md) for GPU preparation, operator parity and timing instructions. The T4 memory and latency targets remain unmeasured.
