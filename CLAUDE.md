# pulserver-shuffling — agent instructions

Public repository: shuffled 3D FSE and MPRAGE plugins and their sequence functions. Nothing vendor-specific
(scanner-side files, product limits or tables), no coil model of a specific product,
no unpublished project material, no data files or credentials.

Plugins follow pulserver's rules (its `AGENTS.md`): `evaluate()` designs one
repetition and counts the rest, never the whole scan; comments describe the code as
it is, never its history.

## Rule 1: use bartorch and blochsim, never reimplement them

Before writing any numerical routine (an FFT, a solver, an encoding operator, a NUFFT,
coil compression, coil maps, GRAPPA or SPIRiT, partial Fourier, wavelets, a Bloch or
EPG simulation, a dictionary or subspace, a fit), search the bartorch and blochsim
APIs and call what is there. BART runs only through bartorch's Python API. A missing
routine goes upstream to bartorch or blochsim first. Every report names the bartorch
and blochsim calls the work used.

## Build and test

```bash
pip install -e .[dev]
ruff format --check . && ruff check .
pytest -q
```
