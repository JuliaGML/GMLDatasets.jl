# Known issues

### K1 · The `DataLoader` constructor for labelled images is type piracy

- **location:** `src/data_loader.jl:28`
- **evidence:** `Aqua.test_piracies(GMLDatasets)` fails with one result; `test/quality/aqua.jl` marks
  it `broken = true`. The method adds to `DataLoader`, which `ReducedComplexityModeling` owns and
  `GeometricMachineLearning` re-exports, for argument types that this package does not own.
- **kind:** defect
- **found:** issue #29, part M29 of the test-suite migration

### K7 · On Julia pre and nightly the testset "Pendulum dataset" does not finish within the two-hour job limit

- **location:** `test/runtests.jl:10`
- **evidence:** CI run 47919173545 on `main` (2d5a9a5). On Julia 1.14.0-beta2 (job "Julia pre") and
  1.15.0-DEV (job "Julia nightly") the testsets "Aqua", "MNIST utilities and the classification
  DataLoader", "IDX reader" and "Docstrings" pass within 40 s of "Running tests...". The next testset,
  "Pendulum dataset" (`test/pendulum.jl`), prints no summary, and GitHub cancels the test step at
  2 h (`duration_ms=7197096` on pre). On Julia 1.13.4 (job "Julia 1 - ubuntu-latest") the same
  testset passes in 42.4 s and the whole test step takes 2 min 20 s. The log shows no output after
  "Docstrings", so the testset inside `test/pendulum.jl` that stalls is not known.
- **kind:** defect
- **found:** 2026-12-08, CI run 47919173545 on `main` and run 47930908383 on pull request #63

## Scripts

### K4 · Four MNIST scripts outside the revision harness use an API that GeometricOptimizers 0.9 and 0.10 do not define

- **location:** `scripts/geometric_optimizers/mnist.jl:401`, `mnist_cuda.jl:828`, `mnist_metal.jl:569`,
  `mnist_metal_short.jl:576`
- **evidence:** the four scripts call `Adam(T)` and `MomentumMethod(momentum_coefficient)`;
  GeometricOptimizers 0.9 and 0.10 define only `Adam(; β₁, β₂, δ)` and `MomentumMethod(; α)`. The
  scripts environment takes GeometricOptimizers 0.10, so each script stops at its first such call. The
  harness scripts are ported.
- **kind:** defect
- **found:** 2026-10-23, in the port of the revision harness to GeometricOptimizers 0.9

### K5 · On a CUDA host the environment preflight stops, and the pendulum stage cannot run, because the gradient of a device-resident point arrives on the host

- **location:** `scripts/revision/check_environment.jl:62`
- **evidence:** the preflight calls `rgrad(Y, randn(Float32, 4, 2))` at a `StiefelManifold` on the
  device. GeometricOptimizers 0.9 and 0.10 check the backends there (`_check_gradient_backend`) and raise
  `ArgumentError: mixed backends`, where 0.8 moved the gradient across with a temporary
  `_match_backend`. The pendulum trainer passes Zygote's gradient through GML's `train!` to the
  optimizer step, and that gradient is on the host for device parameters (GML #258, AbstractNeuralNetworks
  #39, both open). Shown with a fake GPU backend on GeometricOptimizers 0.9.0; not run on a CUDA
  device. The image stages keep their parameters on the host and are unaffected.
- **kind:** upstream
- **found:** 2026-10-23, in the port of the revision harness to GeometricOptimizers 0.9
