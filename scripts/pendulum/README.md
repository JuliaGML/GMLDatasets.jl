# The pendulum scripts

`train_sae.jl` and `plot_dataset.jl` train a symplectic autoencoder on the pendulum data set and draw
that data set; see the [top-level README](../../README.md). The other scripts here train symplectic
autoencoders (SAEs) and left-inverse SAEs by vector-field learning and evaluate their reduced models.
Everything runs in the `scripts/` environment, from the repository root.

## Vector-field learning

The data are states `x` of the pendulum on the solution manifold `𝓜 ⊂ ℝ⁴`, the lift
`q = (sin θ, cos θ)`, `p = p_θ (cos θ, -sin θ)` of `angular_to_euclidean`, on which
`H(q, p) = |p|²/2 + q₂` is the pendulum's energy `p_θ²/2 + cos θ`, and the pendulum's vector field
`X(x)` there. With encoder `Ψ^enc: ℝ⁴ → ℝ²` and decoder `Ψ^dec: ℝ² → ℝ⁴`, the loss is the relative
reconstruction error of `Ψ^dec∘Ψ^enc`, optionally the relative error of `H∘Ψ^dec∘Ψ^enc` against `H`,
and `λ` times the relative error of the reduced vector field `𝕁₂∇(H∘Ψ^dec)` at `ξ = Ψ^enc(x)` against
the pushed-forward one, `∇Ψ^enc(x) X(x)`. The norms are over the batch, and both derivatives are
central differences.

| file | what it is |
|:--|:--|
| `fit_vector_field.jl` | trains an SAE or a left-inverse SAE with this loss; settings by environment variables, listed in its header; writes the weights, the loss history and the settings to one HDF5 file |
| `evaluate_losses.jl` | the three errors that `fit_vector_field.jl` prints after training (reconstruction, vector field, energy), for a trained network, without training |
| `plot_vector_field.jl` | evaluates a network: reduced orbits from encoded states, their periods, `H∘Ψ^dec` along them, their θ-winding, distances from `𝓜`, enclosed areas against the action, the critical points of `H∘Ψ^dec` and the separatrix; draws the latent plane into PNGs and, with `FIGURE`, into one figure at a printed width of 455 pt |
| `pendulum_common.jl` | pendulum level sets, actions, periods, enclosed areas and the distance from `𝓜`, for `plot_vector_field.jl` |
| `weights/vector_field/` | the starting weights and the runs below; each run records its settings, its starting weights (`init`) and its loss history |

The loss is `VectorFieldLoss` of `fit_vector_field.jl`: `LatentVectorFieldLoss` of
GeometricMachineLearning
([JuliaGNI/GeometricMachineLearning.jl#338](https://github.com/JuliaGNI/GeometricMachineLearning.jl/pull/338),
commit `e262d11c`) as the runs
were trained with it. The released `LatentVectorFieldLoss` has other terms: root-mean-square errors
with fixed scales, the energy term against a reference state, and another finite-difference step. It
would give other numbers, and other networks, so the copy stays.

## The runs

The SAE is `SymplecticAutoencoder(4, 2; n_encoder_blocks = 2, n_decoder_blocks = 2,
n_encoder_layers = 10, n_decoder_layers = 20, n_decoder_output_layers = 10, sympnet_upscale = 20)`,
4402 parameters (counted as GeometricMachineLearning's `parameterlength` does, the lift by the
dimension of its Stiefel manifold). `weights/vector_field/sae_reconstruction.h5` holds such an SAE
trained on reconstruction alone (`Float32`, no settings recorded); every run here starts from its
decoder.

A left-inverse SAE (`LeftInverseSymplecticAutoencoder`, `ARCH=leftinverse`) has only a decoder; its
encoder is the decoder's left inverse, so its weights are the decoder's. Four of them went through the
same chain:

| name | settings | parameters |
|:--|:--|:--|
| `half` | `LI_LAYERS=20 LI_AMBIENT=10`: the SAE's decoder, 20 gradient layers on ℝ², the lift, 10 on ℝ⁴ | 2801 |
| `wide` | `half` with every gradient layer upscaled 31 instead of 20 times, `LI_UPSCALE=31` | 4341 |
| `biorthogonal_half` | `half` with a biorthogonal lift (`BiorthogonalPSDLayer`), `BIORTHOGONAL=true` | 2803 |
| `biorthogonal_wide` | `wide` with a biorthogonal lift | 4343 |

Each chain has four stages on `𝓜⁻` (the librating states, the separatrix and the rotating states with
`p_θ < 0`), each of 2000 epochs on 6000 states, 85% with `H` uniform in `[-0.9, 3]` and 15% on the
separatrix, `λ = 1`, batch size 512 and Adam with a learning rate decaying from `1e-3` to `1e-5`;
each stage continues from the weights of the previous one. With `<name>` one of the four names,
the files are

| file | loss terms | sampling | starts from |
|:--|:--|:--|:--|
| `Mminus_-0.9_3.0_leftinverse_<name>_warm.h5` | reconstruction, vector field | uniform in θ | the decoder of `sae_reconstruction.h5` |
| `Mminus_-0.9_3.0_leftinverse_<name>_time_from_warm.h5` | reconstruction, vector field | uniform in time | `…_warm.h5` |
| `Mminus_-0.9_3.0_leftinverse_<name>_time_energy.h5` | energy, vector field | uniform in time | `…_time_from_warm.h5` |
| `Mminus_-0.9_3.0_leftinverse_<name>_time_energy_rec.h5` | reconstruction, energy, vector field | uniform in time | `…_time_energy.h5` |

The first stage copies the SAE's decoder layer by layer; `wide` takes it into the first rows of
every widened gradient layer and starts the added rows with scale zero, so that it starts from that
decoder too. The weight `A` of that decoder's lift is off the Stiefel manifold, `|AᵀA - I| ≈ 9e-5`
(a `Float32` file), and the left inverse needs `AᵀA = I` to machine precision, so the copy replaces
`A` by its polar factor `U`; a biorthogonal lift starts at `(U, U)`.

The last stage of `wide` diverged, its loss from a minimum of 1.24 to 15.0
(`…_leftinverse_wide_time_energy_rec.h5`); it was run again from the same `…_time_energy.h5` with
`SEED=2` into `…_leftinverse_wide_time_energy_rec_seed2.h5`, the final network of `wide`. In
`biorthogonal_half` the loss rose in the first two stages (to 1.86 from a minimum of 0.83, to 2.68
from 2.00), in `biorthogonal_wide` in the first stage (to 6.98 from a minimum of 0.98).

The `init` attribute of each file names the file it started from in this directory.

### Training

```sh
W=scripts/pendulum/weights/vector_field
fit() { julia --startup-file=no --project=scripts scripts/pendulum/fit_vector_field.jl; }
export DATA=Mminus HMIN=-0.9 HMAX=3 NPOINTS=6000 EPOCHS=2000
export ARCH=leftinverse LI_LAYERS=20 LI_AMBIENT=10   # half
N=Mminus_-0.9_3.0_leftinverse_half
INIT=$W/sae_reconstruction.h5 OUT=$W/${N}_warm.h5 fit
SAMPLING=time INIT=$W/${N}_warm.h5 OUT=$W/${N}_time_from_warm.h5 fit
SAMPLING=time RECONSTRUCTION=false ENERGY=true \
  INIT=$W/${N}_time_from_warm.h5 OUT=$W/${N}_time_energy.h5 fit
SAMPLING=time ENERGY=true \
  INIT=$W/${N}_time_energy.h5 OUT=$W/${N}_time_energy_rec.h5 fit
```

For `wide` add `LI_UPSCALE=31`, for the biorthogonal lift `BIORTHOGONAL=true`, with the name in `N`;
the rerun of the last stage of `wide` is that stage with `SEED=2` and
`OUT=$W/${N}_time_energy_rec_seed2.h5`. `ARCH=sae` (the default) trains the SAE itself.

The chains of `wide`, `biorthogonal_half` and `biorthogonal_wide` ran with GeometricMachineLearning
0.10.1 and GeometricOptimizers 0.10.1; that of `half` ran before the release of 0.10.1, from
GeometricMachineLearning's main branch with
[JuliaGNI/GeometricMachineLearning.jl#338](https://github.com/JuliaGNI/GeometricMachineLearning.jl/pull/338) merged, with the
same optimizer. GeometricOptimizers 0.10.1 does not contain
[JuliaGNI/GeometricOptimizers.jl#203](https://github.com/JuliaGNI/GeometricOptimizers.jl/pull/203),
so Adam's step on the biorthogonal lift need not lower the loss. `scripts/Project.toml` admits later 0.10 releases of GeometricOptimizers; to train as the
runs here were trained, hold it at 0.10.1:

```sh
julia --project=scripts -e 'using Pkg; Pkg.add(name = "GeometricOptimizers", version = "0.10.1")'
```

and keep that change out of commits.

### The errors

`evaluate_losses.jl` runs `fit_vector_field.jl` up to its training call, so on the same 6000 seeded
states, and prints the three errors of the network in `INIT`:

```sh
W=scripts/pendulum/weights/vector_field
export DATA=Mminus HMIN=-0.9 HMAX=3 NPOINTS=6000 SAMPLING=time ENERGY=true OUT=/dev/null
export ARCH=leftinverse LI_LAYERS=20 LI_AMBIENT=10
ev() { julia --startup-file=no --project=scripts scripts/pendulum/evaluate_losses.jl; }
INIT=$W/Mminus_-0.9_3.0_leftinverse_half_time_energy_rec.h5 ev
LI_UPSCALE=31 INIT=$W/Mminus_-0.9_3.0_leftinverse_wide_time_energy_rec_seed2.h5 ev
BIORTHOGONAL=true INIT=$W/Mminus_-0.9_3.0_leftinverse_biorthogonal_half_time_energy_rec.h5 ev
BIORTHOGONAL=true LI_UPSCALE=31 INIT=$W/Mminus_-0.9_3.0_leftinverse_biorthogonal_wide_time_energy_rec.h5 ev
```

| network | reconstruction | vector field | energy |
|:--|:--|:--|:--|
| `half` | 0.3876 | 0.0075 | 0.1025 |
| `wide` (`SEED=2`) | 0.3071 | 0.0213 | 0.1547 |
| `biorthogonal_half` | 0.4212 | 0.0049 | 0.0896 |
| `biorthogonal_wide` | 0.8993 | 0.2889 | 0.7619 |

## The latent plane

`plot_vector_field.jl` reads the architecture and the layer numbers from the file. Without `FIGURE`
it integrates the reduced orbits from the encoded states of seven pendulum energies, prints what it
finds and writes `latent_dynamics_vf$TAG.png` (with `SPLIT`, also `…_energy.png` and `…_full.png`)
into `OUTDIR`, by default the directory it is run from:

```sh
VF_WEIGHTS=scripts/pendulum/weights/vector_field/Mminus_-0.9_3.0_leftinverse_half_time_energy_rec.h5 TAG=_half \
  julia --startup-file=no --project=scripts scripts/pendulum/plot_vector_field.jl
```

The reduced orbits are integrated with the implicit midpoint rule. Its step is halved from
`dt = 0.002` until `H∘Ψ^dec` varies by at most `TOL = 1e-3` along the orbit, down to `dt/MAX_K`
(default 256). An orbit that misses `TOL` at `dt/MAX_K` stops the script; `FINEST=1` keeps it
instead, at `dt/MAX_K`, and prints how far `H∘Ψ^dec` varies along it; `K0` starts the halving at
`dt/K0`. Some orbits of the left-inverse SAEs need `dt/256` and take up to about two hours.
`MAX_K=1 FINEST=1` integrates every orbit once, at `dt`, as a quick look whose orbits need not be
resolved; for `half` it takes under three minutes.

`FIGURE` (a path) draws the latent plane at a printed width of 455 pt, with `SPLIT` and `LOBE`, and
integrates only the orbits it draws. For a network whose `H∘Ψ^dec` has no separatrix, which holds for
the four networks here, (a) shows the level sets of `H∘Ψ^dec` through the encoded states of the
orbits and the reduced orbits from them; an orbit that does not return, leaves its level or jumps is
drawn up to that point, which a small black + marks. `ZOOMS` gives the windows that (b), (c) magnify;
the last panel is the area of the largest closed level-set loop against the level (blue below
`H = 1`, orange above). `ORBITS` (a directory) caches each reduced orbit in
`<weights>_H=<H>_TOL=<TOL>.h5`, so that a second run, for instance with other `ZOOMS`, integrates
nothing. For `half`:

```sh
FIGURE=latent_half.pdf LOBE=1 SPLIT=1 SPLIT_H=-0.5,0.9,1.18,1.26,2 \
  ZOOMS='-104,-99,2.5,6.5;-17.5,-10.5,-6.2,-2.6' ORBITS=orbits \
  VF_WEIGHTS=scripts/pendulum/weights/vector_field/Mminus_-0.9_3.0_leftinverse_half_time_energy_rec.h5 TAG=_half \
  julia --startup-file=no --project=scripts scripts/pendulum/plot_vector_field.jl
```

and for `wide`, `FIGURE=latent_wide.pdf`, `ZOOMS='141,152,0.5,8;110,153,-1.2,1'`,
`…_leftinverse_wide_time_energy_rec_seed2.h5` and `TAG=_wide`. Three orbits of these networks miss
`TOL` at `dt/256` and need `K0=256 MAX_K=256 FINEST=1`: that of `wide` from `H = 2` (`H∘Ψ^dec`
varies by 0.017 along it) and those of `biorthogonal_wide` from `H = -0.5` and `H = 0.9` (210 and
108), which do not return.

For an SAE whose `H∘Ψ^dec` has a separatrix, `FIGURE` draws the separatrix, its lobe and a small
well of `H∘Ψ^dec` instead; `SPLIT_LEVELS` adds the reduced orbits on given levels of `H∘Ψ^dec`, and
`WELL` sets the window of the well, which by default is that of the SAE trained by this chain.
