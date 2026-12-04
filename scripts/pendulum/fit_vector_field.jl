# Train a SymplecticAutoencoder (the SAE), or with ARCH=leftinverse the left-inverse SAE with the same
# decoder, with a latent vector-field loss on states of 𝓜
# (one rotating family, or 𝓜⁻; DATA below): the reconstruction error plus λ times the error of the reduced vector
# field 𝕁₂∇_ξ(H∘Ψ^dec) at ξ = Ψ^enc(x) against the pendulum's vector field pushed forward by the
# encoder, ∇Ψ^enc(x) X(x), with X the pendulum's vector field on 𝓜. No target decoder: the data are
# states on 𝓜 and the vector field there.
#
# The loss is VectorFieldLoss below: GeometricMachineLearning's LatentVectorFieldLoss as the runs in
# weights/vector_field/ were trained with it, before its release changed its terms. Run from the
# repository root, in the scripts environment:
#
#   julia --project=scripts scripts/pendulum/fit_vector_field.jl
#
# README.md gives the settings and the commands of the runs.
#
# Environment:
#   DATA (rotating)       rotating: one rotating family, θ uniform on the circle, H uniform in
#                         [HMIN, HMAX] (default 1.2, 3), p_θ = -√(2(H - cos θ)) < 0 (θ decreasing;
#                         HMIN > 1 keeps it away from the separatrix);
#                         Mminus: 𝓜⁻, libration, the separatrix and the
#                         rotating branch with p_θ < 0: H uniform in [HMIN, HMAX] (default -0.9, 3),
#                         θ on the arc cos θ ≤ H with either sign of p_θ for H < 1, θ on the circle
#                         with p_θ < 0 for H > 1, and a fraction SEPFRAC (0.15) of the points on the
#                         separatrix H = 1, both branches
#   SAMPLING (angle)      angle: θ uniform along each orbit; time: uniform in time along each orbit
#                         (the separatrix points keep θ uniform)
#   NROT (0)              further states on the rotating branch, H uniform in [1, HMAX]
#   RECONSTRUCTION (true) false: the vector-field term alone (no reconstruction term)
#   ENERGY (false)        true: add the relative error of H∘Ψ^dec∘Ψ^enc against H
#   NPOINTS (4000), EPOCHS (1000), LAMBDA (1), BATCH (512), SEED (1)
#   ARCH (sae)            sae: the SAE, sae_arch below; leftinverse: the left-inverse SAE
#                         (LeftInverseSymplecticAutoencoder) with
#                         the SAE's decoder (2 blocks, 20 gradient layers ℝ² → ℝ², the
#                         lift to ℝ⁴, 10 output layers, upscale 20, tanh); its encoder is the decoder's
#                         left inverse and has no weights of its own
#   LI_LAYERS (20), LI_AMBIENT (10)
#                         ARCH=leftinverse: the gradient layers before the lift and after it (n_layers,
#                         n_ambient_layers); 20, 20 has the SAE's number of parameters (4401
#                         against 4402 by parameterlength, the encoder's 10 layers on ℝ⁴ added after the
#                         lift)
#   LI_UPSCALE (20)       ARCH=leftinverse: the upscaling factor of every gradient layer (sympnet_upscale);
#                         31 gives LI_LAYERS = 20, LI_AMBIENT = 10 4341 parameters, against the SAE's
#                         4402. Copied from a narrower layer, a gradient layer takes its rows
#                         first; the further rows keep their random weights and biases with scale zero,
#                         so that the layer is the copied one
#   BIORTHOGONAL (false)  ARCH=leftinverse: true makes the lift a BiorthogonalPSDLayer, (Φ, Ψ) with ΨᵀΦ = I,
#                         in place of the PSDLayer; the first stage starts it at (U, U), U the polar
#                         factor of the Stiefel weight of INIT's lift, so that it starts where the
#                         Stiefel runs started
#   INIT                 weights to start from (e.g. weights/vector_field/sae_reconstruction.h5), converted to
#                         Float64; by default a random initialisation. With ARCH=leftinverse and a file of
#                         the SAE (no `architecture` attribute), only its
#                         decoder weights are copied, layer by layer into the leading layers before and
#                         after the lift; the further layers keep their random weights and biases with
#                         scale zero, the identity, so that the network starts from that decoder; the
#                         lift's weight is projected onto the Stiefel manifold (see below)
#   OUT                   where to write the weights; the file also holds the loss history and settings
using GeometricMachineLearning, LinearAlgebra, Printf, HDF5
import Random

# LatentVectorFieldLoss of GeometricMachineLearning e262d11c, with which the runs in weights/vector_field/
# were trained; 0.10.1 makes its vector-field and energy terms root-mean-square errors with fixed scales,
# the energy term against a reference state, and its step cbrt(eps). With ξ = Ψ^enc(x), it is the
# relative reconstruction error, with ENERGY the relative energy error ‖H(Ψ^dec(ξ)) - H(x)‖/‖H(x)‖, and λ
# times the relative error of 𝕁₂∇_ξ(H∘Ψ^dec)(ξ) against ∇Ψ^enc(x)X(x); the norms are over the batch, and
# both derivatives are central differences with step h.
struct VectorFieldLoss{HT} <: GeometricMachineLearning.NetworkLoss
    hamiltonian::HT
    λ::Float64
    h::Float64
    reconstruction::Bool
    energy::Bool
    n_encoder_layers::Int   # where the encoder ends in the chain of an SAE; a left-inverse SAE splits itself
end
function VectorFieldLoss(
        arch, hamiltonian; λ = 1, h = 1e-4, reconstruction = true, energy = false)
    N = arch isa GeometricMachineLearning.LeftInverseSymplecticAutoencoder ? 0 :
        length(GeometricMachineLearning.encoder_model(arch).layers)
    VectorFieldLoss(hamiltonian, Float64(λ), Float64(h), reconstruction, energy, N)
end
# the relative error, and the absolute one where the target vanishes
function relative_error(prediction, target)
    (n = norm(target); iszero(n) ? norm(prediction) : norm(prediction - target) / n)
end
function split_autoencoder(loss::VectorFieldLoss, model::Chain, ps)
    N, M, vals = loss.n_encoder_layers, length(model.layers), values(ps)
    (Chain(ntuple(i -> model.layers[i], N)...), ntuple(i -> vals[i], N),
        Chain(ntuple(i -> model.layers[N + i], M - N)...), ntuple(i -> vals[N + i], M - N))
end
# the encoder of a left-inverse SAE takes the reversed parameter tree, as in its forward pass
function split_autoencoder(::VectorFieldLoss, model::GeometricMachineLearning.LeftInverseAutoencoderLayer, ps)
    (Chain(model.encoder_layers...), GeometricMachineLearning._reverse_params(ps),
        Chain(model.decoder_layers...), ps)
end
# ∇_ξ(H∘Ψ^dec) for each column of ξ; the shift is a column broadcast, built without mutation for Zygote
function latent_hamiltonian_gradient(loss::VectorFieldLoss, dec, ps_dec, ξ::AbstractMatrix)
    n = size(ξ, 1)
    h = convert(eltype(ξ), loss.h)
    rows = map(1:n) do i
        δ = map(j -> j == i ? h : zero(h), 1:n)
        reshape(
            (loss.hamiltonian(dec(ξ .+ δ, ps_dec)) .-
             loss.hamiltonian(dec(ξ .- δ, ps_dec))) ./ (2h), 1, :)
    end
    reduce(vcat, rows)
end
function poisson_latent(g::AbstractMatrix)
    (n = size(g, 1) ÷ 2; vcat(g[(n + 1):end, :], -g[1:n, :]))
end   # 𝕁₂ₙ g
const Autoencoder = Union{Chain, GeometricMachineLearning.LeftInverseAutoencoderLayer}
function (loss::VectorFieldLoss)(model::Autoencoder, ps, input::AbstractMatrix, output::AbstractMatrix)
    enc, ps_enc, dec, ps_dec = split_autoencoder(loss, model, ps)
    h = convert(eltype(input), loss.h)
    ξ = enc(input, ps_enc)
    decoded = dec(ξ, ps_dec)
    reconstruction_error = loss.reconstruction ? relative_error(decoded, input) :
                           zero(eltype(input))
    energy_error = loss.energy ?
                   relative_error(loss.hamiltonian(decoded), loss.hamiltonian(input)) :
                   zero(eltype(input))
    pushed_forward = (enc(input .+ h .* output, ps_enc) .-
                      enc(input .- h .* output, ps_enc)) ./ (2h)
    reduced = poisson_latent(latent_hamiltonian_gradient(loss, dec, ps_dec, ξ))
    reconstruction_error + energy_error + loss.λ * relative_error(reduced, pushed_forward)
end
# a DataLoader of an input and an output matrix holds them as tensors with a trailing dimension of one
function (loss::VectorFieldLoss)(model::Autoencoder, ps, input::AbstractArray{T, 3},
        output::AbstractArray{T, 3}) where {T}
    loss(model, ps, reshape(input, size(input, 1), :), reshape(output, size(output, 1), :))
end

const DATA = get(ENV, "DATA", "rotating")
const HMIN = parse(Float64, get(ENV, "HMIN", DATA == "Mminus" ? "-0.9" : "1.2"))
const HMAX = parse(Float64, get(ENV, "HMAX", "3.0"))
const SEPFRAC = parse(Float64, get(ENV, "SEPFRAC", "0.15"))
const SAMPLING = get(ENV, "SAMPLING", "angle")
const NROT = parse(Int, get(ENV, "NROT", "0"))
const RECONSTRUCTION = get(ENV, "RECONSTRUCTION", "true") == "true"
const ENERGY = get(ENV, "ENERGY", "false") == "true"
const NPOINTS = parse(Int, get(ENV, "NPOINTS", "4000"))
const EPOCHS = parse(Int, get(ENV, "EPOCHS", "1000"))
const LAMBDA = parse(Float64, get(ENV, "LAMBDA", "1.0"))
const BATCH = parse(Int, get(ENV, "BATCH", "512"))
const OUT = get(ENV,
    "OUT",
    joinpath(@__DIR__,
        "weights",
        "vector_field",
        "$(DATA)_$(HMIN)_$(HMAX)$(SAMPLING == "time" ? "_time" : "")$(haskey(ENV, "INIT") ? "_warm" : "").h5"))
Random.seed!(parse(Int, get(ENV, "SEED", "1")))

# H(q, p) = |p|²/2 + q₂ on ℝ⁴; 𝓜 is the lift q = (sin θ, cos θ), p = p_θ (cos θ, -sin θ) of
# GMLDatasets.angular_to_euclidean, on which H = p_θ²/2 + cos θ.
Hmat(X) = vec(sum(abs2, X[3:4, :]; dims = 1)) ./ 2 .+ X[2, :]
# A state on the orbit of energy H (p_θ < 0 if rotating), as (θ, sign of p_θ). SAMPLING = angle: θ
# uniform on the orbit. SAMPLING = time: uniform in time along the orbit, density ∝ dt = dθ/|p_θ|, the
# distribution of the pendulum's own trajectories; a near-separatrix orbit then puts most of its
# points near the unstable equilibrium, and a librating one more near its turning points.
function state(H)
    if SAMPLING == "time"
        if H >= 1                                     # accept θ with probability min|p_θ| / |p_θ(θ)|
            while true
                θ = 2π * rand()
                rand() < sqrt(2 * (H - 1)) / sqrt(2 * (H - cos(θ))) && return (θ, -1)
            end
        end
        # θ = π + (π - a) sin s; dt ∝ |cos s| / |p_θ| ds, bounded at the turning points
        a = acos(H)
        θof(s) = π + (π - a) * sin(s)
        w(s) = abs(cos(s)) / sqrt(max(2 * (H - cos(θof(s))), eps()))
        wmax = 1.05 * maximum(w, range(0, 2π; length = 401))
        while true
            s = 2π * rand()
            rand() * wmax < w(s) && return (θof(s), cos(s) > 0 ? 1 : -1)
        end
    end
    H >= 1 && return (2π * rand(), -1)
    a = acos(H)                                       # cos θ ≤ H on θ ∈ [a, 2π - a]
    (a + (2π - 2a) * rand(), rand(Bool) ? 1 : -1)
end
E = DATA == "Mminus" ?
    [rand() < SEPFRAC ? 1.0 : HMIN + (HMAX - HMIN) * rand() for _ in 1:NPOINTS] :
    HMIN .+ (HMAX - HMIN) .* rand(NPOINTS)
# NROT further states on the rotating branch, H uniform in [1, HMAX]
E = vcat(E, 1 .+ (HMAX - 1) .* rand(NROT))
θσ = [DATA == "Mminus" ? (H == 1 ? (2π * rand(), rand(Bool) ? 1 : -1) : state(H)) :
      (2π * rand(), -1) for H in E]
θ = first.(θσ)
pθ = last.(θσ) .* sqrt.(max.(2 .* (E .- cos.(θ)), 0))
X = permutedims(hcat(sin.(θ), cos.(θ), pθ .* cos.(θ), -pθ .* sin.(θ)))
maximum(abs.(Hmat(X) .- max.(E, cos.(θ)))) < 1e-12 ||
    error("a sampled state misses its energy")
# The pendulum's vector field on 𝓜, θ̇ = p_θ, ṗ_θ = sin θ, lifted: not 𝕁₄∇H of ℝ⁴, which is free fall
# and not tangent to 𝓜, so that its push-forward would see the encoder's derivatives off 𝓜.
θdot = pθ;
pdot = sin.(θ)
V = permutedims(hcat(cos.(θ) .* θdot, -sin.(θ) .* θdot,
    pdot .* cos.(θ) .- pθ .* sin.(θ) .* θdot, -pdot .* sin.(θ) .- pθ .* cos.(θ) .* θdot))

const ARCH = get(ENV, "ARCH", "sae")
ARCH in ("sae", "leftinverse") || error("ARCH is sae or leftinverse, not $(ARCH)")
sae_arch = SymplecticAutoencoder(
    4, 2; n_encoder_blocks = 2, n_decoder_blocks = 2, n_encoder_layers = 10,
    n_decoder_layers = 20, n_decoder_output_layers = 10, sympnet_upscale = 20)
const LI_LAYERS = parse(Int, get(ENV, "LI_LAYERS", "20"))
const LI_AMBIENT = parse(Int, get(ENV, "LI_AMBIENT", "10"))
const BIORTHOGONAL = get(ENV, "BIORTHOGONAL", "false") == "true"
BIORTHOGONAL && ARCH != "leftinverse" && error("BIORTHOGONAL=true needs ARCH=leftinverse")
const LI_UPSCALE = parse(Int, get(ENV, "LI_UPSCALE", "20"))
LI_UPSCALE != 20 && ARCH != "leftinverse" && error("LI_UPSCALE needs ARCH=leftinverse")
arch = ARCH == "sae" ? sae_arch :
       LeftInverseSymplecticAutoencoder(
    4, 2; n_blocks = 2, n_layers = LI_LAYERS, n_ambient_layers = LI_AMBIENT,
    sympnet_upscale = LI_UPSCALE, activation = tanh,
    (BIORTHOGONAL ? (; biorthogonal = true) : (;))...)
nn = NeuralNetwork(arch, CPU(), Float64)
# copyto! of arrays of another size copies as many entries as fit, so the sizes are checked
function copy_params!(d::AbstractArray, s::AbstractArray)
    size(d) == size(s) ||
        error("a $(join(size(s), '×')) parameter does not fit into a $(join(size(d), '×')) one")
    copyto!(d, s)
end
# the Stiefel weight U of the SAE's lift into a biorthogonal lift: (Φ, Ψ) = (U, U), the PSDLayer it starts as
function copy_params!(d::GeometricMachineLearning.BiorthogonalManifold,
        s::GeometricMachineLearning.StiefelManifold)
    copy_params!(parent(d), hcat(Matrix(s), Matrix(s)))
end
# by name, layers and the parameters of a layer alike (a loaded file sorts the latter); a missing or extra
# name would otherwise leave layers at their initial weights or drop layers of the file
function copy_params!(d::Union{NamedTuple, GeometricMachineLearning.NetworkParameters},
        s::Union{NamedTuple, GeometricMachineLearning.NetworkParameters})
    Set(keys(d)) == Set(keys(s)) ||
        error("the network has the parameters $(sort(collect(keys(d)))), the file $(sort(collect(keys(s)))): check ARCH, LI_LAYERS, LI_AMBIENT")
    foreach(k -> copy_params!(d[k], s[k]), keys(d))
end
# a gradient layer (weight K, bias b, scale a) into a wider one: its rows first, the further rows with scale
# zero, which leaves the layer x ↦ x + Kᵀ(a ⊙ σ(Kx + b)) as it was; any other layer as copy_params!
function copy_widened!(d::NamedTuple, s::NamedTuple)
    Set(keys(d)) == Set((:weight, :bias, :scale)) == Set(keys(s)) ||
        return copy_params!(d, s)
    m, k = size(s.weight)
    size(d.weight, 1) >= m && size(d.weight, 2) == k ||
        error("a $(m)×$(k) gradient layer does not fit into a $(join(size(d.weight), '×')) one")
    copyto!(view(d.weight, 1:m, :), s.weight)
    copyto!(view(d.bias, 1:m), s.bias)
    copyto!(view(d.scale, 1:m), s.scale)
    fill!(view(d.scale, (m + 1):length(d.scale)), 0)
    d
end
copy_widened!(d, s) = copy_params!(d, s)
if haskey(ENV, "INIT")
    init_arch = HDF5.h5open(
        f -> haskey(HDF5.attributes(f), "architecture") ?
             read(HDF5.attributes(f)["architecture"]) : "sae",
        ENV["INIT"])
    if ARCH == "leftinverse" && init_arch == "sae"
        # the SAE's decoder, whose layers are L1-L20 (ℝ²), L21 (the lift), L22-L31 (ℝ⁴);
        # the left-inverse SAE's parameters are its decoder's, L1-L$(LI_LAYERS), the lift, then the rest
        LI_LAYERS >= 20 && LI_AMBIENT >= 10 ||
            error("the SAE's decoder does not fit into LI_LAYERS = $(LI_LAYERS), LI_AMBIENT = $(LI_AMBIENT)")
        ps, ps0 = GeometricMachineLearning.params(nn),
        GeometricMachineLearning.params(decoder(load(NeuralNetwork, ENV["INIT"], sae_arch)))
        target(i) = Symbol("L", i <= 20 ? i : i - 20 + LI_LAYERS)
        foreach(i -> copy_widened!(ps[target(i)], ps0[Symbol("L", i)]), 1:31)
        copied = Set(target.(1:31))
        foreach(k -> k in copied || fill!(ps[k].scale, 0), keys(ps))
    else
        init_arch == ARCH || error("INIT holds a $(init_arch) network, not a $(ARCH) one")
        init_biorthogonal = HDF5.h5open(
            f -> haskey(HDF5.attributes(f), "biorthogonal") &&
                 read(HDF5.attributes(f)["biorthogonal"]),
            ENV["INIT"])
        init_biorthogonal == BIORTHOGONAL ||
            error("INIT holds a left-inverse SAE with $(init_biorthogonal ? "a biorthogonal" : "a Stiefel") lift; set BIORTHOGONAL=$(init_biorthogonal)")
        # load(NeuralNetwork, file, arch) builds Chain(arch), which the left-inverse SAE does not have:
        # its parameters are read alone
        copy_params!(GeometricMachineLearning.params(nn),
            ARCH == "sae" ?
            GeometricMachineLearning.params(load(NeuralNetwork, ENV["INIT"], arch)) :
            load(GeometricMachineLearning.NetworkParameters, ENV["INIT"]))
    end
    # The left inverse needs the lift's weight A on the Stiefel manifold, AᵀA = I, to machine precision;
    # the decoder of sae_reconstruction.h5 (Float32) is off by |AᵀA - I| ≈ 9e-5, which the 20 layers
    # on ℝ² amplify to an error of Ψ^enc∘Ψ^dec of order 0.1. Its polar factor U Vᵀ replaces it.
    # A biorthogonal lift copied from that decoder becomes (U, U) with U the polar factor of its Φ = Ψ; a
    # later stage keeps its trained pair.
    if ARCH == "leftinverse"
        for l in values(GeometricMachineLearning.params(nn))
            if init_arch == "sae" && l isa NamedTuple && haskey(l, :weight) &&
               l.weight isa GeometricMachineLearning.BiorthogonalManifold
                B = parent(l.weight)
                n = size(B, 2) ÷ 2
                F = svd(B[:, 1:n])
                U = F.U * F.Vt
                copyto!(B, hcat(U, U))
                @printf("biorthogonal lift set to (U, U), U the polar factor: |ΨᵀΦ - I| = %.1e\n",
                    norm(B[:, (n + 1):end]' * B[:, 1:n] - I))
            end
            l isa NamedTuple && haskey(l, :weight) &&
            l.weight isa GeometricMachineLearning.StiefelManifold || continue
            F = svd(Matrix(l.weight))
            copyto!(l.weight.A, F.U * F.Vt)
            @printf("lift projected onto the Stiefel manifold: |AᵀA - I| = %.1e\n",
                norm(Matrix(l.weight)' * Matrix(l.weight) - I))
        end
    end
end
loss = VectorFieldLoss(
    arch, Hmat; λ = LAMBDA, reconstruction = RECONSTRUCTION, energy = ENERGY)
reconstruction = VectorFieldLoss(arch, Hmat; λ = 0)
dl = DataLoader(X, V; suppress_info = true)
steps = EPOCHS * ceil(Int, size(X, 2) / BATCH)
# Adam with decay, as the runs were trained (the SAE's through the Optimizer of the branch of
# JuliaGNI/GeometricMachineLearning.jl#338)
function train()
    o = TrainingOptimizer(GeometricMachineLearning.params(nn);
        AdamOptimizerWithDecay(steps; η₁ = 1e-3, η₂ = 1e-5)...)
    train!(nn, o, dl, Batch(BATCH), EPOCHS; loss, show_progress = false)
end
@printf("%d states (%s, %s) with H in [%.2f, %.2f]; initial loss %.4f\n",
    size(X, 2), DATA, ARCH, HMIN, HMAX, loss(nn, X, V))
t = @elapsed losses = train()
rec = reconstruction(nn, X, V)
@printf("%d epochs in %.0f s: loss %.4f → %.4f (reconstruction %.4f, vector field %.4f)\n",
    EPOCHS, t, losses[1], losses[end],
    rec, VectorFieldLoss(arch, Hmat; reconstruction = false)(nn, X, V))
@printf("energy error %.4f\n", norm(Hmat(nn(X)) .- Hmat(X)) / norm(Hmat(X)))
mkpath(dirname(OUT))
HDF5.h5open(OUT, "w") do f
    save(f, nn)
    f["loss"] = losses
    a = HDF5.attributes(f)
    a["data"] = DATA
    a["sampling"] = SAMPLING
    a["n_rot"] = NROT
    a["reconstruction"] = RECONSTRUCTION
    a["energy"] = ENERGY
    a["init"] = get(ENV, "INIT", "random")
    a["HMIN"] = HMIN
    a["HMAX"] = HMAX
    a["lambda"] = LAMBDA
    a["epochs"] = EPOCHS
    a["n_points"] = size(X, 2)
    a["batch"] = BATCH
    ARCH == "sae" || (a["architecture"] = ARCH; a["n_layers"] = LI_LAYERS;
        a["n_ambient_layers"] = LI_AMBIENT;
        a["biorthogonal"] = BIORTHOGONAL; a["sympnet_upscale"] = LI_UPSCALE)
end
println("saved ", OUT)
