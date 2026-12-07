# Checks of the left-inverse SAEs of `LW_ARCH=leftinverse` before a run: at the warm start the network
# is the PSD (the same reconstruction of the training data), its encoder is a left inverse of its
# decoder there and also with every gradient layer active and, for a biorthogonal lift, Φ ≠ Ψ, and
# the number of weights against the SAE's.
#
#     LW_ARCH=leftinverse [LW_LI_AMBIENT=5] [LW_BIORTHOGONAL=1] julia --project=scripts scripts/linear_wave/check_left_inverse.jl

using LinearAlgebra
using Random
include(joinpath(@__DIR__, "common.jl"))

ARCH == "leftinverse" || error("check_left_inverse.jl checks LW_ARCH=leftinverse, not $ARCH")

"The largest `|enc(dec(z)) - z|` over 100 random latent states."
function left_inverse_residual(network, n)
    enc, dec = encoder(network), decoder(network)
    Z = randn(2n, 100)
    maximum(norm.(eachcol(enc(dec(Z)) - Z)))
end

"""
    activate!(network)

Give every gradient layer a random scale, so that none of them is the identity, and move a
biorthogonal lift `(Φ, Ψ)` to `(Φ, Ψ + (I - ΦΦᵀ)W)` for a random `W`, a pair with `ΨᵀΦ = I` and
`Φ ≠ Ψ`.
"""
function activate!(network)
    for p in values(GeometricMachineLearning.params(network))
        if hasproperty(p, :weight) && p.weight isa GeometricMachineLearning.BiorthogonalManifold
            ΦΨ = parent(p.weight)
            m = size(ΦΨ, 2) ÷ 2
            Φ = ΦΨ[:, 1:m]
            ΦΨ[:, (m + 1):end] .+= (I - Φ * Φ') * randn(size(Φ))
        elseif hasproperty(p, :scale)
            randn!(p.scale)
        end
    end
    network
end

data = training_data()
X = reshape(data, size(data, 1), :)
count_params(nn) = sum(length, Iterators.flatten(map(values, values(GeometricMachineLearning.params(nn)))))
for n in HALF_REDUCED_DIMS
    psd = fit_psd(data, n)
    network = warm_start!(NeuralNetwork(architecture(n), CPU(), Float64), psd)
    enc, dec = encoder(network), decoder(network)
    e_psd = norm(psd(X) - X) / norm(X)
    e_li = norm(dec(enc(X)) - X) / norm(X)
    left_warm = left_inverse_residual(network, n)
    left_active = left_inverse_residual(activate!(network), n)
    sae = NeuralNetwork(sae_architecture(n), CPU(), Float64)
    @printf("%s n = %2d: warm start reconstruction %.6e (PSD %.6e), max |enc(dec(z)) - z| %.1e at the warm start, %.1e active, weights %d (SAE %d)\n",
        arch_name(), n, e_li, e_psd, left_warm, left_active, count_params(network),
        count_params(sae))
    abs(e_li - e_psd) < 1e-10 * max(1, e_psd) || error("the warm start is not the PSD")
    left_warm < 1e-10 || error("the encoder is not a left inverse at the warm start")
    left_active < 1e-10 || error("the encoder is not a left inverse with active layers")
end
