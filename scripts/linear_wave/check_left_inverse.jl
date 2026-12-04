# Checks of the left-inverse SAEs of `LW_ARCH=leftinverse` before a run: at the warm start the network
# is the PSD (the same reconstruction of the training data), its encoder is a left inverse of its
# decoder, and the number of weights against the SAE's.
#
#     LW_ARCH=leftinverse [LW_LI_AMBIENT=5] [LW_BIORTHOGONAL=1] julia --project=scripts scripts/linear_wave/check_left_inverse.jl

using LinearAlgebra
include(joinpath(@__DIR__, "common.jl"))

data = training_data()
X = reshape(data, size(data, 1), :)
for n in HALF_REDUCED_DIMS
    psd = fit_psd(data, n)
    network = warm_start!(NeuralNetwork(architecture(n), CPU(), Float64), psd)
    enc, dec = encoder(network), decoder(network)
    e_psd = norm(psd(X) - X) / norm(X)
    e_li = norm(dec(enc(X)) - X) / norm(X)
    Z = randn(2n, 100)
    left = maximum(norm.(eachcol(enc(dec(Z)) - Z)))
    count_params(nn) = sum(length, Iterators.flatten(map(values, values(GeometricMachineLearning.params(nn)))))
    sae = NeuralNetwork(sae_architecture(n), CPU(), Float64)
    @printf("%s n = %2d: warm start reconstruction %.6e (PSD %.6e), max |enc(dec(z)) - z| %.1e, weights %d (SAE %d)\n",
        arch_name(), n, e_li, e_psd, left, count_params(network), count_params(sae))
    abs(e_li - e_psd) < 1e-10 * max(1, e_psd) || error("the warm start is not the PSD")
    left < 1e-10 || error("the encoder is not a left inverse")
end
