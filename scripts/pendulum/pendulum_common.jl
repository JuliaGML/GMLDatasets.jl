module PendulumAnalysis

using GeometricMachineLearning, HDF5, GMLDatasets, PoincareInvariants
using SimpleSolvers, QuadGK

export weights, load_sae, lift, encode_curve, level_set, librating, rotating, sepbranch,
       angular, true_period, fpi, signed_area, dist_M

# The reconstruction-trained SAE from which the vector-field runs of fit_vector_field.jl start.
const weights = get(ENV, "SAE_WEIGHTS",
    joinpath(@__DIR__, "weights", "vector_field", "sae_reconstruction.h5"))

# The symplectic autoencoder of fit_vector_field.jl (sae_arch there), at the upscale its file records,
# 20 by default.
function load_sae(path = weights)
    attr(name, default) = HDF5.h5open(
        f -> haskey(HDF5.attributes(f), name) ?
             read(HDF5.attributes(f)[name]) : default,
        path)
    arch = SymplecticAutoencoder(
        4, 2; n_encoder_blocks = 2, n_decoder_blocks = 2, n_encoder_layers = 10,
        n_decoder_layers = 20, n_decoder_output_layers = 10, sympnet_upscale = attr("sympnet_upscale", 20))
    load(NeuralNetwork, path, arch)
end

# Convert after lifting; keep each network call pointwise.
lift(θ, p; T = Float32) = T.(vec(vcat(angular_to_euclidean([θ], [p])...)))
encode_curve(enc, θ, p) = stack((enc(lift(a, b)) for (a, b) in zip(θ, p)); dims = 1)

# Analytic level-set sampling is specific to these figures; the packages supply the
# pendulum dynamics and coordinate transforms, but not this parametrisation.
angles(n) = 2π .* range(0, 1; length = n+1)[1:(end - 1)]
function libration(H, s)
    (k = sqrt((1+H)/2);
        (π .+ 2 .* asin.(clamp.(k .* sin.(s), -1, 1)), 2 .* k .* cos.(s)))
end
librating(H, n) = libration(H, angles(n))
rotating(H, n; sgn = -1) = (s = angles(n); (collect(s), sgn .* sqrt.(2 .* (H .- cos.(s)))))
level_set(H; n, sgn = -1) = H < 1 ? librating(H, n) : rotating(H, n; sgn)
sepbranch(lo, hi, n) = libration(1 - 1e-12, range(lo, hi; length = n))

"Signed ∮ p dq; rows are points, columns are (q..., p...)."
function fpi(M; plan = FirstFourierPlan)
    # The finite-difference plan requires an even point count. A repeated endpoint
    # leaves the polygon integral unchanged (unlike resampling its corners).
    if plan === FirstFinDiffPlan && isodd(size(M, 1))
        M = vcat(M, M[1:1, :])
    end
    compute!(CanonicalFirstPI{Float64, size(M, 2)}(size(M, 1), plan), Matrix{Float64}(M))
end

# Counter-clockwise area is -∮ p dq. The finite-difference plan is exactly the
# polygon integral; retain its sign even for self-intersecting curves.
signed_area(M) = -fpi(M; plan = FirstFinDiffPlan)

"Angular action via the closed Euclidean lift, avoiding an artificial seam in θ."
function angular(H, n = 16_000; sgn = -1)
    θ, p = level_set(H; n, sgn)
    abs(fpi(permutedims(vcat(angular_to_euclidean(θ, p)...))))
end

"Period of the normalised pendulum; QuadGK evaluates the complete elliptic integral."
function true_period(H)
    H < 1 ?
    4first(quadgk(s -> inv(sqrt(1 - (1+H)/2 * sin(s)^2)), 0, π/2)) :
    first(quadgk(θ -> inv(sqrt(2(H - cos(θ)))), 0, 2π))
end

# The Euclidean distance in ℝ⁴ of a state x = (q₁, q₂, p₁, p₂) from the solution manifold
# 𝓜 = {(u, v) : |u| = 1, u·v = 0}. For a fixed unit vector u the nearest v is p - (p·u)u, so
#     dist(x, 𝓜)² = min over |u| = 1 of |q - u|² + (p·u)²,
# a minimum over the angle φ of u = (cos φ, sin φ): on a grid of NGRID angles, refined by Newton's
# method on the derivative. Normalizing q and removing the radial momentum gives a state of 𝓜 that
# need not be the nearest one, so it bounds this distance only from above.
function dist_M(x; NGRID = 256)
    q, p = (x[1], x[2]), (x[3], x[4])
    f(φ) = (
        u = (cos(φ), sin(φ)); (q[1] - u[1])^2 + (q[2] - u[2])^2 + (p[1]*u[1] + p[2]*u[2])^2)
    φ = argmin(f, range(0, 2π; length = NGRID + 1)[1:(end - 1)])
    function residual!(y, z, _)
        c, s = cos(z[1]), sin(z[1])
        b = p[1]*c + p[2]*s
        y[1] = -2*(-q[1]*s + q[2]*c) + 2b*(-p[1]*s + p[2]*c)
        y
    end
    z = [φ]
    solve!(z, NewtonSolver(
        z, similar(z); F = residual!, max_iterations = 20, verbosity = 0))
    # Retain the grid candidate if the solver reaches a different stationary point.
    sqrt(max(min(f(z[1]), f(φ)), 0.0))
end

end
