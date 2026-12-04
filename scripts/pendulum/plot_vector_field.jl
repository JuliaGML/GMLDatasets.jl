# Evaluate an autoencoder trained by fit_vector_field.jl. For pendulum orbits inside and outside the
# training range, compare the encoded orbit with the reduced orbit (implicit midpoint on H∘Ψ^dec)
# from the same encoded state: the period against the pendulum's, the value and range of H∘Ψ^dec
# along it, the θ-winding of the decoded orbit, its distance from 𝓜, and the latent area enclosed by
# both against the action J(H). Also prints the critical points of H∘Ψ^dec around the encoded data.
# Draws latent_dynamics_vf$TAG.png: (a) the phase portrait of H∘Ψ^dec there, with its separatrices
# (the levels through its saddles), critical points, and one reduced orbit per regime the data contain;
# (b) H∘Ψ^dec∘Ψ^enc against H for states of all three regimes. With SPLIT set, (a) and (b) are two
# figures, latent_dynamics_vf$TAG.png and latent_dynamics_vf$TAG_energy.png, in OUTDIR (by default the
# directory it is run from). With FIGURE (a path), LOBE and SPLIT: the latent plane at a printed width
# of 455 pt, written to FIGURE (commands in README.md). ARCH (by default the file's
# `architecture` attribute, else sae): leftinverse evaluates a left-inverse SAE of fit_vector_field.jl,
# with the layer numbers its file records. Also prints the reconstruction error on
# the states of the data's regimes and, for a left-inverse SAE, max |Ψ^enc(Ψ^dec(z)) - z| over the window.
# Run from the repository root:
#
#   VF_WEIGHTS=scripts/pendulum/weights/vector_field/Mminus_-0.9_3.0_leftinverse_half_time_energy_rec.h5 TAG=_half \
#     julia --startup-file=no --project=scripts scripts/pendulum/plot_vector_field.jl
using GeometricMachineLearning, HDF5, ForwardDiff, LinearAlgebra, Printf,
      GeometricIntegrators, SimpleSolvers, CairoMakie
include("pendulum_common.jl")
using .PendulumAnalysis: load_sae, angular, true_period, signed_area, dist_M

const WEIGHTS = get(ENV,
    "VF_WEIGHTS",
    joinpath(@__DIR__, "weights", "vector_field", "Mminus_-0.9_3.0_leftinverse_half_time_energy_rec.h5"))
function attr(name, default)
    HDF5.h5open(
        f -> haskey(HDF5.attributes(f), name) ? read(HDF5.attributes(f)[name]) :
             default, WEIGHTS)
end
const DATA, HMIN, HMAX = attr("data", "rotating"), attr("HMIN", 1.2), attr("HMAX", 3.0)
const ARCH = get(ENV, "ARCH", attr("architecture", "sae"))
# load(NeuralNetwork, file, arch) builds Chain(arch), which the left-inverse SAE does not have: the
# network is built and its parameters are read alone
function load_leftinverse(path)
    arch = LeftInverseSymplecticAutoencoder(
        4, 2; n_blocks = 2, n_layers = attr("n_layers", 20),
        n_ambient_layers = attr("n_ambient_layers", 10), sympnet_upscale = attr("sympnet_upscale", 20), activation = tanh,
        (attr("biorthogonal", false) ? (; biorthogonal = true) : (;))...)
    nn = NeuralNetwork(arch, CPU(), Float64)
    ps = GeometricMachineLearning.params(nn)
    ps0 = load(GeometricMachineLearning.NetworkParameters, path)
    foreach(k -> foreach(l -> copyto!(ps[k][l], ps0[k][l]), keys(ps[k])), keys(ps))
    nn
end
nn = ARCH == "leftinverse" ? load_leftinverse(WEIGHTS) : load_sae(WEIGHTS)
enc = encoder(nn);
dec = decoder(nn)
losses = HDF5.h5open(f -> read(f["loss"]), WEIGHTS)

H4(x) = (x[3]^2 + x[4]^2) / 2 + x[2]
F(z) = H4(dec(z))
lift(θ, p) = PendulumAnalysis.lift(θ, p; T = Float64)   # CairoMakie also exports lift
const offM = dist_M
function θwinding(X)
    (θ = [atan(x[1], x[2]) for x in X]; d = diff(vcat(θ, θ[1:1]));
        round(Int, sum(mod.(d .+ π, 2π) .- π) / 2π))
end
enclosed(Z) = abs(signed_area(Z))   # the latent area a closed curve encloses, with PoincareInvariants

# The pendulum orbit at energy H as a closed curve in time order: librating (H < 1) from θ = π with
# p_θ > 0, θ = π + (π - a) sin t with cos a = H, so that the points cluster at the turning points;
# rotating (H > 1) from θ = 0 with p_θ < 0.
function orbit(H; n = 400)
    if H < 1
        a = acos(H)
        t = range(0, 2π; length = 2n + 1)[1:(end - 1)]
        θ = π .+ (π - a) .* sin.(t)
        p = sign.(cos.(t)) .* sqrt.(max.(2 .* (H .- cos.(θ)), 0))
    else
        θ = range(2π, 0; length = 2n + 1)[1:(end - 1)]
        p = -sqrt.(2 .* (H .- cos.(θ)))
    end
    collect(zip(θ, p))
end
# the pendulum's period and its action, from pendulum_common.jl
period(H) = true_period(H)
action(H) = angular(H)

# The reduced orbit from z0, at the points t = 0, dt, 2dt, … The exact flow keeps H∘Ψ^dec at its value
# at z0, so the step is halved until the implicit midpoint rule keeps it within TOL of that value at
# every step: at dt alone, orbits of the left-inverse SAEs drift off their level and far from 𝓜.
const TOL = 1e-3
# the finest step tried, dt/MAX_K; an orbit whose H∘Ψ^dec still varies by more than TOL there stops
# the script, unless FINEST=1, which keeps it at that step and reports its variation. K0 (default 1):
# the first step tried is dt/K0, a power of two.
const MAX_K = parse(Int, get(ENV, "MAX_K", "256"))
const K0 = parse(Int, get(ENV, "K0", "1"))
const FINEST = get(ENV, "FINEST", "0") == "1"
# the orbit, its period (NaN if it does not return) and the largest variation of H∘Ψ^dec along it
function traj(z0; T = 25.0, dt = 0.002)
    g(q, p) = ForwardDiff.gradient(F, [q[1], p[1]])
    hv(v, t, q, p, params) = (v[1] = g(q, p)[2]; v)
    hf(f, t, q, p, params) = (f[1] = -g(q, p)[1]; f)
    hh(t, q, p, params) = F([q[1], p[1]])
    k = K0
    local Z, drift
    while true
        sol = integrate(HODEProblem(hv, hf, hh, (0.0, T), dt / k, [z0[1]], [z0[2]]), ImplicitMidpoint())
        Zf = hcat([sol.q[i][1] for i in 0:(length(sol.q) - 1)], [sol.p[i][1]
                                                                 for i in 0:(length(sol.p) - 1)])
        drift = maximum(abs(F(z) - F(z0)) for z in eachrow(Zf))
        if drift <= TOL || (FINEST && k >= MAX_K)
            drift <= TOL ?
            (k > 1 &&
             @printf("  reduced orbit from (%.3f, %.3f): step dt/%d\n", z0..., k)) :
            @printf("  reduced orbit from (%.3f, %.3f): kept at step dt/%d, where H∘Ψ^dec varies by %.2e > %.0e\n",
                z0..., k, drift, TOL)
            Z = Zf[1:k:end, :]
            break
        end
        k < MAX_K ||
            error(@sprintf("the reduced orbit from (%.4f, %.4f) varies H∘Ψ^dec by %.2e > %.0e at step dt/%d",
                z0..., drift, TOL, k))
        @printf("  reduced orbit from (%.3f, %.3f): drift %.2e at dt/%d, halving\n",
            z0..., drift, k)
        flush(stdout)
        k *= 2
    end
    # one period: the first local minimum of the distance from z0 after leaving it, below 0.1; the
    # latent speed can be large, so a fixed threshold can be stepped over
    d = [norm(Z[i, :] .- z0) for i in 1:size(Z, 1)]
    far = something(findfirst(>(0.3), d), 1)
    back = findnext(
        i -> 1 < i < length(d) && d[i] < 0.1 && d[i] <= d[i - 1] && d[i] <= d[i + 1],
        1:length(d), far)
    Z[1:something(back, size(Z, 1)), :], back === nothing ? NaN : (back - 1) * dt, drift
end
# ORBITS (a directory): the reduced orbit from the encoded state of H is read from
# <weights>_H=<H>_TOL=<TOL>.h5 there if that file exists, and written to it otherwise, so that a run
# with other ZOOMS integrates nothing; the file's initial state must be that of these weights
function traj_cached(H, z0)
    haskey(ENV, "ORBITS") || return traj(z0)[1:2]
    path = joinpath(ENV["ORBITS"], string(
        splitext(basename(WEIGHTS))[1], "_H=", H, "_TOL=", TOL, ".h5"))
    if isfile(path)
        z0f, Z, T, drift = HDF5.h5open(
            f -> (read(f["z0"]), read(f["Z"]), read(f["T"]),
                haskey(f, "drift") ? read(f["drift"]) : 0.0),
            path)
        z0f == z0 || error("$(path) starts at $(z0f), not at the encoded state $(z0)")
        drift > TOL &&
            @printf("  cached reduced orbit from H = %s: H∘Ψ^dec varies by %.2e > %.0e\n",
                H, drift, TOL)
        return Z, T
    end
    Z, T, drift = traj(z0)
    mkpath(ENV["ORBITS"])
    HDF5.h5open(f -> (f["z0"] = z0; f["Z"] = Z; f["T"] = T; f["drift"] = drift), path, "w")
    Z, T
end
encoded(H) = permutedims(reduce(hcat, [enc(lift(θ, p)) for (θ, p) in orbit(H; n = 200)]))

@printf("weights %s: data %s, H in [%.2f, %.2f], final loss %.4f\n",
    WEIGHTS, DATA, HMIN, HMAX, losses[end])
# librating orbits in blue (4063D8), rotating ones in orange (C1701E)
const LIB, ROT, OTHER = Makie.RGBf(0x40 / 255, 0x63 / 255, 0xD8 / 255),
Makie.RGBf(0xC1 / 255, 0x70 / 255, 0x1E / 255), (:gray, 0.6)
# the separatrix in red (CB3C33); the lobe in (:gold, 0.5)
const SEP = Makie.RGBf(0xCB / 255, 0x3C / 255, 0x33 / 255)
inM⁻(θ, p) = p^2 / 2 + cos(θ) <= 1 || p < 0

# the window: the encoded states of the data's regimes up to H = HMAX + 0.6
data_states = [(θ, p) for θ in range(0, 2π; length = 121)[1:(end - 1)]
               for p in range(-3.6, 3.6; length = 91)
               if p^2 / 2 + cos(θ) <= HMAX + 0.6 &&
    (DATA == "Mminus" ? inM⁻(θ, p) : (p < 0 && p^2 / 2 + cos(θ) >= HMIN))]
Ξ = reduce(hcat, [enc(lift(θ, p)) for (θ, p) in data_states])
qs = range(minimum(Ξ[1, :]) - 0.3, maximum(Ξ[1, :]) + 0.3; length = 240)
ps = range(minimum(Ξ[2, :]) - 0.3, maximum(Ξ[2, :]) + 0.3; length = 240)
V = [F([a, b]) for a in qs, b in ps]
# the reconstruction on these states of 𝓜, and the distance of the reconstructed states from 𝓜
Xd = [lift(θ, p) for (θ, p) in data_states];
Rd = [dec(enc(x)) for x in Xd]
@printf("reconstruction on %d states of the data's regimes: relative error %.4f, max |x̃ - x| %.4f, distance of x̃ from 𝓜 mean %.4f, max %.4f\n",
    length(Xd), norm(reduce(vcat, Rd .- Xd)) / norm(reduce(vcat, Xd)),
    maximum(norm.(Rd .- Xd)), sum(offM.(Rd)) / length(Rd), maximum(offM.(Rd)))
ARCH == "leftinverse" &&
    @printf("left inverse: max |Ψ^enc(Ψ^dec(z)) - z| = %.2e on a 60×60 grid of the window\n",
        maximum(norm(enc(dec([a, b])) - [a, b])
    for a in range(first(qs), last(qs); length = 60),
    b in range(first(ps), last(ps); length = 60)))

# Newton on ∇F = 0 with SimpleSolvers, from a grid of starting points; the Jacobian is ForwardDiff's
function newton(z0)
    z = copy(z0)
    G!(y, x, _) = (y .= ForwardDiff.gradient(F, x); y)
    # full Newton steps (Static), as a plain Newton iteration: a line search ends in other critical points
    try
        solve!(z,
            NewtonSolver(z, similar(z); F = G!, linesearch = Static(),
                max_iterations = 30, verbosity = 0))
    catch                       # a singular Hessian on the way: no critical point from this start
        z .= NaN
    end
    z
end
crit = Tuple{Vector{Float64}, Symbol}[]
for a in range(first(qs), last(qs); length = 18),
    b in range(first(ps), last(ps); length = 18)

    z = newton([a, b])
    (all(isfinite, z) && first(qs) < z[1] < last(qs) && first(ps) < z[2] < last(ps) &&
     norm(ForwardDiff.gradient(F, z)) < 1e-8 &&
     all(norm(z .- c[1]) > 1e-3 for c in crit)) || continue
    λ = eigvals(Symmetric(ForwardDiff.hessian(F, z)))
    push!(crit, (z, all(λ .> 0) ? :min : all(λ .< 0) ? :max : :saddle))
end
sort!(crit; by = c -> F(c[1]))
for (z, k) in crit
    x = dec(z)
    @printf("critical point: %-6s (%6.3f, %6.3f)  H∘Ψ %7.3f  decodes to θ %5.2f, p_θ %6.2f, %.2f from 𝓜\n",
        k, z..., F(z), atan(x[1], x[2]), x[2]*x[3] - x[1]*x[4], offM(x))
end
# the separatrices: levels through the saddles in the energy range of the data
sad = [F(z) for (z, k) in crit if k == :saddle && -1 <= F(z) <= HMAX + 0.6]
isempty(sad) &&
    println("no saddle in the window with H∘Ψ in [-1, HMAX + 0.6]: no separatrix")
# Alone (SPLIT), the portrait draws one of these levels, the separatrix: the level through the saddle
# that best separates the encoded librating from the encoded rotating states of the data, i.e. that
# maximises (librating states below it) - (rotating states below it), both as fractions. The levels
# through the other saddles (between the minima into which a well splits, saddle-maximum pairs) are
# left out; they run along ridges too narrow for the contour grid and show up as dots.
Fd = [F(c) for c in eachcol(Ξ)]
Hd = [p^2 / 2 + cos(θ) for (θ, p) in data_states]
libd = Hd .< 1;
rotd = (Hd .> 1) .& (Hd .<= HMAX)
function score(s)
    count(libd .& (Fd .< s)) / max(count(libd), 1) -
    count(rotd .& (Fd .< s)) / max(count(rotd), 1)
end
sep = isempty(sad) || DATA != "Mminus" ? nothing : sad[argmax(score.(sad))]
sep === nothing ||
    @printf("separatrix: the level %.3f, below it %.1f%% of the librating and %.1f%% of the rotating states\n",
        sep, 100count(libd .& (Fd .< sep)) / count(libd),
        100count(rotd .& (Fd .< sep)) / count(rotd))

# SPLIT: the phase portrait as a figure of its own, the energy map as another (…$TAG_energy.png)
const SPLIT = haskey(ENV, "SPLIT")
fig = Figure(size = SPLIT ? (1000, 1150) : (1100, 640), fontsize = 24)
figE = SPLIT ? Figure(size = (900, 620), fontsize = 24) : fig
# alone (SPLIT), the portrait fills its box: the two axes are not drawn to the same scale
ax = Axis(fig[SPLIT ? 2 : 1, 1]; xlabel = L"z_q", ylabel = L"z_p", aspect = SPLIT ?
                                                                            nothing :
                                                                            DataAspect())
axe = Axis(SPLIT ? figE[1, 1] : fig[1, 2]; xlabel = L"H",
    ylabel = L"H\circ\Psi^\mathrm{dec}\circ\Psi^\mathrm{enc}")
# alone (SPLIT), no level sets: the orbits of each regime at increasing energy show the portrait
SPLIT || contour!(ax, qs, ps, V; levels = range(-1, HMAX + 0.6; step = 0.25),
    color = (:gray, 0.45), linewidth = 0.7)
levels_drawn = SPLIT ? (sep === nothing ? Float64[] : [sep]) : sad
# SPURIOUS (a value): alone, also draw, dashed, the level through the saddle nearest it, one that bounds
# families of reduced orbits without separating the pendulum's regimes
spur = SPLIT && haskey(ENV, "SPURIOUS") && !isempty(sad) ?
       sad[argmin(abs.(sad .- parse(Float64, ENV["SPURIOUS"])))] : nothing
spur === nothing || @printf("spurious saddle level drawn: %.3f\n", spur)
spur === nothing || contour!(
    ax, qs, ps, V; levels = [spur], color = :black, linewidth = 2, linestyle = :dash)
# LOBE: alone, shade the lobe of the separatrix, the component of {H∘Ψ^dec > separatrix level} around the
# maximum nearest the separatrix's saddle (found by flood fill a hair above the level, so that it does not
# leak through the saddle), mark it with a dashed box, and draw it magnified in …$TAG_lobe.png
LOBE = SPLIT && haskey(ENV, "LOBE") && sep !== nothing   # false below if no lobe is bounded by the separatrix
function lobe_mask(qg, pg, Vg, seed, level)
    above = Vg .> level + 2e-3
    i0 = argmin([hypot(a - seed[1], b - seed[2]) for a in qg, b in pg])
    mask = falses(size(Vg))
    stack = [i0]
    while !isempty(stack)
        i = pop!(stack)
        (mask[i] || !above[i]) && continue
        mask[i] = true
        for d in (CartesianIndex(1, 0), CartesianIndex(-1, 0), CartesianIndex(0, 1), CartesianIndex(0, -1))
            j = i + d
            checkbounds(Bool, mask, j) && !mask[j] && push!(stack, j)
        end
    end
    mask
end
if LOBE
    zs = first(only([(z, k) for (z, k) in crit if k == :saddle && abs(F(z) - sep) < 1e-9]))
    # the lobe is bounded by the separatrix: among the maxima above its level, the one whose region does
    # not reach the edge of the window (the others lie in the outer region of rotating orbits)
    maxima = [z for (z, k) in crit if k == :max && F(z) > sep]
    bounded(m) = !(any(m[1, :]) || any(m[end, :]) || any(m[:, 1]) || any(m[:, end]))
    cands = [(z, lobe_mask(qs, ps, V, z, sep)) for z in maxima]
    cands = filter(c -> any(c[2]) && bounded(c[2]), cands)
    isempty(cands) &&
        (println("no lobe bounded by the separatrix: drawn without one"); LOBE = false)
end
if LOBE
    lobe_seed, lmask = cands[argmin([norm(z .- zs) for (z, _) in cands])]
    @printf("lobe: seed (%.3f, %.3f), area %.3f\n", lobe_seed...,
        count(lmask) * step(qs) * step(ps))
    contourf!(ax, qs, ps, Float64.(lmask); levels = [0.5, 1.5], colormap = [(:gold, 0.5)])
    idx = findall(lmask)
    qi = [qs[i[1]] for i in idx]
    pi = [ps[i[2]] for i in idx]
    # the zoom window: the lobe and the saddle, with a margin
    lq = (min(minimum(qi), zs[1]), max(maximum(qi), zs[1]))
    lp = (min(minimum(pi), zs[2]), max(maximum(pi), zs[2]))
    # FIGURE: a tighter window, on the separatrix and its neighbouring levels rather than the orbits around them
    mq, mp = haskey(ENV, "FIGURE") ?
             (0.08 * (lq[2] - lq[1]) + 0.02, 0.15 * (lp[2] - lp[1]) + 0.03) :
             (0.25 * (lq[2] - lq[1]) + 0.05, 0.6 * (lp[2] - lp[1]) + 0.1)
    zoomq = (lq[1] - mq, lq[2] + mq)
    zoomp = (lp[1] - mp, lp[2] + mp)
    lines!(ax, [zoomq[1], zoomq[2], zoomq[2], zoomq[1], zoomq[1]],
        [zoomp[1], zoomp[1], zoomp[2], zoomp[2], zoomp[1]];
        color = :black, linewidth = 1.2, linestyle = :dot)
end

Hs = DATA == "Mminus" ? [-0.5, 0.5, 0.9, 1.1, 2.0, HMAX, HMAX + 0.6] :
     [1.1, HMIN, (HMIN + HMAX) / 2, HMAX, HMAX + 0.6]
haskey(ENV, "EXTRA_H") &&
    (Hs = sort(unique(vcat(Hs, parse.(Float64, split(ENV["EXTRA_H"], ","))))))
# alone (SPLIT, M⁻): three librating and three rotating orbits, light to dark with increasing H
blues(t) = (1-t)*Makie.RGBf(1, 1, 1) + t*LIB;
oranges(t) = (1-t)*Makie.RGBf(1, 1, 1) + t*ROT
# SPLIT_H ("-0.5,0.9,1.02,..."): the energies drawn instead, shaded by order within each regime
# capped at 0.8: the darkest :Oranges are red-brown, too close to the separatrix red
shades(n) = n == 1 ? [0.7] : collect(range(0.4, 0.8; length = n))
# SPLIT_LEVELS ("1.09,1.15"): levels of H∘Ψ^dec to draw as well; each is the reduced orbit from the
# encoded state of the rotating orbit of energy H in (1.02, 2) whose first encoded state lies on that
# level, found by bisection in H (H∘Ψ^dec of that state increases with H there for the SAE's weights)
function H_for_level(ℓ; lo = 1.02, hi = 2.0)
    g(H) = F(encoded(H)[1, :]) - ℓ
    glo = g(lo)
    @assert glo < 0 < g(hi) "level $(ℓ) not bracketed by the encoded states of H in [$(lo), $(hi)]"
    for _ in 1:40
        mid = (lo + hi) / 2
        gm = g(mid)
        gm < 0 ? (lo = mid) : (hi = mid)
    end
    @printf("level %.3f: the encoded state of H = %.5f\n", ℓ, (lo + hi) / 2)
    (lo + hi) / 2
end
const SPLIT_ORBITS = let Hs_ = haskey(ENV, "SPLIT_H") ?
                               sort(parse.(Float64, split(ENV["SPLIT_H"], ","))) :
                               [-0.5, 0.5, 0.9, 1.1, 2.0, 3.0]
    haskey(ENV, "SPLIT_LEVELS") &&
        (Hs_ = sort([Hs_; H_for_level.(parse.(Float64, split(ENV["SPLIT_LEVELS"], ",")))]))
    lib = filter(<(1), Hs_)
    rot = filter(>(1), Hs_)
    [collect(zip(lib, blues.(shades(length(lib)))));
     collect(zip(rot, oranges.(shades(length(rot)))))]
end
drawn = DATA == "Mminus" ? (SPLIT ? Dict(SPLIT_ORBITS) : Dict(0.5 => LIB, 2.0 => ROT)) :
        Dict((HMIN + HMAX) / 2 => ROT)
SPLIT && DATA == "Mminus" && (Hs = sort(unique(vcat(Hs, first.(SPLIT_ORBITS)))))
# FIGURE draws only the orbits of SPLIT_ORBITS: the other energies are not integrated
haskey(ENV, "FIGURE") && SPLIT && DATA == "Mminus" && (Hs = sort(first.(SPLIT_ORBITS)))
drawn_orbits = Tuple{Matrix{Float64}, Any}[]
split_drawn = Tuple{Float64, Matrix{Float64}, Float64}[]   # (H, orbit, H∘Ψ^dec) when SPLIT, M⁻
returns = Dict{Float64, Bool}()                             # whether the reduced orbit from H returns
@printf("%6s %7s %7s %8s %19s %5s %6s %7s %7s %7s\n",
    "H", "T", "T_red", "H∘Ψ", "H∘Ψ range", "wind", "dist", "J", "|J_lat|", "|J_red|")
for H in Hs
    Zenc = encoded(H)
    z0 = Zenc[1, :]
    Z, T = traj_cached(H, z0)
    X = [dec(Z[i, :]) for i in 1:size(Z, 1)]
    Hr = F.(eachrow(Z[1:10:end, :]))
    @printf("%6.2f %7.3f %7.3f %8.3f [%7.3f, %7.3f] %5d %6.2f %7.3f %7.3f %7.3f\n",
        H, period(H), T, F(z0),
        extrema(Hr)..., θwinding(X), maximum(offM.(X)), action(H), enclosed(Zenc),
        enclosed(Z))
    @printf("  latent extents H=%.2f: encoded q [%.3f,%.3f], reduced q [%.3f,%.3f], reduced p [%.3f,%.3f]\n",
        H, extrema(Zenc[:, 1])..., extrema(Z[:, 1])..., extrema(Z[:, 2])...)
    haskey(drawn, H) || continue
    if SPLIT && DATA == "Mminus"
        push!(split_drawn, (H, Z, F(z0)))
        returns[H] = !isnan(T)
    else
        lines!(ax, [Z[:, 1]; Z[1, 1]], [Z[:, 2]; Z[1, 2]]; color = drawn[H], linewidth = 3)
        push!(drawn_orbits, (Z, drawn[H]))
    end
end
# Alone (SPLIT, M⁻) the orbits are coloured and labelled by their regime in the latent space: librating
# (blues) below the latent separatrix level, rotating (oranges) above it, whatever the pendulum's regime
# at the encoded state; the legend gives the pendulum energy H and the latent energy H∘Ψ^dec.
split_legend = Tuple{Any, Any}[]
const latexstring = Makie.LaTeXStrings.latexstring
if SPLIT && DATA == "Mminus"
    # without a separatrix, by the pendulum's regime at the encoded state
    inside(o) = sep === nothing ? o[1] < 1 : o[3] < sep
    libs = sort(filter(inside, split_drawn); by = o -> o[3])
    rots = sort(filter(!inside, split_drawn); by = o -> o[3])
    for (group, cmap, name) in ((libs, blues, "below"), (rots, oranges, "above"))
        # the darkest shade next to the separatrix level: the highest below it, the lowest above it
        for ((H, Z, E), t) in zip(
            group, name == "above" ? reverse(shades(length(group))) : shades(length(group)))
            c = cmap(t)
            lines!(ax, [Z[:, 1]; Z[1, 1]], [Z[:, 2]; Z[1, 2]]; color = c, linewidth = 3)
            push!(drawn_orbits, (Z, c))
            push!(split_legend,
                (LineElement(color = c, linewidth = 3),
                    latexstring("H\\circ\\Psi^\\mathrm{dec} = ", @sprintf("%.2f", E))))
        end
    end
end
isempty(levels_drawn) ||
    contour!(ax, qs, ps, V; levels = levels_drawn, color = SEP, linewidth = 2.6)
for (z, k) in crit
    -1 <= F(z) <= HMAX + 0.6 || continue
    SPLIT &&
        !(k == :saddle && any(l -> l !== nothing && abs(F(z) - l) < 1e-9, (sep, spur))) &&
        continue   # alone: only these saddles
    k == :saddle ?
    scatter!(ax, [z[1]], [z[2]]; marker = :xcross, color = :black, markersize = 16) :
    scatter!(ax, [z[1]], [z[2]]; color = k == :min ? LIB : :white,
        strokecolor = :black, strokewidth = 1.5, markersize = 12)
end
allZ = reduce(vcat, first.(drawn_orbits))
mainq = (min(first(qs), minimum(allZ[:, 1]))-0.1, max(last(qs), maximum(allZ[:, 1]))+0.1)
mainp = (min(first(ps), minimum(allZ[:, 2]))-0.1, max(last(ps), maximum(allZ[:, 2]))+0.1)
limits!(ax, mainq..., mainp...)

# (b): the energy the reduced model assigns to each state, by regime; shaded: the training range
all_states = [(θ, p) for θ in range(0, 2π; length = 61)[1:(end - 1)]
              for p in range(-3.6, 3.6; length = 73)
              if p^2 / 2 + cos(θ) <= HMAX + 0.6]
Hx = [p^2 / 2 + cos(θ) for (θ, p) in all_states];
px = last.(all_states)
Hz = [F(enc(lift(θ, p))) for (θ, p) in all_states]
vspan!(axe, max(HMIN, -1), HMAX; color = (:gray, 0.15))
lines!(axe, [-1, HMAX + 0.6], [-1, HMAX + 0.6]; color = :black, linewidth = 1)
for (sel, col) in ((Hx .< 1, LIB), ((Hx .>= 1) .& (px .< 0), ROT), (
    (Hx .>= 1) .& (px .> 0), OTHER))
    scatter!(axe, Hx[sel], Hz[sel]; color = col, markersize = 5)
end
elements = [
    LineElement(color = SEP, linewidth = 2.6), LineElement(color = LIB, linewidth = 3),
    LineElement(color = ROT, linewidth = 3), MarkerElement(color = OTHER, marker = :circle, markersize = 10)]
labels = [SPLIT ? "separatrix" : "level through a saddle", "orbit from a librating state",
    "orbit from a rotating state", "rotating, θ increasing"]
if DATA != "Mminus"
    elements = [LineElement(color = ROT, linewidth = 3),
        MarkerElement(color = LIB, marker = :circle, markersize = 10),
        MarkerElement(color = OTHER, marker = :circle, markersize = 10)]
    labels = ["orbit from a rotating state", "librating", "rotating, θ increasing"]
end
if DATA == "Mminus" && isempty(sad)      # no saddle, no separatrix to label
    elements = elements[2:end]
    labels = labels[2:end]
end
# OUTDIR: where the PNGs go; by default the directory the script is run from
base = joinpath(mkpath(get(ENV, "OUTDIR", pwd())), "latent_dynamics_vf" *
                                                   get(ENV, "TAG", ""))
if SPLIT
    lines_ = [e isa LineElement for e in elements]
    if DATA == "Mminus"         # the separatrix, its saddle, and the six orbits by energy
        elements = [LineElement(color = SEP, linewidth = 2.6);
                    MarkerElement(color = :black, marker = :xcross, markersize = 16);
                    first.(split_legend)]
        labels = [sep === nothing ? "separatrix" :
                  latexstring("\\text{separatrix: } H\\circ\\Psi^\\mathrm{dec} = ", @sprintf("%.2f",
                      sep));
                  L"P"; last.(split_legend)]
        if spur !== nothing
            insert!(elements, 2, LineElement(color = :black, linewidth = 2, linestyle = :dash))
            insert!(labels,
                2,
                latexstring(
                    "\\text{spurious saddle level: } H\\circ\\Psi^\\mathrm{dec} = ",
                    round(spur; digits = 2)))
        end
        LOBE && (insert!(elements, 3, PolyElement(color = (:gold, 0.5)));
            insert!(labels, 3, L"K"))
        isempty(levels_drawn) && (elements = elements[3:end]; labels = labels[3:end])
        lines_ = trues(length(elements))
    else
        elements = [elements[lines_];
                    MarkerElement(color = :black, marker = :xcross, markersize = 16)]
        labels = [labels[lines_]; "saddle"]
        lines_ = trues(length(elements))
    end
    Legend(fig[1, 1], elements, labels; framevisible = false, orientation = :horizontal,
        nbanks = DATA == "Mminus" ? cld(length(elements), 2) : 3, labelsize = 22)
    Legend(figE[2, 1],
        [LIB, ROT, OTHER] .|>
        c -> MarkerElement(color = c, marker = :circle, markersize = 10),
        ["librating", "rotating, θ decreasing", "rotating, θ increasing"]; framevisible = false, orientation = :horizontal)
    CairoMakie.save(base * "_energy.png", figE; px_per_unit = 2)
    # zoomed out: the window grown to hold the whole drawn orbits
    allZ = reduce(vcat, first.(drawn_orbits))
    qf = range(min(first(qs), minimum(allZ[:, 1])) - 0.3,
        max(last(qs), maximum(allZ[:, 1])) + 0.3; length = 300)
    pf = range(min(first(ps), minimum(allZ[:, 2])) - 0.3,
        max(last(ps), maximum(allZ[:, 2])) + 0.3; length = 300)
    Vf = [F([a, b]) for a in qf, b in pf]
    figF = Figure(size = (1000, 1150), fontsize = 24)
    axf = Axis(figF[2, 1]; xlabel = L"z_q", ylabel = L"z_p")

    spur === nothing || contour!(axf, qf, pf, Vf; levels = [spur], color = :black,
        linewidth = 2, linestyle = :dash)
    for (Z, c) in drawn_orbits
        lines!(axf, [Z[:, 1]; Z[1, 1]], [Z[:, 2]; Z[1, 2]]; color = c, linewidth = 3)
    end
    sep === nothing ||
        contour!(axf, qf, pf, Vf; levels = [sep], color = SEP, linewidth = 2.6)
    for (z, k) in crit
        k == :saddle && any(l -> l !== nothing && abs(F(z) - l) < 1e-9, (sep, spur)) &&
            scatter!(axf, [z[1]], [z[2]]; marker = :xcross, color = :black, markersize = 16)
    end
    limits!(axf, first(qf), last(qf), first(pf), last(pf))
    Legend(figF[1, 1], elements, labels; framevisible = false, orientation = :horizontal,
        nbanks = DATA == "Mminus" ? cld(length(elements), 2) : 3, labelsize = 22)
    CairoMakie.save(base * "_full.png", figF; px_per_unit = 2)
    if LOBE
        # magnified, on a finer grid, so that the separatrix along its narrow ridge is resolved
        qz = range(zoomq...; length = 400)
        pz = range(zoomp...; length = 400)
        Vz = [F([a, b]) for a in qz, b in pz]
        figZ = Figure(size = (1000, 900), fontsize = 24)
        axz = Axis(figZ[2, 1]; xlabel = L"z_q", ylabel = L"z_p")
        contourf!(axz, qz, pz, Float64.(lobe_mask(qz, pz, Vz, lobe_seed, sep));
            levels = [0.5, 1.5], colormap = [(:gold, 0.5)])

        for (Z, c) in drawn_orbits
            lines!(axz, [Z[:, 1]; Z[1, 1]], [Z[:, 2]; Z[1, 2]]; color = c, linewidth = 3)
        end
        contour!(axz, qz, pz, Vz; levels = [sep], color = SEP, linewidth = 2.6)
        scatter!(axz, [zs[1]], [zs[2]]; marker = :xcross, color = :black, markersize = 18)
        scatter!(axz, [lobe_seed[1]], [lobe_seed[2]]; color = :white,
            strokecolor = :black, strokewidth = 1.5, markersize = 14)
        limits!(axz, zoomq..., zoomp...)
        function inzoom(Z)
            any(zoomq[1] <= Z[i, 1] <= zoomq[2] && zoomp[1] <= Z[i, 2] <= zoomp[2]
            for i in axes(Z, 1))
        end
        zoom_indices = [i for (i, (Z, _)) in enumerate(drawn_orbits) if inzoom(Z)]
        zoom_elements = [elements[1:3]; first.(split_legend)[zoom_indices]]
        zoom_labels = [labels[1:3]; last.(split_legend)[zoom_indices]]
        Legend(figZ[1, 1],
            [zoom_elements;
             MarkerElement(color = :white, strokecolor = :black,
                 strokewidth = 1.5, marker = :circle, markersize = 14)],
            [zoom_labels; latexstring("\\text{maximum in the lobe}")];
            framevisible = false, orientation = :horizontal,
            nbanks = cld(length(elements) + 1, 2), labelsize = 22)
        CairoMakie.save(base * "_lobe.png", figZ; px_per_unit = 2)
        # FIGURE (a path): the portrait and the lobe side by side, drawn at a printed width of 455 pt
        # (\textwidth of a 12pt LaTeX article), so that fontsize is the printed size: 10 pt, that
        # document's \footnotesize, for ticks and legend, the LaTeX axis labels a point larger; one legend
        # below both panels. No title: a caption describes the panels.
        if haskey(ENV, "FIGURE")
            # a small well of H∘Ψ^dec below the separatrix level at the far end of the rotating orbits
            # (minimum 1.083 at (2.016, -1.732) for the SAE's weights), whose level-set component the
            # grid of (a) resolves only as two dots: (c) draws its lower half, around the minimum and the
            # tip, where the loops at the neighbouring levels part, on a fine grid, and (a) the same contour.
            # The window is that of the SAE's weights; WELL = "q1,q2,p1,p2" sets another.
            wq1, wq2, wp1, wp2 = parse.(Float64, split(get(ENV, "WELL", "1.99,2.115,-1.815,-1.715"), ","))
            qy = range(wq1, wq2; length = 400)
            py = range(wp1, wp2; length = 400)
            Vy = [F([a, b]) for a in qy, b in py]
            @printf("well: H∘Ψ^dec down to %.3f in the window of (c)\n", minimum(Vy))
            figP = Figure(size = (455, 420), fontsize = 10, figure_padding = 4)
            pa = Axis(figP[1, 1]; xlabel = L"z_q", ylabel = L"z_p",
                xlabelsize = 11, ylabelsize = 11,
                xticklabelsize = 10, yticklabelsize = 10)
            pb = Axis(figP[1, 2]; xlabel = L"z_q", xlabelsize = 11,
                xticklabelsize = 10, yticklabelsize = 10,
                xticks = [-0.2, 0.2])
            pc = Axis(figP[1, 3]; xlabel = L"z_q", xlabelsize = 11,
                xticklabelsize = 10, yticklabelsize = 10,
                xticks = [2.0, 2.05, 2.1])
            contourf!(
                pa, qs, ps, Float64.(lmask); levels = [0.5, 1.5], colormap = [(:gold, 0.5)])

            contourf!(pb, qz, pz, Float64.(lobe_mask(qz, pz, Vz, lobe_seed, sep));
                levels = [0.5, 1.5], colormap = [(:gold, 0.5)])

            # the separatrix under the orbits; the orbits within 0.05 of its level, which run along it,
            # dashed on top, so that the red shows between the dashes and each side keeps its colour
            contour!(pa, qf, pf, Vf; levels = [sep], color = SEP, linewidth = 1.6)
            contour!(pb, qz, pz, Vz; levels = [sep], color = SEP, linewidth = 1.6)
            contour!(pa, qy, py, Vy; levels = [sep], color = SEP, linewidth = 1.6)
            contour!(pc, qy, py, Vy; levels = [sep], color = SEP, linewidth = 1.6)
            nearsep(Z) = abs(F(Z[1, :]) - sep) < 0.05
            # one colour per family: librating (below the separatrix level)
            # `lib`, rotating `rot`; orbits of one family are told apart by the line style: dashed next to
            # the separatrix level, then solid, dotted, dash-dotted with growing distance from it
            for i in eachindex(drawn_orbits)
                Z = drawn_orbits[i][1]
                drawn_orbits[i] = (Z, F(Z[1, :]) < sep ? LIB : ROT)
            end
            function ostyle(Z)
                nearsep(Z) && return Linestyle([0, 3, 5])
                E = F(Z[1, :])
                same = sort([abs(F(W[1, :]) - sep)
                             for (W, _) in drawn_orbits
                             if !nearsep(W) && (F(W[1, :]) < sep) == (E < sep)])
                (:solid, :dot, :dashdot)[min(3, findfirst(==(abs(E - sep)), same))]
            end
            # (a): the orbits; (b), (c): the levels next to the separatrix as whole contours on the fine
            # grids, every component of them (the lobe family in K, the loops around the well), the
            # other orbits as orbits
            for (Z, c) in drawn_orbits, a in (pa, pb, pc)

                nearsep(Z) && a !== pa && continue
                lines!(
                    a, [Z[:, 1]; Z[1, 1]], [Z[:, 2]; Z[1, 2]]; color = c, linewidth = 1.2,
                    linestyle = ostyle(Z))
            end
            for (Z, c) in drawn_orbits
                nearsep(Z) || continue
                E = F(Z[1, :])
                contour!(pb, qz, pz, Vz; levels = [E], color = c,
                    linewidth = 1.2, linestyle = Linestyle([0, 3, 5]))
                contour!(pc, qy, py, Vy; levels = [E], color = c,
                    linewidth = 1.2, linestyle = Linestyle([0, 3, 5]))
            end
            lines!(pa, [wq1, wq2, wq2, wq1, wq1], [wp1, wp1, wp2, wp2, wp1];
                color = :black, linewidth = 0.6, linestyle = :dot)
            lines!(pa, [zoomq[1], zoomq[2], zoomq[2], zoomq[1], zoomq[1]],
                [zoomp[1], zoomp[1], zoomp[2], zoomp[2], zoomp[1]];
                color = :black, linewidth = 0.6, linestyle = :dot)
            for a in (pa, pb)
                scatter!(
                    a, [zs[1]], [zs[2]]; marker = :xcross, color = :black, markersize = 8)
            end
            scatter!(pb, [lobe_seed[1]], [lobe_seed[2]]; color = :white,
                strokecolor = :black, strokewidth = 1, markersize = 7)
            limits!(pa, mainq..., mainp...)
            limits!(pb, zoomq..., zoomp...)
            limits!(pc, wq1, wq2, wp1, wp2)
            Label(figP[2, 1], "(a)"; fontsize = 10, tellwidth = false)
            Label(figP[2, 2], "(b)"; fontsize = 10, tellwidth = false)
            Label(figP[2, 3], "(c)"; fontsize = 10, tellwidth = false)
            # the legend of the PNG portrait, with marks and lines at this figure's sizes
            pel = [LineElement(color = SEP, linewidth = 1.2);
                   MarkerElement(color = :black, marker = :xcross, markersize = 7);
                   PolyElement(color = (:gold, 0.5));
                   [LineElement(color = c, linewidth = 1.2, linestyle = ostyle(Z))
                    for (Z, c) in drawn_orbits];
                   MarkerElement(color = :white, strokecolor = :black,
                       strokewidth = 1, marker = :circle, markersize = 6)]
            Legend(figP[3, 1], pel, [labels; latexstring("\\text{maximum in the lobe}")];
                framevisible = false, orientation = :vertical, labelsize = 10,
                patchsize = (14, 8), rowgap = 0, tellheight = true)
            # (d): the enclosed area of the level-set loops against the level across the separatrix: one
            # loop around the crescent below the level, two above it, the outer one around the inner
            # branch of the separatrix and the lobe loop in K, oppositely oriented.
            # The loops are traced as contours on a fine grid over the outer loop of the separatrix.
            CT = Makie.Contours
            outer = argmax(l -> length(CT.coordinates(l)[1]),
                CT.lines(CT.levels(CT.contours(qf, pf, Vf, [sep]))[1]))
            ox, oy = CT.coordinates(outer)
            q2 = range(minimum(ox) - 0.15, maximum(ox) + 0.15; step = 0.002)
            p2 = range(minimum(oy) - 0.15, maximum(oy) + 0.15; step = 0.0035)
            V2 = [F([a, b]) for a in q2, b in p2]
            function shoelace(x, y)
                0.5 * sum(x[i] * y[mod1(i + 1, end)] - x[mod1(i + 1, end)] * y[i]
                for i in eachindex(x))
            end
            function inloop(x, y, z)
                c = false
                for i in eachindex(x)
                    j = mod1(i + 1, length(x))
                    (y[i] > z[2]) != (y[j] > z[2]) &&
                        z[1] < x[i] + (z[2] - y[i]) * (x[j] - x[i]) / (y[j] - y[i]) &&
                        (c = !c)
                end
                c
            end
            # per level: the area of the largest closed loop (crescent or outer) and of the loop around the
            # lobe's maximum (0 if none)
            function loopareas(E)
                ls = [CT.coordinates(l)
                      for l in CT.lines(CT.levels(CT.contours(q2, p2, V2, [E]))[1])]
                ls = [(x, y)
                      for (x, y) in ls
                      if length(x) > 20 && hypot(x[1] - x[end], y[1] - y[end]) < 1e-6]
                a = [(abs(shoelace(x, y)), inloop(x, y, lobe_seed)) for (x, y) in ls]
                big = maximum(first, a)
                lob = [v for (v, i) in a if i && v < 0.5 * big]
                big, isempty(lob) ? 0.0 : minimum(lob)
            end
            Fmax = F(lobe_seed)
            Eb = sep .- [0.1, 0.08, 0.06, 0.04, 0.03, 0.02, 0.015, 0.01,
                0.007, 0.005, 0.003, 0.002, 0.001, 0.0005, 0.0002]
            # above the level: dense up to just below the maximum in the lobe, and only computed loops are
            # drawn (no segment extrapolated to the maximum; loops the grid no longer resolves are dropped)
            Ea = sort(unique([sep .+ [0.0002, 0.0005, 0.001, 0.002, 0.003, 0.005, 0.007];
                              collect(range(sep + 0.01, Fmax - 0.0005; length = 40))]))
            Ab = [loopareas(E)[1] for E in Eb]
            La = [loopareas(E) for E in Ea]
            Uarea = Ab[end]
            Karea = La[1][2]
            @printf("(d): |U| = %.4f, |K| = %.4f, outer just above %.4f\n", Uarea, Karea,
                La[1][1])
            pd = Axis(figP[3, 2:3]; xlabel = L"H\circ\Psi^\mathrm{dec}",
                ylabel = L"\mathrm{area}-|U|",
                xlabelsize = 11, ylabelsize = 11, xticklabelsize = 10, yticklabelsize = 10,
                yticks = ([-Karea, 0, Karea], [L"-|K|", L"0", L"|K|"]))
            vlines!(pd, [sep]; color = SEP, linewidth = 0.8, linestyle = :dot)
            lines!(pd, Eb, Ab .- Uarea; color = LIB, linewidth = 1.2)
            lines!(pd, Ea, first.(La) .- Uarea; color = ROT, linewidth = 1.2)
            kept = findall(A -> A[2] > 0, La)
            @printf("(d): loop in K computed up to %.4f (maximum %.4f), area there %.5f\n",
                Ea[kept[end]], Fmax, La[kept[end]][2])
            lines!(pd, Ea[kept], -last.(La[kept]); color = ROT,
                linewidth = 1.2, linestyle = :dashdot)
            # the two levels next to the separatrix of (a)-(c); the y-range of (d) holds their dots
            dots = Float64[]
            for (Z, c) in drawn_orbits
                nearsep(Z) || continue
                E = F(Z[1, :])
                A = loopareas(E)
                push!(dots, A[1] - Uarea)
                scatter!(pd, [E], [E < sep ? A[1] - Uarea : A[1] - Uarea]; color = c,
                    strokecolor = :black, strokewidth = 0.5, markersize = 6)
                E > sep && scatter!(pd, [E], [-A[2]]; color = :white,
                    strokecolor = c, strokewidth = 1, markersize = 6)
            end
            limits!(pd,
                min(sep - 0.025,
                    minimum(F(Z[1, :]) for (Z, _) in drawn_orbits if nearsep(Z); init = sep) -
                    0.006),
                Fmax + 0.004,
                min(-2.6Karea, minimum(dots; init = 0.0) - Karea), max(
                    4Karea, maximum(dots; init = 0.0) + Karea))
            Label(figP[4, 2:3], "(d)"; fontsize = 10, tellwidth = false)
            colsize!(figP.layout, 1, Relative(0.46))
            colsize!(figP.layout, 2, Relative(0.28))
            rowgap!(figP.layout, 2)
            CairoMakie.save(ENV["FIGURE"], figP; pt_per_unit = 1)
            println("saved ", ENV["FIGURE"])
        end
    end
    # FIGURE without a lobe (a network whose H∘Ψ^dec has no separatrix, such as the left-inverse SAEs):
    # the layout of the figure with a lobe, at its size, without the separatrix, the lobe and the well. (a): the
    # level sets of H∘Ψ^dec through the encoded states (thin) and the reduced orbits from them (thick),
    # librating `lib`, rotating `rot` by the pendulum's regime there; a reduced orbit that does not return
    # within T = 25, or leaves its level (by more than 0.02) or jumps (a step longer than 1% of the window),
    # is drawn up to that point, which a small black + marks. ZOOMS ("q1,q2,p1,p2;…"): the windows of (a),
    # drawn dotted there, that (b), (c), … magnify, on grids of their own; with ORBITS, a run that changes
    # only ZOOMS integrates nothing.
    # (d): the area enclosed by the closed level-set loops against the level, the largest per level
    # (\mathcal{A}; blue below H = 1, orange above).
    if haskey(ENV, "FIGURE") && !LOBE && DATA == "Mminus"
        Ξq, Ξp = extrema(Ξ[1, :]), extrema(Ξ[2, :])
        mq, mp = 0.04 * (Ξq[2] - Ξq[1]), 0.04 * (Ξp[2] - Ξp[1])
        qa = range(Ξq[1] - mq, Ξq[2] + mq; length = 500)
        pa_ = range(Ξp[1] - mp, Ξp[2] + mp; length = 500)
        Va = [F([a, b]) for a in qa, b in pa_]
        diag_ = hypot(last(qa) - first(qa), last(pa_) - first(pa_))
        # the orbit up to the first step that leaves its level or jumps; whole if it returns and does neither
        function cutoff(Z)
            E = F(Z[1, :])
            k = findfirst(
                i -> abs(F(Z[i, :]) - E) > 0.02 || norm(Z[i, :] .- Z[i - 1, :]) > 0.01diag_,
                2:size(Z, 1))
            k === nothing ? (Z, false) : (Z[1:k, :], true)
        end
        orbits = [(H, cutoff(Z)..., E) for (H, Z, E) in split_drawn]
        oc(H) = H < 1 ? LIB : ROT
        for (H, Z, cut, E) in orbits
            @printf("figure: orbit from H = %.3f (H∘Ψ^dec %.3f): %s\n", H,
                E,
                returns[H] && !cut ? "returns" :
                cut ? @sprintf("cut after %d of its steps", size(Z, 1)) :
                "does not return within T = 25")
        end
        zooms = haskey(ENV, "ZOOMS") ?
                [parse.(Float64, split(w, ",")) for w in split(ENV["ZOOMS"], ";")] :
                Vector{Float64}[]
        nz = length(zooms)
        figP = Figure(size = (455, 420), fontsize = 10, figure_padding = 4)
        axs = [Axis(figP[1, 1]; xlabel = L"z_q", ylabel = L"z_p", xlabelsize = 11,
            ylabelsize = 11, xticklabelsize = 10, yticklabelsize = 10)]
        for (i, w) in enumerate(zooms)
            # two ticks inside the window, as the zooms of the figure with a lobe
            push!(axs,
                Axis(figP[1, 1 + i]; xlabel = L"z_q", xlabelsize = 11,
                    xticklabelsize = 10, yticklabelsize = 10,
                    xticks = round.(range(
                        w[1] + 0.2(w[2] - w[1]), w[2] -
                                                 0.2(w[2] - w[1]); length = 2))))
        end
        grids = [(qa, pa_, Va)]
        for w in zooms
            qz_ = range(w[1], w[2]; length = 300)
            pz_ = range(w[3], w[4]; length = 300)
            push!(grids, (qz_, pz_, [F([a, b]) for a in qz_, b in pz_]))
        end
        # all orbits solid (dotted is, in the figure with a lobe, the orbit farthest from the separatrix); an orbit
        # that is cut ends in a small black + (not the × of the saddle P)
        ostyle(H, Z, cut) = :solid
        # a saddle without a lobe: its level, the separatrix of the script's choice, in `sep`, and the saddle
        saddles = sep === nothing ? Vector{Float64}[] :
                  [z for (z, k) in crit if k == :saddle && abs(F(z) - sep) < 1e-9]
        for (a, (qg, pg, Vg)) in zip(axs, grids)
            sep === nothing ||
                contour!(a, qg, pg, Vg; levels = [sep], color = SEP, linewidth = 1.6)
            for (H, Z, cut, E) in orbits
                contour!(
                    a, qg, pg, Vg; levels = [E], color = (oc(H), 0.45), linewidth = 0.6)
            end
            for (H, Z, cut, E) in orbits
                closed = returns[H] && !cut
                lines!(a, closed ? [Z[:, 1]; Z[1, 1]] : Z[:, 1],
                    closed ? [Z[:, 2]; Z[1, 2]] : Z[:, 2];
                    color = oc(H), linewidth = 1.2, linestyle = ostyle(H, Z, cut))
                scatter!(a, [Z[1, 1]], [Z[1, 2]]; color = oc(H), markersize = 4)
                closed || scatter!(a, [Z[end, 1]], [Z[end, 2]]; marker = :cross,
                    color = :black, markersize = 6)
            end
            for z in saddles
                scatter!(
                    a, [z[1]], [z[2]]; marker = :xcross, color = :black, markersize = 8)
            end
        end
        limits!(axs[1], first(qa), last(qa), first(pa_), last(pa_))
        for (i, w) in enumerate(zooms)
            limits!(axs[1 + i], w...)
            lines!(axs[1], [w[1], w[2], w[2], w[1], w[1]], [w[3], w[3], w[4], w[4], w[3]];
                color = :black, linewidth = 0.6, linestyle = :dot)
        end
        for (i, _) in enumerate(axs)
            Label(figP[2, i], "($(Char('a' + i - 1)))"; fontsize = 10, tellwidth = false)
        end
        # (d): the closed loops of each level on the grid of (a), and on the zoom grids
        CT = Makie.Contours
        function shoelace(x, y)
            0.5 * abs(sum(x[i] * y[mod1(i + 1, end)] - x[mod1(i + 1, end)] * y[i]
            for i in eachindex(x)))
        end
        function maxloop(E)
            best = 0.0
            for (qg, pg, Vg) in grids
                for l in CT.lines(CT.levels(CT.contours(qg, pg, Vg, [E]))[1])
                    x, y = CT.coordinates(l)
                    length(x) > 20 && hypot(x[1] - x[end], y[1] - y[end]) < 1e-6 &&
                        (best = max(best, shoelace(x, y)))
                end
            end
            best
        end
        Es = filter(E -> abs(E - 1) > 0.02, collect(range(HMIN, HMAX; length = 60)))
        As = maxloop.(Es)
        pd = Axis(figP[3, 2:max(2, nz + 1)];
            xlabel = L"H\circ\Psi^\mathrm{dec}", ylabel = L"\mathcal{A}",
            xlabelsize = 11, ylabelsize = 11, xticklabelsize = 10, yticklabelsize = 10)
        sep === nothing ||
            vlines!(pd, [sep]; color = SEP, linewidth = 0.8, linestyle = :dot)
        for (sel, c) in ((Es .< 1, LIB), (Es .> 1, ROT))
            k = sel .& (As .> 0)
            lines!(pd, Es[k], As[k]; color = c, linewidth = 1.2)
        end
        for (H, Z, cut, E) in orbits
            A = maxloop(E)
            A > 0 && scatter!(pd, [E], [A]; color = oc(H), strokecolor = :black,
                strokewidth = 0.5, markersize = 6)
        end
        @printf("figure (d): closed loops at %d of %d levels; area/J at the levels: %s\n",
            count(>(0), As),
            length(Es),
            join(
                [@sprintf("%.2f: %.3f/%.3f", E, A, angular(E))
                 for (E, A) in zip(Es[1:6:end], As[1:6:end])],
                ", "))
        Label(figP[4, 2:max(2, nz + 1)], "($(Char('a' + length(axs))))"; fontsize = 10, tellwidth = false)
        pel = [LineElement(color = oc(H), linewidth = 1.2, linestyle = ostyle(H, Z, cut))
               for (H, Z, cut, E) in orbits]
        plab = [latexstring("H\\circ\\Psi^\\mathrm{dec} = ", @sprintf("%.2f", E))
                for (H, Z, cut, E) in orbits]
        if sep !== nothing
            pel = [LineElement(color = SEP, linewidth = 1.2);
                   MarkerElement(color = :black, marker = :xcross, markersize = 7); pel]
            plab = [latexstring("\\text{separatrix: } H\\circ\\Psi^\\mathrm{dec} = ", @sprintf("%.2f",
                        sep)); L"P"; plab]
        end
        Legend(figP[3, 1], pel, plab;
            framevisible = false, orientation = :vertical, labelsize = 10,
            patchsize = (14, 8), rowgap = 0, tellheight = true)
        nz > 0 && colsize!(figP.layout, 1, Relative(0.46))
        rowgap!(figP.layout, 2)
        CairoMakie.save(ENV["FIGURE"], figP; pt_per_unit = 1)
        println("saved ", ENV["FIGURE"])
    end
else
    Legend(fig[3, 1:2], elements, labels; framevisible = false, orientation = :horizontal)
    Label(fig[2, 1], "(a)"; tellwidth = false)
    Label(fig[2, 2], "(b)"; tellwidth = false)
end
CairoMakie.save(base * ".png", fig; px_per_unit = 2)
println("saved figure")
