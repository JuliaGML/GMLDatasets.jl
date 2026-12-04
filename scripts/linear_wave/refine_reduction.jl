# Reduction errors at a refined reduced time step, for the rows of `errors.jl` whose reduced
# integration does not conserve H∘ℛ.
#
#     LW_ARCH=leftinverse LW_LI_AMBIENT=5 [LW_BIORTHOGONAL=1] LW_TAG=_li_a5_warm_e1000 \
#         julia --project=scripts --threads=auto scripts/linear_wave/refine_reduction.jl
#
# The reduced model conserves H∘ℛ exactly, so a relative drift `hred_drift` above LW_REFINE_TOL
# (default 0.1) along the reduced solution of `errors.jl` is an error of the implicit midpoint rule
# at the FOM time step, not of the reduction. For each such row the reduced system is integrated
# again with the step halved, Δt/k for k = 2, 4, … up to LW_REFINE_MAX_K (default 64), until the
# drift is at most LW_REFINE_TOL; the reduction error is then taken at the FOM times, every k-th
# reduced step, with the formula of `errors.jl`. A drift that is not finite counts as above the
# tolerance. A row that does not reach the tolerance keeps the finest step tried and is flagged with
# `converged = false`.
#
# Reads `$(LW_OUTPUT_DIR)/errors$(LW_TAG).csv` and writes `errors$(LW_TAG)_refined.csv`: every row
# of the input, with the columns `step_division` (k, 1 for a row that was not refined) and
# `converged`. The settings of the run, `LW_ARCH` and the epochs among them, must be those that
# `errors$(LW_TAG).h5` records, so that the networks loaded are the ones `errors.jl` evaluated.

using GeometricIntegrators: ImplicitMidpoint, integrate
using LinearAlgebra: norm

include(joinpath(@__DIR__, "common.jl"))

const REFINE_TOL = parse(Float64, get(ENV, "LW_REFINE_TOL", "0.1"))
const REFINE_MAX_K = parse(Int, get(ENV, "LW_REFINE_MAX_K", "64"))
REFINE_MAX_K ≥ 1 || error("LW_REFINE_MAX_K must be at least 1, not $REFINE_MAX_K")
above_tol(drift) = !(drift <= REFINE_TOL)  # true for NaN

# The settings `errors.jl` ran with, against those of this run.
HDF5.h5open(errors_path("h5"), "r") do file
    attributes = HDF5.attributes(file)
    for (k, v) in pairs(settings())
        key, value = string(k), v isa Bool ? Int(v) : v
        haskey(attributes, key) || error("$(errors_path("h5")) does not record $key")
        read(attributes[key]) == value ||
            error("$(errors_path("h5")) has $key = $(read(attributes[key])), this run $value")
    end
end

function read_rows(path)
    lines = readlines(path)
    header = Symbol.(split(lines[1], ','))
    map(lines[2:end]) do l
        v = split(l, ',')
        NamedTuple{Tuple(header)}((v[1], parse(Int, v[2]), parse(Int, v[3]),
            (parse(Float64, x) for x in v[4:end])...))
    end
end

rows = read_rows(errors_path("csv"))
full_solutions = Dict(μ => integrate(full_problem(μ), ImplicitMidpoint()) for μ in TEST_MU)

# The reduced solution at step Δt/k, its relative drift of H∘ℛ and the reduction error at the
# FOM times.
function reduced_at_step(network, μ, k)
    problem = full_problem(μ)
    enc, dec = encoder(network), decoder(network)
    rs = HRedSys(enc.architecture.full_dim, enc.architecture.reduced_dim, enc, dec,
        problem.equation.v,
        problem.equation.f, problem.equation.hamiltonian, problem.timespan,
        problem.timestep / k, problem.ics; parameters = problem.parameters,
        integrator = ImplicitMidpoint())
    sol = GeometricMachineLearning.integrate_reduced_system(rs)
    # The solutions are indexed from 0; `ordered` gives their values as a `Vector` from 1.
    ordered(f, s) = [f(i) for i in firstindex(s.t):lastindex(s.t)]
    Z = ordered(i -> dec(vcat(sol.q[i], sol.p[i])), sol)
    H = [LinearWave.hamiltonian(0.0, z[1:N], z[(N + 1):end], (μ = μ,)) for z in Z]
    drift = maximum(abs, H .- first(H)) / abs(first(H))
    full = full_solutions[μ]
    X = ordered(i -> vcat(full.q[i], full.p[i]), full)
    Zfom = Z[1:k:end]
    length(Zfom) == length(X) && ordered(i -> sol.t[i], sol)[1:k:end] ≈ ordered(i -> full.t[i], full) ||
        error("the refined grid does not contain the FOM times: $(length(Z)) reduced, ",
            "$(length(X)) FOM steps, t ∈ $(extrema(sol.t)) and $(extrema(full.t))")
    # `GeometricMachineLearning.reduction_error`'s norm, which `errors.jl` reports: the Frobenius
    # norms of the q and the p parts are added, ‖Δq‖ + ‖Δp‖ over ‖q‖ + ‖p‖.
    qp(Y) = (reduce(hcat, (y[1:N] for y in Y)), reduce(hcat, (y[(N + 1):end] for y in Y)))
    (Zq, Zp), (Xq, Xp) = qp(Zfom), qp(X)
    e_red = (norm(Zq - Xq) + norm(Zp - Xp)) / (norm(Xq) + norm(Xp))
    drift, e_red
end

all(r -> r.method in ("PSD", method_name()), rows) ||
    error("$(errors_path("csv")) holds methods other than PSD and $(method_name())")
todo = [i for (i, r) in enumerate(rows) if r.method != "PSD" && above_tol(r.hred_drift)]
println(length(todo), " of ", length(rows), " rows have an H∘ℛ drift above ", REFINE_TOL)
out = Vector{Any}([merge(r, (step_division = 1, converged = !above_tol(r.hred_drift)))
                   for r in rows])
for r in rows[todo]
    check_sae_metadata(sae_path(r.n, r.seed), r.n, r.seed)
end
Threads.@threads for i in todo
    r = rows[i]
    network = load_network(sae_path(r.n, r.seed), r.n)
    k, drift, e_red = 1, r.hred_drift, r.reduction_error
    while above_tol(drift) && 2k <= REFINE_MAX_K
        k *= 2
        drift, e_red = reduced_at_step(network, r.mu, k)
    end
    out[i] = merge(r, (reduction_error = e_red, hred_drift = drift, step_division = k,
        converged = !above_tol(drift)))
    @printf("%s n = %2d μ = %.3f: e_red %.3e → %.3e at Δt/%d, drift %.1e → %.1e%s\n",
        r.method, r.n, r.mu, r.reduction_error, e_red, k, r.hred_drift, drift,
        above_tol(drift) ? " (not converged)" : "")
end

path = replace(errors_path("csv"), r"\.csv$" => "_refined.csv")
columns = keys(first(out))
open(path, "w") do io
    println(io, join(columns, ','))
    for r in out
        println(io, join((v isa AbstractFloat ? repr(v) : string(v) for v in values(r)), ','))
    end
end
println("wrote ", path)
