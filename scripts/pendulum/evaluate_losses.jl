# The three errors of a network trained by fit_vector_field.jl, for the network in INIT: what
# fit_vector_field.jl prints after training (reconstruction, vector field, energy), evaluated without
# training. It runs that script up to its training call, with the same environment variables, so on
# the same 6000 seeded states. Run from the repository root, in the scripts environment, for example
# for the left-inverse SAE with the SAE's decoder:
#
#   DATA=Mminus HMIN=-0.9 HMAX=3 NPOINTS=6000 SAMPLING=time ENERGY=true OUT=/dev/null \
#     ARCH=leftinverse LI_LAYERS=20 LI_AMBIENT=10 \
#     INIT=scripts/pendulum/weights/vector_field/Mminus_-0.9_3.0_leftinverse_half_time_energy_rec.h5 \
#     julia --startup-file=no --project=scripts scripts/pendulum/evaluate_losses.jl
#
# and with LI_UPSCALE=31 for the wide networks, BIORTHOGONAL=true for a biorthogonal lift.
const FIT = joinpath(@__DIR__, "fit_vector_field.jl")
src = readlines(FIT)
stop = findfirst(startswith("t = @elapsed losses = train()"), src)
include_string(
    Main, join(src[1:(stop - 1)], "\n") * """

@printf("%s: reconstruction %.4f, vector field %.4f, energy error %.4f\\n", basename(ENV["INIT"]),
    reconstruction(nn, X, V), VectorFieldLoss(arch, Hmat; reconstruction = false)(nn, X, V),
    norm(Hmat(nn(X)) .- Hmat(X)) / norm(Hmat(X)))
""",
    FIT)
