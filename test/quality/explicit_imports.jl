using ExplicitImports
using GMLDatasets
using Test

# `KernelAbstractions.zeros` is owned by `KernelInterface`, which is not a direct dependency.
const NON_OWNER_QUALIFIED = (
    :zeros,  # KernelInterface (via KernelAbstractions)
)

# Each name in an ignore tuple carries its owner in a comment.
const NON_PUBLIC_QUALIFIED = (
    :initial_condition,  # GeometricProblems.LinearWave
    :zeros              # KernelInterface (via KernelAbstractions)
)

# `src/GMLDatasets.jl` imports `KernelAbstractions` implicitly.
test_explicit_imports(GMLDatasets;
    no_implicit_imports = false,
    all_qualified_accesses_via_owners = (; ignore = NON_OWNER_QUALIFIED),
    all_qualified_accesses_are_public = (; ignore = NON_PUBLIC_QUALIFIED))
