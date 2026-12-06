# What more than one test file uses, and the packages every test file
# does: a helper, not a test. Every test process includes it before its
# test files (`TEST_HELPERS` in `test_groups.jl`), so that each test file
# runs on its own after it (TreeAMR's TESTING.md). A definition that a
# second test file uses goes here, never in a test file; a package that
# only one test file uses is that file's own `using`.

using Test
using TreeAMR
using TreeHydro

"""
    gate_run(f)

`f()`, a run that only testsets of the gate tier read, in a run whose tier
holds the gate, and `nothing` in the quick tier: a file's runs are
top-level constants that its testsets share, and a testset `@tier` leaves
out does not stop the run it would have read ("Testing" in `CODE.md`).
"""
gate_run(f) = tier_runs(:gate) ? f() : nothing

# The operators the conservative family wants for a second-order scheme:
# prolongation of order 3, one more than the scheme's own, as TreeAMR's
# interface-order rule has it. `evolution_tests.jl` refines nothing, so
# only the family matters there; it is spelled out so that the refined runs
# of step 5 differ from these in the mesh and in nothing else.
# `stepping_tests.jl` runs its two-level wave with them.
evolution_ops() = Operators(family=Conservative, prolongation=3, restriction=2)

# The conservative family at the interface order the scheme wants, as every
# other test file runs it: `reset_tests.jl`'s, and `vacuum_setup`'s below.
reset_ops() = Operators(family=Conservative, prolongation=3, restriction=2)

"""
Floors whose atmosphere pressure sits three orders above the pressure floor.

That gap is not decoration. A reset atmosphere cell is written as
`prim2con(eos, (ρ_atm, 0…, p_atm))` and read back by the next `con2prim`; if
`p_atm` sat *at* `p_floor`, the round trip could land a fraction of an ulp
below it and the pressure rule would fire on a cell the reset had just
placed — which is the configuration `Floors` refuses outright when `p_atm <
p_floor` and the one this leaves room around.
"""
reset_floors(::Type{T}) where {T} =
    Floors{T}(; ρ_atm=T(1 // 10^4), p_atm=T(1 // 10^5), p_floor=T(1 // 10^8))

# The state a step has to survive: blocks of gas alternating with blocks of
# vacuum a hundred times below `ρ_atm`, so that the interior of a vacuum
# block is still vacuum after one step while its edge is not.
# `reset_tests.jl` steps it through the integrator's hooks, and
# `stepping_tests.jl` through the by-owner and the broadcast stage
# arithmetic.
function vacuum_setup(::Type{T}, ::Val{D}; N=8, roots=2) where {T,D}
    forest = hydro_forest(Val(D), N; roots=roots, refined=false, T=T)
    U = FieldSet{T}(forest, D + 2; G=2)
    eos = IdealGas(T(7 // 5))
    floors = reset_floors(T)
    p = HydroProblem(U, reset_ops(); eos=eos, floors=floors, limiter=:minmod)
    u = statevector(U)
    arr = statearray(u, U)
    host = zeros(T, size(arr))
    zeros_ = ntuple(_ -> zero(T), Val(D))
    gas = prim2con(eos, (one(T), zeros_..., one(T)))
    vac = prim2con(eos, (floors.ρ_atm / 100, zeros_..., floors.p_atm / 100))
    for b in 1:nblocks(U), idx in CartesianIndices(ntuple(_ -> N, D))
        cell = isodd(b) ? vac : gas
        for v in 1:(D + 2)
            host[Tuple(idx)..., v, b] = cell[v]
        end
    end
    copyto!(arr, host)
    return (forest=forest, U=U, p=p, u=u, eos=eos, floors=floors)
end
