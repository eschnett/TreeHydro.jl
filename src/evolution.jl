# The right-hand side: the three field sets, the three kernels that write
# them, and the seven steps that call the kernels in order.
#
# This is the first file that touches the mesh. Everything before it is
# pointwise arithmetic on tuples — an equation of state, two conversions,
# two floor rules, a reconstruction and three Riemann solvers — and
# everything here is about *where* those numbers live and in what order
# they are computed. TreeAMR's `test/burgers.jl` is the worked example and
# this is that file with two steps added: a `con2prim` pass over every
# stored cell and the primitive field set it writes. See "The right-hand
# side" and "Field sets" in `CODE.md`.
#
# The three ghost widths are the thing to keep straight, and they are why
# every kernel below takes its `G`s as `Val`s:
#
#   * `U`, conserved, cell-centered, `G = 2` — the only evolved set, so the
#     state vector is `statevector(U)`;
#   * `P`, primitive, cell-centered, `G = 2` — the same layout as `U`, so
#     that one stored index serves both;
#   * `F_d`, `d = 1 … D`, `facecentered(D, d)`, `G = 0` — computed over the
#     closed range and never exchanged.
#
# Face `i` of a block (in `1 … N+1`) lies between cells `i−1` and `i`; cell
# `i` is stored at `i + G_P` in `P` and the face at `i + G_F` in `F_d`.
# Under `stored = true` — the `con2prim` launch, and nothing else here —
# the kernel's index *is* the stored index and adds nothing.

# --- parity across a reflecting face -------------------------------------

"""
    reflects(forest) -> Bool

Whether any face of `forest` is **reflecting** — TreeAMR's M10, declared
when the forest is built and filled by the ghost schedule itself, mirrored
copies with a sign per variable, on every backend. It is not a boundary
hook, and a case with reflecting faces needs none there.
"""
reflects(forest::Forest) = any(r -> r[1] || r[2], forest.reflecting)

"""
    state_parity(forest, nvars) -> Vector{NTuple{D,Parity}} or nothing

The parity of each variable of a **cell-centered** hydro field set under a
mirror across a face normal to each dimension, or `nothing` on a forest
with no reflecting face — where TreeAMR asks for none and the field set is
exactly what it was before (added 2026-09-29).

The conserved state `(ρ, S₁…S_D, E)` and the primitive set `(ρ, v₁…v_D, p,
λ, hit)` share the rule: slot `1 + d` is the `d` component of a vector and
changes sign in a mirror normal to `d` (`OddParity`) and in no other, and
everything else is a scalar — the density, the energy, the pressure, and
the primitive set's two diagnostic slots, the cell's signal speed
`max_d(|v_d| + c_s)` and its floor-hit flag, both of which are the same at
a point and at its mirror image. So one function serves `U` (`nvars = D +
2`) and `P` (`nvars = D + 4`), and it refuses any other count rather than
guess what the extra slots are.

This is physics the mesh cannot know, which is why TreeAMR refuses a field
set over a reflecting forest without it: a variable with no declared
parity has no value beyond the wall, and the first prolongation that reads
its ghosts would carry that into the interior. See "Boundaries" in
`CODE.md`.
"""
function state_parity(forest::Forest{D}, nvars::Integer) where {D}
    reflects(forest) || return nothing
    nvars in (D + 2, D + 4) || throw(ArgumentError(
        "a hydro field set holds the $(D + 2) conserved variables or the " *
        "$(D + 4) primitives and diagnostics, got nvars = $nvars: the parity " *
        "of an extra slot is physics this function does not know."))
    return [ntuple(e -> v == 1 + e ? OddParity : EvenParity, D) for v in 1:nvars]
end

"""
    flux_parity(forest, d) -> Vector{NTuple{D,Parity}} or nothing

The parity of each component of the flux set in direction `d` — the flux
of `(ρ, S₁…S_D, E)` through a face normal to `d` — or `nothing` on a forest
with no reflecting face. A flux is the product of a state variable and the
face normal, so in a mirror normal to `e` it takes the **product** of the
two parities: the variable's (odd for `S_e`) and the normal's (odd for `d =
e`). The mass flux through a face normal to `y` is odd across a wall normal
to `y`, and the `y` momentum flux through it — `ρ v_y² + p` — is even, as
the pressure is.

The flux sets carry no ghosts and are never mirrored, but TreeAMR asks
every field set over a reflecting forest for its parity, and the one given
is the true one rather than a placeholder.
"""
function flux_parity(forest::Forest{D}, d::Integer) where {D}
    reflects(forest) || return nothing
    odd(v, e) = (v == 1 + e) ⊻ (d == e)
    return [ntuple(e -> odd(v, e) ? OddParity : EvenParity, D) for v in 1:(D + 2)]
end

"""
    HydroProblem(U, ops; eos, floors, limiter, riemann = :hlle, fixup = true,
                 boundary = nothing, prims = nothing, fluxes = nothing,
                 accounting = ResetAccounting{T}(D + 2))

Everything a hydrodynamic right-hand side needs, built once per mesh: the
conserved state and its ghost schedule, the primitive set the
reconstruction reads, the `D` flux sets and their interface schedules, the
per-block spacings on whatever backend the data lives on, the equation of
state and the floors, and — as `Val`s, so that the kernels specialize on
them and no branch survives into the innermost loop — the dimension, the
three ghost widths, the limiter and the Riemann solver.

`U` is the only evolved set, so it is the one argument: `P` and the fluxes
are scratch, rewritten at every evaluation, and this builds them unless
they are handed in. After a [`regrid!`](@ref) the problem is rebuilt
rather than mutated, since both kinds of schedule and the spacings are
derived from the leaf array; pass the existing `prims` and `fluxes` when
doing so, because `regrid!` resized them in place (`fs => nothing`) and
reallocating them would throw that away.

**`limiter` has no default.** The cases choose differently and the choice
changes what is being measured: `:none` — the plain centered slope — is
what a convergence study wants, since a limiter clips at smooth extrema
and would hide the scheme's own order behind its footprint, while
`:minmod` or `:mc` is what a shock wants. `riemann` defaults to `:hlle`,
which is the decision recorded in "Riemann solver" in `CODE.md`: `:hllc`
is the comparison, measured on the Kelvin–Helmholtz instability, not the
baseline.

`fixup = false` skips the flux sets' [`unify!`](@ref) and nothing else —
the negative control for the conservation claim. `boundary` is the hook
[`fill_ghosts!`](@ref) calls on ghost regions facing outside a
non-periodic domain, or `nothing` for a fully periodic one.

`accounting` is the [`ResetAccounting`](@ref) that
[`reset_atmosphere!`](@ref) accumulates its injection and its hit count
into. It is mutable and host-side, and it is a *keyword* rather than
something the problem makes for itself because a run rebuilds its problem
after every regrid: [`evolve!`](@ref) creates one per run and hands the same
one to every problem it builds, so the totals survive the rebuild. The
default is a fresh record with the injection measurement off, which is what
a caller building a problem for one solve wants.

The layout requirements are checked here rather than discovered later: `U`
cell-centered with `G ≥ 2` in every dimension (the reconstruction reads
cells `i−2 … i+1`, and both sides of a same-level face must compute the
flux from the same four values — see "Conservation at coarse-fine faces"
in `CODE.md`), `P` with the same forest, ghost width and centering as `U`
so that one stored index serves both, and fluxes with `G = 0`.
"""
struct HydroProblem{T,D,GU,GP,GF,LIM,RS,FU,FP,FL,SC,IS,SP,EOS,FLR,BC,ACC}
    U::FU                        # conserved, cell-centered, G = 2
    P::FP                        # primitive + 2 diagnostic slots, same layout
    fluxes::FL                   # NTuple{D,FieldSet}, facecentered(D, d), G = 0
    schedule::SC
    ischeds::IS                  # NTuple{D,UnifySchedule}
    spacings::SP                 # per block, wherever the kernels run
    eos::EOS
    floors::FLR
    boundary::BC
    accounting::ACC              # host-side, mutable, never a kernel argument
    fixup::Bool
    valD::Val{D}
    valGU::Val{GU}
    valGP::Val{GP}
    valGF::Val{GF}
    limiter::Val{LIM}
    solver::Val{RS}
end

# The three admissible values of each, in the order `CODE.md` introduces
# them. Named here so that the constructor's message can list them and the
# list cannot drift from the methods that exist.
const HYDRO_LIMITERS = (:none, :minmod, :mc)
const HYDRO_SOLVERS = (:llf, :hlle, :hllc)

function HydroProblem(U::FieldSet{T,D}, ops::Operators; eos::EquationOfState,
                      floors::Floors, limiter::Union{Symbol,Nothing}=nothing,
                      riemann::Symbol=:hlle, fixup::Bool=true, boundary=nothing,
                      prims=nothing, fluxes=nothing,
                      accounting=ResetAccounting{float(real(T))}(D + 2)) where {T,D}
    forest = U.forest
    backend = get_backend(U.work)

    limiter === nothing && throw(ArgumentError(
        "HydroProblem has no default limiter: pass `limiter` explicitly, one " *
        "of $(HYDRO_LIMITERS). The choice is the case's, not the scheme's — " *
        ":none is the plain centered slope, which keeps the truncation error " *
        "a clean O(h²) and is what a convergence study measures, while a " *
        "limited slope is what keeps a shock monotone and clips at a smooth " *
        "extremum while doing it."))
    limiter in HYDRO_LIMITERS || throw(ArgumentError(
        "limiter must be one of $(HYDRO_LIMITERS), got :$limiter: the limiter " *
        "travels into the flux kernel as a Val and `slope` has a method for " *
        "each of those three and no others, so an unknown symbol would be a " *
        "MethodError inside a kernel launch rather than here."))
    riemann in HYDRO_SOLVERS || throw(ArgumentError(
        "riemann must be one of $(HYDRO_SOLVERS), got :$riemann: the solver " *
        "travels into the flux kernel as a Val and `riemann_flux` has a " *
        "method for each of those three and no others."))

    all(==(:cell), U.centering) || throw(ArgumentError(
        "the conserved state is cell-centered; got $(U.centering). A finite " *
        "volume scheme evolves cell averages, and the staggered sets here are " *
        "the fluxes, which this builds itself."))
    all(>=(2), U.G) || throw(ArgumentError(
        "the reconstruction reads cells i−2 … i+1, so the conserved state " *
        "needs G >= 2 in every dimension for the two sides of a same-level " *
        "face to compute the same flux from the same four values; got " *
        "G=$(U.G). It is also what the Conservative family's p = 3 " *
        "prolongation needs."))
    U.nvars == D + 2 || throw(ArgumentError(
        "the conserved state holds (ρ, S₁…S_D, E), which is $(D + 2) " *
        "variables in $D dimensions; got nvars=$(U.nvars)."))

    P = prims === nothing ?
        FieldSet{T}(forest, D + 4; G=U.G, centering=U.centering,
                    parity=state_parity(forest, D + 4), backend=backend) :
        prims
    P.forest === forest || throw(ArgumentError(
        "the primitive set must be over the same forest as the conserved " *
        "state: block indices come from the leaf array, and two forests with " *
        "the same leaves today would still be a different mesh tomorrow."))
    (P.G == U.G && P.centering == U.centering) || throw(ArgumentError(
        "the primitive set must have the conserved state's layout, G=$(U.G) " *
        "and centering $(U.centering); got G=$(P.G) and $(P.centering). The " *
        "con2prim pass runs over every stored cell of both and uses one index " *
        "for both, so a different ghost width would read the wrong cell."))
    P.nvars == D + 4 || throw(ArgumentError(
        "the primitive set holds the $(D + 2) primitives (ρ, v₁…v_D, p) and " *
        "two diagnostic slots — the cell's signal speed and its floor-hit " *
        "flag, both written by the con2prim kernel because block_mapreduce " *
        "maps a scalar function over one variable and cannot form |v| + c_s " *
        "from three; got nvars=$(P.nvars), expected $(D + 4)."))

    fluxes = fluxes === nothing ?
             ntuple(d -> FieldSet{T}(forest, D + 2; G=0,
                                     centering=facecentered(D, d),
                                     parity=flux_parity(forest, d), backend=backend),
                    D) : fluxes
    all(f -> all(==(0), f.G), fluxes) || throw(ArgumentError(
        "a flux set carries no ghosts: it is computed over the closed range " *
        "and never exchanged, and the interface fixup reads and writes " *
        "closed-range values only; got G=$(map(f -> f.G, fluxes))."))

    schedule = GhostSchedule(U, ops)
    ischeds = ntuple(d -> UnifySchedule(fluxes[d]), D)
    spacings = to_backend(backend, block_spacings(forest, T))
    GU, GP, GF = U.G, P.G, first(fluxes).G
    return HydroProblem{T,D,GU,GP,GF,limiter,riemann,typeof(U),typeof(P),
                        typeof(fluxes),typeof(schedule),typeof(ischeds),
                        typeof(spacings),typeof(eos),typeof(floors),
                        typeof(boundary),typeof(accounting)}(
        U, P, fluxes, schedule, ischeds, spacings, eos, floors, boundary,
        accounting, fixup,
        Val(D), Val(GU), Val(GP), Val(GF), Val(limiter), Val(riemann))
end

# --- the three kernels ----------------------------------------------------

# Step (2): the primitives, in **every stored cell** of every block, ghosts
# included. That is the whole point of the pass — the reconstruction reads
# primitives two cells into the neighbours, so a recovery over the owned
# range alone would leave the flux at a block's own boundary face reading
# zeros. The launch is `map_blocks!(…; stored = true)` and so the global
# index *is* the stored index: nothing is added to it anywhere below, and a
# kernel written for the owned range would be silently wrong here, since
# both are in bounds.
#
# It also writes the two diagnostic slots, because it is the only pass that
# holds all `D + 2` primitives of a cell at once: slot `D+3` the signal
# speed `max_d(|v_d| + c_s)`, which sets the time step, and slot `D+4` the
# floor-hit flag as a `1` or a `0`. `block_mapreduce` maps a scalar
# function over *one* variable's values, so it could form neither from the
# primitives themselves; with the numbers written down, `λ_max` and the
# floor count are plain reductions over one slot. See "Field sets" in
# `CODE.md`.
@kernel function con2prim_kernel!(prim, @Const(cons), eos, floors,
                                  ::Val{D}) where {D}
    I = @index(Global, NTuple)                     # already a stored index
    b = I[D + 1]
    c = ntuple(d -> I[d], Val(D))
    # `@inbounds` *inside* the closure, not around the `ntuple`. The
    # annotation propagates into an inlined callee only when that callee is
    # marked `@propagate_inbounds`, and an anonymous closure is not — so
    # `@inbounds ntuple(v -> cons[...], …)` compiles to the checked reads it
    # looks like it removed. This is the package's characteristic idiom, so
    # the mistake would be made `D + 2` values at a time; see "Bounds
    # checking in the kernels" in `CODE.md`.
    Ucell = ntuple(v -> @inbounds(cons[c..., v, b]), Val(D + 2))
    Pcell, hit = con2prim(eos, floors, Ucell)
    @inbounds for v in 1:(D + 2)
        prim[c..., v, b] = Pcell[v]
    end
    @inbounds prim[c..., D + 3, b] = signal_speed(eos, Pcell)
    # `one`/`zero` of a value rather than of a captured type: a `Type` in a
    # kernel closure is the leak "Running on a device" in `CODE.md` warns
    # about.
    @inbounds prim[c..., D + 4, b] = hit ? one(first(Pcell)) : zero(first(Pcell))
end

# Step (3): reconstruction and Riemann solve fused into one kernel per
# direction, launched over the flux set's **closed** range, so `I[d]` runs
# over `1 … N+1` and the transverse indices over `1 … N` — a block computes
# the flux on both of its own faces, and making the two sides of a
# coarse-fine face agree afterwards is `unify!`'s job: the face is a
# point the flux set shares between the blocks on its two sides
# (TreeAMR 0.3), and the coarse copy takes the fine faces' average.
#
# Face `I[d]` lies between cells `I[d]−1` and `I[d]`; cell `i` of `P` is
# stored at `i + GP[e]` per dimension, the face at `I[e] + GF[e]`.
# Transversally a face index *is* a cell index, in both field sets. This is
# the Burgers flux kernel's index arithmetic unchanged; what differs is
# that each of the four stencil points is a `D + 2`-tuple rather than one
# number.
@kernel function flux_kernel!(flux, @Const(prim), eos, floors, ::Val{D}, ::Val{GP},
                              ::Val{GF}, ::Val{d}, lim::Val,
                              solver::Val) where {D,GP,GF,d}
    I = @index(Global, NTuple)                     # (i1..iD, block)
    b = I[D + 1]
    c = ntuple(e -> I[e] + GP[e], Val(D))
    m1 = Base.setindex(c, c[d] - 1, d)
    m2 = Base.setindex(c, c[d] - 2, d)
    p1 = Base.setindex(c, c[d] + 1, d)

    P₋₂ = ntuple(v -> @inbounds(prim[m2..., v, b]), Val(D + 2))
    P₋₁ = ntuple(v -> @inbounds(prim[m1..., v, b]), Val(D + 2))
    P₀ = ntuple(v -> @inbounds(prim[c..., v, b]), Val(D + 2))
    P₊₁ = ntuple(v -> @inbounds(prim[p1..., v, b]), Val(D + 2))

    P_L, P_R = face_states(lim, eos, floors, P₋₂, P₋₁, P₀, P₊₁)
    F = riemann_flux(solver, eos, P_L, P_R, Val(d))

    f = ntuple(e -> I[e] + GF[e], Val(D))
    @inbounds for v in 1:(D + 2)
        flux[f..., v, b] = F[v]
    end
end

# Step (5): `du = −Σ_d (F_d[i+1] − F_d[i]) / h` for every one of the
# `D + 2` conserved variables, over the state's owned cells and written
# straight into the state layout.
#
# All `D` flux sets share one `GF`, which is what lets one stored index
# serve every direction. The sum over directions is written out, one method
# per dimension, rather than as a loop over `d` (amended in step 14): a loop
# indexes the tuple of flux arrays with a *runtime* `d`, which the compiler
# neither unrolls nor resolves, and that cost the kernel 6.35 ms against
# 1.41 ms written out — the same additions in the same order, bit for bit.
# `+(z, a, b)` is `(z + a) + b`, so the order is the loop's.
@inline face_difference(F, c, v, b, ::Val{d}) where {d} =
    @inbounds F[Base.setindex(c, c[d] + 1, d)..., v, b] - F[c..., v, b]

@inline flux_difference_sum(z, F::NTuple{1,Any}, c, v, b) =
    z + face_difference(F[1], c, v, b, Val(1))
@inline flux_difference_sum(z, F::NTuple{2,Any}, c, v, b) =
    z + face_difference(F[1], c, v, b, Val(1)) + face_difference(F[2], c, v, b, Val(2))
@inline flux_difference_sum(z, F::NTuple{3,Any}, c, v, b) =
    z + face_difference(F[1], c, v, b, Val(1)) + face_difference(F[2], c, v, b, Val(2)) +
    face_difference(F[3], c, v, b, Val(3))

@kernel function divergence_kernel!(du, fluxes, @Const(spacings), ::Val{D},
                                    ::Val{GF}) where {D,GF}
    I = @index(Global, NTuple)                     # (i1..iD, block)
    b = I[D + 1]
    c = ntuple(e -> I[e] + GF[e], Val(D))
    o = ntuple(e -> I[e], Val(D))
    h = @inbounds spacings[b]
    for v in 1:(D + 2)
        acc = flux_difference_sum(zero(eltype(du)), fluxes, c, v, b)
        # A source term would enter here, as `du = −ΔF/h + S_v(P)`: gravity,
        # a geometric source in curvilinear coordinates, the GRMHD
        # connection terms. The Euler system on a Cartesian mesh has none,
        # so the slot is empty and named rather than absent — it is the one
        # line that would change (see "The right-hand side" in `CODE.md`).
        @inbounds du[o..., v, b] = -acc / h
    end
end

# --- the right-hand side --------------------------------------------------

"""
    hydro_rhs!(du, u, p::HydroProblem, t)

The seven-step conservative right-hand side, written out by the application
as "The right-hand side" in `CODE.md` sets it out:

    scatter!(U, u)                          # (0) state → working array
    fill_ghosts!(U, schedule; boundary)     # (1) conserved ghosts
    con2prim over every stored cell         # (2) primitives, ghosts included
    for d in 1:D                            # (3) reconstruct + Riemann
        unify!(F_d, …)                      # (4) the fixup, unless fixup = false
    end
    du = −Σ_d ΔF_d / h                      # (5) the divergence
    unify!(du, U, schedule)                 # (6) keep the state unified

There is no `semidiscretize`-style wrapper, here as everywhere: the mesh
supplies the launches and the exchange, the application supplies the
physics and the order.

**Pure in `(u, t)`, and it never mutates `u`.** `P` and the flux sets are
scratch, fully rewritten at every evaluation, and nothing reads them from a
previous one; the atmosphere reset that does touch the state acts on the
*stage* vector from inside the integrator's limiter hook, which is where
the method defines that to happen (see "Floors and the atmosphere" in
`CODE.md`).

**Step (6) changes no bit, and is there anyway.** TreeAMR's rule is that
every state an application stores is unified at all times — every copy of a
point that several blocks share holds the value the fill would give it —
and that every right-hand side ends with this call. A cell-centered set has
no shared point, so `u` is unified by construction and the call returns
before any launch or message; it is the line a state with a staggered field
in it, GRMHD's face-centered `B`, cannot do without. Unlike step (4) it does
not depend on `fixup`. See "Every stored state is unified" in `CODE.md`.

The `ntuple` over `Val(D)` is not decoration: it unrolls the direction loop
so that each launch gets a *constant* `Val(d)`, which is what the flux
kernel specializes its face dimension on.
"""
function hydro_rhs!(du, u, p::HydroProblem{T,D}, t) where {T,D}
    scatter!(p.U, u)
    fill_ghosts!(p.U, p.schedule; boundary=p.boundary)
    map_blocks!(con2prim_kernel!, p.P, p.P.work, p.U.work, p.eos, p.floors, p.valD;
                stored=true)
    ntuple(Val(D)) do d
        map_blocks!(flux_kernel!, p.fluxes[d], p.fluxes[d].work, p.P.work, p.eos,
                    p.floors, p.valD, p.valGP, p.valGF, Val(d), p.limiter, p.solver)
        p.fixup && unify!(p.fluxes[d], p.ischeds[d])
        nothing
    end
    map_blocks!(divergence_kernel!, p.U, statearray(du, p.U),
                map(f -> f.work, p.fluxes), p.spacings, p.valD, p.valGF)
    unify!(du, p.U, p.schedule)
    return nothing
end

"""
    update_primitives!(p::HydroProblem, u)

Steps (0) to (2) of [`hydro_rhs!`](@ref) and no further: scatter `u` into
the conserved set, fill its ghosts, and recover the primitives in every
stored cell. Returns the primitive field set.

A driver needs this outside a right-hand-side evaluation — before the
first step, to measure `λ_max` for the time step; after a chunk, to feed
the refinement criterion, which reads `ρ` and `p`; after a regrid, before
anything asks `P` a question. Computing the fluxes as well would be the
expensive two thirds of an evaluation thrown away.

`P` is scratch, so this leaves the problem in exactly the state a
subsequent [`hydro_rhs!`](@ref) would overwrite anyway.
"""
function update_primitives!(p::HydroProblem{T,D}, u) where {T,D}
    scatter!(p.U, u)
    fill_ghosts!(p.U, p.schedule; boundary=p.boundary)
    map_blocks!(con2prim_kernel!, p.P, p.P.work, p.U.work, p.eos, p.floors, p.valD;
                stored=true)
    return p.P
end

"""
    max_signal_speed(P::FieldSet)
    max_signal_speed(p::HydroProblem)

`λ_max = max over owned cells of max_d (|v_d| + c_s)`, the fastest signal
anywhere on the mesh — the number the global time step is built from (see
[`hydro_dt`](@ref) and "Time integration and the time step" in `CODE.md`).

**Two entry points, one implementation** (the split arrived in step 7, as
[`hydro_flags`](@ref)'s did and for the same reason): the driver's
initial-data cycle has no [`HydroProblem`](@ref) to hold a primitive set,
because the forest is still changing under it, and measures the speed on a
scratch set instead.

**`P` must be current**: this reads diagnostic slot `D + 3`, which the
`con2prim` kernel wrote at the last [`hydro_rhs!`](@ref) or
[`update_primitives!`](@ref) call. It is a plain
[`block_mapreduce`](@ref) over that one slot precisely because the slot
exists — a reduction cannot form `|v| + c_s` from three variables, so the
kernel that held all three wrote the number down.

**One number for the whole mesh**, through TreeAMR's `mesh_mapreduce`: the
per-block maxima combined in block order on each rank and across ranks in
rank order, so the answer moves neither with the thread count nor with the
rank count (amended 2026-10-02, for MPI: it was `maximum` of TreeAMR's
per-block `block_mapreduce`, which the same bits serially, and over a
distributed forest a rank's own speed — so every rank would have sized its
own step and taken its own number of them, and the exchange would have
hung). A maximum is exact under any association.
"""
max_signal_speed(p::HydroProblem) = max_signal_speed(p.P)

function max_signal_speed(P::FieldSet{T,D}) where {T,D}
    R = float(real(T))
    P.nvars == D + 4 || throw(ArgumentError(
        "the signal speed lives in diagnostic slot $(D + 3) of the primitive " *
        "set, which the con2prim kernel writes; got nvars=$(P.nvars) where " *
        "$(D + 4) was expected."))
    return mesh_mapreduce(identity, max, zero(R), P; vars=D + 3)
end

"""
    floor_hits(p::HydroProblem)

How many **owned** cells had a floor fire in them when the primitives were
last recovered, as an `Int`: the sum of diagnostic slot `D + 4`, which the
`con2prim` kernel wrote as a `1` or a `0` per cell.

The count is a measurement the design depends on and not a diagnostic (see
"Floors and the atmosphere" in `CODE.md`): where it is zero the
conservation claim is the plain one, and where it is not, the drift is
claimed net of a measured injection. This is the *owned* population;
[`ghost_floor_hits`](@ref) is the other one.

**Whose flags they are depends on who wrote the slot last**, and both
callers want that. After [`hydro_rhs!`](@ref) or
[`update_primitives!`](@ref) the slot holds the `con2prim` pass's flags over
every owned cell, which is the count the driver accumulates per chunk; after
[`reset_atmosphere!`](@ref) it holds the reset's own, which is how the reset
counts the cells it changed. `P` is scratch and is rewritten in full by the
next evaluation, so the two never mix within one measurement.

Requires `P` to be current, as [`max_signal_speed`](@ref) does.

**Over the whole mesh**, through `mesh_mapreduce`, and so collective over a
distributed forest (amended 2026-10-02, for MPI); the reset's own count,
which runs at every stage, takes this rank's share alone and is combined
where it is reported (see [`ResetAccounting`](@ref)). The sum is of `0`s and
`1`s and exact in any order.
"""
function floor_hits(p::HydroProblem{T,D}) where {T,D}
    R = float(real(T))
    return roundint(mesh_mapreduce(identity, +, zero(R), p.P; vars=D + 4))
end

# This rank's share of `floor_hits`, with no message: the count the reset
# adds at every stage and every step, where a collective per call would put
# a synchronization of every rank on the per-evaluation path for a number
# that is read once per chunk.
function local_floor_hits(p::HydroProblem{T,D}) where {T,D}
    R = float(real(T))
    values = block_mapreduce(identity, +, zero(R), p.P; vars=D + 4)
    return isempty(values) ? 0 : roundint(sum(values))
end

# The ghost population's count. `block_mapreduce` reduces a block's
# *interior*, which is the whole of what it offers and exactly what this one
# cannot use, so this is the one reduction in the package written as a
# launch of its own: one work item per block, each summing the flag slot
# over its own block's stored cells and skipping the owned ones, with the
# per-block values combined on the host in **block order**. That is
# TreeAMR's own discipline for `block_mapreduce`, spelled out here because
# the range is the application's this once (see "Field sets" in `CODE.md`).
#
# `S` is the stored extent and `N`, `G` the owned range inside it; all three
# travel as `Val`s so the loops unroll and the kernel holds no host array
# beyond its output.
@kernel function ghost_flags_kernel!(counts, @Const(prim), init, slot::Int,
                                     ::Val{D}, ::Val{G}, ::Val{N},
                                     ::Val{S}) where {D,G,N,S}
    b = @index(Global)
    acc = init
    for c in CartesianIndices(S)
        idx = Tuple(c)
        owned = true
        for d in 1:D
            owned &= G[d] < idx[d] ≤ G[d] + N
        end
        owned || (acc += prim[idx..., slot, b])
    end
    counts[b] = acc
end

"""
    ghost_floor_hits(p::HydroProblem)

How many **ghost** entries had a floor fire in them when the primitives were
last recovered, as an `Int`: diagnostic slot `D + 4` summed over each
block's stored extent *minus* its owned range.

The other half of [`floor_hits`](@ref)'s population split, and the reason
the split exists. The ghost cells of `U` are filled by prolongation across
a coarse-fine face, and that prolongation is unlimited and acts on `ρ`, `S`
and `E` *separately* — so across a strong shock it can produce a fine ghost
whose internal energy `E − ½S²/ρ` is negative, which `con2prim` then floors.
Whether it does, and how often against the owned count, is the concrete
measurement that decides whether to ask upstream for a limited,
positivity-preserving prolongation; `CODE.md` puts that question under
"Field sets" and answers it on the Sedov blast. A count that is zero here on
Sod and on the entropy wave is what says the question is about Sedov and not
about the exchange in general.

**Ghost *entries* are counted, not cells.** A physical cell that is a ghost
of two blocks contributes twice, because what is being measured is how often
the recovery meets an unphysical ghost, not how many cells of the domain are
unphysical — and the two are different questions at a face where several
blocks meet.

Requires `P` to be current over the **stored** extent, which
[`update_primitives!`](@ref) and [`hydro_rhs!`](@ref) both leave it: the
`con2prim` pass is the `stored = true` launch. Note that
[`reset_atmosphere!`](@ref) writes the slot for owned cells only, so this
must be asked after a recovery and not after a reset.
"""
function ghost_floor_hits(p::HydroProblem{T,D}) where {T,D}
    R = float(real(T))
    P = p.P
    n = nblocks(P)
    # A rank with no blocks has no ghosts and launches nothing; it still
    # takes part in the combination below, which is collective.
    n == 0 && return rank_reduce(+, P, 0; present=false)
    backend = get_backend(P.work)
    counts = allocate(backend, R, (n,))
    S = ntuple(d -> size(P.work, d), D)
    # By owner, as every block-shaped launch in TreeAMR is since 0.1.3: each
    # block's flags are summed on the thread that wrote them.
    TreeAMR.launch_by_owner!(ghost_flags_kernel!, backend, counts, P.work, zero(R),
                             D + 4, p.valD, Val(P.G), Val(P.forest.N), Val(S);
                             ndrange=(n,))
    synchronize(backend)
    host = Array(counts)
    total = 0
    for b in 1:n
        total += roundint(host[b])
    end
    # Across ranks in rank order (amended 2026-10-02, for MPI): an integer
    # sum, so exact whatever the partition.
    return rank_reduce(+, P, total)
end

"""
    hydro_dt(forest, cfl, λ_max, ::Val{D})

The global time step, `cfl · h_min / (D · λ_max)`.

One step for the whole hierarchy, from the finest spacing and the fastest
signal: TreeAMR has no subcycling. The `D` is the sum over
directions of an unsplit scheme's CFL condition, bounded above by
`D · λ_max` — slightly conservative, and simpler than a per-cell sum. See
"Time integration and the time step" in `CODE.md`, which is also where the
driver's obligation to re-measure `λ_max` at the end of each chunk is set
out.
"""
hydro_dt(forest, cfl::T, λ::T, ::Val{D}) where {T,D} =
    cfl * minimum_spacing(T, forest) / (D * λ)

"""
    conserved_totals(U::FieldSet)

The domain integral `Σ hᴰ U_v` of each of the `D + 2` conserved variables,
as a tuple.

The quantity the conservation claim is about, and there are `D + 2` of
them here where Burgers had one: total mass, each momentum component and
the total energy, each with its own integral and its own scale (see
[`conserved_scales`](@ref) and "Conservation at coarse-fine faces" in
`CODE.md`). Per block through [`total_mass`](@ref), which is TreeAMR's
volume-weighted `mesh_mapreduce`, and combined in block order, so the value
does not move with the thread count.
"""
conserved_totals(U::FieldSet{T,D}) where {T,D} =
    ntuple(v -> total_mass(U, v), Val(D + 2))

"""
    conserved_totals(U::FieldSet, u::AbstractVector)

The same `D + 2` integrals taken over a **state vector** instead of over the
working array: `Σ_b h_bᴰ Σ_cells u_v`, with `U` supplying the layout and the
per-block spacings.

[`reset_atmosphere!`](@ref) is the caller, and it is why the method exists.
The reset acts on a stage vector the integrator owns, in between two
right-hand-side evaluations, so there is no scatter at that moment and the
working array holds some other stage's numbers; measuring the injection off
`U` would measure the wrong state. TreeAMR's `mesh_mapreduce` offers exactly
this pair of forms for exactly this reason.

One `mesh_mapreduce` per variable, weighted by the cell volume — the same
call `total_mass` makes for the field-set form, so the two methods combine
their per-block values identically. That call is the one place a reduction
crosses blocks: the per-block values are scaled and combined on the host
there, and under MPI (TreeAMR's M7) across ranks as well, so this total
turns global without a communicator appearing in this package. See "Field
sets" and "Multi-threading" in `CODE.md`.

Where nothing has been written between two calls the two results are
**bit-identical** — the same numbers reduced in the same order — which is
what makes the injection of a reset that fired nowhere exactly zero rather
than zero to a tolerance.
"""
function conserved_totals(U::FieldSet{T,D}, u::AbstractVector) where {T,D}
    forest = U.forest
    # `float(real(T))` inline rather than a local `R` the closures capture,
    # as TreeAMR's `total_mass` does: a closure over a local holding a type
    # stores it as a `DataType`, which upstream measured (on Julia 1.10) as a
    # dynamic dispatch per block (see its `volume_weighted_norm`).
    init = zero(float(real(T)))
    cellvolume(key) = spacing(float(real(T)), forest, key)^D
    return ntuple(v -> mesh_mapreduce(identity, +, init, U, u; vars=v,
                                      weight=cellvolume), Val(D + 2))
end

"""
    conserved_scales(U::FieldSet)

`Σ hᴰ |U_v|` for each of the `D + 2` conserved variables, as a tuple — the
scale each drift in [`conserved_totals`](@ref) is roundoff against.

The absolute value matters: a momentum component whose total is zero by
symmetry — the Kelvin–Helmholtz `S_y`, every Sedov `S_d` — would otherwise
be compared against nothing at all, and the mass integral itself can be
small through cancellation for a field that changes sign.

One volume-weighted `mesh_mapreduce` of `abs` per variable, the combination
[`conserved_totals`](@ref) uses, so a total and its scale are reduced the
same way and both turn global under M7 in the one place TreeAMR reduces
across blocks and ranks. See "Multi-threading" in `CODE.md`.
"""
function conserved_scales(U::FieldSet{T,D}) where {T,D}
    forest = U.forest
    init = zero(float(real(T)))
    cellvolume(key) = spacing(float(real(T)), forest, key)^D
    return ntuple(v -> mesh_mapreduce(abs, +, init, U; vars=v,
                                      weight=cellvolume), Val(D + 2))
end

# The three places the atmosphere reset may act, in the order `CODE.md`
# introduces them. Named here so that both `hydro_solve!` and `evolve!` can
# refuse an unknown one with the same sentence.
const HYDRO_RESETS = (:stage, :step, :none)

"""
    check_reset(reset) -> reset

`reset` if it is one of `$(HYDRO_RESETS)`, an `ArgumentError` saying what
each of them means otherwise.

Split out so that [`evolve!`](@ref) can refuse a typo before it adapts a
mesh rather than at the first chunk, and so that the two callers cannot
drift apart on what the admissible values are.
"""
function check_reset(reset::Symbol)
    reset in HYDRO_RESETS || throw(ArgumentError(
        "reset must be one of $(HYDRO_RESETS), got :$reset: :stage runs the " *
        "atmosphere reset on every stage value the right-hand side reads and " *
        "on every step's result, which is GRMHD practice and the default; " *
        ":step runs it once on the step's result, which is " *
        "the cheaper hook and the comparison the Sedov blast measures; and " *
        ":none leaves the conserved state alone, which is the first draft's " *
        "behaviour and the negative control. See \"Floors and the " *
        "atmosphere\" in CODE.md."))
    return reset
end

"""
    forest_levels(forest) -> sorted Vector{Int}

The refinement levels the forest's leaves actually occupy, sorted and
without duplicates.

A one-line mesh query, here because every conservation claim this package
makes across a coarse-fine face rests on the mesh *having* one, and
`nblocks > roots^D` does not say that on its own — a forest could have been
refined and coarsened back. `[0, 1]` is what the static two-level
hierarchies of [`hydro_forest`](@ref) and [`sod_forest`](@ref) must report,
and a run that quietly produced `[0]` would pass every drift assertion for
the wrong reason (see "Conservation at coarse-fine faces" in `CODE.md`).
"""
forest_levels(forest) = sort(unique(level.(forest.leaves)))

"""
    convergence_rate(hs, errs)

Least-squares slope of `log(err)` against `log(h)` — the measured order of
a convergence study, from more than two resolutions at once so that one
noisy point does not become the answer.

TreeWave's and TreeAMR's, copied rather than depended on, as
`precision.jl` and `device.jl` are.
"""
function convergence_rate(hs, errs)
    x = log.(hs)
    y = log.(errs)
    n = length(x)
    x̄, ȳ = sum(x) / n, sum(y) / n
    return sum((x .- x̄) .* (y .- ȳ)) / sum((x .- x̄) .^ 2)
end
