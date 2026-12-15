# TreeHydro.jl — Design

TreeHydro.jl solves the equations of Newtonian ideal hydrodynamics with a
high-resolution shock-capturing (HRSC) finite-volume scheme on an
adaptively refined mesh. It is the second worked example for
[TreeAMR.jl](https://github.com/eschnett/TreeAMR.jl), and the
*conservative* one. [TreeWave](https://github.com/eschnett/TreeWave.jl)
shows the mesh under a second-order finite-difference scheme that needs
nothing special at coarse-fine faces; this package shows it under a
finite-volume scheme that needs everything TreeAMR's M8 milestone added —
the conservative operator family, per-field-set ghost widths, ghost-free
face-centered flux fields, and the interface flux restriction that makes
the scheme conserve across refinement boundaries.

**Status.** Complete. Every number is in
[Measured results](#measured-results), beside the prediction it confirms or
corrects. Every physics number there comes from a test that runs on every
push; the exceptions are said where they stand — the timings, the benchmark
and Symmetry tables, the opt-in device runs, and two rows recorded but not
run in the suite (the ramp's `h = 1/1024` in step 6 and the `D = 2` tube at
`N = 32` in step 5). What was not measured, or was measured and
deliberately not built, is under [Possible
extensions](#possible-extensions); H7, higher-order reconstruction, stays
optional and is not planned. Two things this package needed from TreeAMR
before its first milestone are under [Upstream
prerequisites](#upstream-prerequisites). How the package got here — the
milestones and their steps, who decided what and when, the alternatives
tried, and the measurements that later ones replaced — is in
[HISTORY.md](HISTORY.md); a step number below, and the "Step N" headings of
[Measured results](#measured-results), name a step of the plan listed at
the top of [HISTORY.md](HISTORY.md#milestones-and-steps).

**Contents**

- [Goals](#goals)
- [Scope and non-goals](#scope-and-non-goals)
- [Upstream prerequisites](#upstream-prerequisites)
- [The equations](#the-equations)
- [The scheme](#the-scheme)
  - [Field sets](#field-sets)
  - [Reconstruction](#reconstruction)
  - [Riemann solver](#riemann-solver)
  - [Time integration and the time step](#time-integration-and-the-time-step)
  - [Floors and the atmosphere](#floors-and-the-atmosphere)
  - [What has a GRMHD counterpart, and what is deliberately not used](#what-has-a-grmhd-counterpart-and-what-is-deliberately-not-used)
- [The right-hand side](#the-right-hand-side)
- [Conservation at coarse-fine faces](#conservation-at-coarse-fine-faces)
- [Every stored state is unified](#every-stored-state-is-unified)
- [Operator order](#operator-order)
- [Boundaries](#boundaries)
- [The cases](#the-cases)
  - [Entropy wave](#entropy-wave)
  - [Sod shock tube](#sod-shock-tube)
  - [Sedov blast wave](#sedov-blast-wave)
  - [Kelvin–Helmholtz instability](#kelvinhelmholtz-instability)
- [The refinement criterion](#the-refinement-criterion)
- [Regridding: one driver, restart per chunk](#regridding-one-driver-restart-per-chunk)
- [Checkpoint and restart](#checkpoint-and-restart)
- [Precision](#precision)
- [Multi-threading](#multi-threading)
- [Running on a device](#running-on-a-device)
- [Running distributed](#running-distributed)
- [File layout](#file-layout)
- [Testing](#testing)
- [Measured results](#measured-results)
  - [Step 3 — the entropy wave on the uniform mesh](#step-3--the-entropy-wave-on-the-uniform-mesh)
  - [Step 4 — Sod on the uniform mesh](#step-4--sod-on-the-uniform-mesh)
  - [Step 5 — the static two-level mesh](#step-5--the-static-two-level-mesh)
  - [Step 6 — the refinement criterion](#step-6--the-refinement-criterion)
  - [Step 7 — the driver and the tracked shock tube](#step-7--the-driver-and-the-tracked-shock-tube)
  - [Step 8 — the atmosphere reset](#step-8--the-atmosphere-reset)
  - [Step 9 — the Sedov blast](#step-9--the-sedov-blast)
  - [Step 10 — Kelvin–Helmholtz](#step-10--kelvinhelmholtz)
  - [Step 11 — the viewers and the figure job](#step-11--the-viewers-and-the-figure-job)
  - [A movie](#a-movie)
  - [Raising the level cap](#raising-the-level-cap)
  - [Bounds checking in the kernels](#bounds-checking-in-the-kernels)
  - [Step 13 — threads](#step-13--threads)
  - [Step 14 — the benchmark and the device](#step-14--the-benchmark-and-the-device)
  - [Step 12 — precision](#step-12--precision)
  - [Checkpoint and restart, measured](#checkpoint-and-restart-measured)
  - [Reflecting walls, measured](#reflecting-walls-measured)
  - [The zoom showcase](#the-zoom-showcase)
- [Possible extensions](#possible-extensions)
- [Open questions](#open-questions)

## Goals

- **Exercise M8 end to end**, from a real downstream package using the
  public API only: a cell-centered state with `G = 2` and `Conservative`
  operators; `D` face-centered flux sets with `G = 0`;
  `UnifySchedule` / `unify!` (TreeAMR 0.3; `InterfaceSchedule` /
  `restrict_interfaces!` before it); `regrid!` over
  `fs => schedule` pairs, including `fs => nothing` for the sets that are
  merely resized; and the physical-boundary hook, which no downstream
  code has used yet (TreeWave is periodic throughout). The particular
  things to stress, from `TODO.md`: regridding, and conservation across
  refinement boundaries.
- **Rehearse a relativistic MHD code.** The eventual goal (not of this
  package) is GRMHD, so every numerical method here is chosen to have a
  direct GRMHD counterpart, and methods that only work for Newtonian
  hydro are avoided even where they would be better here. The table under
  [What has a GRMHD counterpart](#what-has-a-grmhd-counterpart-and-what-is-deliberately-not-used)
  is the checklist.
- **Be small.** One equation system, one scheme with a handful of
  switches, four initial conditions, one time-stepping driver.
- **Run in the caller's floating-point type, on the caller's backend, on
  any thread count with bit-identical results**, as TreeWave does and
  for the same reasons. Nothing here is new in that respect; it is
  inherited discipline — and so is the one qualification it carries. The
  state, the mesh, the schedule, every per-block value and every max, min
  or integer reduction are bit-identical across thread counts; a
  floating-point *sum* — the conserved totals, the L1 norms, the injection
  — is promised to roundoff only, across thread counts, rank counts,
  backends and machines. Today those sums are exact as well, because the
  CPU fold under `block_mapreduce` is unchanged; the promise is what a
  test may lean on. See [Multi-threading](#multi-threading).
- **Produce a picture worth looking at.** The 2D Kelvin–Helmholtz
  instability is the case that exists for this, alongside what it
  measures.

## Scope and non-goals

- **Newtonian Euler equations, ideal-gas equation of state.** No
  gravity, no source terms, no viscosity, no cooling. The RHS keeps the
  *slot* where source terms go, because GRMHD has geometric sources and
  the structure `∂ₜU = −∇·F + S` should not need rearranging later; the
  slot is empty here.
- **No MHD.** Constrained-transport MHD is the next package, not a
  later milestone of this one. It needs two things TreeAMR has specified
  but not implemented — a state vector spanning several field sets (the
  cell-centered hydro state *and* the face-centered `B`), and a
  divergence-preserving prolongation of face fields, which is not a
  tensor product and is an application operator. TreeHydro is deliberately
  the package that does *not* need either: one evolved field set, one
  schedule, so that the M8 features are exercised without those two open
  items in the way. What TreeHydro settles — primitive recovery as an
  explicit fallible step, the atmosphere reset, HLL-family fluxes,
  primitive reconstruction, the chunked regrid driver — is what the MHD
  package inherits unchanged.
- **Second-order reconstruction.** Piecewise-linear MUSCL with a
  limiter, which is `G = 2`. Higher order (PPM, WENO) is a listed
  extension with a known price (`G = 3` and the interface-order rule
  re-measured), not a milestone.
- **No mesh machinery.** Anything about trees, ghosts, or interpolation
  belongs upstream. The one place this package is likely to *want*
  something from the mesh — a limited, positivity-preserving
  prolongation of hydro data — is recorded as an upstream question
  rather than built here (see [Operator order](#operator-order)).
- **Not a production code.** `evolve!` writes checkpoints and restarts
  from them, through TreeAMR's `save_checkpoint` and `load_checkpoint`, so
  that the long device runs TreeAMR's M9a names can outlast a queue's day.
  Those two functions are TreeIOHDF5's since TreeAMR 0.2, and TreeIOHDF5 is
  a dependency of this package. It is still not a production code in the
  other two senses — no unit system, and output only for the viewers. See
  [Checkpoint and restart](#checkpoint-and-restart).
- **Dirichlet physical boundaries, and reflecting faces.** Dirichlet
  boundaries are what the device-capable `CellBoundary` hook can express,
  and — set to the initial state — they are exact for a shock tube or a
  blast wave until a wave reaches the boundary, which the driver checks in
  advance. Reflection TreeAMR has had since 0.1.3 as a **first-class
  face** and not a hook at all — M10 declares it on the forest and the
  ghost schedule fills it with mirrored copies and a sign per variable, on
  every backend. This package wires it through, and the Kelvin–Helmholtz
  half box uses it; see [Boundaries](#boundaries). Outflow is CPU-only
  upstream and unused.

  **Inconsistent:** TreeAMR's own `HISTORY.md` ("Domain and boundaries")
  records outflow faces arriving on 2026-10-13 as a face kind filled by
  transfers, on every backend; the sentence above says outflow is CPU-only
  upstream.

## Upstream prerequisites

Two things this package needs from TreeAMR, both about the storage rather
than the physics, which is why they go upstream instead of being spelled
out here:

1. **`map_blocks!(kernel!, fs, …; stored = true)`** — a launch over every
   *stored* point of every block, ghosts included, beside the existing
   owned and closed ranges. The consumer is the `con2prim` pass of step
   (2) of the right-hand side: the reconstruction reads primitives two
   cells into the neighbours, and with the exchange in conserved
   variables those primitives have to be recovered in the ghost cells. A
   pointwise kernel over the stored extent is a statement about the
   layout, not about hydrodynamics.
2. **An all-variables form of the coordinate callbacks** —
   `fill_by_coordinates!`, `adapt_to_initial_data!`'s `initial`, and
   `CellBoundary` / `boundary_by_coordinates` — called once per point and
   returning every variable at once, beside the present
   `(x, v) -> value` form. The consumer is `prim2con`: an initial or
   boundary state is a primitive state converted to a conserved one, and
   the conversion needs all the primitives at once. Per variable it would
   be evaluated `D + 2` times per cell, and in the boundary hook's case
   at every RHS evaluation.

Both are in TreeAMR's releases, and TreeAMR comes from the General
registry, so what the tests see is a released version and a change
upstream arrives here only with a release; the compat bound is under
[File layout](#file-layout).

`test/prerequisite_tests.jl` asserts the two prerequisites rather than
assuming them — that `fill_by_coordinates!(AllVariables(f), fs)` fills a
field set with *bit-for-bit* the numbers the per-variable form does (the
convergence studies compare against numbers the two forms must agree on,
so agreement to roundoff would put a floor under every error this package
measures), and that `map_blocks!(…; stored = true)` reaches every stored
point with the kernel's index *as* the stored index, checked on a
face-centered set with `G = (0, 1)` so that a per-dimension ghost width
with a zero in it is what is tested. The rest of the M8 surface —
`UnifySchedule`, `unify!`, `isunified`, `CellBoundary`,
`boundary_by_coordinates`, `firing_boxes`, `block_mapreduce` — is checked
as a list of exported names, which is the cheapest thing that fails when a
release moves under a rename.

## The equations

The Euler equations in `D` dimensions, in conservation form, for the
**conserved variables** `U = (ρ, S₁, …, S_D, E)` — mass density,
momentum density, total energy density — with `nvars = D + 2`:

    ∂ₜ ρ   + ∂_d (ρ v_d)             = 0
    ∂ₜ S_i + ∂_d (S_i v_d + p δ_id)  = 0
    ∂ₜ E   + ∂_d ((E + p) v_d)       = 0

The **primitive variables** are `P = (ρ, v₁, …, v_D, p)`. The two are
related through the equation of state, here the ideal gas with adiabatic
index `γ`:

    p = (γ − 1) ρ ε,     E = ρ ε + ½ ρ v²,     c_s² = γ p / ρ

**Variable order**: index 1 is `ρ`, indices `2 … D+1` are the
`D` momentum (velocity) components, index `D+2` is `E` (`p`). The same
positions in `U` and `P`, so that a kernel reading "variable `1+d`" reads
the `d`-component of whichever set it was handed.

**`prim2con`** is algebraic. **`con2prim`** is algebraic here too —
`v = S/ρ`, `ε = (E − ½ S²/ρ)/ρ`, `p = (γ−1) ρ ε` — but it is written
as what it is in GRMHD: a function `con2prim(eos, floors, U) → (P, ok)`
that may *fail* (negative density or internal energy) and may *floor*
(see [Floors and the atmosphere](#floors-and-the-atmosphere)), returning
whether it did. The Newtonian case
never iterates; the GRMHD case runs a one-dimensional root find behind
the same signature. Keeping the signature is the point.

**The equation of state is a struct**, `IdealGas(γ)`, behind a small
interface — `pressure(eos, ρ, ε)`, `internal_energy(eos, ρ, p)`,
`soundspeed(eos, ρ, p)` — so that a hybrid or tabulated EOS is a new
struct and nothing else. `γ` is stored in the working type `T`, and is a
case parameter: Sod uses `7/5`, Kelvin–Helmholtz uses `5/3` (following
the setups they are compared against).

What writing `src/eos.jl` and `src/floors.jl` settled, beyond the above:

- **A state is an `NTuple{D+2,T}` and nothing indexes one by a literal.**
  `density`, `velocity`, `momentum`, `pressure_of` and `energy` are the
  accessors, and `statedims` is the `Val{D}` read off the tuple's length,
  so every function is generic in `D` without being told it. A `P[3]`
  that means the pressure in 1D and the second velocity component in 2D
  is the mistake this removes; it is invisible at the call site.
- **A non-positive or `NaN` density never reaches the division.** The
  atmosphere condition is tested in `con2prim` *before* `S/ρ` is formed,
  so `ρ ≤ 0` returns the atmosphere state rather than an `Inf` velocity
  that a later comparison could not undo.
- **Every floor comparison is the negation of the healthy condition** —
  `!(ρ ≥ ρ_atm)`, `!(p ≥ p_floor)` — because a `NaN` fails `<` and `≥`
  alike, and the natural spelling would report a state full of `NaN`s as
  needing no floor. The consequence is a claim worth having: `hit` is
  true for *any* `U` that is not a finite physical state. A `NaN` in `ρ`
  yields the atmosphere state, which is finite; a `NaN` that reaches only
  `p` yields `hit = true` and `p = p_floor` with `ρ` and `v` as they
  came, since the two rules are rules about `ρ` and `p` and a repaired
  velocity would make a broken state indistinguishable from a floored
  one.
- **`Floors` refuses `p_atm < p_floor`**, beside the three positivity
  checks, because the atmosphere state would otherwise trip the pressure
  floor and `apply_floors` would not be idempotent — the property the
  stage reset of H4 rests on. With the check, idempotence holds *bit for
  bit* rather than to roundoff: both rules select a state rather than
  computing one.
- **The recovery's cancellation is real, and it is not the floors'.**
  `ε = (E − ½ S·S/ρ)/ρ` loses relative accuracy in proportion to
  `½ρv²/(ρε)`, so a pressure floor orders of magnitude below the kinetic
  energy survives a round trip through `U` only to that ratio, and
  whether a state sitting exactly *on* `p_floor` trips it again is a
  question about the last ulp. Idempotence is therefore claimed on
  `apply_floors`, where it is exact, and the round trip is claimed on the
  values and not on the flag.

## The scheme

A dimensionally unsplit, second-order, method-of-lines finite-volume
scheme: MUSCL reconstruction of primitives, an HLL-family approximate
Riemann solver, strong-stability-preserving Runge–Kutta in time. This is
the standard skeleton of every production GRMHD code, and that, not its
merits for Sod's problem, is why it is the choice.

### Field sets

Three kinds of field set over one forest:

| set | centering | `nvars` | `G` | in the state vector | at a regrid |
|---|---|---|---|---|---|
| `U`, conserved | cell | `D+2` | `2` | yes | `U => schedule` (Conservative, `p = 3`) |
| `P`, primitive | cell | `D+4` | `2` | no | `P => nothing` (resized; recomputed by the next RHS) |
| `F_d`, fluxes, `d = 1 … D` | `facecentered(D, d)` | `D+2` | `0` | no | `F_d => nothing` |

Face `i` of a block (in `1 … N+1`) lies between cells `i−1` and `i`; cell
`i` is stored at `i + G_U` in `U` and `i + G_P` in `P`, the face at
`i + G_F` in `F_d`. `coordinates(fs, b, idx)` takes **stored** indices.
Getting this wrong produces plots that look almost right.

**`P` carries two diagnostic slots beyond the `D + 2` primitives.** Slot
`D+3` is the cell's signal speed `max_d (|v_d| + c_s)` and slot `D+4` its
floor-hit flag, `1` or `0`; the `con2prim` kernel writes both as it
recovers each cell, over the stored extent like everything else it writes.
They are there because `block_mapreduce` maps a *scalar* function over
*one* variable's values and so cannot form `|v_d| + c_s` from three of
them — the reduction would need the velocity and the sound speed of the
same cell at once, which its signature does not offer. The kernel that
already holds all `D + 2` primitives writes the number once, after which
`λ_max` and the owned-cell floor count are plain `block_mapreduce` calls
over one slot each, exact across thread counts (a `max` and an
integer-valued sum; see the next paragraph) and with no second pass over
the data. The alternative — a reduction kernel of this package's own over
the stored extent — would be mesh machinery written downstream, which
`CLAUDE.md` rules out. (The *ghost*-cell floor count does need the stored
extent, which `block_mapreduce` does not cover; that one is a
one-item-per-block kernel summing slot `D+4`.)

Every work item owning its output slot is race freedom: the per-block
values `block_mapreduce` returns are bit-identical across thread counts,
and so is any reduction whose `op` is a `max`, a `min` or an integer sum.
Combining the partials of a floating-point *sum* in block order is what
upstream does not promise — a sum is reproducible to roundoff only, across
thread counts, rank counts, backends and machines, because a hierarchical
device reduction and a plain `Allreduce` both need the association to be
theirs. Of the two reductions above, `λ_max` is a `max` and the floor
count is a sum of `1`s and `0`s that `roundint` closes, an exact integer
per block and in total, so neither can move whatever the fold does; the
same holds for `indicator_scales`, `peak_compression`, the `p = ∞` norms
and the ghost count. The conserved totals, `conserved_scales`, the
injection and the `p = 1` norms *are* floating-point sums. They are exact
across thread counts today because the CPU fold under `block_mapreduce`
and `total_mass` is unchanged, and they are promised roundoff; what that
means for the thread workload is under [Multi-threading](#multi-threading).
The totals do not combine by hand: TreeAMR exports `mesh_mapreduce(f, op,
init, fs[, u]; vars, weight)`, the per-block values scaled by
`weight(key)` and combined over the mesh, and its `total_mass` is that
call with the cell volume as the weight. `conserved_totals` in both forms
and `conserved_scales` are that call too, `mesh_mapreduce(identity | abs,
+, zero(R), U[, u]; vars = v, weight = key -> spacing(R, forest, key)^D)`,
so every total, scale and injection in this package goes through the one
reduction TreeAMR carries across blocks and, under M7, across ranks, which
is how they are global without a communicator appearing in this package.
The evidence that this moved not one bit is under
[Multi-threading](#multi-threading).

`U` is the **only evolved set**, so the state vector is `statevector(U)`
and the several-set form TreeAMR has specified is not needed. `G = 2` on
`U` is the same-level conservation obligation from TreeAMR's
"Conservation at coarse-fine faces": the reconstruction at a block's own
boundary face reads cells `i−2 … i+1`, and both sides of that face must
compute the flux from the same four values. It is also what the
`Conservative` family's `p = 3` prolongation needs (`G ≥ (p−1)/2 = 1`)
and what `p = 5` would need (`G ≥ 2`), so the order is free to move
within the layout. `N ≥ 2G` puts `N ≥ 4`; tests use `N = 8`, demos
`N = 16 … 32`.

**`P` has `U`'s ghost width and centering, and holds primitives in its
ghost cells too.** The reconstruction reads primitives at `i−2 … i+1`, so
a block needs primitives two cells into its neighbours. There are two
ways to get them, and the choice is a real design decision because the
two prolongate different quantities across a coarse-fine face:

- **(a) Exchange `U`, recover `P` everywhere.** `fill_ghosts!` moves
  conserved variables (conservatively, with the operators of the
  schedule); then one pointwise `con2prim` pass over *every stored cell*
  of `U`, ghosts included, writes `P`. `P` is never exchanged and needs no
  schedule.
- **(b) Recover `P` on owned cells, exchange `P`.** One `con2prim` pass
  over the owned range, then `fill_ghosts!(P, …)` with operators of the
  application's choice — this is the "primitive-variable-based
  prolongation" TreeAMR's design lists as an application operator.

**(a) is decided.** It keeps the state vector and everything the mesh
interpolates in conserved variables, so the ghost exchange, the regrid
transfer and the conservation argument are one story; it is one schedule
rather than two; and it is what the Burgers example already does, with
`con2prim` as the identity. Its known weakness is that an unlimited linear
prolongation of `ρ`, `S`, `E` *separately* into a fine ghost cell across a
strong shock can produce a negative internal energy there, which
`con2prim` then floors. That is a measurement, not an argument: the driver
counts floor hits in ghost cells separately from owned cells (see
[Floors and the atmosphere](#floors-and-the-atmosphere)), and if the ghost
count dominates on the Sedov blast, that is the concrete case to take
upstream as a request for a limited prolongation — and the point at which
(b) would be reconsidered. It does not dominate; see
[Floors and the atmosphere](#floors-and-the-atmosphere).

**`map_blocks!(…; stored = true)` is an upstream prerequisite** rather than
a direct launch here: a launch over every stored point of every block is a
statement about the storage layout, which is the mesh's to make, and a
second application spelling out `size(fs.work)` would be a second copy of
that statement. See [Upstream prerequisites](#upstream-prerequisites).

`ghost_floor_hits(p)` is the one-item-per-block kernel this section
promised: it sums slot `D + 4` over each block's stored cells, skips the
owned range, and combines the per-block values on the host in block order.
It counts ghost *entries* and not cells, so a physical cell that is a ghost
of two blocks counts twice — what is being measured is how often the
recovery meets an unphysical ghost. It reads **zero** on the tracked shock
tube and on the entropy wave, which is what says the question above is
about the Sedov blast in particular and not about the exchange in general.

### Reconstruction

Piecewise-linear reconstruction of **primitive variables**, component by
component, with a slope limiter chosen per run through a `Val` so that
the flux kernel specializes and the branch disappears (as the Burgers
kernel does):

| limiter | slope from `a = P_i − P_{i−1}`, `b = P_{i+1} − P_i` | use |
|---|---|---|
| `:none` | `(a + b)/2` | convergence studies on smooth data — a limiter clips at smooth extrema and would hide the interface behind its own footprint |
| `:minmod` | `minmod(a, b)` | the robust default for shocks |
| `:mc` | `minmod(2a, 2b, (a+b)/2)` | monotonized central — less diffusive, the usual GRMHD default, and what the Kelvin–Helmholtz rolls want |

Face states at the face between cells `i−1` and `i`:
`P_L = P_{i−1} + ½ σ_{i−1}`, `P_R = P_i − ½ σ_i`. With a TVD limiter the
reconstructed `ρ` and `p` lie between neighbouring cell values and so
stay positive; with `:none` they may not, and the face states go through
the same floor function `con2prim` uses before the flux is formed.

Primitives rather than conserved variables, because
reconstructing `U` produces pressure oscillations at contacts and, in
GRMHD, would cost a root find per *face state* instead of per cell and
put its failures where they are hardest to handle. Characteristic-variable
reconstruction is rejected for the GRMHD reason: the eigenvectors are
expensive and nobody uses them there.

`src/reconstruction.jl` is `slope(lim, a, b)`
for the three limiters and
`face_states(lim, eos, floors, P₋₂, P₋₁, P₀, P₊₁) -> (P_L, P_R)`. What
writing it settled:

- **The face-state floor hits are not counted, anywhere.**
  `face_states` returns the two floored states and discards both flags.
  Under a TVD limiter they cannot fire on physical cell states at all —
  the face value lies between the two neighbouring cell values, so a
  positive `ρ` and `p` on both sides give a positive `ρ` and `p` at the
  face, which is a testset of its own — and under `:none` they can,
  which is why the call is there. The counts the design depends on are
  the ones in *cells*, owned and ghost (see
  [Floors and the atmosphere](#floors-and-the-atmosphere)); a third count
  over face states, which are not cells and are rebuilt at every stage of
  every step, would only blur the ghost count that decides the upstream
  prolongation question.
- **`:mc` is `minmod` applied twice**, not a third formula. Where
  `a b > 0` all three candidates carry the sign of `a`, so the
  smaller-magnitude rule composes: `minmod(minmod(2a, 2b), (a+b)/2)`; and
  where `a b ≤ 0` the inner call already returns zero, so `:mc`'s
  vanishing at an extremum comes from the same line that gives `:minmod`
  its own. All three slopes are symmetric in their arguments and odd
  under negation.
- **A fourth limiter is refused at compile time** by not existing: a
  symbol with no method is a `MethodError` where the kernel specializes,
  not a branch taken in the middle of a run.

### Riemann solver

Three fluxes, selected by a `Val` like the limiter, all needing only
the primitive face states and the equation of state:

- **LLF / Rusanov.** `F = ½(F_L + F_R) − ½ λ (U_R − U_L)`, with
  `λ = max(|v_L| + c_L, |v_R| + c_R)`. The simplest and most diffusive;
  the fallback every GRMHD code keeps for cells that fail otherwise.
- **HLLE** (the default). Two-wave HLL with Davis's speed
  estimates, `s_L = min(v_L − c_L, v_R − c_R)`,
  `s_R = max(v_L + c_L, v_R + c_R)`. Needs the fastest and slowest
  signal speeds and nothing else, which in GRMHD are the fast
  magnetosonic speeds — this is *the* GRMHD flux.
- **HLLC.** Restores the contact wave HLLE smears. It has a GRHD
  counterpart (Mignone & Bodo 2005) and HLLD is the MHD one, so it is
  admissible. It is *the comparison, not the baseline*: the
  Kelvin–Helmholtz case is where HLLE's contact diffusion shows, so HLLC
  is measured against HLLE there.

`v` here is the component normal to the face; the tangential momenta are
advected. The flux function takes the direction `d` as a `Val` and the
velocity as an `NTuple{D}`, so one function serves every direction and
every `D`.

Deliberately **not** the flux: the exact Riemann solver. It exists in
this package — as the *reference solution* for the shock tube — but it
has no GRMHD counterpart as a flux and is not used as one.

`src/riemann.jl` is
`physical_flux(eos, P, ::Val{d})`, `signal_speed(eos, P)` and
`riemann_flux(::Val{:llf|:hlle|:hllc}, eos, P_L, P_R, ::Val{d})`. What
writing them settled:

- **`s_R − s_L > 0` is a fact about the floors, not about Davis's
  estimate.** `s_R − s_L ≥ (v_L + c_L) − (v_L − c_L) = 2 c_L > 0` because
  `c_s = sqrt(γ p / ρ)` is strictly positive wherever `ρ ≥ ρ_atm` and
  `p ≥ p_floor`, which `apply_floors` guarantees of every state that
  reaches a flux. So the HLL average never divides by zero, and the
  guarantee is the floors' rather than the solver's.
- **The HLLC transcription is Toro's**, *Riemann Solvers and Numerical
  Methods for Fluid Dynamics*, 3rd ed., §10.4: the contact speed is
  (10.37), the star state (10.39) with `E_K` the total energy per unit
  *volume* so that `E_K/ρ_K` is the specific total energy, and
  `F★_K = F_K + s_K (U★_K − U_K)` is (10.38). Davis's speeds are shared
  with HLLE, so the two differ in the middle wave and in nothing else,
  which is what makes the H5 comparison a comparison of that wave.
- **HLLC's four-way cascade also removes the divisions that could
  vanish.** `F_L` if `s_L ≥ 0`, else `F★_L` if `s★ ≥ 0`, else `F★_R` if
  `s_R ≥ 0`, else `F_R`: the left star state is reached only when
  `s_L < 0 ≤ s★` and the right one only when `s★ < 0 ≤ s_R`, so the
  `s_K − s★` each divides by straddles zero. `s★`'s own denominator,
  `ρ_L (s_L − v_L) − ρ_R (s_R − v_R)`, is a sum of two strictly negative
  terms for the same reason `s_R − s_L` is positive.
- **A stationary contact is exact under HLLC and wrong under HLLE by a
  closed form.** With both states at rest and at equal pressure, Davis
  gives `s_R = −s_L = max(c_L, c_R)` and the HLLE average collapses to
  its dissipative term: its mass flux is `c (ρ_L − ρ_R)/2` where the
  exact flux is zero. HLLC's `s★` is zero there and its star state is the
  cell state, so it returns the exact flux `(0, p δ_id, 0)`. Both halves
  are asserted in the tests; the second is what the H5 measurement is
  about.
- **LLF is at least as diffusive as HLLE**, and Sod's states *at rest*
  are the degenerate pair where the two coincide exactly (`s_R = −s_L`
  makes the two central terms equal and `|s_L s_R|/(s_R − s_L) = λ/2`).
  Worth recording because "LLF is the diffusive one" is otherwise checked
  on the one pair where it is not.
- **The direction enters in two places only**: as an index into the
  velocity tuple, and as the slot the pressure — and, in HLLC, the
  contact speed — is written to with `Base.setindex`. One method serves
  every `d` and every `D`, which a cyclic-permutation test asserts.

The comparison was made on the
shear layer, which is where it belongs, and it is not close. `M(t = 1.5)`
on uniform meshes:

| | 32² | 64² | 128² |
|---|---|---|---|
| HLLC | 0.011608 | 0.075489 | 0.123981 |
| HLLE | 0.000662 | 0.006599 | 0.035717 |
| ratio | 17.53 | 11.44 | 3.471 |

**HLLC at half the linear resolution is further along than HLLE at full
resolution** — 0.075489 at 64² against 0.035717 at 128², and 0.011608 at
32² against 0.006599 at 64². On this flow HLLE therefore costs at least a
factor of two in linear resolution, which is four in cells and eight in
work; and it costs it in the *growth rate* and not merely in the amplitude
(2.5803 against 1.1712 over the same window). The ratio narrows with
resolution, as two consistent fluxes must, which is what says this is
diffusion and not a defect. The shear layer *is* a contact, HLLE's
two-wave average is what smears it, and that is the whole of the
difference between the two solvers — the stationary-contact unit test says
the same thing in closed form on one pair of states, and this says it on a
flow.

What is **not** measured by any of this is the shock cases. HLLE remains
the package-wide default of `HydroProblem` and `evolve!` because it is
*the* GRMHD flux — it needs only the fastest and slowest signal speeds,
which in GRMHD are the fast magnetosonic ones — and because the baseline a
comparison is made against should be the one every result before this
milestone was taken with. `kh_run`'s `riemann` keyword defaults to `:hllc`
and nothing else in the package does.

The criterion this decision was made by was written down **before** the
HLLE runs were made, and two of its three clauses failed to decide;
recording that is the point of writing it first. It asked (1) that the two
uniform fine references agree in `M(t_end)` to within 5%, and they differ
by 247%; (2) that HLLC's *tracked* run be closer to its own fine reference
than HLLE's is, and both are within a percent — 0.42% against 0.29%, HLLE
nominally closer — because a tracked run measured against a fine run *with
the same flux* measures the **mesh** and not the flux, and the mesh is
equally good under either. Clause (3), the difference between the two fine
references, was overwhelming, and the resolution sweep above is the
amendment that turns it into a decision.

### Time integration and the time step

`SSPRK33`, fixed step, the way TreeAMR's Burgers test uses it:
conservation holds for any Runge–Kutta method (every stage's `du` sums to
zero), but only a strong-stability-preserving one keeps a limited scheme's
shocks monotone. Its limiter hooks are also where the atmosphere reset
acts (see [Floors and the atmosphere](#floors-and-the-atmosphere)) — a
second reason for an SSP method, since a positivity-preserving correction
is what those hooks exist for.

The integrator is
[IMEXRungeKutta](https://github.com/eschnett/IMEXRungeKutta.jl)'s, which
the Tree* packages use for every time integration, explicit ones included.
It is `IRK.SSPRK33()`, the same Shu–Osher (3,3) method written in
**Butcher form** (`Ã = [0 0 0; 1 0 0; ¼ ¼ 0]`, `b̃ = (1/6, 1/6, 2/3)`),
through one `hydro_integrator` in `src/stepping.jl` that `hydro_solve!` and
`evolve!` both build. Three things follow from it:

- **The stage arithmetic runs by block owner.** `state_partition` hands
  the integrator TreeAMR's `threadchunks(nblocks)` ownership as a
  partition of the state vector, so every stage combination of a block's
  entries is formed on the thread `map_blocks!` runs that block on — the
  same placement TreeAMR gives every per-block pass — and the scratch is
  first-touched the same way. A device state takes the integrator's
  broadcast path instead (`state_partition` returns `nothing`), and the two
  paths are bitwise the same, which `test/stepping_tests.jl` asserts.
- **`evolve!` builds one integrator per chunk and hands each the previous
  one's scratch** while the mesh is unchanged (IMEXRungeKutta's `reuse`),
  stepping the state vector in place. It builds its integrator with
  `alias_u0 = true`, and must set `integ_prev = nothing` after any regrid
  that changed the mesh: the state vector has another length then, and
  IMEXRungeKutta refuses the scratch with an `ArgumentError` rather than
  silently resizing it. `hydro_solve!` does not alias: it returns a new
  vector and leaves its argument alone — `sod.jl`, `sedov.jl` and the tests
  rely on that.
- **Where a stage limiter's correction goes.** In Butcher form the stage
  limiter acts on a stage value just before the right-hand side reads it,
  and that correction reaches `uⁿ⁺¹` only through the right-hand side; only
  the step limiter writes the stored state. See [Floors and the
  atmosphere](#floors-and-the-atmosphere) for what that does to `:stage`,
  and to the injection, which is an equality under both cadences.

One global time step for the whole hierarchy — TreeAMR has no
subcycling — from the finest spacing and the fastest signal:

    λ_max = max over cells and d of (|v_d| + c_s)         # a block_mapreduce over P
    dt    = cfl · minimum_spacing / (D · λ_max)           # cfl ≈ 0.4

The `D` is the sum over directions of an unsplit scheme's CFL condition,
bounded above by `D · λ_max`; slightly conservative, and simpler than a
per-cell sum. `λ_max` is measured **once per chunk**, beside a headroom
factor and a recheck that throws (below), because
the integrator owns the steps within a chunk and a step-adaptive `dt`
would mean a callback fighting a fixed-step `solve`. The driver
re-measures `λ_max` at the end of the chunk and *throws* if the step it
used violated the condition — a loud failure naming the chunk rather than
an instability a few chunks later.

**A Riemann problem's fastest signal is *not in its initial data*.** Sod's
initial data carries nothing above `c_L = sqrt(7/5) ≈ 1.18322`; the gas
behind the shock, which does not exist until the discontinuity resolves,
carries `u★ + c★_R ≈ 2.19157`. The ratio is **1.8522** (see [Measured
results](#step-4--sod-on-the-uniform-mesh)), so a step sized from
`max_signal_speed(p)` at the start of a chunk would run the first steps of
that chunk at nearly twice the CFL number it asked for. The speed is
constant in the sense that matters — it stops growing once the waves are
formed — and that is exactly the wrong sense for a `λ_max` measured at
`t = 0`. Two consequences:

- **The shock tube takes its `λ` from the exact solution.**
  `max_signal_speed(::ExactRiemann)` is the supremum over all time, by
  construction, so `sod_errors` needs no headroom at all. That is
  available because Sod has a closed-form solution; the driver does not
  have one.
- **The per-chunk `λ_max` needs a headroom factor, as a case parameter,
  beside the end-of-chunk recheck.** The recheck is a detector, not a
  guard: it fires *after* the chunk that violated the condition has
  already been integrated. Sod's 1.8522 is the number that sizes the
  factor — it is the largest growth within a chunk that any case here
  produces, and it is produced by the first chunk of a shock tube, which
  is the configuration the driver meets on Sod, on Sedov's deposition
  and on any restart from discontinuous initial data. A second, much
  smaller contribution is measured beside it: the *discrete* state sits
  above the exact supremum at a discontinuity by 0.49% at `N = 16`, falling
  to 0.0056% at `N = 128`, because a reconstruction of a jump produces a
  face state the exact solution does not contain.

On Sedov, `λ_max` decreases after the deposition, and the first chunk is
not covered by that. Sedov's jump at `r₀` is a Riemann problem like Sod's,
and its star region is not present at `t = 0`, so `λ_max` grows within the
first chunk by **1.16537, 1.25164 and 1.10396** in `D = 1, 2, 3` — smaller
than Sod's 1.8522 because the blast's initial sound speed is already
large, and still a growth. `HydroCase(::SedovBlast)` uses
`speed_headroom = 2`, and those are also the largest growths over each
run.

The driver sizes each chunk's step from
`cfl · h_min / (D · speed_headroom · λ)` with `λ` measured once at the
start of the chunk, re-measures at the end, and calls
`check_cfl(dt_used, h_min, D, cfl, λ_end)`, which **throws** an
`ArgumentError` naming the chunk, both speeds, the headroom and the two
remedies. The comparison carries a few ulp of slack, because the step
actually taken is `(stop − t)/steps` with an integer `steps` and is
therefore at most the step that was asked for; the equality case is real.

The measurement that justifies the parameter existing: `speed_headroom = 1`
on Sod throws in the **first chunk**, with `λ_end = 1.9486` against a step
sized for `1.25` — a CFL number of **0.6236** against the requested 0.4. At
`2` the same run completes, and `λ_end` never exceeds `2λ` at any chunk,
with `λ` rising from 1.1832 to 2.2047 over the run. So the recheck is not
decoration: it fires on the first thing a driver does with discontinuous
initial data, and the headroom is what stops it firing.

The headroom feeds one other thing, and that is the constraint which sets
the regrid cadence. The travelling margin is derived from
`speed_headroom · λ · chunk` at the cap's spacing, and TreeAMR's
recruitment reaches one ring of neighbours, so the travel must stay under
one finest-level block width `(L/roots)/2^cap`. On the tracked tube that
caps the cadence at `chunk < 0.0071` in `D = 1` at a cap of 2, and
`chunk = 1/50` is refused by `refinement_buffer` naming the constraint —
the guard working, not a tuning knob. Doubling the travel through the
headroom is conservative by exactly the factor the headroom is, and in the
right direction: a margin that is too wide costs cells, and one that is too
narrow costs the feature.

IMEXRungeKutta forms the stage combinations by block owner, and on this
machine they cost about 1 ms per step on a 262144-cell mesh at any thread
count — at the memory bandwidth, not serial. See [Step 14 — the
benchmark and the device](#step-14--the-benchmark-and-the-device).

### Floors and the atmosphere

Two regimes, two rules, as in every GRMHD code:

- **Atmosphere.** Where `ρ < ρ_atm`, the cell *is* vacuum and its whole
  state is replaced: `ρ = ρ_atm`, `v = 0`, `p = p_atm`. Zeroing the
  velocity is the point in astrophysics — a star's exterior is where
  `|v| + c_s` would otherwise run away and set the time step — and it is
  what makes this a *reset* rather than a clamp.
- **Pressure floor.** Where `ρ ≥ ρ_atm` but the internal energy
  `E − ½ S²/ρ` is non-positive or below `p_floor/(γ − 1)`: keep `ρ` and
  `v`, set `p = p_floor`. Only `E` changes.

`ρ_atm`, `p_atm` and `p_floor` are case parameters in `T`, held in a
`Floors` struct beside the EOS. One function,
`apply_floors(eos, floors, P) → (P′, hit)`, implements both rules on a
primitive state and is the only place they are written down.

**Where the reset acts.** The first draft floored `P` only and left `U`
untouched, which conserves exactly and is enough for the cases here. It
is not enough for what the package rehearses: a star evolved in a large
vacuum region, where the atmosphere must be *imposed on the state* or
its velocities run away. So `U` is reset — and the question is where,
given that TreeAMR's RHS contract forbids the RHS to mutate `u` and an
external integrator owns the stages. The ways it can be done
consistently, and what each costs:

1. **In the integrator's own stage hook.** IMEXRungeKutta takes
   `stage_limiter!(u, integrator, p, t)` and
   `step_limiter!(u, integrator, p, t)` as `init` keywords — the hooks that
   exist for positivity-preserving limiters, which is what this is. The
   reset is a pointwise kernel over `statearray(u, U)`: `con2prim`,
   `apply_floors`, `prim2con`, written back where anything changed. It
   needs no ghosts, no spacings and no scatter, only the EOS and the
   floors, which the hook reaches through `p`. This is GRMHD practice —
   reset after every substep — spelled in the integrator's vocabulary,
   and the RHS contract is untouched: the RHS never mutates `u`; the
   *method* does, where the method defines it. `reset = :stage` is the
   default; `:step` (the cheaper hook, once per step) and `:none` (the
   first draft's behaviour) are switches, so that what the per-stage
   reset buys over the per-step one is a measurement on Sedov rather
   than an inheritance.

   **`:stage` is both of IMEXRungeKutta's hooks.** Its `SSPRK33` is in
   Butcher form, and its stage limiter is called on the two stage values
   per step that the right-hand side reads beyond `uⁿ` — on a scratch
   copy, just before the right-hand side — and not on the step's result,
   which is the step limiter's. So `:stage` passes the reset as **both**:
   `reset_stage!` as the stage limiter and `reset_atmosphere!` as the step
   limiter, which resets every state the right-hand side reads and every
   state stored, three calls per step. `:step` is the step limiter alone.
   The difference that matters is where a stage correction goes: it
   changes the right-hand side's *input* and reaches `uⁿ⁺¹` only through a
   flux divergence, which conserves, where OrdinaryDiffEq's Shu–Osher
   stages carried it forward with weights `1/6, 2/3, 1`. Only the step
   limiter moves a total, `reset_stage!` accounts no injection, and the
   injection is an equality under both cadences (below). Passing
   `reset_atmosphere!` as the stage limiter alone would leave every stored
   state unreset; passing it as both would count stage corrections as
   injection, which no total ever sees. The hooks are `init` keywords
   whose omission is silent, and `test/reset_tests.jl` asserts both the
   flooring and the hit counts, which is the only thing that would notice
   (see [Step 8](#step-8--the-atmosphere-reset)). The positivity argument
   an SSP method offers rests on limited stage values that are *convex
   combinations* of limited states; in Butcher form that convexity is not
   what the limiter sees, and whether that matters for a GRMHD code is the
   open question TreeAMR records as "Shu–Osher against Butcher form".
2. **A `DiscreteCallback`** with an always-true condition, modifying
   `integrator.u` and calling `u_modified!`. Equivalent to the
   `step_limiter!` and less direct; not adopted, recorded because it is
   what works with a method that has no limiter hook.
3. **At chunk boundaries only**, in the driver, where the state is
   scattered anyway. Free, and useless for a star: an atmosphere
   velocity runs away within a few steps, not a few chunks. Rejected as
   the only reset; kept as one of the two places the reset also runs
   (below).
4. **A conservative alternative that is not a reset:**
   positivity-preserving flux limiting (Zhang & Shu 2010; the
   flux-correction form of Hu, Adams & Shu 2013), blending each
   high-order flux toward the first-order LLF flux by the factor that
   keeps every forward-Euler update above the floor; SSPRK is a convex
   combination of forward-Euler steps, so positivity carries over. It
   lives inside the RHS, conserves to roundoff, and guarantees
   positivity — but not an atmosphere *value*, and it cannot zero a
   velocity, so it does not do the astrophysical job. It also interacts
   with the coarse-fine fixup: an average of limited fine fluxes need
   not keep the coarse cell positive. Listed under extensions as the
   complement, not the replacement.

**What "consistent" has to mean**, and how each part is checked:

- **`U` and `P` agree after a reset.** The *state* is idempotent **bit for
  bit** — at `Float64` and at `Float32`, in `D = 1, 2, 3`, on a synthetic
  state carrying all six populations (healthy gas, `0 < ρ < ρ_atm`,
  `ρ = 0`, `ρ < 0`, `ρ = NaN`, and a healthy density with a negative
  internal energy). The *flag* is not, and the reason is the
  `prim2con`/`con2prim` round trip: a pressure-floored cell recovers its
  internal energy through the cancellation `E − ½S²/ρ`, so where the
  kinetic energy dominates, the recovered pressure lands a fraction of an
  ulp below `p_floor` and the rule fires again — writing
  `prim2con(eos, (ρ, v, p_floor))` from the same `ρ` and the same `v`,
  which is the same arithmetic on the same numbers and therefore the same
  bits. Second-pass counts on that state: 2 of 13 floored cells at
  `Float64` in `D = 1`, none in `D = 2`, 85 of 426 in `D = 3`, none at
  `Float32` in any dimension. So the reset is a fixed point of the state
  and not of its own report, which is why the counts are taken per call
  rather than read back off the flag slot. `con2prim` of the reset `U`
  reproduces the floored `P` to roundoff of the *data's own scale* — not
  of `p_floor`, for the same cancellation reason — and every cell in
  which no floor fired is bit-identical to what it was.
- **Conservation is accounted for, not assumed.** A reset injects mass,
  momentum and energy; the injection is *measured* — the per-variable
  totals of the stage vector before and after the reset, through
  `block_mapreduce` over `(U, u)`, accumulated over the chunk — and
  reported beside the drift. Where no cell is floored the two totals are
  bit-identical and the injection is exactly zero, so the roundoff
  conservation claim stands unchanged on the entropy wave, Sod and
  Kelvin–Helmholtz; on Sedov the drift is reported as fixup roundoff
  plus measured injection, and the negative control compares the two
  runs on the drift *net of* injection. The accounting doubles the
  reductions per stage and is a keyword the tests turn on and the demos
  do not. Only the step limiter, `reset_atmosphere!`, measures an
  injection — once per step and after every regrid — and the stage
  limiter, `reset_stage!`, counts hits and measures nothing, for the
  reason given under option 1 above.

  "Exactly" is the word. On the tracked shock tube under `:stage` and
  under `:step`, and on the entropy wave through the driver, the injection
  comes back `(0.0, 0.0, 0.0)`, the reset hit count is `0`, the ghost
  floor count is `0` — and the final state, the drift, the step count and
  the mesh history are **bit-identical** to the `reset = :none` run's.
  That is what the "written back only where `hit` is true" rule buys, and
  it is why every roundoff drift bound recorded in this file is unchanged
  with `:stage` the default and every run in the suite calling the reset
  three times per step. A kernel that wrote `prim2con(con2prim(U))`
  unconditionally would be the same physics and would move every cell by a
  few ulp at every stage — and since `:stage` is the default, every run in
  this suite would then drift, turning every roundoff conservation bound in
  this file into a tolerance and the `:none` comparison into an
  approximation. The reset's own tests would still pass; the claim that
  catches it is the bit-identity above, in `test/reset_tests.jl`, where the
  injection is `0.0` rather than `≈ 0.0`. The accounting is
  `accounting = false` by default and then returns `nothing` rather than a
  tuple of zeros, so that "not measured" cannot be read as "measured and
  zero". One honest exception it reports rather than hides: a state
  carrying a `NaN` has no total, so the injection into it is a `NaN` in the
  variable the `NaN` lived in and a finite number in the others — the
  state is repaired all the same.
- **The reset is a pure pointwise map**, so it is bit-identical across
  thread counts and identical on every backend, and it composes with
  the RHS's purity: the RHS reads the reset `u` and nothing else.
- **The RHS-level floor on `P` stays, as the second line.** The reset
  reaches owned cells only, because that is what the state vector holds;
  ghost cells are refilled from owned data at every evaluation, and a
  *prolongated* fine ghost across a strong shock can still be
  unphysical, as can a reconstructed face state under `:none`. So step
  (2) of the RHS still applies `apply_floors` to `P` everywhere, never
  touching `U`. With the stage reset in place, hits in owned cells
  should be rare there — the reset already handled the stage that
  produced them — and the ghost count is the measurement of the
  ghost-exchange decision above.
- **After a regrid, before the next `solve`**, the driver runs the same
  reset on the gathered state: the `p = 3` prolongation into a fresh
  fine block is unlimited and can produce an unphysical owned cell,
  which would otherwise wait for the first stage of the next chunk to
  be caught.

**Floor hits are counted, per chunk, in two populations:** owned cells
(the stage reset's count, accumulated over the chunk) and ghost cells (a
per-block count over the stored extent of `U` at the chunk boundary,
combined in block order; `firing_boxes` covers owned cells only). The
ghost count is what the Sedov milestone reports against the
ghost-exchange decision.

`src/floors.jl` holds `ResetAccounting` and
`reset_atmosphere!(u, integrator, p, t)` — a `map_blocks!` launch over the
owned cells of `statearray(u, U)`, writing back only where `hit` came back
true and writing the flag into `P`'s diagnostic slot `D + 4` as it goes;
`src/evolution.jl` holds `ghost_floor_hits`, `check_reset`, the state-vector
form of `conserved_totals`, and `hydro_solve!`'s `reset` keyword;
`src/driver.jl` wires `reset` and `accounting` through `evolve!` and calls
the reset a second time after every `regrid!`. The numbers are in
[Measured results](#step-8--the-atmosphere-reset). What the implementation
settled:

- **The hit count is always taken and the injection is not.** The count is
  one `block_mapreduce` over one diagnostic slot, which `floor_hits`
  already was; the injection is two full reductions of the state per call.
  So the count rides along with every reset and the injection is behind
  `accounting`.
- **`P`'s flag slot is shared between the recovery and the reset, and the
  sharing is safe because `P` is scratch.** After `hydro_rhs!` or
  `update_primitives!` the slot holds the `con2prim` pass's flags over
  every stored cell, which is what `floor_hits` and `ghost_floor_hits` read
  at a chunk boundary; immediately after a reset it holds the reset's own,
  over owned cells only, which is what the reset reads. The two never mix
  within one measurement, and no second field set is needed — which is the
  alternative this rejected, since a `FieldSet` of flags handed back in
  after every regrid would be mesh bookkeeping written downstream.
- **The ghost count is the one reduction in the package written as a launch
  of its own**: one work item per block, summing slot `D + 4` over that
  block's stored cells and skipping the owned range, with the per-block
  values combined on the host in block order. `block_mapreduce` reduces a
  block's *interior*, which is exactly the range this count must not use.
  The block order is this package's own discipline here and not an
  inheritance, and for this count it is not even load-bearing: the flags
  are `1`s and `0`s, each block's partial is an exact integer and the host
  closes each with `roundint`, so the total is the same under any
  association. Both floor counts stay exact whatever upstream's fold
  becomes; the reductions the narrowing does reach are listed under
  [Multi-threading](#multi-threading).
- **The record is host-side, mutable, and held by the problem.** A run
  rebuilds its `HydroProblem` after every regrid, so a record the problem
  made for itself would start again at every mesh change; `evolve!` makes
  one per run and hands the same one to every problem it builds. No kernel
  ever receives it.
- **`reset = :none` skips the post-regrid reset too**, so that it is the
  negative control it is meant to be rather than "the reset, minus the
  hooks".

**Inconsistent:** the paragraph before the list above places
`hydro_solve!`'s `reset` keyword in `src/evolution.jl`; [File
layout](#file-layout) puts `hydro_solve!` in `src/stepping.jl`.

**On Sedov, the case where the floors fire.** The numbers are in
[Measured results](#step-9--the-sedov-blast).

- **The atmosphere rule never fires on Sedov, at any size the tests can
  afford.** The prediction above put the firing in the evacuated interior,
  where the similarity solution's density falls six orders of magnitude:
  `G(λ) ∼ λ^{D/(γ−1)}` passes `10⁻⁶` at `λ ≈ 0.06` in `D = 2`. The
  *discrete* bubble never gets there — numerical diffusion refills it, and
  the measured minimum density is **6.7e-2** on the tracked `D = 2` run at
  `h = 1/128` — so `ρ < ρ_atm` is not reached, no velocity is ever zeroed,
  and every mass injection in this package is still **exactly zero**. The
  remedy is not a shallower atmosphere: `ρ_atm` is set six orders below the
  data by the refinement criterion's global floor term, and raising it to
  make the rule fire would be tuning a measurement into existence.
- **What fires is the pressure floor, and what makes it fire is the
  coarse-fine face.** The interface flux restriction replaces a coarse
  cell's flux with the average of its fine neighbours', and in gas whose
  internal energy is `p_amb/(γ−1) = 2.5e-5` that correction can take it
  below `p_floor`. On the static two-level mesh: **4136** owned cells and
  **40** ghost entries in `D = 2`, **24576** and **4786** in `D = 3`,
  `:stage` resetting the step's result as well as the stage values. On
  every *uniform* mesh, and on the tracked mesh — whose coarse-fine faces
  stand in undisturbed gas — nothing fires at all. This is the interaction
  the fourth option above named in the abstract ("an average of limited
  fine fluxes need not keep the coarse cell positive"), met in the concrete
  and from the other direction.
- **The injection is energy only, and it is exactly energy only.** The
  pressure floor keeps `ρ` and `v`, so `prim2con` writes `ρ` back bit for
  bit and the mass injection is exactly zero; the momentum injection is
  *roundoff* rather than zero, because the same round trip recomputes
  `S = ρ (S/ρ)`, which is not the bits it started from — measured
  `-1.65e-24` in `D = 3` against a bound of `2.2e-14`.
- **The accumulated injection is an equality under both cadences.** The
  stage limiter's correction does not reach a total, so it is not counted,
  and the `:stage` drift equals its injection to `8.9e-16` in `D = 2` and
  `3.6e-15` in `D = 3`, against roundoff bounds of `8.0e-13` and
  `2.5e-13`. Under `:step`, which resets once on the step's own result, the
  drift **equals** the injection — to `4.4e-16` and `2.2e-16` against the
  same bounds. The equality under `:stage` is the integrator's Butcher
  form; under OrdinaryDiffEq it was a bound (see
  [HISTORY.md](HISTORY.md#floors-and-the-atmosphere)).
- **So what does `:stage` buy over `:step`?** On this case: three times the
  repairs (4136 against 1384 owned cells in `D = 2`, 24576 against 8232 in
  `D = 3`) for the same final state to roundoff. What it buys is what it
  was adopted for and this case cannot show — a stage vector that is never
  seen in an unphysical state by the *next* stage's right-hand side — and
  the case where that matters is a star in a vacuum, not a blast in an
  ambient. `:stage` stays the default, GRMHD practice being the reason, and
  the measurement recorded here is that on a blast the cheaper cadence is
  indistinguishable in the answer.
- **The ghost floor count answers the upstream question, and the answer is
  "not on the exchange in general".** `ghost_floor_hits` is zero on the
  entropy wave, on Sod, on every uniform mesh and on the tracked Sedov
  mesh; it is nonzero exactly where a `p = 3` prolongation spans a strong
  shock, and there a `p = 1` prolongation takes it to zero as well (see
  [Operator order](#operator-order)). So a limited, positivity-preserving
  prolongation is not needed to make the ghost exchange work; it is what
  one would ask for to keep `p = 3` accuracy *and* the `p = 1` floor count,
  and the trade is now measured rather than assumed.

### What has a GRMHD counterpart, and what is deliberately not used

| here | GRMHD counterpart |
|---|---|
| conserved `(ρ, S_i, E)` evolved, primitives `(ρ, v_i, p)` recovered | `(D, S_i, τ)` densitized by `√γ`; primitives by a 1D root find |
| `con2prim` as a fallible, flooring step | the same, and where most of the code's robustness lives |
| atmosphere reset of `U` after every stage; pressure floor on `P` in the RHS | the same two rules in the same two places |
| `IdealGas` behind an EOS interface | hybrid or tabulated EOS behind the same |
| primitive reconstruction, MC or minmod | the same |
| HLLE from `|v| ± c_s` | HLLE from the fast magnetosonic speeds |
| HLLC (the Kelvin–Helmholtz default) | HLLC (Mignone & Bodo 2005), HLLD |
| LLF fallback | LLF fallback |
| MOL, SSPRK33 (IMEXRungeKutta, Butcher form, stages by block owner), unsplit flux divergence, one global `dt` | the same; an IMEX tableau of the same package when stiff sources arrive |
| empty source-term slot in the divergence kernel | geometric source terms |
| Löhner indicator on `ρ` and `p` | the same, plus `B` |
| Dirichlet boundary from the initial state | an analytic exterior |
| a reflecting face (TreeAMR's M10) with a parity per variable | equatorial, bitant and octant reflection symmetry |

**Not used, on purpose:** the exact Riemann solver as a flux; Roe's
solver and any characteristic decomposition; operator (Strang) splitting;
the MUSCL–Hancock predictor; the dual-energy formalism; artificial
viscosity; Lagrange-plus-remap; anything that needs the Newtonian
eigenvectors in closed form.

## The right-hand side

The conservative RHS of TreeAMR's "Application interface", with two
steps added for the primitives — seven in all, in this order:

    scatter!(U, u)                                   # (0) state → working array
    fill_ghosts!(U, schedule; boundary)              # (1) conserved ghosts
    con2prim!(P, U)                                  # (2) every stored cell, ghosts included
    for d in 1:D
        map_blocks!(flux_kernel!, F_d, …)            # (3) reconstruct + Riemann, N+1 faces
        unify!(F_d, isched[d])                       # (4) the fixup at coarse-fine faces
    end
    map_blocks!(divergence_kernel!, U, statearray(du, U), …)  # (5) du = −Σ_d ΔF_d / h  (+ S = 0)
    unify!(du, U, schedule)                          # (6) keep the state unified; no bit changes here

Step (3) fuses reconstruction and flux into one kernel per direction, as
the Burgers flux kernel does: at face `i` of the closed range it reads
primitives `i−2 … i+1`, forms `P_L`, `P_R`, and writes the flux. Storing
per-cell left and right face states as a separate pass — the other common
arrangement — costs two more field sets for nothing at second order.

Two properties inherited from TreeWave and TreeAMR, restated because a
hydro code has more places to break them: **the RHS never mutates `u`**
— the atmosphere reset mutates the *stage vector*, from inside the
integrator's limiter hook, which is where the method defines that to
happen (see [Floors and the atmosphere](#floors-and-the-atmosphere)) —
and **the RHS is a pure function of `(u, t)`**: `P` and `F_d` are
scratch, fully rewritten at every evaluation, and nothing reads them
from a previous one.

`HydroProblem` is the container the integrator carries, in the shape of
`BurgersProblem`: the three kinds of field set, the ghost schedule, the
`D` interface schedules, the per-block spacings on the field set's
backend, the EOS and floors, and — as `Val`s — `D`, the three ghost
widths, the limiter and the Riemann solver. It is rebuilt after every
regrid and takes the existing `P` and `F_d` when it is, since `regrid!`
already resized them.

`src/evolution.jl`, in `hydro_rhs!`, is the seven steps above with nothing
between them. What the writing settled:

- **`HydroProblem(U, ops; eos, floors, limiter, riemann = :hlle, fixup =
  true, boundary = nothing, prims = nothing, fluxes = nothing)`.** `U` is
  the only field set the caller builds, because it is the only evolved
  one; `P` and the `D` flux sets are scratch and the constructor allocates
  them, or takes the ones a `regrid!` has already resized. `limiter` has
  **no default** — the cases choose differently, and a default would pick
  one of them silently — while `riemann` defaults to `:hlle`, which is
  this document's decision and not the caller's. The layout obligations
  are checked here rather than discovered later: `U` cell-centered with
  `G ≥ 2` everywhere, `P` with `U`'s forest, ghost width and centering and
  `nvars = D + 4`, the fluxes with `G = 0`. A tenth keyword, `accounting`,
  is the host-side `ResetAccounting` the reset accumulates into,
  defaulting to a fresh record with the injection measurement off;
  `evolve!` hands one record to every problem it builds.
- **Three kernels, three ranges.** `con2prim_kernel!` runs under
  `stored = true` and its index *is* the stored index; `flux_kernel!` runs
  over the flux set's own range, one launch per direction with a constant
  `Val(d)`, and reads `P` at `c[d]−2 … c[d]+1` around face `I[d]`;
  `divergence_kernel!` runs over the owned range and writes straight into
  the state layout. The empty source slot is a comment on the line that
  would carry `S(P)`. `map_blocks!`'s two ranges differ in what the
  kernel adds: by default a block's own points — the `N` cells of a
  cell-like dimension, the `N+1` faces of a vertex-like one, both face
  planes (TreeAMR 0.3, "Closed blocks", where the `closed` keyword this
  launch took before is gone) — and the kernel adds `G[d]`; under
  `stored = true` every stored point including ghosts, and the kernel's
  index *is* the stored index — nothing to add. A kernel written for one
  form is wrong under the other. A face on a block face is a point the
  flux set shares between the blocks on its two sides, each computing
  its own copy, and `unify!` gives the coarse copy the fine faces'
  average.
- **Four helpers the driver will want** live beside the right-hand side
  rather than inside it: `update_primitives!(p, u)` is steps (0)–(2)
  alone, so a driver can refresh `P` for `λ_max` or for the refinement
  criterion without computing fluxes; `max_signal_speed(p)` and
  `floor_hits(p)` are the two reductions over the diagnostic slots, and
  both require `P` to be current; `hydro_dt(forest, cfl, λ, Val(D))` is
  the time step above.

## Conservation at coarse-fine faces

The mechanism is TreeAMR's and needs nothing from this package but the
obligation: with `G = 2` on `U`, same-level faces agree bit for bit, and
step (4) replaces every coarse flux on a coarse-fine face by the
area-weighted average of the fine ones. What this package adds is that
there are now **`D + 2` conserved quantities**, each with its own domain
integral, and the claim is made for all of them:

- Total mass, each momentum component and total energy are conserved to a
  few ulp of their own scale `Σ hᴰ |U_v|` over a run on the static
  two-level mesh in `D = 1, 2, 3`; the drift does not grow with the step
  count — the worst of the `D + 2` integrals moves by **0.003 to 0.011 ulp
  of its own scale per step**. The negative control — `fixup = false`, the
  single difference, same mesh and same step count — leaks by
  `1e-4 … 3e-5` of the scale, which is **1e8 to 1e9 times** the bound the
  fixup run meets. The **uniform control**: on a single-level mesh the two
  runs agree bit for bit, since `unify!` has no coarse-fine face to act
  on: the two copies of a same-level face are computed from the same
  values and are already one number. All three are in [Measured results](#measured-results).
  This is TreeAMR's M8b table, repeated for a system. The static mesh is
  the sharper measurement of the two — the moving one is the next item —
  because nothing but the fixup differs between the runs.
- The moving mesh holds as well as the static one. On the tracked Sod
  tube — the mesh rebuilt under the solution **9** times in `D = 1` over
  588 steps and **3** times in `D = 2` over 431 — the mass and energy
  drifts are `3.3e-16` and `1.6e-15` in `D = 1` and `4.2e-17` and
  `1.9e-16` in `D = 2`, and the momentum equals its closed-form boundary
  flux to `8.6e-16` and `1.0e-16`. The negative control leaks `4.2e9`,
  `1.2e9` and `7.4e9` times more in `D = 1` and `1.0e9`, `7.8e8` and
  `4.9e8` in `D = 2`, on **the same mesh history and the same step
  count** — the leak does not move the criterion, which is worth knowing
  because it means the two runs really do differ in one line. The static
  measurement is still the sharper one, and this is the one that says
  prolongating a fresh fine block and restricting a coarsened one preserve
  the integrals too.
- The **momentum** is the new case: for a momentum component whose total
  is zero by symmetry (the Kelvin–Helmholtz `S_y`, the Sedov `S_d`), the
  drift is measured against the maximum of that component's `Σ hᴰ |S_d|`
  over the run, not against its total, which may be zero. The scale can be
  zero too. On Sod the initial state is at rest, so `Σ hᴰ |S|` is
  *exactly* zero at `t = 0` and the momentum has no scale of its own at
  all. There the drift is measured against the closed-form boundary flux
  `(p_L − p_R)·t_end·A` it is claimed to equal, which is a better
  yardstick than any norm of the state — see
  [Sod shock tube](#sod-shock-tube).
- The **atmosphere reset** does touch `U`, and what it injects is
  measured rather than lost in the drift (see
  [Floors and the atmosphere](#floors-and-the-atmosphere)): the claim is
  made on the drift net of the measured injection, and where no cell is
  floored — every case but Sedov — the injection is exactly zero and the
  claim is the plain one. The floor-hit counts are reported beside the
  drift so that a run that conserved *because* nothing interesting
  happened is distinguishable from one that conserved through a strong
  shock.

## Every stored state is unified

TreeAMR's rule, which every application and companion package keeps
(TreeAMR's [`docs/src/unified.md`](https://github.com/eschnett/TreeAMR.jl/blob/main/docs/src/unified.md)):
**every state an application stores is unified at all times** — every copy
of a point that several blocks share holds the value the fill would give
it. Under closed blocks a point on a block face is such a point, and the
state vector stores every copy; an integrator moves each copy with its own
block's right-hand side, and the fill makes them one number in the working
array but never in `u`. So every right-hand side ends with `unify!(du, …)`,
and every other write of the state is unified after it.

Here the rule holds by construction. The evolved state is one
cell-centered set, and a cell-centered set has no shared point: a cell
average lies half a cell in from every face and belongs to one block — at
a coarse-fine face, at a mirror and across the periodic wrap alike. So:

- **Step (6) of the right-hand side changes no bit.** `unify!(du, U,
  schedule)` finds no shared point of `U` in the schedule and returns
  before any launch or message, so it is no collective round under MPI
  here, and a rank with no blocks passes through it. It is made anyway:
  the rule asks it of every right-hand side, and it is the line GRMHD's
  state cannot do without — constrained transport adds a face-centered
  `B`, whose face values are shared points. It does not depend on
  `fixup`.
- **The rule's other obligations have nothing to act on.** There is no
  prescribed wall: the Dirichlet boundary is a hook that fills ghost
  cells, and a mirror is a parity on the ghost fill
  ([Boundaries](#boundaries)). Initial data, the atmosphere reset, a
  regrid's `gather!` and a restart all write cell values, each of which
  has one copy, and nothing in the package unifies or settles a state
  before reading it. A set with shared points added to the state would
  need each of those writes unified — the reset only where it wrote, so
  that the bit-identity with `:none` survives ([Floors and the
  atmosphere](#floors-and-the-atmosphere)).
- **The flux sets are not state.** They do have shared points — every
  face on a block face — and step (4) unifies them; `fixup = false` leaves
  the two copies of a coarse-fine face apart on purpose, as the negative
  control of [Conservation at coarse-fine
  faces](#conservation-at-coarse-fine-faces). They are scratch, rewritten
  at every evaluation and read only by the divergence kernel.

`test/reflecting_tests.jl` checks the premise at `t = 0` and at the end of
every chunk of the tracked Kelvin–Helmholtz half box — two mirrors, the
periodic wrap, a two-level mesh regridded every chunk: TreeAMR's
`isunified`, which unifies the shared planes in place, compares with zero
tolerance and restores them, and is in every TreeAMR from 0.3.3 on. The
test guards the premise rather than the arithmetic: a set with shared
points added to the state, or a `unify!` that writes a cell-centered set,
fails there first.

## Operator order

The state's ghosts and its regrid transfer use the `Conservative` family:
restriction the exact average (no order), prolongation of odd order `p`.
TreeAMR's interface-order rule for a flux divergence — measured on
Burgers in M8b — says `p` must exceed the scheme's order by *one*, so a
second-order scheme wants **`p = 3`**, and `p = 5` buys nothing further.
Two things this package adds to that finding:

- The rule holds for the system as it did for the scalar, and the
  prediction — L∞ rates 1, 2, 2 for `p = 1, 3, 5` and L1 rates 2, 2, 2,
  with the refined `p = 3` run landing on the unrefined control's rate —
  is met without amendment in both dimensions. The table is in
  [Measured results](#measured-results): L∞ **0.963 / 2.034 / 2.037** in
  `D = 1` against a control of 2.024, and **0.925 / 2.041 / 2.037** in
  `D = 2` against 2.029, with every L1 rate between 1.90 and 2.02. The
  norm is part of the result here as it was on Burgers, and for the same
  reason: the defect an order-`p` prolongation leaves sits on the
  coarse-fine face and nowhere else, so a volume-weighted norm multiplies
  its `O(h^p)` by the shrinking measure of the region it occupies and sees
  the scheme's own order whatever `p` is. The **negative control on the
  rate** reproduces TreeAMR's finding closely — with `fixup = false` at
  `p = 1` the L1 rate falls from 1.966 to **1.111** in `D = 1` and from
  1.900 to **1.192** in `D = 2`, against Burgers' 1.98 → 1.12 and
  1.80 → 1.25, while L∞ stays at 1.0 either way — which is what pins the
  locality of the defect on *conservation* and not on the flux-divergence
  form: without the fixup the residual has net mass and the equation
  carries it downstream as an `O(h)` plateau, which an integral norm does
  see.
- **The `p = 1` question is a real one here, and the answer is a trade
  with a price on it.** Piecewise-constant prolongation is the only linear
  prolongation that is positivity-preserving for every field, and Burgers
  measured that an integral norm never sees the interface defect it
  leaves. For a limited shock-capturing scheme judged in L1 on
  discontinuous solutions — the Sod and Sedov cases — `p = 1` may be
  indistinguishable from `p = 3` in the error and strictly better in the
  floor count. The Kelvin–Helmholtz rolls, smooth and L∞-sensitive, are
  where `p = 3` should win. **Default `p = 3`, with `p = 1` measured beside
  it on all three shock cases and the table recorded here.** A *limited*
  linear prolongation — `p = 3` accuracy with `p = 1` positivity — is what
  a hydro code would actually want, is not a fixed-weight tensor-product
  stencil, and is therefore the one upstream request this package is most
  likely to make.

  **What the entropy wave says about it.** On a smooth solution `p = 1`
  costs exactly what the rule says: a full order in L∞ (0.963 and 0.925
  against a control of 2.024 and 2.029) and *nothing at all* in L1 (1.966
  and 1.900, inside the spread of the `p = 3` and `p = 5` runs). So the
  smooth case reproduces the Burgers finding and decides nothing: it
  confirms that an integral norm cannot see the interface defect, which is
  the premise of the question rather than its answer. The question is what
  happens in L1 on a *discontinuous* solution, where the scheme's own rate
  is about 0.9 rather than 2 and where positivity is a live concern — Sod
  and Sedov, run at `p = 1` beside `p = 3` with the floor counts beside the
  errors.

  **The first discontinuous row, and it goes against `p = 1`.** On the
  tracked Sod tube in `D = 1`:

  | `p` | L1 against the exact solution | tracking | cells | floor hits |
  |---|---|---|---|---|
  | 1 | 4.701364e-3 | **0.9091** | 216 | 0 |
  | 3 | **4.540016e-3** | 1.0000 | 200 | 0 |
  | 5 | 4.539988e-3 | 1.0000 | 200 | 0 |

  `p = 1` is 3.6% worse in L1, uses 8% more cells, and — the interesting
  column — **loses tracking**: the defect a piecewise-constant prolongation
  leaves on a coarse-fine face is itself a second difference, so the
  indicator fires on it, on a block that is not at the cap. So on this case
  the lower order costs accuracy *and* mesh, and buys nothing in the floor
  count because Sod fires no floor at all. Positivity is the argument for
  `p = 1`, and Sod cannot speak to it. Sedov, whose density spans orders of
  magnitude and whose bubble sits at the atmosphere, is where the floor
  count becomes a real column.

  **The answer is a trade with a price on it.** It took two measurements,
  and the first was that the *tracked* blast cannot answer it either:
  `tracking == 1` puts the refined region's boundary ahead of the shock by
  construction, so a tracked run's prolongation only ever acts on
  undisturbed ambient gas, and `p = 1` there is indistinguishable from
  `p = 3` in every column — same exponent, same peak, same cells, same mesh
  history, no floor hit either way. The question needs a prolongation
  acting **across a strong shock**, which is the static two-level mesh
  `sedov_forest(refined = :center)`, where the blast leaves the refined
  region. There, in `D = 2` over 433 steps:

  | `p` | L1 against the uniform fine run | reset hits | ghost hits | energy drift |
  |---|---|---|---|---|
  | 1 | 4.427249e-2 | **0** | **0** | 2.0e-15 |
  | 3 | **4.406604e-2** | 4136 | 40 | 1.24609e-5 |

  So `p = 1` buys **exact positivity** — nothing floored, nothing injected,
  conservation at roundoff — for **0.47%** of L1. That is the argument
  `p = 1` was proposed for, measured, and it is the opposite sign from
  Sod's row, where `p = 1` was 3.6% worse and bought nothing. The two rows
  do not disagree: they measure different things, and which one a case is
  in depends on whether its prolongation ever spans a shock.

  **`p = 3` stays the default.** The interface-order rule is what it is
  there for, it is better in L1 on both discontinuous cases that can tell
  the difference, and it is strictly better on the smooth ones. What the
  table changes is the *upstream request*: a limited,
  positivity-preserving prolongation would buy `p = 3`'s 0.47% and
  `p = 1`'s zero floor count together, and that is now a request with a
  number on it rather than a guess. It is still not made, because the
  floor count it would remove is a count of repairs the reset already
  makes correctly and accounts for exactly.

## Boundaries

**Dirichlet wherever the physics does not require periodicity; periodic
only where it does.** Two arguments decide it:

- **Cost.** A periodic boundary face is an ordinary face of the exchange
  — a copy, or a prolongation and a restriction where the levels differ,
  and under MPI (TreeAMR's M7) a message. A Dirichlet face is a kernel
  over the outward-facing ghost regions with no transfer behind it and,
  later, no communication. The saving per RHS evaluation is modest on
  one node and real across nodes, and it is free.
- **Coverage.** The physical-boundary hook is the one exchange path no
  downstream code exercises. A tube's two `x` faces run it on faces
  only; a case that is Dirichlet on *every* face runs it on the edge and
  corner regions too, which TreeAMR fills unconditionally and which
  TreeWave never touches.

What that gives per case:

| case | boundaries | why |
|---|---|---|
| entropy wave | periodic in all directions | the exact solution passes through the boundary; nothing else is exact |
| Sod | Dirichlet in `x`, periodic transversally | the `x` states are the initial ones until a wave arrives; transversally the planar solution is translation-invariant, and a Dirichlet boundary set to the *initial* state there would be wrong from the first step |
| Sedov | Dirichlet (the ambient state) on every face | the ambient gas is uniform and at rest until the shock arrives; this is the case that runs the hook on edges and corners |
| Kelvin–Helmholtz | periodic in all directions | intrinsic: the shear flow and its `sin(4πx)` seed in `x`, McNally's two-interface setup in `y` |
| Kelvin–Helmholtz, half box | periodic in `x`, reflecting at `y = 0` and `y = ½` | the mirrored seed makes the full box its own mirror image in both lines, so the lower half between two mirrors is the whole flow at half the cells |

**Reflecting faces.** A face can be a **mirror**: the
solution beyond it is its own mirror image, with the velocity normal to it
reversed. This is TreeAMR's M10 and it is **not a boundary hook** — the face
is declared when the forest is built (`reflecting = ((lo, hi), …)`) and the
ghost schedule fills it itself, by mirrored copies, restrictions and
prolongations with a parity factor per variable, in the same transfer
kernel as every other exchange and so on every backend, edges and corners
included. The boundary hook never sees such a face, and a case whose every
non-periodic face reflects needs none. What the package supplies is the
**parity** of each variable, which TreeAMR refuses to build a field set
over a reflecting forest without — `parity` must give every variable
`EvenParity` or `OddParity` in each such dimension — because it is physics:
[`state_parity`](@ref)`(forest, nvars)` makes slot `1 + d` odd across a
face normal to `d` and everything else even — the same rule for the
conserved state (`D + 2`) and for the primitive set (`D + 4`), whose two
diagnostic slots (the signal speed and the floor flag) are scalars — and
[`flux_parity`](@ref)`(forest, d)` gives a flux component the product of
its variable's parity and its face normal's. A new
`FieldSet{T}(forest, …)` anywhere a reflecting forest can reach must pass
one; on every other forest both return `nothing`. `HydroCase`
carries the faces as `reflecting`, `evolve!` builds its forest with them,
and the checkpoint recipe records them. `HydroCase(w::KelvinHelmholtz;
half = true)` is the case that uses them; see [Kelvin–Helmholtz
instability](#kelvinhelmholtz-instability) and [Reflecting walls,
measured](#reflecting-walls-measured).

**Dirichlet from the initial data** is
`boundary = boundary_by_coordinates(initial_U)`, the `CellBoundary` form,
which runs on every backend. Set to the initial state, it is exact as
long as no wave has reached the boundary — and *not transparent* once one
has: a fixed state reflects, so a shock hitting it behaves as if it hit a
wall. Periodic boundaries would be no better there (the shock would
re-enter from the other side), so the rule is the same in either case
and the driver *asserts* it before the run: `t_end · λ_max` against the
distance from the feature to the nearest physical boundary. The hook is
passed to `fill_ghosts!`, to `regrid!` (which fills ghosts before its
transfer) and to `adapt_to_initial_data!` alike; forgetting the second is
the bug that would arrive one chunk late.

**`evolve!` does not check it — the case does.** The check compares
`t_end · λ` against the distance from the *feature* to the nearest
physical boundary, and both of those are case knowledge: the driver knows
neither where the feature is nor what the supremum of `λ` over all time
will be, and the `λ` it can measure is the one that is not a bound. So
`assert_no_arrival` stays in `src/sod.jl`, the tests call it beside the
run, and every later case owes itself the same. If it fires, shorten
`t_end` or enlarge the box; do not remove it. It is written on the
*characteristic* speed rather than on the shock's own travel, which is
conservative by about 25% on Sod's data and conservative in the right
direction.

**Inconsistent:** the paragraph before this one, [Scope and
non-goals](#scope-and-non-goals) ("which the driver checks in advance")
and [Sedov blast wave](#sedov-blast-wave) ("the driver's arrival check
enforces") say the driver asserts the arrival; this paragraph, from
`CLAUDE.md`, says `evolve!` does not check it and the case does.

The hook runs *between* the copy/restriction phase and the prolongation
sweep, as TreeAMR's M2 amendment describes, because prolongation at a
domain edge reads tangentially into the source's outer ghosts. A two-level
mesh whose refined region touches a Dirichlet boundary is the
configuration that would show a mistake there; the Sod tests include one
on a face, and the Sedov tests include one on an edge and a corner.

The shock tube is the first downstream use of the physical-boundary path,
and `src/sod.jl` uses it through
`boundary_by_coordinates(AllVariables(x -> prim2con(eos, sod_state(w, x))))`
handed to `HydroProblem`'s `boundary` keyword. What the exercise showed:

- **One callback serves the interior at setup and the exterior forever.**
  The same `AllVariables` object goes to `fill_by_coordinates!` and, wrapped
  in `boundary_by_coordinates`, to `fill_ghosts!`. That they are the same
  object is what makes the boundary exact rather than merely consistent, and
  it is the shape the other three cases will copy.
- **The claim has to be made after the run, not before it.** At `t = 0`
  every ghost cell holds the initial state whether the hook ran or not,
  because the interior does too. After seventy steps the interior near the
  diaphragm has moved, and then the two halves separate: the outer `x`
  ghosts still hold the left and right conserved states *exactly*, while the
  transverse ghosts hold the evolved interior of their periodic neighbour.
  A test written at `t = 0` would pass with no hook at all.
- **The corner and edge regions of a Dirichlet face are filled.** With
  `D = 2`, the outer `x` ghosts hold the boundary state over the whole
  transverse extent, the transverse ghost rows included — TreeAMR fills
  them unconditionally, so the tube's two faces already exercise a little
  of what Sedov's six will exercise in full.
- **Transverse periodicity is not a detail.** A Dirichlet condition applied
  across the tube instead of along it would be wrong from the first step and
  would still produce a profile that looks like a shock tube, which is why
  both halves are asserted rather than only the interesting one.
- **Direction independence came out bit for bit**, over the whole stored
  array including the ghosts the hook wrote: see
  [Measured results](#measured-results).

**A refined region touching the Dirichlet face.**
`sod_forest(…; refined = :left)` refines every root block whose center
along the tube is below `x₀`, so the low physical face is covered by
*fine* blocks and the single coarse-fine face sits at the diaphragm. What
that measured:

- **The hook reaches a fine block's outer ghosts, and reaches all of
  them.** After the run every stored entry of the outward-facing ghost
  region of every boundary block holds the conserved left or right state
  *exactly* — the level-1 blocks on the low face included, and the ghost
  rows *across* the tube included, which TreeAMR fills unconditionally.
  Asserted after the run and not before it, for the reason given above.
- **A coarse-fine face beside a physical one conserves.** Mass and energy
  drift by no more than the uniform mesh of the same coarse spacing does,
  and the momentum by the boundary flux; without the fixup all three leak
  by four to seven orders of magnitude more. At `N = 32` in `D = 1`, where
  the boundary's own numerical flux has itself reached roundoff, the drift
  is `1.1e-16`, `6.7e-16` and `2.8e-17` against bounds of `2.8e-13`,
  `6.9e-13` and `9.0e-14`.
- **What it does *not* exercise, and it is worth being explicit.** The M2
  ordering case in full is a prolongation reaching *tangentially* into
  hook-filled ghosts, and that needs two physical faces meeting at an edge
  or a corner. The tube is periodic across itself, so its only physical
  faces are its two ends and they never meet. That case is Sedov's, where
  every face is Dirichlet (below). What `:left` exercises is the
  hook on a fine block and a coarse-fine face with the boundary state on
  one side of the refined region.

The hook's other two call sites, `regrid!` and `adapt_to_initial_data!`,
are wired in `evolve!` and exercised on the tracked tube: after the
adaptation cycle every stored entry of the outward-facing ghost regions
along the tube holds its conserved boundary state exactly — ghost rows
across the tube included — on blocks that did not exist when the run
started, and it stays that way through nine regrids;
`test/driver_tests.jl` counts the outward-facing ghost entries that do not
hold their boundary state on blocks the cycle created.

**The M2 ordering case in full.** The blast is
Dirichlet on every face, so `sedov_forest(refined = :corner)` puts a *fine*
block where every physical face meets — two in `D = 2`, three in `D = 3` —
and `refined = :edge` puts a line of them along a 3D edge, where two do.
The blast sits at the centre and these meshes are run for a few tens of
steps, so the corner is undisturbed throughout and the claim is about the
exchange and nothing else. What it showed:

- **The hook fills the corner and edge regions, and fills all of them.**
  Zero mismatched entries out of **1664**, **72000** and **59360** stored
  outward-facing entries on the 2D corner, the 3D edge and the 3D corner —
  counting an entry as outward-facing if it lies in the outer ghost range
  of *any* dimension whose block sits against a physical face, so the
  regions reachable by neither face alone are included.
- **The prolongation sweep that runs after the hook reads what the hook
  wrote.** The fine corner block's interior is untouched: its density and
  its energy are **bit-identical** to the ambient, and its momenta — which
  start at exactly zero, so any nonzero value is a change — move by at most
  `1.5e-54`, which is `1e-33` of one ulp of the ambient energy density. A
  tangential prolongation reading unfilled ghosts would put the *blast's*
  numbers there, not a `1e-54`.
- **The momenta are exactly zero in `D = 2` and are not in `D = 3`**, and
  the difference is the pressure flux failing to cancel in the last bit
  through one more tensor factor. It is recorded because "bit-identical"
  was the natural claim to write and is true only of `ρ` and `E`.
- **A coarse-fine face beside two physical ones conserves.** Every drift is
  at or below its roundoff bound on all three meshes.

## The cases

Four initial conditions. As in TreeWave, none is a variation on another:
each measures something the others cannot.

| case | `D` | boundaries | reference | what it measures |
|---|---|---|---|---|
| entropy wave | 1, 2, 3 | periodic | exact | the scheme's order; the interface-order rule for a system; conservation on a static mesh |
| Sod shock tube | 1, 2, (3) | Dirichlet in `x`, periodic else | exact Riemann solver | shock capturing against a known answer; conservation through regrids; direction independence; the boundary hook |
| Sedov blast | 1, 2, **3** | Dirichlet (ambient) on every face | similarity law; uniform-fine run | a strong shock through the floors and the atmosphere reset; a refined region that follows a closed expanding surface (a growing *disk*); the 3D coarse-fine face; the boundary hook on edges and corners |
| Kelvin–Helmholtz | 2 | periodic | published diagnostics; uniform-fine run | a contact-dominated, vortical flow; refinement following a growing structure; the picture |

**Initial data is given as primitives** — a pure `x -> P` closure per
case, returning all `D + 2` values as a tuple — and converted with
`prim2con` once per cell. TreeAMR's per-variable coordinate callbacks,
`(x, v) -> value`, would evaluate `P(x)` `D + 2` times per cell and,
worse, would make the boundary hook do the same at every RHS evaluation;
an all-variables form of `fill_by_coordinates!`, of
`adapt_to_initial_data!`'s `initial` and of `CellBoundary` is therefore an
**upstream prerequisite** (see
[Upstream prerequisites](#upstream-prerequisites)), and the cases are
written against it.
**Point samples at cell centers**, not cell averages: every
case but the entropy wave is discontinuous or nearly so, where a cell
average is no better defined than a sample, and the initial-data cycle
re-evaluates the data on every mesh it produces, which a closed-form
average could not do for a mesh-dependent `h`. The entropy wave's
convergence study fills exact cell averages on the host, as the Burgers
study does, because there the `O(h²)` difference is exactly what is
being measured.

### Entropy wave

    ρ = ρ₀ + a sin(2π (Σ_d x_d − Σ_d v_d t) / L),   v = const,   p = const

An exact solution of the *nonlinear* Euler equations in any `D`: with
uniform velocity and pressure the momentum and energy equations reduce
to advection of `ρ`. It is the system's counterpart of the Burgers sine
— smooth, exact, periodic, and dependent on `Σ x_d` so that every flux
direction does real work — and it is what pins the **order**: run at
several `N` on the M3 two-level hierarchy held fixed in physical space
(`hydro_forest`, a copy of `burgers_forest`), with `:none` as the
limiter, and the slope of the error against `h` is 2 or it is not.

It is also the smooth case for the interface-order table above and for
the static-mesh conservation control. It is a contact wave, which is
exactly what HLLE diffuses most; the rate is unaffected, the constant is
not. Every entropy-wave number in this file is HLLE's; the HLLE/HLLC
comparison was made on the shear layer, where it decided something, and
the entropy wave under HLLC is listed under [Possible
extensions](#possible-extensions).

Not a demo: it lives in the tests and the viewer does not draw it.

`src/entropywave.jl`. On the *uniform* mesh (`refined = false`) it is the
control; on the M3 two-level hierarchy it is where the package's two
central numbers come from — conservation of all `D + 2` integrals with the
fixup against a ten-order leak without it, and the interface-order table
at `p = 1, 3, 5`. The rates and the drifts are in [Measured
results](#measured-results). What the writing settled:

- **The parameters are a struct**, `EntropyWave(T, Val(D); ρ₀ = 1,
  a = 1//5, v = 1, p₀ = 1, γ = 7//5, L = 1, floors)`, `isbits` and
  carrying its own EOS and floors, so that one object is the whole case
  and every default is a rational converted to `T`. `v_d = 1` in every
  direction, so no momentum component is zero by accident; the floors sit
  eight orders of magnitude below the data and never fire, which the tests
  assert rather than assume.
- **Everything is an exact cell average and there is no quadrature
  anywhere.** The average of `sin(k Σ_d x_d)` over a cube of side `h` is
  `((2/(kh)) sin(kh/2))^D` times its value at the center; `v` and `p` are
  constant, so the averages of `S = ρ v` and `E = p/(γ−1) + ½ ρ v²` follow
  from the averaged `ρ` exactly, and the reference at time `t` is the same
  expression with `x_d → x_d − v_d t`. Unlike Burgers' sine, this solution
  never becomes implicit, so the reference needs neither a Newton solve
  nor a Gauss–Legendre oracle. The damping factor depends on the *block's*
  own `h`, which is why the fill is a host loop and one `copyto!`.
- **The `O(h²)` damping factor is not optional.** It is the same order as
  the error being measured, so a reference built from point samples would
  put an `O(h²)` floor under every number in the table and the study would
  measure the initial data.
- **`entropywave_errors` returns the whole claim**, not just an error:
  the two norms, the per-variable drift *and* the per-variable scale it is
  roundoff against, the floor count, `h`, the step count and the block
  count. A run that conserved because nothing happened is then
  distinguishable from one that conserved through something.

### Sod shock tube

The standard states, `(ρ, v, p) = (1, 0, 1)` for `x < ½` and
`(⅛, 0, ⅒)` for `x > ½`, `γ = 7/5`, on `[0, 1]`, to `t = 0.2`; the
fastest wave reaches a boundary at `t ≈ 0.29`, so the Dirichlet boundary
is exact for the whole run with margin, and the driver's assertion says
so.

**Reference:** the exact Riemann solution (Toro's pressure iteration and
sampling), host `Float64` code in the role TreeWave's Hankel table
plays, evaluated at cell centers and compared in the volume-weighted L1
norm. L1 convergence at a rate between 0.8 and 1 on a uniform mesh —
0.903 measured — as a limited second-order scheme gives on a solution
with a contact and a shock; this is a check that the scheme is right, not
a claim of order.

**What it measures beyond that:**

- **Conservation through regrids** in `D = 1` and `2`: the refined region
  follows the shock (and the contact, and the rarefaction — the Löhner
  indicator on `ρ` fires on all three), the mesh is rebuilt every chunk,
  and all `D + 2` integrals hold to roundoff with the fixup and leak
  without it. The M8b acceptance test, for a system. They do, and the
  leak is `4.9e8` to `7.4e9` times the bound.
- **A tracked shock matches the uniformly fine reference at fewer
  cells**, reduced onto a common grid as `track_shock` does, with the
  uniform coarse mesh as the control that says refinement bought
  something (the error ratio is 1.0004 and 1.0000 against a control of
  3.678 and 1.850).
- **Direction independence, bit for bit** (both halves hold, with no
  differing entry anywhere). On a uniform mesh the tube along `y` is the
  tube along `x` transposed, and the `D = 2` planar tube's profile equals
  the `D = 1` run's: the transverse flux differences are *exactly* zero
  (both faces see identical states), and adding an exact zero is exact. A
  cheap, sharp claim about the flux kernel having no preferred direction,
  worth asserting because the `ntuple` loops over `d` are the place a
  stray asymmetry would hide.
- **The boundary hook**, as above.

`D = 3` is a smoke test at small size; the planar tube in 3D exercises
nothing the 2D one does not, except cost.

`src/exact_riemann.jl` and `src/sod.jl`. The numbers on the uniform mesh
are in [Measured results](#step-4--sod-on-the-uniform-mesh). What the
writing settled:

- **The `t ≈ 0.29` above is the shock's travel time, and the assertion is
  made on the characteristic speed instead.** `assert_no_arrival` compares
  `t_end · λ` against the distance from the diaphragm to the nearer
  physical boundary, with `λ` the supremum of `|v| + c_s` over the exact
  solution, so it permits `t_end < 0.228` rather than `0.285`. That is
  conservative by the right amount and in the right direction: the
  boundary state is exact only while *nothing* has reached it, and a
  characteristic carries information a shock front does not.
- **The parameters are a struct**, `SodTube(T, Val(D); ρ_L = 1, v_L = 0,
  p_L = 1, ρ_R = 1//8, v_R = 0, p_R = 1//10, γ = 7//5, x₀ = 1//2, L = 1,
  direction = 1, floors)`, `isbits` and carrying its own EOS and floors, as
  `EntropyWave` is. **The tube's axis is a type parameter**, not a field,
  so that the coordinate the initial data reads is a compile-time index
  rather than a runtime index into a tuple — which matters because the
  initial-data callback is also the boundary hook and runs as a kernel at
  every right-hand-side evaluation.
- **The forest is a tuple of root counts**, not one count. The two kinds of
  direction are not alike: the tube wants several roots and the transverse
  directions want one, since the solution is uniform across the tube and a
  planar tube wastes nothing by being thin. TreeAMR's blocks are cubes, so
  the transverse *extents* follow from the tube's root spacing rather than
  being given — a box of side `L` across would be `roots[direction]` times
  too much mesh.
- **`λ` comes from the exact solution**, which is the point recorded
  under [Time integration and the time
  step](#time-integration-and-the-time-step) and the one thing about this
  case that generalizes badly: a driver without a closed-form solution
  cannot do the same and needs a headroom factor instead.
- **The conservation claim is a different claim here.** With a physical
  boundary the domain integral is not constant, and the entropy wave's
  "constant to roundoff" is simply false. What replaces it is sharper: until
  a wave arrives, both sides of each boundary face are in that face's own
  initial state, which is at rest, so the only nonzero component of the
  Euler flux there is the pressure, and the momentum total must move by
  exactly `(p_L − p_R) · t_end · A` while the mass and the energy totals do
  not move at all. That is an equality with a closed form, and it fails for
  a forgotten hook, for a reflecting boundary and for a run long enough for
  a wave to arrive. The roundoff conservation claim proper is made for Sod
  on a refined mesh (below), as the *difference* between two runs sharing
  this same boundary flux.

**The two static two-level configurations.** `sod_forest` takes
`refined`, which is `false`/`:none`, `:middle` or `:left`. Both refined
meshes are still non-periodic along the tube and periodic across it, both
are 2:1 balanced, and both refine whole root blocks on a criterion that
reads the tube's axis *alone* — across the tube there is one root block and
the solution does not vary, so a criterion that also asked about the
transverse center would refine nothing or everything depending on the
box's thickness. What they settled about the case:

- **`:middle` exists so that the shock crosses a coarse-fine face.** It
  refines the root blocks whose center along the tube lies in
  `(L/4, 3L/4)`, as `hydro_forest` does for the periodic box, so the
  diaphragm starts *inside* the refined region and the shock — travelling
  at 1.752156 — leaves it at `t = 0.14268`, before the standard
  `t_end = 0.2`, ending at `x = 0.85043`. A refined region the solution
  never left would make every conservation assertion pass for the wrong
  reason, so the crossing is asserted from the exact solution rather than
  assumed.
- **`:left` puts the refined region against the Dirichlet face**, with the
  single coarse-fine face at `x₀`; see the note under
  [Boundaries](#boundaries) for what it does and does not exercise.
- **The mass and energy drift here is the boundary's, not the coarse-fine
  face's, and it is a discretization error rather than roundoff.** The
  numerical foot of the rarefaction and of the shock reaches the Dirichlet
  faces and lets a little mass and energy across: `2.1e-11` of the mass at
  `N = 16` in `D = 1`, falling by about four orders of magnitude per
  halving of `h` and gone by `N = 32` (`D = 2` needs `N = 32` too). So the
  claim made with the fixup is the larger of roundoff and *ten times what
  the uniform mesh at the same coarse spacing drifts by* — the refined runs
  come in at 0.15 to 2.8 times the uniform ones, so a coarse-fine face adds
  nothing — and at the resolution where the boundary is itself clean the
  plain roundoff bound holds on a mesh with a coarse-fine face in it. The
  negative control is compared against the run *with* the fixup and not
  against that bound, since the leak is what is being measured and
  inflating the yardstick would measure the yardstick. So a conservation
  test written at `8 eps · scale · nsteps` fails on a coarse tube for a
  reason that has nothing to do with the coarse-fine face.
- **The momentum's yardstick is the boundary flux and not a norm.** Sod's
  initial state is at rest, so `Σ hᴰ |S|` is *exactly* zero and
  `conserved_scales` gives the momentum no scale at all. The closed form
  `(p_L − p_R)·t_end·A` is the better yardstick anyway: it is an equality
  rather than a bound. The refined runs meet it to `5e-11` relative and
  the runs without the fixup miss it by `2e-3` to `4e-3`.
- **The two-level tube's error is 1.338 times the uniform run's at the same
  finest spacing**, in `D = 1` and in `D = 2` alike, and below the uniform
  run's at the coarse spacing. That is a sanity bound and not the
  tracked-shock claim, which needs a mesh that follows the shock (below).

**The tracked tube.** `HydroCase(::SodTube)` and `evolve!`; the numbers are
in [Measured results](#step-7--the-driver-and-the-tracked-shock-tube).
What it settled about the case:

- **A tracked shock does match the uniformly fine reference, and the
  match is much better than the static mesh's 1.338.** The tracked run's
  L1 error against the exact Riemann solution is **1.0004** times the
  uniform run's at the same finest spacing in `D = 1` and **1.0000** times
  it in `D = 2`, against a uniform *coarse* control at 3.678 and 1.850.
  Reduced onto the grid the meshes have in common, the tracked and fine
  runs differ by `1.745e-5` in `D = 1` where the coarse and fine runs
  differ by `1.073e-2` — three orders of magnitude, and four in `D = 2`.
  The static two-level mesh cost 1.338 because its refined region did not
  move; a mesh that follows the waves costs essentially nothing.
- **`tracking == 1.0`**: every cell whose indicator exceeded `refine_tol`
  sat on a block already at the cap, at every one of the 40 chunks in
  `D = 1` and 30 in `D = 2`. This is the claim the case exists for, and it
  is a claim about the *criterion plus the buffer plus the cadence*
  together — the buffer table below is what it costs.
- **The cell saving is real but modest, because Sod's waves are most of
  the tube.** 200 cells against 256 in `D = 1` (22%) and 1472 against 2048
  in `D = 2` (28%). By `t = 0.2` the rarefaction head has reached
  `x = 0.263` and the shock `x = 0.850`, so 59% of the box holds something
  the criterion fires on; the `D = 2` run stops at `t = 0.15` for cost,
  where it is 44%. A case whose feature is a thin shell — Sedov — is where
  the saving becomes the headline.
- **`speed_headroom = 1` throws in the first chunk**, which is the
  measurement that makes the headroom a parameter. See
  [Time integration and the time
  step](#time-integration-and-the-time-step).
- **The boundary hook's other two call sites hold.** After the adaptation
  cycle the two root blocks meeting at the diaphragm are at the cap, and
  every stored entry of the outward-facing ghost regions along the tube —
  ghost rows across the tube included — holds its conserved boundary state
  exactly, on blocks that did not exist when the run started.

### Sedov blast wave

Uniform ambient gas at rest, `ρ₀ = 1`, small pressure `p_amb`, with
energy `E₀` deposited as thermal energy in a top-hat of radius `r₀`
around the center: `p = (γ − 1) E₀ / V_D(r₀)` inside, `p_amb` outside,
`γ = 7/5`. The classic test of a strong shock (density jump
`(γ+1)/(γ−1) = 6`, a near-vacuum interior where floors are exercised for
real), and the case `TODO.md` names for 3D.

**Deposition is defined as a function of position**, not as "one cell",
so that the initial-data cycle can re-evaluate it on each mesh; `r₀` is
chosen to span several cells at the refinement cap. The energy actually
deposited depends slightly on which cell centers fall inside `r₀`, so
**the `E₀` that enters the similarity law is the measured
`Σ hᴰ E` at `t = 0` on the adapted mesh**, less the ambient thermal
energy, not the nominal value.

**Reference, in two parts.** The similarity solution
`r_s(t) = ξ₀ (E₀ t² / ρ₀)^{1/(D+2)}` gives two checks that need no
constant: the **exponent** — the slope of `log r_s` against `log t` is
`2/(D+2)`, i.e. `2/3`, `1/2`, `2/5` in `D = 1, 2, 3`, once `r_s ≫ r₀` —
and the **post-shock density jump** of 6. `ξ₀(γ, D)` and the full radial
profile come from the standard quadrature of the similarity ODE (Kamm &
Timmes 2007), as host `Float64` reference code; the classical value
`ξ₀ ≈ 1.033` for `γ = 7/5` in 3D (Taylor) is the check on that code.
The profile is the second part and is **an extension, not a milestone**:
the exponent, the jump, and the comparison against a uniform
fine run are the acceptance, and the profile is what makes the
radial-scatter figure (below) quantitative rather than qualitative.
`bin/visualize2d.jl --case=sedov` sweeps the profile parametrically in `u`
and draws it against the *measured* `E₀`, stopping at the shock, the law
being the strong-shock limit and describing nothing outside it.

**What it measures:**

- **Floors and the atmosphere reset**: how many cells are floored and
  where (the interior bubble against fine ghosts at the shock), what the
  reset injects, that the drift net of the injection is roundoff, and
  what `:stage` buys over `:step`.
- **The 3D coarse-fine face**, where the fixup averages `2 × 2` fine
  faces, under a real shock. The 3D adaptive run is expensive (TreeWave
  measured minutes for a wave-equation shell); the test runs it at
  `N = 4`, `roots = 4`, cap 1 over 15 chunks — see
  [Step 9](#step-9--the-sedov-blast) — and `bin/` does not run it at all.
  The Sedov viewer is `D = 2` only, since a 3D render needs a midplane
  slice; that render is under [Possible extensions](#possible-extensions).
- **The early phase is where the time step is smallest** — `c_s` inside
  the hot spot scales as `(E₀/V_D(r₀))^{1/2}` — which is recorded here so
  that the first chunk being slow is expected rather than investigated.

Dirichlet boundaries holding the ambient state on every face — the case
that runs the boundary hook on edges and corners, see
[Boundaries](#boundaries); the run stops before `r_s` reaches `L/2`,
which the similarity law predicts in advance and the driver's arrival
check enforces.

`src/sedov_reference.jl` holds the similarity law and `src/sedov.jl` the
case; the numbers are in [Measured results](#step-9--the-sedov-blast).
What the case decided:

- **The parameters.** `p_amb = 1/10⁵`, `r₀ = 1/16` in `D = 1, 2` and `1/8`
  in `D = 3`, `ρ_atm = p_atm = 1/10⁶` and `p_floor = 1/10⁸`. The
  atmosphere sits **six orders below `ρ₀`**, which is what the refinement
  criterion's global floor term needs (`CODE.md` measures it silencing
  `O(1)` noise six orders down at `τ = 0.0020` and five orders down at a
  marginal 0.0196); `p_atm` sits *below* `p_amb` so that a reset in
  undisturbed gas could never raise its energy, and `p_floor` two orders
  below `p_amb` so that the pressure floor can only fire on a state the
  initial data does not contain.
- **`r₀` spans eight cells at the cap and not three or four**, in `D = 1`
  and `D = 2`. The hot spot's sound speed goes as `r₀^{-D/2}`, so halving
  `r₀` doubles `λ` and halves the chunk the travelling margin admits — 100
  chunks instead of 40 — and the wider top hat is also what lets the centre
  flatten within an affordable `t_end`. `D = 3` uses four, where the cap is
  one level.
- **Sedov's chunk bound is tighter than Sod's, and the hot spot's `c_s` is
  why.** The derived margin covers `speed_headroom · λ · chunk` at the
  cap's spacing and must stay under one finest-level block width, and the
  blast's early `λ` is `sqrt(γ p_hot/ρ₀)` with `p_hot = (γ−1)E₀/V_D(r₀)` —
  **6.76** in `D = 2` and **8.27** in `D = 3`, against an `O(1)` wave
  speed. It also scales as `r₀^{-D/2}`, so halving `r₀` doubles `λ` *and*
  halves `h_cap`, tightening the admissible chunk by four.
  `chunk = 1/400` fits the `D = 2` configuration at `r₀ = 1/16` and
  `1/1000` is needed at `1/32`; a chunk that does not fit is refused by
  `refinement_buffer` naming the constraint, which is the guard working.
- **`speed_headroom = 2`.** The jump at `r₀` is a Riemann problem, as on
  Sod, and the gas on the hot side of its contact moves, so `|v| + c_s`
  there exceeds the hot spot's own `c_s` before the discontinuity has
  resolved: `λ_max` grows within the first chunk even though it decreases
  over the blast. Measured first-chunk growth **1.16537, 1.25164,
  1.10396** in `D = 1, 2, 3`, and those are also the largest growths over
  each run. See
  [Time integration and the time step](#time-integration-and-the-time-step).
- **The measured `E₀` is what the law takes, and the ratios are
  1.00000, 1.03451, 1.04445.** In `D = 1` the cells that receive the
  deposition tile `V_1(r₀) = 2r₀` exactly, so the only difference from the
  nominal value is the ambient share of the top hat itself, `3.125e-6`.
- **`shock_radius` reads a density threshold of `3/2 · ρ₀` and is a host
  loop**, not the `firing_boxes` sweep this design first reached for. A
  per-block bounding box loses the correlation between dimensions: the
  shell crosses a block diagonally, so the box's outermost corner sits
  about `w²/(2 r_s)` beyond the outermost firing cell — 22% at the start of
  the `D = 2` fit range and 8% at its end — and a bias that *shrinks as the
  shock grows* lands directly on the slope being measured, costing about
  0.13 of the exponent. The loop is an oracle in the spirit of
  `reduce_to_grid` and runs once per chunk against hundreds of steps.
- **The planar `α` is twice the literature's, and that is a convention.**
  `α = σ_D ∫ …` with `σ_1 = 2`, matching the deposition volume `V_1 = 2r₀`
  this case uses, so `E₀` is the energy on *both* sides of a planar blast;
  Kamm & Timmes count one side. The cylindrical and spherical values agree
  with the recalled ones in every digit.
- **In `src/sedov_reference.jl`, `V − V₀` is never formed.** The similarity
  parameter and its centre value agree to the last bit long before `λ` is
  small — the substitution raises `w` to a power near 10 — so every formula
  is written in terms of `u = V − V₀` and `V` is only ever *formed*, as
  `V₀ + u`. Writing the difference instead produces a `NaN` at
  `λ ≈ 10⁻³`, and the adaptive quadrature then recurses to its depth cap on
  a panel it can never accept, which looks like a hang rather than an
  error.
- **The refined region is a growing *disk*, not a shell.** The evacuated
  bubble is not flat: the similarity solution's `G(λ) ∼ λ^{D/(γ−1)}` is a
  **steep density ramp**, and a Löhner indicator on `ρ` fires throughout
  it, correctly, because the ramp is under-resolved. Measured block history
  in `D = 2`: 40 → 88 → 112 → … → 196 over 40 chunks, **monotone**. Only at
  the very centre, where the ramp has flattened, does the criterion fall
  silent — at `t_end` the blocks within `r < 0.06` report `Coarsen` while
  those from 0.06 to 0.42 fire — so the hollow opens from the inside out
  and opens late. The mesh still follows the blast (`tracking == 1`) and
  still saves cells (12544 against 16384). A criterion that produced a
  shell would have to know that a monotone ramp
  behind a shock is not a feature, which is not something a
  second-difference indicator can be told.
- **The tracked mesh cannot measure the coarse-fine face at all, and that
  is a consequence of tracking rather than a defect.** `tracking == 1`
  means every strongly firing cell sits on a block at the cap, and the
  travelling margin then puts the refined region's boundary *ahead* of the
  shock by construction — so every coarse-fine face of a tracked run stands
  in gas the blast has not reached. Measured: `fixup = false`, `p = 1` and
  `reset = :step` give the same exponent, peak, cell count, mesh history
  and tracking as the run they are controls for, and the two reset cadences
  agree bit for bit. Every claim about the interface flux restriction, the
  prolongation order and the floor counts is therefore made on a **static**
  two-level mesh, `sedov_forest(refined = :center)`, where the blast starts
  inside the refined region and leaves it at `|x_d| = L/4`. That is the
  blast's `sod_forest(:middle)`. A tracked run that "conserves" is not
  evidence that the fixup does anything; Sod's tracked tube did show a
  leak, and only because its Dirichlet boundary sits inside the refined
  region.
- **`sedov_static` is the static-mesh driver.** What the case needs is a
  static-mesh driver, which `uniform_run` — the driver with the cap at
  zero — cannot be; the uniform control is `sedov_static` with
  `refined = false`.

### Kelvin–Helmholtz instability

The case that exists for the picture, and the only one without an exact
solution. **Setup: McNally, Lyra & Passy (2012), ApJS 201:18**
— a smooth-ramp shear layer designed as a *converged* code-comparison
test, rather than the classic sharp-interface setup whose small-scale
structure never converges and whose secondary rolls are grid noise. On
the periodic unit square with `γ = 5/3`, `p = 5/2`, `ρ₁ = 1`, `ρ₂ = 2`,
`v₁ = ½`, `v₂ = −½`, ramp width `L = 1/40`, and
`ρ_m = (ρ₁ − ρ₂)/2`, `v_m = (v₁ − v₂)/2`:

    y ∈ [0, ¼):   ρ = ρ₁ − ρ_m e^{(y − ¼)/L}       v_x = v₁ − v_m e^{(y − ¼)/L}
    y ∈ [¼, ½):   ρ = ρ₂ + ρ_m e^{(¼ − y)/L}       v_x = v₂ + v_m e^{(¼ − y)/L}
    y ∈ [½, ¾):   ρ = ρ₂ + ρ_m e^{(y − ¾)/L}       v_x = v₂ + v_m e^{(y − ¾)/L}
    y ∈ [¾, 1):   ρ = ρ₁ − ρ_m e^{(¾ − y)/L}       v_x = v₁ − v_m e^{(¾ − y)/L}
    v_y = 0.01 sin(4πx)

run to `t = 1.5`. Every line above — the four branches and their signs,
`ρ_m`, `v_m`, the parameter values, the perturbation, `γ`, `p` and
`t_end` — is equations (1)–(5) of arXiv:1111.1764 term for term;
`test/kelvinhelmholtz_tests.jl` re-evaluates them independently from the
paper's own literals and the two agree **bit for bit** over a grid of
sample points. [Step 6](#step-6--the-refinement-criterion) uses the
density ramp's **shape** — the four branches above, in one dimension, at
uniform pressure — as the smooth calibration profile for the refinement
criterion, and nothing else of the setup.

Its diagnostics are the paper's: the **amplitude of the seeded mode**
`M(t)`, from the projections of `v_y` onto `sin(4πx)` and `cos(4πx)`
weighted by `e^{−4π|y − ¼|}` for `y < ½` and by `e^{−4π|(1−y) − ¼|}` for
`y ≥ ½`, so that **both interfaces are read, mirrored onto one another**
(equations (6)–(8). The two interfaces carry the same mode with opposite
sign of `∂_y v_x`, and the mirrored weight is what lets them add rather
than cancel; reading one interface alone would halve the signal and pick
up the other interface's mode with the wrong sign), and the **maximum
`y`-kinetic energy** `max ½ ρ v_y²` over the domain against time.

On a mesh whose cells are not all the same size the sums are
**area-weighted**, the paper's equations (14)–(17) rather than its
uniform-grid (6)–(9):

    s_i = V_y w_i sin(4πx_i) e_i     c_i = V_y w_i cos(4πx_i) e_i
    d_i = w_i e_i                    M   = 2 √((Σs_i/Σd_i)² + (Σc_i/Σd_i)²)

with `w_i` the cell's area. That is the form this package uses, because an
adaptive mesh has cells of two sizes by construction: the uniform sums
would weight a coarse cell as though it were a fine one and `M` would jump
at every regrid. The two forms agree exactly on a uniform mesh, where
`w_i` cancels between numerator and denominator.

`M(t)` grows exponentially through the linear phase and eventually
saturates. Two upper bounds are quoted and the measured rate must stay
below both, neither being this problem's own: the paper's loose guide for
the **infinite-domain incompressible** flow is `M ∝ e^{4.384 t}` (Wang et
al. 2010, Eq. 18), with `max ½ρv_y² ∝ e^{2 × 4.384 t}` since that quantity
is quadratic in `v_y`; and the **sharp-interface** incompressible rate
`k Δv √(ρ₁ρ₂)/(ρ₁+ρ₂) = 4π √2/3 = 5.9238` for `k = 4π`. The ramp and the
compressibility both slow the real thing.
The quantitative reference is a **uniform fine run of this code**, as
for the shock cases; the paper's curves are the sanity check on their
shape, since the setup is theirs. Their Figure 4 is the Pencil Code
reference at 4096² and their Figure 7 puts every code's `M(t)` at 128²,
256² and 512² beside it: `M` starts at `0.01`, **dips and then plateaus
until `t ≈ 0.45`** before it takes off, and reaches a few tenths at
`t = 1.5` without a plateau at the end. That is the shape to match and not
a number.

**What it measures:**

- **Refinement following a structure that grows** rather than travels:
  two strips at `t = 0`, then rolls, then the whole layer — the
  criterion's behaviour under a feature whose footprint changes shape,
  which neither the pulse nor the shell tests.
- **Conservation of `S_x`, `S_y` and `E`** under a flow with no shocks
  to speak of, where the leak without the fixup is small in absolute
  terms and the roundoff claim is correspondingly sharper.
- **HLLE against HLLC**: HLLC wins by a factor of two in linear
  resolution, because the shear layer *is* a contact, and it is this
  case's default; the package-wide default stays HLLE. See [Riemann
  solver](#riemann-solver) and [Step 10](#step-10--kelvinhelmholtz).
- **The picture**: a filmstrip of `ρ` at four times, one heatmap per
  block with the block boundaries drawn and coloured by level, in the
  manner of TreeWave's `visualize2d.jl`; `M(t)` and the maximum
  `y`-kinetic energy against time with the uniform reference over them;
  block count against time — `bin/visualize2d.jl --case=kh`. The
  diagnostics are the ones `kh_run` records, reached through its
  `observer` pass-through, so the figure plots the run's own curves rather
  than a second computation of them. The four frames are
  `t = 0, 1/2, 1, 3/2` on one colour range, the fit window `2a ≤ M ≤ 6a`
  is shaded under `M(t)`, and the uniform fine run's 256 blocks are drawn
  across the block count as the mesh the 232 are being compared with.
  `--movie` keeps all 301 frames the observer hands over instead of four.
  It exists because the strip cannot show *order* — that the mode decays
  before it grows, and that the refined region thickens with the rolls
  rather than travelling with them — which is the one thing this case is
  for. See [A movie](#a-movie).

**What the case decided, beside the flux** — each measured rather than
assumed, and each recorded with its number under
[Step 10](#step-10--kelvinhelmholtz):

- **`speed_headroom = 1`.** The flow is smooth and subsonic and carries no
  Riemann problem whose star region could outrun the initial data's
  `λ_max`, which is the mechanism that forces `2` on Sod and on Sedov.
  Measured worst growth over 300 chunks: **1.00031**. The entropy wave is
  the only other case at `1`.

  **This holds at the calibrated cap and not at deeper ones, and the
  reason is not the physics.** `λ` does grow within a
  chunk here — the recorded 1.00031 says so — and at `speed_headroom = 1`
  the step is sized for exactly `λ`, so the *only* thing absorbing that
  growth is integer-step quantization: the step actually taken is
  `chunk / ceil(chunk / dt_requested)`, which is at most the step asked for
  and usually less. That incidental slack is what the case has been running
  on, and it shrinks as the mesh refines because a chunk holds more steps:

  | cap | steps per chunk | slack | growth it tolerates |
  |---|---|---|---|
  | 2 (calibrated) | 9 | 8.34% | 270× the observed growth |
  | 3 | 17 | 2.95% | 95× |
  | 4 | 33 | **0.0083%** | **0.25× — throws** |

  Measured: `--cap=4 --chunk=1/200` throws out of [`check_cfl`](@ref) in
  chunk 228 with a CFL number of 0.40010 against 0.4, on a growth of
  1.00033 — the same growth the case has always had, against a quarter of
  the slack it needs. So `speed_headroom = 1` was never a statement that
  `λ` does not grow; it was a statement that the quantization happened to
  cover the growth at `cap = 2`, and the cover is a lottery on where
  `chunk / dt` falls relative to an integer rather than a margin anyone
  chose. A deeper cap needs a headroom above 1 — `1.05` is 150× the
  observed growth and costs 5% more steps — and **shortening the chunk is
  not the remedy here**, which is worth saying because it *is* the remedy
  for the buffer margin: it scales the growth down linearly while leaving
  the tolerance a lottery. `bin/visualize2d.jl` exposes
  `--speed-headroom=` for this.
- **`chunk = 1/200`, and it is the *margin* that sets it, not the CFL
  condition.** The derived buffer is `ceil(headroom·λ·chunk/h_cap) + 1`,
  and on this case the buffer is what decides how much of the box is
  refined: a 3-cell margin (`chunk = 1/200`) refines 128 of the 256
  possible finest blocks and a 7-cell one (`chunk = 1/64`) refines all 256,
  which is the uniform fine mesh under another name and passes every test
  in the file. **A feature that grows
  rather than travels gets nothing from a travelling margin** and pays the
  whole saving for it — which is new, the tube and the blast both having
  features that travel.
- **The growth window is a range of `M`, not of `t`**: from twice the
  seeded amplitude to six times it, `2a ≤ M ≤ 6a`. Stated that way it means
  the same thing at every resolution and under either flux, because the
  phase a run is in is a property of how far the mode has grown and not of
  the clock. `M` first *decays* while the ramp sheds the transient, so a
  window opened at `t = 0` would measure that instead.

**The half box.** `KelvinHelmholtz(…; seed =
:mirrored)` multiplies the seeded mode by `sin(2πy)`: McNally's mode at the
lower interface, its mirror image at the upper one, and zero on both mirror
lines. Under it the whole setup is its own mirror image in `y = 0` and `y =
½` — the profiles of `ρ` and `v_x` always were, and McNally's `v_y = a
sin(4πx)` was not, being even in a line where a normal velocity must be odd
— so `HydroCase(w; half = true)` runs the lower half alone, periodic in `x`
and reflecting at both `y` faces, with the full box's root blocks. The
envelope is evaluated at the mirror point and negated in the upper half,
so that the initial data is odd **exactly** and not to roundoff —
`sin(2π(1 − y))` is not `−sin(2πy)` in floating point — and
`mode_amplitude` reads the upper half's `v_y` reversed under this seed, so
that the two interfaces add rather than cancel and the two boxes report
one `M`. The half box refuses McNally's seed. It exists for the showcase
(`showcase/`), a zoom through twenty levels where halving the cells is
worth having; the claims of this section are all made on the full box
under McNally's seed, which is unchanged.

A note on what it is *not*: a `Float32` Kelvin–Helmholtz run will not
reproduce the `Float64` one late in the run. The instability amplifies
roundoff exponentially, so the two diverge in detail while agreeing in
mesh statistics early and in `M(t)` through the linear phase. TreeWave's
"the same mesh at both precisions" claim is made here for Sod and Sedov
only; for Kelvin–Helmholtz the claim is the growth rate and the first
chunks, and it is recorded as such rather than asserted where it cannot
hold.

## The refinement criterion

A per-cell **Löhner indicator on the primitives `ρ` and `p`**, reduced
to a per-block verdict through `firing_boxes`, with TreeWave's
two-threshold scheme and travelling margin. What is the same as TreeWave
and what is different:

**Same:** two thresholds meaning two things — `refine_tol`
("under-resolved here") and `coarsen_tol` ("something is here at all"),
their gap the hysteresis band; four marks — `(Refine, box)` below the
cap, `(Keep, box)` at it (the equal-level margin that travels with the
feature), bare `Coarsen` where nothing fired, bare `Keep` otherwise; the
box keyed on `coarsen_tol` for the reason TreeWave records (a block at the
cap has stopped being under-resolved, so a box keyed on `refine_tol`
would make the margin unreachable exactly where it exists for);
`maxlevel_cap` named a cap; and `refinement_buffer(forest, cap, travel)`
with `travel = λ_max · chunk`, the fastest signal times the regrid
cadence, `+1` because the margin must exceed the motion.

**Different, on purpose:**

- **Which variables.** `ρ` and `p`, and not the velocity. `ρ` catches
  the contact and the shear layer, `p` catches shocks and rarefactions
  (it is flat across a contact), and both are **positive** — bounded
  away from zero by the floors — which is what makes the next point work.
- **The noise floor is Löhner's local one, plus a global term.**
  TreeWave found the classic local floor `ε(|u₊| + 2|u₀| + |u₋|)` fatal
  and replaced it with a global amplitude, because its fields cross zero
  and a tail of `1e−16` scored `τ ≈ 1` against a floor that shrank with
  it. Positive fields with a large dynamic range — Sedov's density spans
  orders of magnitude between shell and bubble — are the opposite case:
  a single global floor is too high where the gas is thin and too low
  where it is dense, and the local form is right. But the Sedov bubble
  is also where `ρ` sits near the atmosphere and is numerical dust, and
  the local form alone would fire on it. So the denominator carries both,
  `|Δ₊| + |Δ₋| + ε (|u₊| + 2|u₀| + |u₋|) + ε_g · u_ref`, with `u_ref` a
  per-variable global reference (the initial maximum) and `ε_g ≪ ε`. The
  first term guards dynamic range, the second guards the atmosphere.
  Both `ε` are `T(1//100)`-style rationals, and both are calibrated the
  way TreeWave calibrated its thresholds: max `τ` on uniform meshes at
  successive `h`, tabulated, thresholds chosen mid-plateau.
- **One form of the criterion, not two.** TreeWave keeps a host loop
  beside its `firing_boxes` form because the host loop returns `τmax`,
  which its tests and viewer use, and because it is what its numbers were
  measured with. TreeHydro has no such history and starts with the form
  that runs everywhere, following TreeAMR's Burgers test: two
  `firing_boxes` sweeps (one per threshold) and the verdict on the host.
  The viewer computes `τ` on a host copy for its own panel and does not
  need the package to.

**Ghosts must be filled and `P` current** when the criterion runs: the
stencil reaches one cell past the block face. The driver runs
`fill_ghosts!` and the `con2prim` pass before flagging, and flags on `P`.

`src/refinement.jl`: `lohner`, `cell_tau`,
`indicator_scales`, `hydro_flags` and `refinement_buffer`, with the
calibration in [Measured results](#step-6--the-refinement-criterion).
What the implementation settled:

- **The denominator, exactly as written above**, with `ε = 1//100` — the
  literature's value, not calibrated, since it is the local floor's
  relative weight and nothing here asked it to move — and
  **`ε_g = 1//1000`**, which is calibrated from both sides. It is small
  enough to mask nothing: it lowers the shear layer's `τ` by 0.8% and
  Sod's rarefaction fan by 0.5–2.6%. It is large enough to silence an
  atmosphere six orders below the data, which is where Sedov's sits: `O(1)`
  relative noise there scores `τ = 0.0020` with it and **0.971** without
  it. Five orders would be marginal (0.0196 against a `coarsen_tol` of
  0.02) and four would fire outright, which is the statement of how far
  the atmosphere has to be below the data for this to work.
- **The thresholds are `refine_tol = 0.08` and `coarsen_tol = 0.02`**,
  chosen mid-plateau in TreeWave's manner and recorded in
  [Measured results](#step-6--the-refinement-criterion) with the table
  that picks them. The shear layer is what decides them; the
  discontinuities cannot, since they exceed any usable threshold forever.
  They are *not* defaults of `hydro_flags`, which has none for either
  threshold or for the cap.
- **A captured shock scores ≈ 0.57, not ≈ 1, and does not fall with `h`**
  (0.5413, 0.5975, 0.5722, 0.5858 over a factor of eight). The
  non-falling half is the important one and was predicted: the criterion
  never resolves a discontinuity, and `maxlevel_cap` is what binds there
  — on every shock case, not as a safety net. The *value* is the
  amendment. `τ ≈ 1` is what a **sharp** jump scores — Sod's initial data
  gives 0.9657 and 0.9847 in the two cells straddling the diaphragm — and
  capture over three or four cells takes it down to 0.57 and leaves it
  there. So Löhner's canonical `τ > 0.8` detects a jump in the *data* and
  would miss a shock the scheme is actually carrying.
- **A kink does not score `O(1)` forever.** The
  expectation was that the ratio of slope jump to slope sum is
  `h`-independent, so that a rarefaction's head — a corner against a flat
  state — would fire at every resolution as a shock does. It does not:
  the measured head falls almost exactly like `h` (0.1736, 0.1050,
  0.0569, 0.0286). Two reasons, both worth keeping. The scheme rounds the
  corner over a nearly fixed *physical* width, so what the indicator sees
  on a fine mesh is smooth data and not a kink at all; and even for a
  true kink the local `ε` term takes over the denominator once the first
  differences `h·s` fall below `ε·4|u|`, which for `O(1)` data is around
  `h·s ≈ 0.04`. The consequence is the good one: a rarefaction is
  refinable to a finite depth, like the shear layer and unlike the shock.
- **The contact sits in between**: 0.19, 0.22, 0.18, 0.13 — above
  `refine_tol` at every resolution measured, and falling only slowly, as
  the HLL diffusion spreads it over more cells the longer the run goes
  on. It will hold the cap in practice.

**The criterion driving a real `regrid!`, and the buffer against a real
`λ_max · chunk`.** The calibrated thresholds do what
they were calibrated to do on a mesh that moves: on the tracked Sod tube
the initial-data cycle converges in 3 passes in `D = 1` and 2 in `D = 2`,
the mesh holds the diaphragm at the cap, and every strongly firing cell
stays on a block at the cap for the whole run. The buffer table is in
[Measured results](#step-7--the-driver-and-the-tracked-shock-tube), and it
says something neither upstream package's did: TreeAMR measured a margin
narrower than the motion coming out *slightly worse* than none at all, and
TreeWave measured it coming out no worse; here the widths are **strictly
ordered**, every cell of margin buying both tracking and accuracy. The
difference is what the margin is around. TreeAMR's and TreeWave's narrow
margins were measured on features their criteria could resolve away, where
losing the feature and half-holding it cost the same; a shock fires
forever, so a partially covered shock is partially resolved and the
partial credit is real.

## Regridding: one driver, restart per chunk

Regridding changes the length and the meaning of the state vector, so
each chunk is a fresh `solve` and a fresh `HydroProblem` — TreeAMR's
prescription, TreeWave's and Burgers' practice. What is different here is
that **there is exactly one time-stepping loop**:

    adapt_to_initial_data!(U, ops; initial, flags, buffer, boundary)
    p = HydroProblem(U, ops; eos, floors, limiter, riemann, fixup)
    for c in 1:chunk_count(t_end, chunk)
        λ  = max_signal_speed(p)                     # block_mapreduce over P
        dt = cfl · minimum_spacing(forest) / (D · speed_headroom · λ)
        integ = IRK.init(IMEXProblem(hydro_rhs!, nothing, u, (t, stop), p),
                         IRK.SSPRK33(); dt, stage_limiter = reset_stage!,
                         step_limiter = reset_atmosphere!,   # the reset
                         partition = state_partition(U, u), reuse = prev)
        IRK.solve!(integ)                            # u stepped in place
        scatter!(U, u); fill_ghosts!(U, …; boundary); con2prim!(P, U)
        assert dt ≤ cfl · h / (D · max_signal_speed(p))      # the CFL check
        record totals of every conserved variable, the injection, floor
            counts by population — floor_hits and ghost_floor_hits from
            the recovery, reset_hits from the reset — block count
        observer(p, t, u)                            # before the regrid invalidates U
        maybe save_run(forest, U, u; recipe, criterion, run)   # the checkpoint
        flags = hydro_flags(P; refine_tol, coarsen_tol, cap)
        if regrid!(forest, (U => p.schedule, P => nothing, F_1 => nothing, …);
                   flags, buffer, boundary)
            p = HydroProblem(U, ops; …, prims = p.prims, fluxes = p.fluxes)
            u = statevector(U); gather!(u, U)
            reset_atmosphere!(u, nothing, p, t)       # the reset, per regrid
        end
    end

The step carries the case's `speed_headroom`, and the loop runs over
`chunk_count(t_end, chunk)` chunks, the last one ending on `t_end` exactly
— see [Step 12 — precision](#step-12--precision). The loop also skips the
regrid after its last chunk, as the notes below say. The checkpoint is
written after the observer and before the regrid, and the regrid — flags,
margin, `regrid!`, problem, gather, reset — is one function,
`regrid_chunk!`, which a restart calls first; see
[Checkpoint and restart](#checkpoint-and-restart).

TreeWave has three near-identical loops and records that a fourth would
be the one to drift; the four cases here differ in their initial data,
boundaries, EOS parameters and references, and in nothing about how time
passes. So a **case is data** — a small struct holding the primitive
initial-data closure, the boundary hook or `nothing`, the periodicity,
the extents, `γ`, the floors, and the reference solution — and
`evolve!(case; …)` is the loop. This is a deliberate step past TreeWave's
"no abstraction over initial data", taken because the abstraction here
is over a *loop that already exists three times upstream*, not over
physics.

The loop returns what the tests assert on: the drift of each conserved
integral against its scale, the floor counts — `floor_hits` (owned cells
the recovery found unphysical at a chunk boundary), `reset_hits` (owned
cells the reset changed) and `ghost_hits` (ghost entries the recovery
floored), with `injection` beside them or `nothing` where it was not
measured — the mesh statistics per
chunk, the tracking measure, the final state and forest, and — through
`observer(p, t, u)`, called with `U` scattered and `P` current — whatever
the viewer wants, so that `bin/` contains no time-stepping of its own.

`src/driver.jl`: `HydroCase`, `evolve!`,
`uniform_run`, and the three measurements around them — `check_cfl`,
`tracked_share`, and `reduce_to_grid` / `l1_difference` after TreeAMR's
Burgers test. The numbers are in
[Measured results](#step-7--the-driver-and-the-tracked-shock-tube). What
the implementation settled:

- **The shape of the case.** `HydroCase` holds the primitive initial data
  as a pure `x -> P` closure, the EOS, the floors, the boundary hook or
  `nothing`, the periodicity per dimension, the physical extents, the root
  brick, `speed_headroom`, and an optional reference `(U, t) -> state
  vector`. The two case constructors, `HydroCase(::SodTube)` and
  `HydroCase(::EntropyWave)`, live *with their cases* in `sod.jl` and
  `entropywave.jl` rather than in the driver, which is what keeps the
  driver free of anything case-specific; the dependency runs from the case
  to the loop and never back. The struct carries its own working type, so
  `evolve!` takes `T` as a leading positional argument only to check it
  against the case's, and refuses a mismatch by name.

  **Inconsistent:** this names two case constructors; [File
  layout](#file-layout) also lists `HydroCase(::SedovBlast)` in `sedov.jl`
  and `HydroCase(::KelvinHelmholtz)` in `kelvinhelmholtz.jl`.
- **The headroom is a case parameter, and Sod's is 2.** See [Time
  integration and the time step](#time-integration-and-the-time-step) for
  what the driver does with it and for what `speed_headroom = 1` measures.
- **The criterion the initial-data cycle runs is the evolution's, on a
  scratch primitive set.** The cycle regrids `U` alone with
  `transfer = false` and re-evaluates the initial data, so a primitive set
  built before it would have the wrong number of blocks by the second pass,
  and there is no `HydroProblem` to borrow one from. `hydro_flags` and
  `max_signal_speed` therefore each gained a `FieldSet` method with the
  `HydroProblem` method forwarding — one implementation, two entry points —
  and the cycle's `flags` callback allocates a set per pass, at most
  `maxpasses` allocations of a mesh that is still small. The cycle
  converges in **3** passes on Sod in `D = 1` and **2** in `D = 2`.
- **`uniform_run` is `evolve!` with the cap at zero**, and not a second
  loop. With `maxlevel_cap = 0` nothing can refine and `Coarsen` is never
  issued below level 0, so the mesh never changes; the *fine* reference is
  the case's root brick scaled by `2^cap`, which is why `HydroCase` holds
  the brick and the extents separately — scaling every root count by the
  same factor leaves the box exactly where it was and the blocks cubes.
  The buffer derivation is skipped at a cap of zero, since a mesh that
  cannot refine has no margin to travel.
- **The loop does not regrid after the last chunk**, so the mesh, the block
  count and the state that come back all describe the same thing.
- **The observer is called once at `t = 0` and once per chunk**, with the
  state scattered into `U`, `P` current, and before the regrid that would
  invalidate either — TreeWave's contract, so that the viewers
  get the initial frame without a loop of their own.
- **The cell saving on Sod is modest, and that is the case's doing rather
  than the driver's.** Sod's three waves occupy 59% of the tube by
  `t = 0.2`; the tracked mesh saves 22% of the cells in `D = 1` at
  `t = 0.2` and 28% in `D = 2` at `t = 0.15`. What the tracked run claims
  is the fine reference's *error*, which it matches to four decimal places,
  and the cell count is the price of that match.
- **The tracking measure is taken before the regrid, and that is the
  point.** `tracked_share` asks what fraction of the strongly firing cells
  sit on blocks already at the cap, on the state at the *end* of a chunk —
  so it is a question about the mesh the *previous* regrid built. Taking it
  after the regrid would measure the criterion against itself and return 1
  always.
- **`evolve!` records no time vector, and its histories are off by one
  against the observer.** `nblocks_history`, `λ_history` and
  `buffer_history` are per *chunk*, while the observer fires
  `nchunks + 1` times — once at `t = 0` and once per chunk — so zipping the
  two is a frame-shifted plot. Take `t` and the block count from your own
  observer, as `kh_run` does with `ts` and `nbs` and as both viewers do.

## Checkpoint and restart

A run of this package on an H200 at ten or twenty levels outlasts a
queue's day, and TreeAMR's M9a names it as one of its reasons.
**Everything about the file is upstream**: the forest, the field-set
layout, the atomic and durable write, element types as limbs, the
provenance and the refusals of a file a version cannot read. That is the
"no mesh machinery" rule applied to I/O, and it leaves four things to
`src/checkpoint.jl`: when to write, the run state, the refusal of a restart
with other parameters, and the files' names and rotation.

**The checkpoint functions are TreeIOHDF5's, a dependency of this
package.** TreeAMR 0.2 moved `save_checkpoint`, `load_checkpoint`,
`write_plain`, `read_plain` and `checkpoint_environment`, and its HDF5
extension with them, into the companion package TreeIOHDF5 — the same
signatures and the same file format — which is unregistered and located by a
`[sources]` entry in `Project.toml`, and in `test/Project.toml` for the
tests that call `load_checkpoint` and `save_checkpoint` directly. This
package calls nothing but those exported functions with the plain-data
`data =` form — never the do-block, never an HDF5 type — so it names no
HDF5 type itself, and HDF5 is not in its `[deps]`.
`evolve!` checks every checkpoint keyword **before the initial-data
cycle**, so a job script that names a directory that does not exist fails in
a second and not at the first write hours in.

**Where: at a chunk boundary, after the observer and before the regrid, and
nowhere else.** At a chunk boundary the fixed-step integrator holds nothing
but `(t, u)`: its scratch holds nothing from one step to the next and the
step is recomputed from the forest and the state; mid-chunk, the
integrator's stages would have to be saved. Writing before the regrid, the
restart **replays the regrid** as the first thing it does, before its next
step: `update_primitives!(p, u)` rebuilds the primitives — with `U`'s
ghosts, which the file does not hold — exactly as step (2) of the chunk
left them, the flags are computed from them with the criterion the restart
is given, and `regrid_chunk!`, the one function the loop's own regrid calls
— `hydro_flags`, the margin derived from the chunk's `λ_end` (the last entry
of `λ_end_history`, which the run state already carried) and pushed onto
`buffer_history`, `regrid!`, the rebuilt problem, the gather and the
post-regrid reset of [Floors and the atmosphere](#floors-and-the-atmosphere)
— does the rest. Being the same code path is what keeps the replay exact:
with the criterion unchanged it is the regrid the uninterrupted run made
there, bit for bit. What it buys: **a restart may change the criterion**,
and regrids with the new one before it steps — so a run whose refinement
turns out wrong is corrected from its last checkpoint, not from `t = 0`.
The price is one indicator evaluation per restart.

A second consequence: **the last chunk is a restart point too**, where
`t_end` is a whole number of chunks in `T` — `1/20 = 10 · 1/200` is, at
`Float64`; `7/400` is not — because a longer run would have regridded
there, and a continuation of the finished run does. Elsewhere it writes
nothing: a continued run's chunks would not line up with it, which the
restart's own check of `c_done · chunk == t` would refuse anyway. The
wall-time trigger never fires on the last chunk, which finishes the run.

**What is saved.** The forest and the conserved state `U` with its state
vector `u`, through TreeAMR, and this package's own plain data `(; recipe,
criterion, run)` in its group `TreeHydro.jl`, **format version 2**; version
1 held `(; recipe, run)` after the regrid, and is refused with that reason,
since this version would regrid its state a second time. **Only `U`**: the
primitive set and the fluxes are scratch, and `update_primitives!` rebuilds
`P` — ghosts of `U` included, which the file does not hold — before a
restart's regrid and at the start of every chunk. `u` and not `U.work`:
the state vector is the integrator's and the authoritative copy. The
**run state** is the accumulators behind `evolve!`'s return value — the
chunk and its end time, the step, regrid and pass counts, the three floor
counts and the injection, `λ_initial`, the tracking minimum, the drift, the
scales, the initial totals, and the four histories — so that a restarted
run's *answer* is the uninterrupted one's and not only its state. A new
returned accumulator not added to `run_state` comes back from a restart
counted from the checkpoint rather than from `t = 0`. The chain test
compares the fields listed in `CKPT_FIELDS`, so a new returned field goes
there too.

**Reals are stored exactly.** The accumulators are in `R = float(real(T))`,
which is `Float32x2` in `test/type_tests.jl`, and TreeAMR's plain data
refuse a MultiFloat scalar. So `plain_reals` stores a native float as
itself and any other `isbits` real made of one native float throughout,
with no padding, as the matrix of its limbs `(nlimbs, n)` — the rule
TreeAMR applies to a field set's element type, restated because that
function is internal to TreeIOHDF5 — and a scalar as a one-element vector.

**The recipe and the criterion, and the two things a restart may change.**
A restart is called with the same case and keywords as the run it
continues, and **only `t_end` and the regridding criterion may change** —
`t_end` beyond the checkpoint's time, or it is refused. The recipe is every
parameter that decides a number but the criterion: the working type by
name, `D`, `N`, `G`, the roots, the periodicity, the reflecting faces and
the extents, the equation of state and the floors field by field, the
speed headroom, `chunk` and `cfl`, `limiter`, `riemann`, `fixup`, `reset`
and `accounting`, and the operators. The **criterion** (`run_criterion`)
is `refine_tol`, `coarsen_tol`, `maxlevel_cap`, `ε`, `ε_g` and `buffer`.
Every real goes through `T` and then `plain_reals`, so `2//25` and `0.08`
are the same run at `Float64`, as they are. A restart whose recipe differs
is refused with **one** `ArgumentError` naming every field that differs and
both values; a restart whose criterion differs is run, with one `@info`
naming every field that differs and both values, and returns their names as
`criterion_changed` — `nothing` on a run from the initial data, empty on a
restart that changes nothing. The criterion decides numbers too, which is
why it is reported rather than accepted silently: the log says where a run
stopped being the one it began as. A new `evolve!` keyword that changes the
numbers and is not added to `run_recipe` lets a restart with a different
value run as though it were the same run; a new keyword of the regridding
criterion goes in `run_criterion` instead, and is reported when it changes
rather than refused. What the recipe cannot hold
is the case's closures — its initial data, boundary hook and reference —
and those are trusted. `backend`, `maxpasses` and the observer are not in
it: they decide no number of a run past its initial-data cycle, so nothing
in the recipe keeps a checkpoint written on the host from being continued
on a device — which TreeAMR's load allows, and which this suite does not
test.

**Names and rotation.** The files are `"<prefix>.it<iteration>.h5"`, the
iteration being the cumulative step count since `t = 0`, zero-padded to ten
digits — monotonic across restarts, what a directory listing should say,
and the Cactus convention. After a write has succeeded, every file of the
prefix but the one just written and the newest `num_checkpoints_keep − 1`
others is deleted, **including files an earlier job left behind**, which is
the point in a job chain — and which means **two runs must never share a
prefix**: each would rotate the other's files away. The pattern is
anchored, so neither TreeAMR's `.h5.partial` nor another prefix's files
ever match. The file just written survives even when it is not the newest
(a run restarted from an older checkpoint while newer ones exist), since it
is the only one the running job can vouch for. It is recognised by its
*name*, never by comparing path strings: `run//sedov` lists as
`run/sedov`, and the rotation testset has the doubled separator for that
reason. `latest_checkpoint(prefix)`, the one export, makes a job chain one
command for every job, the first included:

    r = evolve!(case; …, checkpoint_path_prefix = prefix,
                max_walltime_seconds = 23.5 * 3600,
                restart_file = latest_checkpoint(prefix))

**Three triggers**: every `checkpoint_every_chunks` chunks; when
`checkpoint_interval_seconds` of wall-clock time have passed since the last
write or the call (`0` writes at every boundary); and before
`max_walltime_seconds`, timed from the call, runs out. The last is an
estimate: at each boundary the run stops, having written, if the elapsed
time plus the **longest chunk seen so far**, regrid included, plus the
**longest write so far** would pass the limit. Startup and compilation
happen before the call and are not counted, so the caller leaves a margin
below the queue's limit. Timing decides only *when* a file is written,
never what is in it, which is why the bit-identity claims do not depend on
the machine's load. A stopped run returns `finished = false`, the
checkpointed state — before the regrid, on the mesh the last chunk ran on,
`U` scattered and its ghosts filled — and `l1 = linf = nothing`, there
being no answer at `t_end`; a caller reading `r.l1` must look at
`r.finished` first.

**The observer is not checkpointed.** A restart does not call it
at `t = 0`, since the run is not there, and whatever an observer
accumulates is the caller's: a restarted run hands it the chunks it runs and
no others. `kh_run`, whose McNally diagnostics *are* an observer's records,
forwards no `evolve!` keyword and so cannot be restarted by accident.

**What it amounts to** (see [Checkpoint and restart,
measured](#checkpoint-and-restart-measured)). A chain of restarts, one
chunk per job, is the uninterrupted run **bit for bit** in every field
`evolve!` returns — on the tracked tube at `Float64` and `Float32x2`, on a
floored two-dimensional blast, across a change of `t_end`, from a finished
run's last chunk, and in a subprocess at another thread count. A restart
with another criterion regrids with it at the checkpoint's boundary, before
its next step.

## Precision

Inherited from TreeWave wholesale: every driver takes `T` as a leading
positional argument defaulting to `Float64`; physical quantities carry
`T`, counts do not; **no floating-point literal in an expression where
`T` is in play** — `T(1//2)`, `T(7//5)`, `oftype(x[1], 2)` inside
closures; `wrap`/`ceilint`/`floorint`/`roundint`/`tofloat64` from a copied
`precision.jl` where `Base` does not serve a software float. At `Float64`
`T(7//5)` and `1.4` are bit-identical, which is what lets measured numbers
stay put when a driver goes generic.

What differs is which cases each type can run:

| type | Sod, Sedov, entropy wave | Kelvin–Helmholtz |
|---|---|---|
| `Float64` | everything measured here | everything |
| `Float32` | same mesh, same floor counts; errors within 1.2e-3 | same mesh and `M(t)` through the linear phase; then divergence by design |
| `Float32x2` | Sod and Sedov run (arithmetic and `sqrt` only; the references are host `Float64`) | does not run: `sin` and `exp` in the initial data, which MultiFloats lacks |

Every cell of the table holds, the error column by a wide margin. At
`Float32` the tracked tube in `D = 1, 2`, the static two-level blast and
the tracked blast build the `Float64` mesh history exactly, take the same
steps and chunks, and floor the same cells — the blast's 4136 owned resets
and 40 ghost entries at both types; the L1 errors agree to **3.6e-6 and
1.6e-5**, the blast's shock radius and peak to 3.4e-8 and 2.8e-7, and the
entropy wave's L1 and L∞ to **3.1e-4 and 1.2e-3** — the worst of the
table, because its errors are small enough (1.35e-4 and 2.6e-4) that the
*state's* roundoff shows in them. At `Float32x2` the same four runs build
the same meshes and floors, and agree with `Float64` to **1e-13** in every
error. Kelvin–Helmholtz at `Float32` is [Step
10](#step-10--kelvinhelmholtz)'s row: the same mesh at every sample and
`M(t)` to 200 ulp through `t = 2/5`. `test/type_tests.jl` asserts all of
it; getting there took one fix in this package, one upstream, and a third
that only `Float32` could expose — see
[Step 12 — precision](#step-12--precision).

The two host reference codes — the exact Riemann solver and the Sedov
quadrature — stay `Float64` at every `T`, converted once at the
comparison, exactly as TreeWave's Hankel table does.

## Multi-threading

Nothing to configure and nothing to write: every kernel goes through
`map_blocks!` or is a KernelAbstractions launch of its own, every
reduction — `λ_max`, the conserved totals, the floor counts — goes through
`block_mapreduce` or `firing_boxes` (the mode amplitude and the peak
`y`-kinetic energy are host loops in block order, as their section says,
and never left this package), and the per-cell callbacks (initial data,
boundary, flagging) are pure. So the package inherits TreeAMR's
bit-identity across thread counts, and holds itself to it the way TreeWave
does: `test/thread_workload.jl` runs a tracked Sod tube and a short
Kelvin–Helmholtz and prints digests per chunk, and
`test/threading_tests.jl` compares a subprocess at another thread count
character for character. The Kelvin–Helmholtz is in the workload on
purpose: an instability is the case where a summation-order difference
would be *amplified* into a visible one, so it is the sharpest place to
guard the invariant. A third run is a short static Sedov blast on
`sedov_forest(:center)`, because it is the only case in which the floors
fire — both limiter hooks, both floor populations and a nonzero injection
are on the digested path, and a Sod-and-KH workload would digest two zeros
for each.

**TreeAMR places every block on its owner, and so does the integrator.**
TreeAMR runs every per-block pass — `map_blocks!`, `scatter!`/`gather!`,
`fill_by_coordinates!`, `zerofill!`, and the ghost, interface and regrid
phases — on the thread that owns the block, block `b` belonging to the
thread whose chunk of `threadchunks(nblocks)` contains it, and asks that a
new block-shaped launch go through `launch_by_owner!` and a new host loop
over blocks through `TreeAMR.threaded_chunks`. This package has one launch
of its own, the ghost floor count, and it goes through `launch_by_owner!`;
and its integrator's stage arithmetic runs on the same ownership through
`state_partition` (see [Time integration](#time-integration-and-the-time-step)).
So from the first touch of the state vector to the last stage combination,
a block's pages are written by one core. Nothing about the answer changes:
ownership decides *where* a block is computed, never in what order a sum is
taken, and the digests at one and at four threads are identical. Both
helpers are unexported, and `test/prerequisite_tests.jl` checks by name
that they and `threadchunks` still exist.

Under MPI, what the first paragraph calls host loops in block order, and
the per-block maxima and counts combined on the host, are combined across
ranks as well — through `mesh_mapreduce` where the reduction is TreeAMR's,
and through this package's `rank_reduce` where the loop is its own; see
[Running distributed](#running-distributed). Every one-rank branch returns
its argument.

**What is inherited is narrower than the first paragraph says** (TreeAMR's
statement is "Floating-point sums are promised to roundoff only" under its
"Parallelism"). Upstream separates two rules that one name used to cover.
That every work item owns its output slot, and every collecting pass fills
a buffer per task and concatenates in block order, is race freedom: it
costs nothing, it stays, and it keeps the state vector, the leaf array, the
mesh, the schedule, every per-block value `block_mapreduce` returns and
every max, min or integer reduction bit-identical across thread counts —
and across rank counts. That the partials of a floating-point *sum* are
combined in block order is what is not promised: a sum is reproducible to
roundoff only, across thread counts, rank counts, backends and machines,
because a hierarchical device reduction (one workgroup per block, the weak
row of upstream's device table) and a plain `Allreduce` under MPI both need
the association to be theirs. The CPU fold is unchanged for now, so nothing
here moves today.

For this package the line falls as follows. **Exact whatever the fold
does**: `λ_max`, `indicator_scales`, `peak_compression` and every `p = ∞`
norm, all of them a `max`; the two floor counts, which sum `1`s and `0`s
into an exact integer per block and close with `roundint` — no
association changes an integer-valued sum while it fits the mantissa,
`2^24` at `Float32`, which no mesh here approaches — and of which the
ghost count is this package's own kernel and host loop besides; and every
host loop in block order, `M(t)`, `max ½ρv_y²`, `shock_radius`,
`reduce_to_grid`. **Floating-point sums, promised roundoff**: the
conserved totals in both forms, `conserved_scales`, the injection (a
difference of totals), `measured_E₀`, and the `p = 1` norm behind every L1
error. These are bit-identical across thread counts *today*, because the
CPU fold under `block_mapreduce` and `total_mass` is the one the M5 table
was measured with, so the digests compare character for character and
nothing in the suite has to change. But they are exact by the current
implementation and not by contract. **When upstream's fold changes, the
digest lines that carry a floating-point sum — the conserved totals, and
any L1 error or injection the workload prints — are the ones to give an
ulp tolerance, and only those**: a few ulp of `conserved_scales`, as the
cross-machine measurement under [Testing](#testing) already demands of
anything compared against a stored number. The mesh history, the step
count, `λ` and both floor counts stay character for character, and a
tolerance on any of *those* would be hiding a bug.
`conserved_totals(U, u)` and `conserved_scales(U)` are each one
`mesh_mapreduce` per variable with
`weight = key -> spacing(R, forest, key)^D`, the call `total_mass` makes,
so nothing in this package combines per-block values by hand and the M7
`Allreduce` reaches every total, scale and injection without a line
changing here. `test/reset_tests.jl` asserts on a two-level mesh that a
state vector gathered from `U` totals exactly what `U` totals and that the
scale of an all-positive state equals its total, bit for bit — the one
thing the injection being exactly zero where nothing fires cannot see,
since it subtracts two totals of its own; a sequential hand fold of the
same partials differs from it in 3–5 of the `D + 2` variables in
`D = 2, 3`, so the check can fail.

## Running on a device

Also inherited: `backend` is a keyword beside `T` on every driver; the
spacings are uploaded once per `HydroProblem` with a copied
`to_backend`; every closure captures `isbits` only — the EOS struct, the
floors, tuples of thresholds, never a `Type` or a `Vector`; the viewer
takes a `hostcopy`.

**The CPU is a device too.** From TreeAMR 0.4, on KernelAbstractions 0.10,
the CPU backend is PoCL: every function TreeAMR calls inside a kernel —
initial data and boundary callbacks, the `mesh_mapreduce` and
`block_mapreduce` maps, the `firing_boxes` criterion, a `map_blocks!`
kernel — compiles as device code on the CPU as well (TreeAMR's
`docs/src/migration04.md`). So the rule above is checked by every run and
not only by a device's: a closure capturing a `Type`, a `Symbol` or an
array is refused with "passing non-bitstype argument" on a laptop, a
reduction over a range (`sum(f, 1:D)`) is refused as recursion, and a
kernel cannot call `Threads.threadid()`. A test that writes its initial
data as a closure takes the numbers it needs first (`o, z = one(T),
zero(T)`, then `x -> (o, z, …)`), since `T = Float64` in a testset is a
local variable the closure would capture. The math library inside a
kernel is the device's on the CPU too, so a `sin` or `exp` computed in a
kernel and on the host agree to rounding, not bit for bit. The two new device-side pieces are the `con2prim`
pass over the stored extent, which `map_blocks!(…; stored = true)`
launches, and the atmosphere reset, a pointwise kernel over the stage
vector the integrator hands the limiter hook — a device array when the
state lives on a device. Device tests
are opt-in behind `TREEHYDRO_TEST_BACKEND` as in TreeWave, and the
assertion worth having without a device — that the whole RHS reproduces
the host bit for bit on the CPU backend of a second run — is TreeAMR's
Burgers claim, which this package should reproduce for the system at
`Float32` when a device is present.

**`hostcopy` is split.** `hostcopy(fs)` returns `fs` *itself* on the CPU,
so on a machine with no device its copying path would be dead code — which
is every machine CI runs on. The copy is therefore `hostcopy!(dst, src)`,
callable host to host and tested that way; it checks that the two layouts
agree, because a `copyto!` between arrays of equal length and unequal
shape transposes the data instead of failing, and `G` and the centering
are exactly what a destination built carelessly would get wrong. Only
`hostcopy` is exported, as in TreeWave; `hostcopy!` is reached as
`TreeHydro.hostcopy!`.

The per-cell arithmetic of a hydro RHS — a `con2prim`, two reconstructions
and a Riemann solve per face — is an order of magnitude more work per byte
than the wave equation's Laplacian, so on unified memory (Apple silicon)
the RHS should show a device speedup where TreeWave's showed none, and on
an H200 it should beat the bandwidth ratio.

**Right on Apple silicon, and for the hydro kernels more than for the
RHS.** At `Float32` on 512 blocks of `16³` in `D = 3`,
the M3 Pro's GPU takes **79 ms** per `SSPRK33` step against **116–134 ms**
on 8–12 host threads, and **23 ms** per right-hand side against 39–50 ms.
The flux kernel alone is **3.3×** faster on the device (5.1 ms against
16.6 ms); what holds the RHS to about 2× is TreeAMR's own `scatter!` and
ghost fill, which are 61% of the device's RHS against 30% of the host's.
The device run reproduces the host `Float32` run exactly on the tracked
Sod tube and the static Sedov blast — the same mesh history, step count,
L1, reset, ghost and floor counts — and on every driver of the suite in
`D = 1, 2, 3`, the shear layer alone differing, through Metal's `sin`. On
Symmetry an H200 runs a step at **about 11×** a 64-core AMD node and
**49×** 16 host cores, up to 715 million cell updates per second at
`Float64` with `N ≥ 32`; see [Step 14 — the benchmark and the
device](#step-14--the-benchmark-and-the-device).

## Running distributed

A run goes over MPI by passing a
communicator: `evolve!(case; …, comm = MPI.COMM_WORLD)` after `using MPI`
and `MPI.Init()`, launched under `mpiexec` with every rank making the same
call. `comm = nothing`, the default everywhere, is a serial run, and a run
with one rank takes exactly the serial code path. **This package never
loads MPI** — the caller does, and `src/` names no MPI type —
so MPI is in `test/Project.toml` only.

**What TreeAMR does, and what is left here.** TreeAMR keeps the forest on
every rank and distributes the blocks in contiguous runs of the curve; it
makes the ghost exchange, the interface restriction, the regrid with its
repartitioning, `mesh_mapreduce` and the checkpoints collective and
bit-identical to serial but for floating-point sums. Two things it cannot
do, and says so under "What an application must make global itself" in
its `CODE.md`, and both were this package's:

- **A number combined on the host from per-block values is a rank's own.**
  TreeAMR's audit found five here — `max_signal_speed`, `floor_hits`,
  `ghost_floor_hits`, `indicator_scales` and `peak_compression` — and the
  first is the CFL speed: each rank would have sized its own step, taken
  its own number of them, and hung in the next exchange. The rest of the
  audit's list was the diagnostics (`tracked_share`, `reduce_to_grid`,
  `mode_amplitude`, `max_y_kinetic_energy`, `shock_radius`) and the block
  count `kh_run` recorded with `nblocks` where it meant the mesh's.
- **A decision taken from a rank's own clock or file system.** The
  wall-clock checkpoint triggers sent each rank into the collective
  `save_checkpoint`, or past it, by its own reading; the checkpoint
  keyword checks asked each rank's view of the file system whether a
  directory or a restart file exists.

**The decisions:**

- *`comm` is a keyword of `evolve!` and of every driver that builds a
  forest — `sod_errors`, `sedov_static`, `entropywave_errors`, `kh_run` and
  the three forest builders — beside `backend`, and not a field of
  `HydroCase`.* A case is the physics (see [Regridding: one driver,
  restart per chunk](#regridding-one-driver-restart-per-chunk)), and how
  many processes run it is not. Nor is it in the checkpoint's recipe: it
  decides no number the claim covers, and TreeAMR's checkpoints load at any
  rank count, so a restart may change it.
- *A per-block reduction becomes `mesh_mapreduce` wherever it can*, which
  is all four `max`-and-sum reductions above: one call, TreeAMR's
  combination across ranks in rank order, and the same bits as the
  `maximum(block_mapreduce(…))` it replaces serially — Base's `maximum` and
  `sum` are the same pairwise `mapreduce` that `mesh_mapreduce` closes with.
- *What cannot be one — a host loop, a launch of this package's own —
  combines its per-rank partial with `rank_reduce`* (`src/distributed.jl`),
  written as TreeAMR's `combine_blocks` is: one `allgather` of a
  `(present, value)` pair, folded in rank order, a rank with no blocks left
  out rather than folded in as a zero, and at one rank the value itself
  with nothing gathered. `reduce_to_grid`, whose result is an array, sums
  each rank's grid over the ranks with `rank_sum!` instead, each rank
  having filled only the cells its blocks cover. The verbs are TreeAMR's
  unexported `commrank`, `commsize`, `allgather` and `allgatherv`, which
  `test/prerequisite_tests.jl` checks by name as it checks
  `launch_by_owner!`.
- *The reset's hit count stays rank-local while it accumulates.* The reset
  runs at every stage, and a collective there would hold every rank at every
  stage for a number read once per chunk. So `ResetAccounting.hits` is this
  rank's count, `evolve!` sums it over the ranks where it reports it and
  where it checkpoints it, and a restart credits the saved total to rank 0.
  The injection needs nothing: it is a difference of two `conserved_totals`,
  which are global already.
- *A decision from the clock is agreed: any rank's `true` is every rank's.*
  `agree_any` gathers the two flags — write now, stop now — once per chunk,
  and only where a clock-based trigger was asked for; the every-`k`-chunks
  trigger is the same on every rank and is not gathered. `any` rather than
  rank 0's reading, so that the slowest rank's clock is the one that stops
  the run before the queue does.
- *A check of the file system is agreed too*: `agree_refusal` runs the
  checkpoint keyword checks on every rank, and an `ArgumentError` on any rank
  is thrown on every rank — its own error on the rank that refused, and on
  the others one that names it. A node-local path is the ordinary way for
  two ranks to disagree.
- *One rank removes files.* The rotation runs on rank 0 after the
  collective write, and removes with each old index its part files —
  TreeAMR writes `"<index>.<save id>.<j>.h5"` beside the index, one per I/O
  process, for a distributed checkpoint — and any orphan of that index's
  name. `checkpoint_files` and `latest_checkpoint` still list indexes only.
  A new keyword, `checkpoint_io` (TreeAMR's `io`: `:node`, the default, one
  part per node; `:all`, one per rank, which TreeAMR measured faster on the
  cluster; or a number), says how the ranks are grouped; it decides where
  the bytes go and no number of the run.
- *An observer is called on every rank with that rank's `U` and `u`.* The
  diagnostics it may take are the collective ones; a host loop of its own
  over `nblocks(U)` reads one rank's blocks. `kh_run`'s two diagnostics are
  collective, so its curves are the same on every rank.
- *What stays serial*: the viewers in `bin/`, the zoom showcase and
  `bin/benchmark.jl`, none of which passes a communicator. A viewer reads
  blocks with `interiorview` and would draw one rank's; the showcase runs
  on one H200. Neither is a reason to distribute, and both say so.

**What is a rank's and what is the mesh's.** Over a distributed forest
every block index, `nblocks(fs)`, `block_mapreduce`'s vector and
`firing_boxes`' are this rank's, while `nleaves`, `forest.leaves` and
`mesh_mapreduce` are the mesh's; a count of the mesh's blocks is
`nleaves`, never `nblocks`. A check that throws must throw on every rank:
decide it from global data (`reduce_to_grid` checks `forest.leaves`, not
its own blocks) or agree it (`agree_refusal`), since a throw on one rank
leaves the others waiting in their next collective. A rank may hold no
blocks, whenever ranks outnumber leaves, and every function must survive
it: no launch on an empty `ndrange`, no `maximum` of an empty vector, no
read of block 1; `rank_reduce`'s `present = false` leaves such a rank out.
`evolve!`'s returned `U` and `u` are this rank's too, while everything else
it returns is global. Serial tests see none of this — `test/mpi_tests.jl`
is the only thing that will.

**The claim** is the thread claim one level up: **a distributed run is the
serial run — its state, its mesh, its step and chunk counts, every floor
count, every speed, every maximum and the tracking measure, bit for bit at
any rank count — and its sums (the conserved totals, the drift, the
scales, the injection, an L1 error, `M(t)`) agree to roundoff, exactly at
one rank.** Nothing in the scheme is a sum that feeds a decision: the step
comes from a `max`, the flags from a `max`-scaled indicator on cells whose
ghosts TreeAMR fills bit for bit, so the sums' reassociation never reaches
the state.

**How it is tested.** `test/mpi_workload.jl` runs every case once under
`mpiexec -n 3` and three times in that one launch, so that one compilation
serves four rank counts: over all three ranks; over ranks 0 and 1 while
rank 2 runs the same cases over a communicator of itself alone; and then
with no communicator at all on rank 2. Each group writes its lines, and
`test/mpi_tests.jl` compares the three distributed groups' with the serial
group's — every line that is not a sum with `==`, every line of sums number
by number to `rtol = 1e-12, atol = 1e-14` with its text exact, and at one
rank every line with `==`. The cases are chosen for what can break: the
tracked tube (the initial-data cycle, the Dirichlet hook, a regrid that
moves the partition every chunk); the tube on **two blocks**, so that at
three ranks one rank holds no block for the whole run; the tracked shear
layer and its reflecting half box (mirrored transfers between ranks, where
a pack applying the parity factor would lose a `−0`); the static `:center`
blast (both floor populations, the injection); the entropy wave on its
two-level mesh (the interface restriction); the tracked blast written to
part-file checkpoints at every chunk and **restarted from the three-rank
group's checkpoint by every group**, the serial one included, which must
reproduce the uninterrupted run's lines; a wall-time stop; the rotation
with part files; and a restart file that exists on rank 0 only, which must
be refused on every rank. Digests are a fold of `hash` over every element
of the state gathered in curve order (the ranks' state vectors concatenated
in rank order *are* the serial one), not `hash` of the vector, which samples
a long one.

The empty rank found an upstream bug, since fixed in TreeAMR 0.1.6; see
[HISTORY.md](HISTORY.md#running-distributed).

**Measured** (this machine, MPICH_jll 5.0.2 through MPI.jl 0.20.27, one
thread a rank):
the workload writes 68 lines per group, 41 of them exact and 26 of sums;
**every exact line is identical at one, two and three ranks and serially**,
the restarts from the three-rank checkpoint included, and at one rank so is
every sum. At two and three ranks 83 and 76 of the 194 numbers on the sum
lines move, by at most **1.3e-15** absolutely — six ulp of a total of order
one — and the relative difference reaches 2 only on drifts of order `1e-16`,
which are differences of two such totals and have no relative accuracy (the
trap under [Testing](#testing)). The launch takes **1 m 20** of wall clock
for the four groups. `test/mpi_tests.jl` asserts 221
claims on it, and a negative control — one digit changed in an exact line and
one in a sum line of the two-rank file — fails both.

## File layout

| file | contents |
|---|---|
| `src/TreeHydro.jl` | module shell: `using`s, exports, includes |
| `src/precision.jl`, `src/device.jl` | copied from TreeWave (not a dependency on it): `Base` bridges for software floats; `to_backend`, `hostcopy` |
| `src/distributed.jl` | what a run over MPI must make global itself: `rank_reduce`, `rank_sum!`, `agree_any`, `agree_refusal`, `isroot`, over TreeAMR's communicator verbs; see [Running distributed](#running-distributed) |
| `src/eos.jl` | `IdealGas`, `prim2con`, `con2prim`, `soundspeed` |
| `src/floors.jl` | `Floors`, `apply_floors`, the `reset_atmosphere!` step limiter, the `reset_stage!` stage limiter, and the injection accounting |
| `src/reconstruction.jl` | the three slopes, face states |
| `src/riemann.jl` | LLF, HLLE, HLLC fluxes, direction-generic |
| `src/evolution.jl` | the three kernels (`con2prim_kernel!`, `flux_kernel!`, `divergence_kernel!`), `HydroProblem`, `hydro_rhs!`, `update_primitives!`, `max_signal_speed`, `floor_hits`, `hydro_dt`, the conserved totals and scales, `convergence_rate`, and the parity tables `state_parity` and `flux_parity` for reflecting faces |
| `src/stepping.jl` | the integrator: `state_partition`, `hydro_integrator` (IMEXRungeKutta's `SSPRK33` by block owner, the reset in both hooks), `hydro_solve!` |
| `src/refinement.jl` | the Löhner indicator on primitives, `hydro_flags`, `refinement_buffer` |
| `src/driver.jl` | `HydroCase`, `evolve!` — the one loop — `uniform_run`, and its diagnostics: `check_cfl`, `tracked_share`, `reduce_to_grid`, `l1_difference` |
| `src/checkpoint.jl` | what `evolve!` writes and reads through TreeIOHDF5's `save_checkpoint` and `load_checkpoint`: the recipe and its check, the criterion a restart may change and its report, the run state, the exact encoding of reals (`plain_reals`), the file names, `latest_checkpoint` and the rotation |
| `src/exact_riemann.jl` | Toro's exact Riemann solver, host `Float64`, the shock-tube reference |
| `src/sedov_reference.jl` | the similarity law `ξ₀`, its exponent, the energy integral's quadrature and the parametric profile, host `Float64` |
| `src/entropywave.jl`, `src/sod.jl`, `src/sedov.jl`, `src/kelvinhelmholtz.jl` | the four cases: initial data, parameters, references, per-case diagnostics |
| `src/benchmark.jl` | `benchmark_phases` (per-phase timings of a step, after TreeWave's) and `benchmark_driver` (a whole tracked blast) |
| `test/` | one `*_tests.jl` per case holding its unit, structural and physics claims together, plus `reset_tests.jl` for the atmosphere reset (which belongs to no case: its claims are about the floors, the integrator's hooks and the accounting), `stepping_tests.jl` for the integrator, `threading_tests.jl`, `device_tests.jl` and the standalone `thread_workload.jl`; `type_tests.jl` for the precision table; `checkpoint_tests.jl` and the standalone `restart_workload.jl` for checkpoint and restart; `helpers/common.jl`, `test_groups.jl` and `runtests.jl` for the suite's layout; `reflecting_tests.jl` for the parity tables, the Kelvin–Helmholtz half box against the full box, and the unified state; `mpi_tests.jl`, the standalone `mpi_workload.jl` it runs under `mpiexec -n 3` and its launcher `mpi_jobs.jl`, for rank-count independence |
| `.github/workflows/CI.yml` | the one workflow: the quick tier on pull requests and `main` in two Linux jobs; on a schedule, the gate tier on Linux at one thread and at four, macOS and coverage, and `viewer`, which instantiates `bin/` and renders every figure |
| `jobs/gate.toml`, `jobs/gate-gpu.toml`, `ci/gate.sh` | the gate: the gate tier on a cluster's CPU node (bounds-checked, threaded, the site's MPI) and the device tests on its GPU, submitted and posted as a commit status by TreeAMR's script |
| `bin/visualize1d.jl` | the shock tube against the exact solution, per block, coloured by level, with `τ` and the conserved totals against time |
| `bin/visualize2d.jl` | the Kelvin–Helmholtz filmstrip and diagnostics; the Sedov filmstrip and radial scatter (`--case=`); either as a movie (`--movie`) |
| `bin/backend.jl`, `bin/Project.toml` | as in TreeWave |
| `bin/benchmark.jl` | as in TreeWave: the phase table per thread count or device, one tab-separated row per phase, and `--scan=N:roots,…` for a block-size scan in one process; runs against the package environment |
| `bin/symmetry_cpu.sh`, `bin/symmetry_gpu.sh` | the Symmetry jobs: the block-size and thread scans on one 64-core AMD node, and the scan and the device tests on one H200 |
| `showcase/` | the Kelvin–Helmholtz zoom movie: an environment of its own, `simulate.jl` (the zoom-window loop, writing one frame file per movie frame), `render.jl` (the movie from the frames), `kh_zoom.jl` (the schedule, the camera, the folding, the window), the configurations and the Symmetry job; see [The zoom showcase](#the-zoom-showcase) |

File by file, with the names to grep for:

- `src/TreeHydro.jl`, the module shell and its exports.
- `src/precision.jl` (`wrap`, `ceilint`, `floorint`, `roundint`,
  `tofloat64`) and `src/device.jl` (`to_backend`, `hostcopy`, `hostcopy!`),
  both ported from TreeWave.
- `src/distributed.jl`: `rank_reduce` (a per-rank
  partial folded over the ranks in rank order, TreeAMR's `combine_blocks`
  rule), `rank_sum!` (an array summed over the ranks), `agree_any`,
  `agree_refusal` and `isroot`, over TreeAMR's unexported `commrank`,
  `commsize`, `allgather` and `allgatherv` reached through `forest.comm`.
  Every one returns its argument untouched at one rank.
- `src/floors.jl`: `Floors`, `apply_floors`, `in_atmosphere`,
  `atmosphere_state`, and the reset — `ResetAccounting`,
  `reset_atmosphere!(u, integrator, p, t)` (the step limiter, and the call
  after every regrid) and `reset_stage!` (the stage limiter), a
  `map_blocks!` launch over the owned cells of `statearray(u, U)` writing
  back *only* where a floor fired.
- `src/eos.jl`: `EquationOfState`, `IdealGas`, `pressure`,
  `internal_energy`, `soundspeed`, the state accessors `statedims`,
  `density`, `velocity`, `momentum`, `pressure_of`, `energy`, and
  `prim2con` / `con2prim`.
- `src/reconstruction.jl` (`slope` for `:none`, `:minmod` and `:mc`, and
  `face_states`) and `src/riemann.jl` (`physical_flux`, `signal_speed`, and
  `riemann_flux` for `:llf`, `:hlle` and `:hllc`) — all `isbits`,
  pointwise, kernel-callable, non-allocating and inferred.
- `src/evolution.jl`: `HydroProblem`, the three kernels
  `con2prim_kernel!`, `flux_kernel!` and `divergence_kernel!` (the three
  that carry `@inbounds`), `hydro_rhs!`, `update_primitives!`,
  `max_signal_speed`, `floor_hits` (both `mesh_mapreduce`),
  `local_floor_hits` (the reset's per-rank count),
  `ghost_floor_hits` (the package's one
  launch of its own, through `TreeAMR.launch_by_owner!`, then
  `rank_reduce`), `hydro_dt`,
  `conserved_totals` (field-set and state-vector forms),
  `conserved_scales`, `check_reset`, `forest_levels`,
  `convergence_rate`, and the parity tables `reflects`, `state_parity` and
  `flux_parity` that every field set over a reflecting
  forest is built with.
- `src/stepping.jl`: `state_partition`, `hydro_integrator` (IMEXRungeKutta's
  `SSPRK33`, stage arithmetic by block owner, the reset in both hooks) and
  `hydro_solve!`.
- `src/refinement.jl`: `lohner`, `cell_tau`, `indicator_scales`,
  `hydro_flags` and `refinement_buffer`; `hydro_flags` and
  `max_signal_speed` each have a `FieldSet` core and a `HydroProblem`
  forwarder.
- `src/driver.jl`: `HydroCase`, `evolve!` — the one loop, with `reset`
  (default `:stage`), `accounting`, the post-regrid reset, the
  `observer` hook and the checkpoint keywords (`checkpoint_path_prefix`,
  `checkpoint_every_chunks`, `checkpoint_interval_seconds`,
  `max_walltime_seconds`, `num_checkpoints_keep`,
  `checkpoint_hdf5_filters`, `checkpoint_sync_to_disk`, `checkpoint_io`,
  `restart_file`; and `comm`;
  it returns `finished`, `t`, `chunk`, `checkpoints_written`,
  `restart_file` and `criterion_changed` beside the rest), `regrid_chunk!`
  (the end-of-chunk regrid, which the loop and a restart both call) —
  `uniform_run`, `check_cfl`,
  `chunk_count`, `tracked_share`, `reduce_to_grid` and `l1_difference`.
- `src/checkpoint.jl`: `CHECKPOINT_APPLICATION` and
  `CHECKPOINT_VERSION`, `checkpointing_available`, `checkpoint_filename`,
  `checkpoint_files`, `latest_checkpoint` (the one export),
  `rotate_checkpoints!`, `plain_reals` / `from_plain_reals` (reals as
  limbs where they are not native), `run_recipe` / `check_recipe`,
  `run_criterion` / `check_criterion` and `plain_differences`,
  `run_state`, `save_run` / `load_run`, and
  `check_checkpoint_keywords`.
  Included *after* `driver.jl`, because `run_recipe`'s signature names a
  `HydroCase`; `evolve!` reaches it only at run time.
- `src/entropywave.jl` (`EntropyWave`, `hydro_forest`,
  `fill_entropywave_averages!`, `entropywave_reference`,
  `entropywave_errors`, `entropywave_primitive`, `HydroCase(::EntropyWave)`).
- `src/exact_riemann.jl` (`ExactRiemann`, `exact_riemann`, `sample`,
  `max_signal_speed(::ExactRiemann)` — host `Float64`, Toro ch. 4, a
  *reference* and not a flux) and `src/sod.jl` (`SodTube`, `sod_state`,
  `sod_initial`, `sod_conserved`, `sod_boundary`, `sod_forest` with
  `refined = :middle | :left`, `sod_reference`, `assert_no_arrival`,
  `sod_errors`, `HydroCase(::SodTube)`).
- `src/sedov_reference.jl` (`SedovSimilarity`, `sedov_alpha`,
  `sedov_exponent`, `sedov_radius`, `sedov_profile`, `exponent_fit` and an
  `adaptive_simpson` of its own — host `Float64`, the similarity law
  *derived* from the similarity equations rather than transcribed, a
  *reference* and not a method) and `src/sedov.jl` (`SedovBlast`,
  `sedov_state`, `ambient_state`, `sedov_initial`, `sedov_conserved`,
  `sedov_boundary`, `HydroCase(::SedovBlast)`, `sedov_forest` with
  `refined = :center | :corner | :edge`, `sedov_similarity`, `measured_E₀`,
  `shock_radius`, `peak_compression`, `assert_no_arrival(::SedovBlast, …)`
  and `sedov_static`).
- `src/kelvinhelmholtz.jl` (`KelvinHelmholtz` — `D = 2` only, and it
  refuses any other — `kh_state`, `kh_initial`, `kh_conserved`,
  `HydroCase(::KelvinHelmholtz)`, `mode_amplitude` and
  `max_y_kinetic_energy` (McNally's two diagnostics, host loops in block
  order read once per chunk through the observer), `growth_rate`, and the
  two measurement drivers `kh_run` and `kh_uniform`, which install that
  observer and are the only place either diagnostic can be taken; `kh_run`
  passes an `observer` of the caller's through after its own), with
  `seed = :mcnally | :mirrored` and `HydroCase(w; half = true)`, the
  reflecting half box, which refuses McNally's seed.
- `src/benchmark.jl` (`benchmark_phases`, `benchmark_driver`).
- Tests, in tiers ([Testing](#testing)): `test/runtests.jl` runs the
  files of the run's tier in processes laid out by TreeAMR's shared test
  code, or the files it is given in one process; `test/test_groups.jl`
  lists every file with its weight, its tier and whether it spawns;
  `test/helpers/common.jl`, which every process includes first, holds the
  packages every file uses and what more than one file builds on
  (`evolution_ops`, `reset_ops`, `reset_floors`, `vacuum_setup`). Every
  file runs on its own after it. The files, in the order a single process
  runs them: `precision_tests.jl`, `prerequisite_tests.jl`,
  `eos_tests.jl`, `riemann_tests.jl`, `evolution_tests.jl`,
  `reset_tests.jl`, `stepping_tests.jl`, `entropywave_tests.jl`,
  `exact_riemann_tests.jl`, `sod_tests.jl`, `interface_tests.jl`,
  `refinement_tests.jl`, `driver_tests.jl`, `sedov_tests.jl`,
  `kelvinhelmholtz_tests.jl`, `reflecting_tests.jl` (the parity tables,
  the half box against the full box — to roundoff, not bit for bit,
  and why — and the state unified at every chunk), `type_tests.jl` (every case at `Float64`,
  `Float32` and `Float32x2`), `device_tests.jl` (every driver against the
  host; the CPU stands in unless `TREEHYDRO_TEST_BACKEND` names a device,
  and `TREEHYDRO_TEST_T` picks one type), `checkpoint_tests.jl` (restart
  chains against the uninterrupted run, a restart with a changed
  criterion, a finished run continued, the rotation, the refusals), and
  the two that spawn: `threading_tests.jl`, which reruns the standalone
  `test/thread_workload.jl` in a subprocess at another thread count, and
  restarts the standalone `test/restart_workload.jl` there from this
  process's checkpoint, and `mpi_tests.jl`, which runs the standalone
  `test/mpi_workload.jl` under `mpiexec -n 3` through `test/mpi_jobs.jl`.
  Before any of them, the suite refuses a test file `test_groups.jl` does
  not list, and two files defining the same top-level `const` (see
  [Testing](#testing)).
- `bin/`: `Project.toml` (CairoMakie, SixelTerm and KernelAbstractions in
  an environment of their own, with a `[sources]` entry for TreeHydro),
  `backend.jl` (`resolvebackend`, `withbackend`, `checkprecision`, after
  TreeWave's; also included by the benchmark), `visualize1d.jl` (the
  tracked tube against the exact solution, per block coloured by level,
  with `τ` and the conserved totals against time), `visualize2d.jl`
  (`--case=kh|sedov|both`: the filmstrip with block outlines, and per case
  the two McNally diagnostics against the uniform fine run or the radial
  scatter against the similarity profile; `--movie`; `--cap=` and
  `--chunk=`), `benchmark.jl`, and the two Symmetry jobs
  `symmetry_cpu.sh` and `symmetry_gpu.sh`.
- `showcase/`: the Kelvin–Helmholtz zoom movie, in an
  environment of its own like `bin/`'s (`Project.toml` with CairoMakie and
  HDF5 for the frame files, TreeIOHDF5 for the checkpoints, and
  a `[sources]` entry for TreeHydro). `kh_zoom.jl` (the
  configuration, `Geometry`, `Schedule`, `camera_centre`, `fold`, the
  interval folds and `block_cap` — pure, shared by both scripts),
  `simulate.jl` (the zoom-window loop, `evolve!`'s order from TreeHydro's
  pieces, one HDF5 frame file per movie frame, a checkpoint per new level),
  `render.jl` (the movie from the frame files, CairoMakie, no mesh),
  `configs/` (`smoke`, `pilot`, `production`), `symmetry_showcase.sh` and
  `README.md`. `showcase/output/` is gitignored.
- One workflow with two jobs, `CI.yml`'s `test` and `viewer`, and a
  `README.md`.

`floors.jl` is included *before* `eos.jl`: `con2prim` takes a `Floors` and
says so in its signature, and a signature is evaluated where the method is
defined.

`bin/backend.jl` is `include`d by both viewers and by `bin/benchmark.jl`,
which runs against the *package* environment. So it may use only what both
environments have, which today is `KernelAbstractions` — which is why that
is a dependency of `bin/Project.toml` at all, and why a scratch environment
that runs the benchmark must add it by name.

`Project.toml` depends on `TreeAMR`, `KernelAbstractions`,
`IMEXRungeKutta` and `TreeIOHDF5`: `TreeAMR = "0.4"` — here, in `test/`,
`bin/` and `showcase/` — the release on KernelAbstractions 0.10, whose CPU
compiles every callback as device code (see [Running on a
device](#running-on-a-device)); `KernelAbstractions = "0.10"` with it;
`IMEXRungeKutta = "1.3"` — the first release that runs `Float32x2`, see
[Step 12](#step-12--precision) — and `TreeIOHDF5 = "0.2"`, TreeAMR's
checkpoint functions, also from the General registry (a release that
accepts TreeAMR 0.4, which the resolver finds). **(open)** Until TreeAMR
0.4.0 and that TreeIOHDF5 are registered, `Project.toml`,
`test/Project.toml`, `bin/` and `showcase/` name their branches in
`[sources]`; the entries go when the releases exist.
IMEXRungeKutta is not registered and is located by a `[sources]` entry
pinning its `main` — the only pin in the package environment — and a
path-tracked dependency's `[sources]` is honoured, so `bin/` and the
scratch environments of the device and Symmetry runs find it through this
package without an entry of their own. `julia = "1.13"` in `Project.toml`,
`bin/` and `showcase/`, the floor of all the Tree* packages (why: [The 1.13
floor](HISTORY.md#the-113-floor-2026-10-16)). **No HDF5 of its own**: the
package names no HDF5 type. `test/Project.toml` adds `MultiFloats`,
`Random`, `TreeIOHDF5` (for the testsets that call `load_checkpoint`
directly) and `MPI = "0.20"`, which
loads TreeAMR's MPI extension — **no MPI in `[deps]`**: the caller loads
it. `bin/` adds `CairoMakie` and `SixelTerm` in its own environment, and
`showcase/` adds TreeIOHDF5 beside the HDF5 its frame files need.
`bin/Project.toml` keeps a `[sources]` entry for *this* package, which is
unregistered, and `bin/` has its own `Manifest.toml` (gitignored, like the
root's), so `Pkg.update("TreeAMR")` at the root does not touch it: the
viewers can resolve a different TreeAMR from the tests — an older one, if
`bin/`'s Manifest is stale — which is what the `viewer` job in CI exists to
catch. The tests see a released TreeAMR, so an **unreleased** change
upstream is invisible here, which is the higher bar and is worth knowing
before planning on an upstream fix.

## Testing

**The suite runs in tiers, each within a budget**, by the rules of
TreeAMR's `TESTING.md`, which hold for every Tree* repository: `quick`
(every claim at its cheapest instance; the default), `gate` (everything a
merge must not break: every claim in every dimension and float type) and
`full`, which here is the gate tier, since nothing in this suite runs long
enough to need a tier of its own. The tier variable is
`TREEHYDRO_TEST_TIER`. The tiers, the core budget (`TREE_TEST_CORES`,
three unless set), the machine-wide test lock and the layout of the files
over processes are TreeAMR's shared test code, `test/shared/TreeTests.jl`,
which `test/runtests.jl` includes from the TreeAMR it tests against
(every TreeAMR from 0.3.4 on ships it). `test/test_groups.jl`
lists every file with its weight and whether it spawns. Every physics
claim in "Measured results" comes from a test that runs in the gate tier,
and every claim has an instance in the quick tier; the exceptions are the
timings, the benchmark and Symmetry tables, and two results recorded but
not run in the suite (the ramp at `h = 1/1024` in step 6 and the `D = 2`
tube at `N = 32` in step 5), each said where it stands. A number recorded
in this file is a number the gate recomputes before every merge, and a
regression shows up as a changed number rather than as a test that merely
still passes.

**Every test file runs on its own after `test/helpers/common.jl`**, which
holds the packages every file uses and what more than one file builds on
(`evolution_ops`, `reset_ops`, `reset_floors`, `vacuum_setup`, and
`gate_run`, below), so that any split of the files over processes is a
correct one. A file states its own `using`s beyond those. The suite fails
on a `*_tests.jl` that `test_groups.jl` does not list, which would run in
no tier.

**The files of one process share its `Main`, so a top-level `const` name
must be unique across files — and Julia will not tell you.** Julia 1.12
and later quietly allow a `const` to be redefined, the second file's value
replacing the first's; name a file's shared runs with their case
(`TRACKED_SEDOV_1D`, `TRACKED_KH`). The check in `runtests.jl` — which
fails on any duplicate across the test and helper files, from the source
text, before any process starts — is the only guard, since which files
share a process depends on the tier and the budget. How a duplicate
reached CI unseen is in [HISTORY.md](HISTORY.md#testing-and-ci).

**What the quick tier keeps, and what it leaves to the gate.** The suite
is bound by compilation: each process pays for the package and the
drivers once, and each further dimension, float type or flux compiles
every driver again, while the runs themselves are small. So the quick
tier keeps every claim and drops instances — `D = 1` (or `D = 2` where
the claim is two-dimensional), `Float64` and `Float32`, the flux each case
defaults to — and the gate tier adds the rest. Where a file's runs are
top-level constants its testsets share, a run that only gate testsets
read is built through `gate_run(f)`, which is `nothing` in the quick tier:
`@tier` leaves a testset out but not the run it would have read. What
moved, each file's quick tier alone on the laptop (2026-12-06, three at a
time, the machine under other load):

| File | Quick, alone | Left to the gate |
|---|---|---|
| `type_tests.jl` | 72 s (128 s full) | `Float32x2`, the second compilation of every driver (four runs) |
| `kelvinhelmholtz_tests.jl` | 55 s (110 s) | the HLLE runs and the flux comparison; the `Float32` run |
| `checkpoint_tests.jl` | 54 s (126 s) | the `Float32x2` and the `D = 2` restarts; the restart at another thread count moved to `threading_tests.jl` |
| `sedov_tests.jl` | 47 s (84 s) | every `D = 3` run: tracked, static, edge and corner |
| `driver_tests.jl` | 42 s (50 s) | the `D = 2` tube and its controls |
| `device_tests.jl` | 31 s (61 s) | three of the four testsets (the CPU stands in: plumbing) |
| `reset_tests.jl` | 24 s (51 s) | every instance but `Float64`, `D = 1` |
| `interface_tests.jl` | 20 s (56 s) | `D = 2, 3` |
| `entropywave_tests.jl` | 15 s (28 s) | `D = 2, 3` |
| `evolution_tests.jl`, `refinement_tests.jl`, `sod_tests.jl` | 17, 22, 21 s | `D = 2, 3` of their dimension loops |
| `threading_tests.jl` | 53 s (55 s) | the restart at another thread count |
| `mpi_tests.jl` | 65 s (82 s) | nothing: the whole workload, three ranks |

and the rest whole (`stepping_tests.jl` 22 s, `reflecting_tests.jl` 18,
`riemann_tests.jl` 10, `eos_tests.jl` and `prerequisite_tests.jl` 6,
`precision_tests.jl` and `exact_riemann_tests.jl` 3). The full tier's
files alone summed to about 1000 s; the quick tier's to about 610.

**The files that spawn.** `threading_tests.jl` runs
`test/thread_workload.jl` in a subprocess at another thread count — up to
four threads if the run is at one, bounded by the core budget and at least
two, and one if the run is at more — and `mpi_tests.jl` runs
`test/mpi_workload.jl` under `mpiexec -n 3` (`test/mpi_jobs.jl`). The
waiting process does not count against the budget, its subprocesses do;
so the two run in a process of their own, after the groups on a budget
below eight cores (`SPAWNING_CORES = 4`) and beside them above it. The
restart at another thread count, which `checkpoint_tests.jl` used to run,
is in `threading_tests.jl` now, so that no other file spawns. `--plain`
and `--subprocesses` run the two halves on their own.

**The runs.** Each is TreeAMR's `TESTING.md`'s, with its budget:

- *Local*, before a pull request: `Pkg.test()`, the quick tier on three
  cores, then `device_tests.jl` on Metal. Measured 2026-12-06, the laptop
  under other load: **213 s** of tests — three groups of 88, 92 and 97 s,
  then the files that spawn, 114 s — and 226 s for `Pkg.test()` whole, then
  **68 s** on Metal: 294 s against five minutes, which leaves little room;
  the next test to grow moves an instance to the gate. The gate tier on
  the same budget took 340 s, and its four device testsets on Metal 140 s.
  In the quick tier 12 106 tests passed, and 60 testsets and instances
  were left out, each a broken test named in the run's list; the gate
  tier passes 12 681. Before the tiers the whole suite took 6 m 10 in one
  process on the same machine.
- *Quick*, on GitHub, every push to a pull request or `main`: the quick
  tier on Linux, bounds checks forced, in two jobs, `--plain` and
  `--subprocesses`, against ten minutes a job. Before the tiers a pull
  request's one-thread cell spent 16 to 18 minutes in tests, its
  four-thread cell 22 to 24.
- *Gate*, on a cluster, on the head commit before a merge:
  `jobs/gate.toml`, one CPU node with three runs side by side (the gate
  tier bounds-checked at one thread on 24 cores, the gate tier on four
  threads on 32, and `mpi_tests.jl` under the site's own MPI), and
  `jobs/gate-gpu.toml`, `device_tests.jl` on one GPU in `Float64` and in
  `Float32` (`TREEHYDRO_TEST_T`), as two processes. `ci/gate.sh` runs
  TreeAMR's script on this repository and posts the commit status `gate`.
- *Scheduled*, on GitHub, daily when `main` changed and every Monday: the
  gate tier on Linux at one thread and at four, bounds-checked, on macOS
  (the arm64 reduction claim below), and with coverage; and the viewers.

**Code coverage runs on one Linux cell of the schedule, at one thread,
without forced bounds checks, and must stay off the threaded one.**
`julia-actions/julia-runtest` turns coverage on by default; what it costs
on a threaded run is a factor of a hundred.

Julia compiles a coverage hit into an atomic read-modify-write on one
global 64-bit counter per source line (`visitLine` in `src/codegen.cpp`
emits an `AtomicRMW` add at monotonic ordering), and `src/coverage.cpp`
packs the counters of 32 neighbouring lines into one 256-byte block. A
KernelAbstractions CPU launch is one task per thread over chunks of the
*same* kernel, so every thread executing a given kernel line does an
atomic add on the same cache line, and the cost scales with the parallel
work in the kernel. That is why it fell on the `D ≥ 2` runs and left the
one-dimensional ones alone.

Measured locally, on twelve cores with no oversubscription, on the
`D = 2` entropy-wave sweep at `N = (8, 16, 32)` with `--check-bounds=yes`:

| | 1 thread | 4 threads |
|---|---|---|
| coverage off | 1.83 s | 0.79 s |
| coverage on | 10.35 s | 79.13 s |

So coverage alone costs **5.7×** at one thread on kernel-heavy code and
**100×** at four, and it inverts the sign of threading: without it four
threads are 2.3× faster than one, with it 7.7× slower. On the whole
suite, at one thread, it cost **4 m 01 against 12 m 38, a factor of
3.14**. Coverage is wanted — there is a badge in `README.md` and a
`CODECOV_TOKEN` in the repository's secrets — so the rule is **once, where
it is read**: one cell, on the schedule, which is what the badge on
`main` reflects. That cell does not force bounds checks, because
`--code-coverage` together with `--check-bounds=yes` miscompiles on
GitHub's AVX-512 runners under Julia 1.13 (TreeGeneralizedHarmonic's
`CI.yml` has the probes); every other cell and the gate check bounds. How
the coverage came to the macOS cell and left it is in
[HISTORY.md](HISTORY.md#testing-and-ci).

GitHub's runners vary by more than most of the effects being measured. The
same instrumented cell, unchanged configuration, came back at **18 m 08**,
**11 m 24** and **19 m 52** on three consecutive runs — a factor of 1.7 end
to end. Orderings far outside that
band are safe; any comparison of two cells within a factor of two is not,
and should be read as the same measurement twice. So treat every CI timing
as ±70%: only orderings wider than that carry a decision, and a claim about
which cell is slowest needs more than one run behind it.

`timeout-minutes` is one and a half times each run's budget, 15 for a
quick job and 90 for a scheduled one (`TESTING.md`, "Budgets"): a job that
needs more is over budget, and is brought back by moving tests to the
gate tier, not by raising the number. Pushes and pull requests whose every
path matches `**.md` or `docs/**` run nothing — a Markdown change cannot
move a measured number. `CI.yml`'s comments state the arrangement, not how
it was arrived at; the history is in
[HISTORY.md](HISTORY.md#testing-and-ci).

**CI builds precompiled code for one fixed CPU per OS**:
`JULIA_CPU_TARGET=x86-64-v3` on Linux (AVX2 and FMA, which every runner
has) and `apple-m1` on macOS (the oldest Apple Silicon). GitHub's
`ubuntu-latest` runners do not all have the same CPU, and code built for
`native` is refused by a runner with a different one, so a cache *hit*
could still mean every package rebuilt — 7 minutes of CairoMakie in the
viewer job. A single target costs no more to build than `native`; the
price is AVX-512 going unused where a runner has it, and, since Base's
`@simd` reductions follow the target the code was compiled for, Linux
totals that may differ by a few ulp from a `native` build — which the
bounds the suite asserts already allow (below). The target is part of the
cache key (`cache-name`): Julia does not refuse a cached file built for a
different target as long as the CPU can run it, so without the key a
change of target would go on restoring the old files. Each job prints its
runner's CPU before the cache step. On Linux the cache now holds across
CPU models; on macOS it has in TreeWave, whose cell has run on both an
M1 and an M2 Pro **(open: here, until it has run twice on `main`)**. The history is in
[HISTORY.md](HISTORY.md#precompiled-code-and-mixed-runners).

**Across machines the numbers are *not* bit-identical**, which is a trap
for any future test that compares against stored numbers. Measured on CI:
on all four runners then in the matrix — macOS arm64 on the same Julia 1.13
as the generating machine included, with the one differing dependency
tested and cleared — the conserved totals of order one came back **1 to 4
ulp** from the numbers this machine produces. The mechanism is Base's `sum`
and `mapreduce`, whose inner loops run under `@simd` and may therefore
reassociate: the arrangement of vectorized partial sums follows the CPU
target the code was compiled for, and TreeAMR's `block_mapreduce` — hence
every conserved total and every volume-weighted norm here — rests on them.
TreeAMR's bit-identity across *thread counts* is untouched by this and is
asserted; it is bit-identity across *microarchitectures* that Base's
reductions never offered. (TreeAMR narrows what it promises across thread
counts for a floating-point sum to roundoff as well, citing this
measurement as the thing SIMD does break; its CPU fold is unchanged, so the
totals here are still exact across thread counts, by implementation rather
than by contract — see [Multi-threading](#multi-threading).) So a claim of
the form "this run produces this number" needs a tolerance of a few
hundred ulp of the quantity's own scale *and* an absolute floor, and a
claim about a *difference* of two order-one totals — every drift in this
package is one — cannot be made relatively at all. The claims in the suite
are made against bounds instead, which is why they survive the move.

## Measured results

This section takes the numbers as the milestones produce them, each beside
the prediction it confirms or corrects. Everything here is `Float64` on the
CPU backend, and every number is identical at one and at four threads,
except where a section says otherwise — the `Float32` rows of steps 8, 10
and 12, the device tables and Symmetry scans of step 14, and the timings,
which are wall clock on the machine named. The "Step N" headings name the
step that took the numbers (the steps are listed in
[HISTORY.md](HISTORY.md#milestones-and-steps)); measurements that later
ones replaced are in [HISTORY.md](HISTORY.md#measured-results-replaced).

### Step 3 — the entropy wave on the uniform mesh

The M3 box with `roots = 4` left unrefined (`roots = 2` in `D = 3`),
`ρ₀ = 1`, `a = 1/5`, `v_d = 1`, `p₀ = 1`, `γ = 7/5`, `L = 1`, HLLE,
`cfl = 2/5`, to `t = 1/4` (`t = 1/8` in `D = 3`). Rates are the
least-squares slope of the volume-weighted error of the whole `D + 2`
component state vector against `h`, over the `N` listed.

| `D` | limiter | `N` | L1 rate | L∞ rate |
|---|---|---|---|---|
| 1 | `:none` | 8, 16, 32, 64 | **2.015** | **2.024** |
| 2 | `:none` | 8, 16, 32 | **2.021** | **2.029** |
| 1 | `:mc` | 8, 16, 32, 64 | **2.006** | **1.354** |
| 2 | `:mc` | 8, 16, 32 | **1.894** | **1.351** |

Second order with `:none` in both norms and both dimensions, as predicted.
With `:mc` the L1 rate survives and **the L∞ rate does not**: 1.35, and
falling as `N` grows (1.49, 1.25, 1.36 between consecutive `D = 1` pairs;
1.55 then 1.15 in `D = 2`). This is the TVD limiter clipping the sine's
two smooth extrema, where it is first order by construction, so L∞ tends
to 1 while the shrinking width of the clipped region leaves L1 at 2. The
step plan predicted "≥ 1.5 with `:mc`"; that
prediction was wrong in L∞ and the
tests assert 1.2, with the measured value recorded here rather than the
threshold moved to meet it. It is also the reason the convergence study is
run with `:none`: under a limiter the study measures the limiter.

**Conservation, all `D + 2` integrals.** Worst over the `D + 2` variables
of `|Σ hᴰ U_v(t_end) − Σ hᴰ U_v(0)|`, in ulp of that variable's own scale
`Σ hᴰ |U_v|`:

| `D` | limiter | steps | drift, ulp of the scale | per step |
|---|---|---|---|---|
| 1 | `:none` | 47 … 372 | 0.67 … 2.0 | ≤ 0.015 |
| 2 | `:none` | 93 … 372 | 1.0 … 17.1 | ≤ 0.047 |
| 1 | `:mc` | 47 … 372 | 0.67 … 1.33 | ≤ 0.015 |
| 2 | `:mc` | 93 … 372 | 1.71 … 4.0 | ≤ 0.019 |
| 3 | `:none` | 18 | 1.5 | 0.084 |

Roundoff, and not growing with the step count — the drift per step *falls*
as `N` rises. **With `fixup = false` every number above is bit-identical**,
which is the uniform control: `unify!` has no coarse-fine
face to act on, so switching it off must change nothing, and the tests
assert the two runs agree bit for bit rather than merely both conserving.
No floor fired anywhere (`floor_hits == 0` in every run), so the
conservation claim here is the plain one and not one net of an injection.

**The semi-discrete residual** — one right-hand-side evaluation on the
exact initial averages against the exact time derivative of those
averages, `D = 1`, `:none`, `N = 8, 16, 32` — converges at **2.033** in
the volume-weighted L∞ norm. It is the sharpest and cheapest statement
that the space discretization is second order, since no time stepping and
no approximate reference enter it.

### Step 4 — Sod on the uniform mesh

Sod's states on `[0, 1]`, `γ = 7/5`, `:minmod`, HLLE, `cfl = 2/5`, to
`t = 1/5`, Dirichlet along the tube and periodic across it, `roots = 4`
along the tube and one across. Errors are the volume-weighted norms of the
whole `D + 2` component state vector against the exact Riemann solution
sampled at cell centers.

**The exact solver against Toro's Table 4.3**, tests 1, 2 and 3, each to
one unit in the last decimal the table prints:

| test | `p★` | `u★` | `ρ★_L` | `ρ★_R` | Newton steps |
|---|---|---|---|---|---|
| 1, Sod | 0.3031301781 | 0.9274526200 | 0.4263194282 | 0.2655737117 | 4 |
| 2, the 123 problem | 0.0018938734 | 0.0 | 0.0218521182 | 0.0218521182 | 1 |
| 3, the left blast | 460.89378749 | 19.597451389 | 0.5750622985 | 5.9992407048 | 4 |

Every entry also agrees to `1e-4` *relative* except test 2's `p★`: the
table prints 0.00189, which is five decimal places but only three
significant digits, and the agreement is 3.9e-6 absolute, 2.0e-3 relative.
That is the table's rounding, recorded rather than absorbed into a looser
tolerance.

**L1 convergence**, `D = 1`:

| `N` | cells | steps | L1 | L∞ |
|---|---|---|---|---|
| 16 | 64 | 71 | 1.668e-2 | 3.344e-1 |
| 32 | 128 | 141 | 8.501e-3 | 1.997e-1 |
| 64 | 256 | 281 | 4.537e-3 | 2.226e-1 |
| 128 | 512 | 562 | 2.553e-3 | 3.398e-1 |

**L1 rate 0.903**, inside the predicted 0.8 to 1, with the errors falling
monotonically. L∞ is recorded and nothing is asserted on it: on a solution
with a shock in it, L∞ is the error in the one cell nearest the
discontinuity and does not even decrease with `h`. Under `:mc` the same
sweep gives 0.945. HLLC was measured on the shear layer and never on Sod,
so this number has nothing beside it; the sweep under HLLC is under
[Possible extensions](#possible-extensions).

**The signal speed, and why the driver needs headroom.**

| | value |
|---|---|
| `λ` from the exact solution, `u★ + c★_R` | **2.191566** |
| `λ` from the initial data, `c_L = sqrt(7/5)` | 1.183216 |
| **ratio** | **1.85221** |
| `u★ + c★_L`, the gas behind the contact | 1.925175 |
| shock speed | 1.752156 |

The fastest signal is in the post-shock gas, which does not exist at
`t = 0`. The *discrete* state overshoots the exact supremum slightly at the
discontinuity — `λ_final/λ` is 1.00491, 1.00175, 1.00035, 1.000056 at
`N = 16 … 128` under `:minmod` and 1.00775 … 1.00439 under `:mc` — because
a reconstruction of a jump produces a face state the exact solution does
not contain. Both numbers are recorded against
[Time integration and the time step](#time-integration-and-the-time-step).

**Direction independence, bit for bit, both halves.** With `N = 16`,
`roots = 4` along the tube and the same 71 steps in every run:

- the `D = 2` tube along `y`, transposed and with its two momentum
  components swapped, equals the tube along `x` in **every entry of the
  whole stored array** — ghosts included, blocks matched by their
  transposed origins, 0 differences out of 25 600 comparisons;
- the `D = 2` planar tube's profile equals the `D = 1` run's in every
  entry, and `S_y` is exactly zero everywhere.

The two `D = 2` runs' `l1` differ in the last ulp, which is the same
numbers summed in a different order; the claim is made on the solution and
not on the norm, and the `D = 1` and `D = 2` `l1` differ by exactly 3/4
because the norm divides by the number of stored entries and there are
four variables rather than three.

**The drift is the boundary flux.** With a physical boundary the domain
integral is not constant, so the entropy wave's claim does not apply. Until
a wave arrives both sides of each boundary face are in that face's own
initial state — at rest — so the only nonzero flux there is the pressure,
in the momentum row. At `N = 16`:

| `D` | momentum drift | `(p_L − p_R)·t_end·A` | mass | energy | `S_y` |
|---|---|---|---|---|---|
| 1 | 0.17999999994 | 0.18 | 2.1e-11 | 4.7e-11 | — |
| 2 | 0.04499999998 | 0.045 | 5.8e-12 | 1.3e-11 | **0** |

Mass and energy would cross exactly nothing; the `1e-11` is the numerical
rarefaction's foot having diffused a little way toward the left boundary by
`t = 1/5`, and it is roundoff from `N = 32` on. The transverse momentum
drifts by *exactly* zero. **No floor fired in any run**, in any dimension,
at any resolution.

### Step 5 — the static two-level mesh

The M3 two-level box for the entropy wave (`roots = 4`, the middle
sub-box refined once, 2:1 balanced, held fixed in physical space) and the
two static two-level tubes for Sod. `Float64`, HLLE, `cfl = 2/5`;
everything below is identical at one and at four threads.

**Conservation, all `D + 2` integrals, and the negative control.** The
entropy wave with `:none` and `p = 3` to `t = 1/4` (`t = 1/8` in `D = 3`).
The two runs differ in the single line `p.fixup && unify!(…)`
and agree on the mesh, the block count and the step count:

| `D` | `N` | blocks | steps | worst drift with the fixup | worst drift without |
|---|---|---|---|---|---|
| 1 | 8 | 6 | 93 | **0.011** ulp of the scale per step | **1.02e-4** of the scale |
| 2 | 8 | 28 | 186 | **0.0031** | **3.21e-5** |
| 3 | 4 | 120 | 70 | **0.0071** | **2.98e-5** |

"Worst" is over the `D + 2` integrals, each against its own scale
`Σ hᴰ |U_v|`. With the fixup every one of them sits at a *hundredth* of
one ulp of its scale per step; without it every one of them leaks by
`1e8` to `1e9` times the `8 eps · scale · nsteps` bound the fixup run
meets, and by `1e-5` to `1e-4` of the scale. No floor fired in any run.
The 3D entry is the one where a coarse-fine face carries four fine faces
and the fixup's tangential average is a 2×2 rather than a single cell.

**The interface-order rule for the system.** The same wave, `:none`, over
`N = 8 … 64` in `D = 1` and `N = 8 … 32` in `D = 2`, conservative
restriction (exact, and therefore never entering), prolongation order
varied:

| prolongation | L∞, `D = 1` | L∞, `D = 2` | L1, `D = 1` | L1, `D = 2` |
|---|---|---|---|---|
| 1 | **0.963** | **0.925** | 1.966 | 1.900 |
| 3 | 2.034 | 2.041 | 1.971 | 2.009 |
| 5 | 2.037 | 2.037 | 1.976 | 2.009 |
| *unrefined control, `p = 3`* | 2.024 | 2.029 | 2.015 | 2.021 |

The prediction — 1, 2, 2 in L∞ and 2, 2, 2 in L1 — holds, in both
dimensions, without amendment. Order 1 costs a full order in L∞; order 3
recovers the scheme's own rate, landing within **0.013** of the unrefined
control in `D = 1` and **0.012** in `D = 2`, which is the sharper statement
that the interface has stopped being what limits it; order 5 buys nothing
further, and in `D = 2` is fractionally *worse* than order 3 in the third
digit. Every L1 rate is the scheme's own, `p = 1` included.

**The negative control on the rate**, which is what pins the locality of
the interface defect on conservation rather than on the flux-divergence
form:

| | L1, `D = 1` | L1, `D = 2` | L∞, `D = 1` | L∞, `D = 2` |
|---|---|---|---|---|
| `p = 1`, fixup | 1.966 | 1.900 | 0.963 | 0.925 |
| `p = 1`, **no fixup** | **1.111** | **1.192** | 1.021 | 1.042 |

TreeAMR measured 1.98 → 1.12 and 1.80 → 1.25 on Burgers; the system
reproduces it. With the fixup the defect is a dipole — the fine cell loses
exactly what the coarse cell gains — and a first-order hyperbolic operator
carries a zero-mean residual nowhere; without it the residual has net mass
`O(h)` per unit time and is transported downstream as an `O(h)` plateau,
which an integral norm does see. L∞ never depended on the fixup at all.

**Sod across a coarse-fine face.** `:minmod`, `p = 3`, `N = 16`,
`roots = 4` along the tube and one across, to `t = 1/5`, with the
Dirichlet boundary in place. The shock leaves the `:middle` box at
`t = 0.14268` and ends at `x = 0.85043`, so it crosses the coarse-fine
face at `x = 3/4` during the run. Drifts, against the closed-form
boundary flux `(p_L − p_R)·t_end·A` for the momentum (0.18 in `D = 1`,
0.045 in `D = 2`, since `Σ hᴰ |S|` is exactly zero at `t = 0`):

| run | blocks | steps | mass | energy | \|ΔS − flux\| |
|---|---|---|---|---|---|
| `D = 1` `:middle` | 6 | 141 | 8.6e-12 | 2.4e-11 | 9.1e-12 |
| `D = 1` `:left` | 6 | 141 | 4.7e-11 | 1.3e-10 | 5.0e-11 |
| `D = 1` uniform, same coarse `h` | 4 | 71 | 2.1e-11 | 4.7e-11 | 6.0e-11 |
| `D = 1` `:middle`, **no fixup** | 6 | 141 | **3.3e-4** | **1.5e-3** | **7.0e-4** |
| `D = 1` `:left`, **no fixup** | 6 | 141 | **2.2e-3** | **5.8e-3** | **3.1e-4** |
| `D = 2` `:middle` | 10 | 281 | 2.2e-12 | 6.1e-12 | 2.3e-12 |
| `D = 2` `:left` | 10 | 281 | 1.2e-11 | 3.3e-11 | 1.3e-11 |
| `D = 2` uniform, same coarse `h` | 4 | 141 | 5.8e-12 | 1.3e-11 | 1.6e-11 |
| `D = 2` `:middle`, **no fixup** | 10 | 281 | **8.3e-5** | **3.8e-4** | **1.8e-4** |
| `D = 2` `:left`, **no fixup** | 10 | 281 | **5.4e-4** | **1.4e-3** | **7.9e-5** |

The refined runs with the fixup drift by **0.15 to 2.8 times** what the
uniform mesh of the same coarse spacing drifts by, so the coarse-fine face
adds nothing to the boundary's own numerical flux; the runs without it
leak by **6.3e3 to 7.7e7 times** more, and miss the momentum's closed form
by `1.7e-3` to `3.9e-3` relative where the runs with it meet it to
`5.2e-11` … `2.8e-10`. No floor fired in any of them, and the transverse
momentum drifts by *exactly* zero in `D = 2` with the fixup and without it.

**And it is roundoff where the boundary's own flux is.** The residual
above is not roundoff: it is the numerical foot of the rarefaction and the
shock reaching the Dirichlet faces, and it falls by four orders of
magnitude per halving of `h` — `2.1e-11`, `1.1e-16`, `0.0` for the mass on
the uniform `D = 1` mesh at `N = 16, 32, 64`. At `N = 32` in `D = 1` the
two-level tube therefore obeys the entropy wave's plain bound on a mesh
with a coarse-fine face in it:

| run | mass | energy | \|ΔS − flux\| |
|---|---|---|---|
| `:middle`, `N = 32`, 281 steps | **0.0** | **2.2e-16** | **2.8e-17** |
| `:left`, `N = 32`, 281 steps | **1.1e-16** | **6.7e-16** | **2.8e-17** |
| `8 eps · scale · nsteps` | 2.8e-13 | 6.9e-13 | 9.0e-14 |
| the same runs **without the fixup** | 1.8e-4 … 1.1e-3 | 8.0e-4 … 2.9e-3 | 1.5e-4 … 3.4e-4 |

`D = 2` reaches the same point at `N = 32` and costs eight times as much
to say it, so it is recorded here rather than run in the suite.

**The boundary hook on a fine block.** With `refined = :left` the low
physical face is covered by level-1 blocks (one in `D = 1`, two in
`D = 2`), and after the run **every** stored entry of the outward-facing
ghost regions along the tube holds the conserved left or right state
exactly — the rows across the tube included — with zero mismatches out of
the whole slab.

**The error the refinement buys.** The two-level `:middle` tube against the
exact Riemann solution, in the volume-weighted L1 norm, beside the two
uniform runs that bracket it:

| `D` | two-level `:middle` | uniform, same coarse `h` | uniform, same finest `h` | ratio to the fine one |
|---|---|---|---|---|
| 1 | 1.1372e-2 | 1.6678e-2 | 8.5013e-3 | **1.338** |
| 2 | 8.5295e-3 | 1.2517e-2 | 6.3769e-3 | **1.338** |

The same ratio in both dimensions, to four digits. It is a sanity bound and
not a tracking claim: the refined region here is static and half the tube,
so the shock spends most of the run outside it. The claim that refinement
following the shock matches the uniformly fine run at fewer cells is step
7's.

### Step 6 — the refinement criterion

`ε = 1/100`, `ε_g = 1/1000`, `Float64`, `D = 1` unless said otherwise, and
every number identical at one and at four threads. Nothing here is
regridded: these are statements about the indicator on a given mesh.

**What a discontinuity scores, and what the atmosphere scores.** Sod's
initial data on a uniform mesh, `roots = 4`, `N = 8`: exactly the two
cells straddling the diaphragm fire, at **`τ = 0.9657`** and **`0.9847`**,
and every other cell scores **exactly zero**. The two blocks that meet at
`x₀` report exactly those cells as their boxes (`N:N` and `1:1`) and every
other block is a bare `Keep`. In `D = 2` the same holds with a whole
column of cells firing in each. A top-hat pressure in a uniform density fires
on `p` with the density's indicator exactly zero, which is Sedov's initial
data and the case a criterion on `ρ` alone would miss entirely; a pure
contact fires with the pressure's indicator exactly zero. Against that, a synthetic atmosphere six
orders below the data, alternating cell by cell between `ρ_atm` and
`2ρ_atm` and likewise in `p`:

| | max τ in the noisy region |
|---|---|
| `ε_g = 1/1000` | **0.0020** |
| `ε_g = 0` (the negative control) | **0.971** |

Every cell of the noisy region fires with `ε_g = 0`; none of them reaches
even `coarsen_tol` with it. This is the whole justification of the global
term, and the two rows are one test.

**Sod after a short evolution.** `t = 0.1`, `:minmod`, HLLE, `D = 1`,
`roots = 4`, uniform, `cfl = 2/5`. Max `τ` in a ±0.03 window around each
feature, located from the exact solution (`head` at `x = 0.38168`, `tail`
at `0.49297`, contact at `0.59275`, shock at `0.67522`); "inside the fan"
is the middle 40% of the interval between head and tail.

| `h` | shock | contact | fan head | fan tail | inside the fan |
|---|---|---|---|---|---|
| 1/64  | 0.5413 | 0.1871 | 0.1736 | 0.3301 | 0.09010 |
| 1/128 | 0.5975 | 0.2233 | 0.1050 | 0.3713 | 0.03999 |
| 1/256 | 0.5722 | 0.1806 | 0.0569 | 0.1750 | 0.01442 |
| 1/512 | 0.5858 | 0.1279 | 0.0286 | 0.0786 | 0.00476 |

Three of the four expectations held and one did not; the amendments are
recorded under [The refinement
criterion](#the-refinement-criterion). **The shock does not resolve** —
flat to within 10% over a factor of eight in `h` — which is what makes
`maxlevel_cap` load-bearing rather than a safety net, but it scores 0.57
and not the ≈ 1 of a sharp jump, because capture spreads it over three or
four cells. **The fan's interior falls faster than first order and
approaches second** (ratios 2.25, 2.77, 3.03), as the local `ε` term takes
over the denominator. **The fan's kinks fall too**, the head at almost
exactly first order — the prediction that a kink fires forever is wrong
for a numerically computed rarefaction. **The contact** stays above
`refine_tol` throughout and falls slowly.

**The McNally density ramp.** `ρ` from 1 to 2 over an exponential ramp of
width `L = 1/40` at uniform `p = 5/2`, one dimension, no evolution — the
shape of the Kelvin–Helmholtz shear layer, which is the feature the
criterion exists to resolve *and stop*:

| `h` | max τ | ratio |
|---|---|---|
| 1/64  | 0.25354 | |
| 1/128 | 0.12148 | 2.09 |
| 1/256 | 0.05316 | 2.29 |
| 1/512 | 0.02099 | 2.53 |
| 1/1024 | 0.00736 | 2.85 |

(The last row is measured but not asserted in the suite.) The depth this
reaches from a `1/64` base, which is the table the thresholds are read
off, in TreeWave's manner:

| `refine_tol` | depth reached | finest `h` |
|---|---|---|
| 0.03, 0.05 | 3 | 1/512 |
| 0.075, 0.08, 0.10, 0.12 | **2** | 1/256 |
| 0.15, 0.20 | 1 | 1/128 |
| 0.30 | 0 | 1/64 |

Any `refine_tol` in `(0.053, 0.121)` terminates at two levels, so the
defaults for the cases are **`refine_tol = 0.08`** — the geometric middle
of that plateau — and **`coarsen_tol = 0.02`**, a quarter of it as
TreeWave's is a quarter of its own, and ten times the atmosphere's score.
Note what the plateau is *not* about: on Sod the shock and the contact
exceed 0.08 at every resolution and refine to the cap, which is intended.
The plateau is about the smooth feature, because that is the only one
whose refinement the indicator can terminate.

### Step 7 — the driver and the tracked shock tube

`Float64`, the CPU backend, `:minmod`, HLLE, `cfl = 2/5`, the conservative
family at `p = 3` unless said otherwise, `refine_tol = 0.08`,
`coarsen_tol = 0.02`, `ε = 1/100`, `ε_g = 1/1000`, and every number
identical at one and at four threads. Two configurations:

| | `roots` | `N` | cap | `chunk` | `t_end` | headroom |
|---|---|---|---|---|---|---|
| `D = 1` | `(8,)` | 8 | 2 | 1/200 | 1/5 | 2 |
| `D = 2` | `(8, 1)` | 8 | 1 | 1/200 | 3/20 | 2 |

The cadence is not free: the derived margin covers
`speed_headroom · λ · chunk` at the cap's spacing, and TreeAMR's
recruitment reaches one ring of neighbours, so the travel must stay under
one finest-level block width — 1/32 in `D = 1` and 1/16 in `D = 2`. With
`λ = 2.20` and a headroom of 2 that means `chunk < 0.0071` and
`chunk < 0.014`; `chunk = 1/50` is **refused** by `refinement_buffer`,
naming the constraint. The derived width comes out **6** cells on the first
regrid and **7** on every later one in `D = 1`, and **4** throughout in
`D = 2`.

**The tracked tube against its two uniform references.** L1 of the whole
`D + 2`-component state against the exact Riemann solution, volume
weighted; "fine" is the uniform mesh at the tracked run's *finest* spacing
and "coarse" the uniform mesh at its *coarsest*, both through the same
loop with the cap at zero and the same chunk.

| | L1 | ratio to fine | cells | blocks | steps |
|---|---|---|---|---|---|
| `D = 1` tracked | **4.540016e-3** | **1.0004** | 200 | 25 | 588 |
| `D = 1` fine | 4.538238e-3 | 1 | 256 | 32 | 588 |
| `D = 1` coarse | 1.669060e-2 | **3.6778** | 64 | 8 | 156 |
| `D = 2` tracked | **6.215185e-3** | **1.0000** | 1472 | 23 | 431 |
| `D = 2` fine | 6.215186e-3 | 1 | 2048 | 32 | 431 |
| `D = 2` coarse | 1.149851e-2 | **1.8501** | 512 | 8 | 216 |

The same claim without the exact solution in it, through
`reduce_to_grid` onto the grid the meshes have in common (`64` cells in
`D = 1`, `64 × 8` in `D = 2`) and `l1_difference`:

| | tracked − fine | coarse − fine |
|---|---|---|
| `D = 1` | **1.745e-5** | 1.073e-2 |
| `D = 2` | **2.219e-7** | 5.292e-3 |

`tracking == 1.0` in both dimensions: at every one of the 40 chunks in
`D = 1` and 30 in `D = 2`, every cell whose indicator exceeded
`refine_tol` sat on a block already at the cap. The initial-data cycle
converged in **3** passes in `D = 1` and **2** in `D = 2`; the mesh grew
from 12 to 25 blocks in `D = 1` and 14 to 23 in `D = 2`, changing 9 and 3
times; no floor fired in any run.

**Conservation through the regrids, and the negative control.** The bound
on mass and energy is step 5's — the larger of `8 eps · scale · nsteps` and
ten times the uniform mesh's drift at the same coarse spacing, since a
physical boundary's own numerical flux is what remains there — and the
momentum's yardstick is the closed form `(p_L − p_R)·t_end·A` it must
equal (0.18 in `D = 1`, 0.016875 in `D = 2`), because Sod starts at rest
and `Σ hᴰ |S|` gives the momentum no scale at all.

| | mass | energy | \|Δmomentum − flux\| |
|---|---|---|---|
| `D = 1` tracked | 3.331e-16 | 1.554e-15 | 8.604e-16 |
| `D = 1` `fixup = false` | 1.385e-6 | 1.793e-6 | 6.350e-6 |
| ratio | **4.2e9** | **1.2e9** | **7.4e9** |
| `D = 2` tracked | 4.163e-17 | 1.943e-16 | 1.041e-16 |
| `D = 2` `fixup = false` | 4.309e-8 | 1.508e-7 | 5.116e-8 |
| ratio | **1.0e9** | **7.8e8** | **4.9e8** |

The two runs of each pair take the **same number of steps and regrid at
the same chunks with the same block counts**, so they differ in one line
and nothing else — the leak does not move the criterion. The transverse
momentum in `D = 2` is *exactly* zero either way. And the uniform control
is bit-identical with the fixup and without it, which is what says the
leak belongs to the coarse-fine face and not to the driver.

**The buffer-width table** (`D = 1`, everything else as above):

| buffer | L1 | tracking | cells | mesh changes |
|---|---|---|---|---|
| derived, 6–7 | **4.540016e-3** | **1.0000** | 200 | 9 |
| 2 | 4.540964e-3 | 1.0000 | 176 | 14 |
| 1 | 4.546217e-3 | 0.9444 | 168 | 13 |
| 0 | 4.552096e-3 | 0.9048 | 168 | 12 |

Strictly ordered in both columns, which is **neither** upstream finding:
TreeAMR measured a margin narrower than the motion coming out slightly
*worse* than no margin, TreeWave measured it coming out no worse, and here
every cell of margin buys something. See [The refinement
criterion](#the-refinement-criterion) for why. Note also what a narrow
margin costs in the other currency: the mesh changes 14 times instead of 9,
because the refined region has to be rebuilt as the feature walks out of
it.

**`p = 1` against `p = 3` and `p = 5`** (`D = 1`, tracked): the table is
under [Operator order](#operator-order), where it is the first
*discontinuous* row of the question — 4.701364e-3 at tracking 0.9091
and 216 cells for `p = 1`, against 4.540016e-3 at 1.0000 and 200 cells for
`p = 3`, with `p = 5` indistinguishable from `p = 3`, and zero floor hits
throughout.

**The CFL recheck.** `speed_headroom = 1` on Sod throws in the **first**
chunk: `λ_end = 1.9486` against a step sized for `1.25`, a CFL number of
**0.6236** against the requested 0.4. At the case's own headroom of 2 the
run completes, `λ` rises from **1.183216** at `t = 0` to **2.204737**, and
`λ_end ≤ 2λ` at every chunk.

**The entropy wave through the driver**, on the periodic, hook-free path
with the cap at zero, against `entropywave_errors` at the same `N`:

| | driver L1 | study L1 | ratio | steps |
|---|---|---|---|---|
| `D = 1`, `N = 8` | 5.219843e-4 | 5.538618e-4 | 0.9424 | 50 / 47 |
| `D = 1`, `N = 16` | 1.343281e-4 | 1.350740e-4 | **0.9945** | 95 / 93 |
| `D = 2`, `N = 8` | 1.249213e-3 | 1.325157e-3 | 0.9427 | 95 / 93 |

Not bit for bit, and for two reasons that both close like `h²`: the driver
chunks its steps, so it takes a slightly different number of them; and a
case states its initial data as a pure `x -> P`, which is a **point
sample**, where the convergence study fills the exact cell average — a
relative difference of `(kh)²/24` in the amplitude. All `D + 2` integrals
hold to roundoff, which here is the plain claim, the box being periodic.

### Step 8 — the atmosphere reset

`reset_atmosphere!` in the integrator's limiter hook and after every
regrid, its injection accounting, and the ghost population of the floor
count. The design is in [Floors and the
atmosphere](#floors-and-the-atmosphere); these are the numbers, from
`test/reset_tests.jl`. The synthetic state the first four claims are made
on is a uniform periodic mesh whose owned cells cycle through six
populations — healthy gas, `0 < ρ < ρ_atm`, `ρ = 0`, `ρ < 0`, `ρ = NaN`,
and a healthy density with `E < ½S²/ρ` — so that each of the two rules is
reached by every route it has.

**Idempotence is bit for bit, and the flag is not.** Applying the reset
twice gives a state identical to applying it once, `|twice − once|∞ = 0`
exactly, at `Float64` and at `Float32` in `D = 1, 2, 3`. The prediction
said "to roundoff, bit-for-bit not claimed", and the round trip it was
worried about is real — it just does not move the state:

| | cells | floored | second pass reports |
|---|---|---|---|
| `Float64`, `D = 1` | 16 | 13 | **2** |
| `Float64`, `D = 2` | 256 | 213 | 0 |
| `Float64`, `D = 3` | 512 | 426 | **85** |
| `Float32`, `D = 1, 2, 3` | 16 / 256 / 512 | 13 / 213 / 426 | 0 |

A pressure-floored cell recovers its internal energy through the
cancellation `E − ½S²/ρ`; where the kinetic energy dominates, the
recovered pressure lands a fraction of an ulp below `p_floor` and the rule
fires again — and writes `prim2con(eos, (ρ, v, p_floor))` from the same
`ρ` and `v`, which is the same arithmetic on the same numbers. So the
reset is a fixed point of the state and not of its own report.

**`U` and `P` agree, and healthy cells do not move.** `con2prim` of the
reset `U` reproduces the floored `P` to roundoff of the data's own scale
(not of `p_floor`, for the same cancellation reason), and every cell in
which no floor fired is **bit-identical** to what it was — which is the
property the next claim rests on.

**The injection is the state's own change.** On the synthetic state the
accumulated `injection` equals the hand-computed `Σ hᴰ (U_after −
U_before)` to roundoff of `Σ hᴰ (|U_after| + |U_before|)`, per variable,
and `reset_hits` equals the number of floored cells exactly. The momentum
entries are nonzero only because one population keeps its momentum: the
atmosphere rule discards it, the pressure floor does not. A state carrying
a `NaN` has no total, so its injection comes back `NaN` in that variable
and finite in the others — reported rather than hidden, and the state is
repaired all the same.

**Where nothing fires the reset costs exactly nothing.** On the tracked
shock tube (`D = 1`, `t_end = 1/50`, 49 steps, 1 mesh change) and on the
entropy wave through the driver (`D = 1`, `N = 8`, 50 steps):

| | injection | reset hits | ghost hits | owned floor hits |
|---|---|---|---|---|
| Sod, `reset = :stage` | **(0.0, 0.0, 0.0)** | 0 | 0 | 0 |
| Sod, `reset = :step` | **(0.0, 0.0, 0.0)** | 0 | 0 | 0 |
| entropy wave, `:stage` | **(0.0, 0.0, 0.0)** | 0 | 0 | 0 |

and the final state, the drift, the step count, the error and the mesh
history of both hooks are **bit-identical** to the `reset = :none` run's.
That is what makes every roundoff drift bound recorded above still the
same number now that `:stage` is the default and every run in the suite
calls the reset three times per step.

**The hooks are wired, and that is asserted rather than read.** One
`SSPRK33` step on a box half filled with gas and half with a vacuum a
hundred times below `ρ_atm = 1e-4`, at both types in `D = 1, 2`: the
minimum owned density comes out **1e-4** — the atmosphere exactly — under
`:stage` and under `:step`, and **1e-6** under `:none`, with the raw
recovered pressure `1.0e-5` against `-1.0`. The control matters because
the right-hand side floors `P` internally, so a `:none` run completes and
looks healthy from the outside while its *state* is untouched.

The one-step vacuum test asserts the hit counts as well as the flooring:
`:stage` resets 12 owned cells in `D = 1` and 192 in `D = 2` on a step
where `:step` resets 2 and 32, and `:none` resets none — which is what
says the stage hook is installed, since the step's result is floored by
either. And `test/sedov_tests.jl` asserts drift = injection to roundoff
under *both* cadences.

**The ghost population is counted over the stored extent.**
`ghost_floor_hits` equals the hand count of ghost *entries* whose
`con2prim` fired, at both types in `D = 1, 2`, with `floor_hits` equal to
the owned count from the same sweep — the split the Sedov milestone
reports against the ghost-exchange decision.

**What the default reset costs**, read off a controlled comparison: the
tracked tube of `driver_tests.jl` (`D = 1`, `t_end = 1/5`, 588 steps,
9 mesh changes), best of three:

| | 1 thread | 4 threads |
|---|---|---|
| `reset = :none` | 0.020 s | 0.150 s |
| `reset = :step` | 0.020 s | 0.169 s |
| `reset = :stage` | 0.022 s | 0.178 s |
| `:stage` with `accounting = true` | 0.027 s | 0.381 s |

So the per-stage reset costs **10% at one thread and 19% at four** of a
run that is nothing but driver, and `:step` costs a third of that — the
comparison Sedov makes on accuracy is cheap in either direction. The
injection accounting costs **2.5× at four threads**, which is what six
extra whole-state reductions per step buy and exactly why it is a keyword
the tests turn on and the demos do not. (The four-thread column being
slower than the one-thread column is this mesh being tiny — 25 blocks of
8 cells — and is the launch overhead the benchmark of step 14 is for, not
anything the reset introduced.)

### Step 9 — the Sedov blast

`test/sedov_tests.jl`, 225 tests, `Float64`, `:minmod`, HLLE, the
conservative family at `p = 3` and the thresholds step 6 calibrated. The
tracked configurations are `roots = 4`, `N = 8`, `cap = 2` in `D = 1, 2`
and `roots = 4`, `N = 4`, `cap = 1` in `D = 3`, on `[−1/2, 1/2]^D` with
`γ = 7/5`, `ρ₀ = 1`, `p_amb = 10⁻⁵` and `E₀ = 1`.

**The similarity law.** Computed from the parametrization derived in
`src/sedov_reference.jl` rather than transcribed:

| `D` | `α` | `ξ₀ = α^{-1/(D+2)}` | recalled Kamm–Timmes `α` |
|---|---|---|---|
| 1 | 1.0774855847350489 | 0.9754301541925205 | 0.5386 — *half*, see below |
| 2 | 0.9840740168800447 | 1.0040216061302776 | 0.9840 |
| 3 | 0.8510718547582286 | **1.0327774677614250** | 0.8511 |

`ξ₀(7/5, 3) = 1.0328` is Taylor's classical 1.033, which is the check this
file named in advance; `ξ₀(5/3, 3) = 1.1516664179314904` is the other
widely quoted value. The planar `α` is **exactly twice** the recalled one,
which identifies the convention rather than an error: `σ_1 = 2` counts both
sides of `|x| < r`, matching this package's deposition volume `V_1 = 2r₀`,
and Kamm & Timmes count one. The literature values are **as recalled and
unverified against the report** — the public mirrors of its code are gone —
but the agreement in every recalled digit for `D = 2, 3` and to an exact
factor of two for `D = 1` is what the recall is worth. The derivation's own
check is the **momentum equation**, which is the one of the three the
closed form was *not* built from: worst residual `3.62e-14` over the whole
profile in all three geometries at `γ = 7/5` and `5/3`.

**The blast, tracked.** The exponent is fitted over the chunks with
`r_s ≥ 3r₀` (`2r₀` in `D = 3`):

| `D` | exponent | `2/(D+2)` | `r_s/r₀` reached | peak jump | steps / chunks / regrids | cells |
|---|---|---|---|---|---|---|
| 1 | **0.64146** | 0.66667 | 3.81 | 4.11089 | 222 / 25 / 2 | 112 |
| 2 | **0.50443** | 0.50000 | 5.34 | 3.76529 | 774 / 40 / 6 | 12544 |
| 3 | **0.43766** | 0.40000 | 2.72 | 2.05717 | 201 / 15 / 3 | 32768 |

`tracking == 1.0` in every dimension. The peak jump approaches the
strong-shock `(γ+1)/(γ−1) = 6` from below and never exceeds it, as a
captured shock must: the peak is the average over the cell the front sits
in, and it falls with the dimension because the same `h` resolves less of a
spherical shell. The `D = 1` and `D = 3` exponents are the loose ones and
the reason is in the `r_s/r₀` column — the law is the *asymptotic*
solution and those runs are fitted over a blast that has barely forgotten
its top hat.

**The measured `E₀`, and the deposition.** The initial-data cycle converges
in 4, 4 and 3 passes and puts the top hat at the cap:

| `D` | `p_hot` | `c_s` at `t = 0` | top hat, cells across at the cap | measured `E₀` |
|---|---|---|---|---|
| 1 | 3.2 | 2.11660 | 16 | **0.999996875** |
| 2 | 32.59493 | 6.75521 | 16 | **1.0345068127145072** |
| 3 | 48.89240 | 8.27341 | 8 | **1.0444541004175152** |

In `D = 1` the cells that receive the deposition tile `V_1(r₀) = 2r₀`
exactly, so the whole difference from the nominal `E₀ = 1` is the ambient
share of the top hat itself, `p_amb·2r₀/(γ−1) = 3.125e-6`. In `D = 2, 3` it
is which cell centres fall inside a circle and a sphere, and the ratio is
3.5% and 4.4%.

**The first chunk outgrows the speed it was sized from**, which corrects
"`λ_max` only decreases" ([HISTORY.md](HISTORY.md#sedov-blast-wave)):

| `D` | `λ` at chunk 1 | `λ_end` at chunk 1 | growth | worst over the run | `λ` at `t_end` |
|---|---|---|---|---|---|
| 1 | 2.11660 | 2.46670 | **1.16537** | 1.16537 | 2.02621 |
| 2 | 6.75521 | 8.45480 | **1.25164** | 1.25164 | 4.26806 |
| 3 | 8.27341 | 9.13354 | **1.10396** | 1.10396 | 5.65649 |

The largest growth is the first chunk's in every dimension, `λ` falls
monotonically afterwards, and `speed_headroom = 2` covers all of it.

**The tracked mesh against the uniform ones, `D = 2`.** Reduced onto the
32² grid the three meshes share:

| run | cells | \|· − fine\| | peak | exponent |
|---|---|---|---|---|
| tracked | 12544 | **8.293829e-15** | 3.7652916 | 0.5044332 |
| uniform fine | 16384 | — | 3.7652916 | 0.5044332 |
| uniform coarse | 1024 | 1.118716e-1 | 2.2591980 | 0.5087455 |

The tracked run reproduces the uniformly fine run **to roundoff**, which is
a sharper statement than the tube's 1.0004 ratio and has a reason: outside
the refined region the gas is undisturbed, so the coarse blocks hold the
ambient exactly and there is nothing for them to get wrong. Conservation on
the tracked mesh is therefore the plain claim — drift
`(2.2e-16, 1.3e-17, 2.9e-17, 4.4e-16)` against roundoff bounds
`(1.4e-12, 3.2e-13, 3.2e-13, 1.4e-12)` over 774 steps and 6 mesh changes,
injection exactly `(0, 0, 0, 0)`. Unlike Sod's, the *boundary* contributes
nothing: the ambient is at rest and the two faces of each axis carry the
same pressure flux.

**What the tracked mesh cannot measure.** All three controls come back
identical to the run they control:

| run | exponent | peak | cells | floor / reset / ghost hits |
|---|---|---|---|---|
| `p = 3`, `:stage`, fixup | 0.5044332 | 3.7652916 | 12544 | 0 / 0 / 0 |
| `fixup = false` | 0.5044332 | 3.7652916 | 12544 | 0 / 0 / 0 |
| `p = 1` | 0.5044332 | 3.7652916 | 12544 | 0 / 0 / 0 |
| `reset = :step` | 0.5044332 | 3.7652916 | 12544 | 0 / 0 / 0 |

and `:step` is **bit-identical** to `:stage` in the final state and the
drift. The block count rises **monotonically**, 40 → 88 → 112 → … → 196
over 40 chunks, with 20 of the final 196 blocks below the cap; the refined
region is a growing *disk* and not a shell, for the reason recorded under
[Sedov blast wave](#sedov-blast-wave).

**The static two-level mesh, `refined = :center`, `D = 2`** — 28 blocks,
levels `[0, 1]`, 433 steps, the shock reaching `r_s = 0.34587` well past
the coarse-fine face at `1/4`, and every control at the same step count:

| run | mass drift | energy drift | reset hits | ghost hits | injection (E) | L1 vs fine |
|---|---|---|---|---|---|---|
| `p = 3`, `:stage` | 1.332e-15 | 1.24609e-5 | 4136 | 40 | 1.24609e-5 | 4.406604e-2 |
| `p = 3`, `:step` | 1.443e-15 | 1.2457381e-5 | 1384 | 40 | 1.2457381e-5 | 4.406604e-2 |
| `p = 3`, `:none` | 1.221e-15 | **1.554e-15** | 0 | 40 | — | — |
| `p = 1`, `:stage` | 1.665e-15 | **2.0e-15** | **0** | **0** | 0 | 4.427249e-2 |
| `fixup = false` | **4.237033e-3** | **2.9292753e-2** | 0 | 24 | 0 | 6.042174e-2 |
| uniform coarse | 6.66e-16 | 1.1e-16 | 0 | 0 | — | 9.536813e-2 |
| uniform fine | 0 | 1.1e-15 | 0 | 0 | — | — |

Roundoff bounds for the row above: `(7.7e-13, 1.8e-13, 1.8e-13, 8.0e-13)`.
Four things are in that table. The fixup buys **3.2e12** in mass and
**2350×** in energy on a mesh the shock crosses, and the uniform fine run
is **bit-identical** with the fixup and without it, so the leak is the
coarse-fine face's. The `:none` row shows the energy drift of the other
rows is *entirely* the reset's injection and not a leak. Under `:step` the
drift **equals** the injection to `4.44e-16` against a bound of `7.96e-13`;
under `:stage` to `8.9e-16`. And `p = 1`
floors nothing at all, for `0.47%` of L1.

**The same mesh in `D = 3`** — 120 blocks, levels `[0, 1]`, `N = 4`,
`r₀ = 1/8`, 133 steps, `r_s = 0.28082`, peak 1.93896:

| run | mass drift | energy drift | floor / reset / ghost hits |
|---|---|---|---|
| `p = 3`, `:stage` | 3.251e-11 | 4.44841e-5 | 89 / 24576 / 4786 |
| `p = 3`, `:step` | 3.251e-11 | 4.4472762e-5 | 49 / 8232 / 4581 |
| `fixup = false` | **2.758779e-3** | **5.8954619e-2** | 0 / 0 / 4224 |
| uniform coarse | 2.773e-10 | 3.0e-14 | 0 / 0 / 0 |

The 3D coarse-fine face under a real shock, where the fixup averages
`2 × 2` fine faces: **8.5e7** in mass and **1324×** in energy (this ratio
and the 2350× above were taken against the energy drifts under
OrdinaryDiffEq; see [HISTORY.md](HISTORY.md#measured-results-replaced)).
The mass drift is *not* roundoff and is *not* the face's — the uniform mesh at the
same coarse spacing leaks eight times more, which is a strong blast's
numerical precursor reaching the Dirichlet boundary, the same trap Sod's
tube sets. Under `:step` the drift equals the injection to `2.22e-16`
against a bound of `2.47e-13`.

**Floor counts by population**, which is the measurement the design rests
on:

| run | owned (recovery) | owned (reset) | ghost |
|---|---|---|---|
| tracked `D = 2` | 0 | 0 | 0 |
| tracked `D = 3` | 0 | 288 | 1152 |
| `:center` `D = 2` | 0 | 4136 | 40 |
| `:center` `D = 3` | 89 | 24576 | 4786 |
| uniform `D = 2` | 0 | 0 | 0 |

The **atmosphere rule never fires**: the minimum density is `6.7e-2`, not
`10⁻⁶`, so every mass injection is exactly zero and every momentum
injection is roundoff (`-1.65e-24` in `D = 3` against a bound of
`2.2e-14`). What fires is the pressure floor, driven by the coarse-fine
face. See [Floors and the atmosphere](#floors-and-the-atmosphere).

**The corner and the edge of the Dirichlet box**, a few tens of steps with
the blast at the centre:

| mesh | blocks | steps | outward-facing ghost entries | mismatched | corner block's moved entries | worst \|ΔU\| |
|---|---|---|---|---|---|---|
| `D = 2` corner | 19 | 44 | 1664 | **0** | `[0, 0, 0, 0]` | 0 |
| `D = 3` edge | 92 | 40 | 72000 | **0** | `[0, 64, 64, 64, 0]` | 1.476e-54 |
| `D = 3` corner | 71 | 40 | 59360 | **0** | `[0, 64, 64, 64, 0]` | 1.297e-56 |

One ulp of the ambient energy density is `3.39e-21`, so the largest motion
is `10⁻³³` of it; the density and the energy are bit-identical in every
case and only the momenta, which start at exactly zero, move at all. See
[Boundaries](#boundaries).

### Step 10 — Kelvin–Helmholtz

The configuration everything below is measured on: `roots = 4`, `N = 8`,
`cap = 2` on the unit square (so 128² at the finest level),
`chunk = 1/200`, `t_end = 3/2` as the paper runs it, `limiter = :minmod`,
`p = 3`, `cfl = 2/5`, `speed_headroom = 1`, the step 6 thresholds
`refine_tol = 0.08` and `coarsen_tol = 0.02`, and — decided by the flux
measurement below — `riemann = :hllc`. 2700 steps in 300 chunks. The
controls (`fixup = false`, `Float32`) run to `t = 2/5` instead, which is
still inside the transient and is where their claims are visible; the
cap sweep and the flux comparison run to `3/2` with the headline pair.

**The transcription check.** `CODE.md`'s profiles, parameters,
perturbation, `γ = 5/3`, `p = 5/2` and `t = 1.5` are
McNally, Lyra & Passy's equations (1)–(5) **term for term**: the test
re-evaluates them from the paper's own literals and the worst difference
over 38 × 132 sample points is **exactly zero**. The initial data's closed-form integrals check the branch *signs*,
the `ρ_m` terms of the four branches cancelling exactly:

| | closed form | discrete, on the adapted mesh |
|---|---|---|
| `Σ h² ρ` | `(ρ₁+ρ₂)/2 = 3/2` | 1.4999999999999996 (1.3 ulp) |
| `Σ h² S_x` | −0.2125022699707237 | −0.2125079781452482 (2.69e-5 relative) |
| `Σ h² S_y` | 0 | −1.4e-19 |

The `S_x` difference is the midpoint rule's own error and not a defect: the
`e²` term of `ρ v_x` has width `L/2 = 1/80` against `h = 1/128`, where `ρ`
alone has width `L` and integrates to roundoff.

**The instability.** Measured on the tracked run, with the uniform fine
run beside it:

| | tracked, cap 2 | uniform fine 128² |
|---|---|---|
| cells | 14848 | 16384 |
| `M(0)` | 0.010000 (the seed, exactly) | 0.010000 |
| `M` minimum | 0.008063 at `t = 0.335` | — |
| `M(1.5)` | 0.1234566 (×12.346) | 0.1239814 |
| `max ½ρv_y²` at `t = 1.5` | 0.0373349 (×375.0) | 0.0375488 |
| growth rate over `2a ≤ M ≤ 6a` | **2.58036** | 2.58324 |
| kinetic-energy rate, same window | 5.42416 | 5.42662 |

The window is `t ∈ [0.735, 1.150]`, 84 of the 301 samples. The rate
**2.58036** lies below both bounds — Wang et al.'s `4.384` and the
sharp-interface `5.9238` — as it must, and the kinetic energy's rate is
**2.1021** times the mode's, which is the factor of two that says the two
diagnostics are measuring the same thing. The mesh does not set the rate:
the uniform fine run agrees to 0.1%.

**`M(t)` has not saturated by `t = 1.5`, and it is decelerating.** The
local logarithmic derivative falls from **3.349** at `t ≈ 0.5`, through the
window's 2.580, to **1.844** over the last twenty chunks, and `M` is still
at its maximum at `t_end`. So the run ends on the shoulder of the curve
rather than on its plateau.

**Against the paper's curves, the first half of the shape is reproduced and
the second half is under-resolved.** The reference in their Figure 7 starts
at `0.01`, dips and plateaus until `t ≈ 0.45`, then takes off; this run
does the same, with its minimum of 0.008063 at `t = 0.335` and its take-off
at `t ≈ 0.45`, which is a corroboration and not a coincidence — the
transient is the seeded mode not being the eigenmode, and it is the paper's
too. What does **not** reproduce is the late curve: the reference reaches a
few tenths at `t = 1.5` and its local rate does not fall, while this run
reaches **0.1235** and its rate does. That is under-resolution rather than
saturation, and it is the expected place for it: 128² is the lowest
resolution the paper runs, the codes that sit on the reference there are
piecewise-parabolic (Enzo, Athena) or sixth-order (Pencil), and this scheme
is second-order MUSCL. The honest statement is that this package's
Kelvin–Helmholtz run has the right shape, the right bounds and the right
convergence with the cap, and an amplitude at `t = 1.5` below the published
reference's by something like a factor of two at its finest affordable
mesh.

**The mesh.** The initial-data cycle converges in **4 passes** onto 160
blocks — 128 at the cap and 32 at level 1, 10240 cells against the uniform
fine mesh's 16384 — and **every edge of every block at the cap lies within
`1/8` of `y = ¼` or `y = ¾`**, which is five ramp widths and a quarter of
the box in each strip. So the prediction's "two strips at `t = 0`" is
exactly right. The count then rises **160 → 196 (`t = 0.915`) → 220
(`t = 1.355`) → 232 (`t = 1.390`)**, monotonically, in 3 mesh changes, and
at `t_end` 224 of the 256 possible finest blocks are at the cap: the rolls
thicken the layer until the refined region reaches the middle of each slab,
and the run still never refines the whole box. `tracking == 1.0`
throughout, and the margin is **3 cells** at every regrid.

**The margin is what sizes the chunk here, and that is new.** The derived
buffer covers `speed_headroom · λ · chunk` at the cap's spacing; with
`λ = 2.5412` and `h_cap = 1/128`, `chunk = 1/200` gives 3 cells and
`chunk = 1/64` gives 7 — and 7 cells refines **all 256** finest blocks,
which is the uniform fine mesh under another name. A feature that *grows*
rather than travels gets nothing from a travelling margin and pays the
whole saving for it. On the tube and the blast the chunk was bounded from
above by `refinement_buffer` throwing; here it is bounded well below that,
by the saving going away quietly.

**The headroom.** Worst `λ_end/λ` over 300 chunks: **1.00031**, against
`speed_headroom = 1`. `λ` itself moves from 2.5412 to 2.6209 over the whole
run. This is the second case at `1` — the entropy wave is the other — and
for the same reason: there is no jump in the initial data, so there is no
star region absent from it.

**Conservation, and the leak.** There is no physical boundary here, so the
claim is the plain one; and unlike the blast, the coarse-fine faces carry
real flux, because the *whole domain* is in motion and the strips' edges
lie across the flow from `t = 0`:

| | mass | `S_x` | `S_y` | `E` |
|---|---|---|---|---|
| drift, 2700 steps, 3 regrids | 8.88e-16 | 2.78e-16 | 4.45e-18 | 1.78e-15 |
| roundoff bound | 7.19e-12 | 3.24e-12 | 4.01e-13 | 1.88e-11 |
| `fixup = false` (720 steps, `t = 2/5`) | 1.75e-7 | 1.93e-6 | 6.32e-18 | 9.14e-7 |
| its bound | 1.92e-12 | 8.64e-13 | 1.22e-14 | 5.00e-12 |
| ratio to the bound | **9.1e4** | **2.2e6** | 5.2e-4 | **1.8e5** |

with `floor_hits == reset_hits == ghost_hits == 0` and
`injection == (0, 0, 0, 0)` **exactly**, in both runs. So this is the case
step 9 wanted and could not have: a tracked mesh on which the interface
flux restriction is the difference between conservation and a leak.

**`S_y` does not leak, and that is measured rather than assumed.** Its
drift without the fixup is 6.32e-18 against a bound of 1.22e-14 — half a
thousandth of it, where the other three are five and six orders above
theirs. The coarse-fine faces are the horizontal edges of the two strips
and they span the whole of `x`; the `S_y` structure is the single mode
`sin(4πx)`, whose integral over `x` is zero, so the flux mismatch inherits
that zero mean. The other three integrals have no such symmetry protecting
them.

**The cap sweep**, reduced onto the 32² grid the four meshes share:

| | cells | L1 against the fine run | `\|ΔM\|/M` at `t_end` | mean `\|M − M_fine\|` |
|---|---|---|---|---|
| cap 0 (uniform coarse) | 1024 | 5.982e-2 | 0.9064 | 2.846e-2 |
| cap 1 | 4096 | 2.590e-2 | 0.3911 | 1.143e-2 |
| cap 2 | 14848 | **4.244e-4** | **0.004233** | 1.714e-4 |
| uniform fine 128² | 16384 | 0 | 0 | 0 |

All three columns fall monotonically with the cap, and the last step is a
factor of 60 in L1 and 90 in `M`. The adaptive run reaches the fine run's
answer at 91% of its cells — a smaller saving than Sedov's 77%, because a
shear layer occupies a band rather than a shell's neighbourhood, and the
honest statement is that this case is the one where adaptivity buys least.

**HLLE against HLLC** is in "Riemann solver" above, with the table and the
decision. The two numbers to keep here: the growth *rate* is **2.5804**
under HLLC and **1.1712** under HLLE at the same resolution, and HLLC at
64² is ahead of HLLE at 128².

**`Float32`**, to `t = 2/5` (720 steps), against the `Float64` run of the
same configuration: the **same** 160 blocks at levels `[1, 2]` at every one
of the 81 samples, the same step count, the same `tracking = 1.0` and the
same 4 cycle passes; `max |M₃₂ − M₆₄|/M` is **200 ulp of `Float32`**, and
`max |K₃₂ − K₆₄|/K = 2.221e-4`. The final state is *not*
claimed and is not asserted, for the reason the case description gives.
MultiFloats is skipped entirely: `sin` and `exp` are not implemented there,
so this case cannot run at `Float32x2` at all, and Sod and Sedov carry that
half of the precision study.

### Step 11 — the viewers and the figure job

**Every figure reproduces the recorded numbers**, which is the check that
the viewers are drawing the runs this document is about and not
configurations of their own. The tube renders 200 cells in 25 blocks over
588 steps, 40 chunks and 9 regrids at L1 `4.54e-3` and `tracking == 1` with
zero floor hits in either population — step 7's row. The blast renders
12544 cells in 196 blocks, measured `E₀ = 1.03451` against a nominal 1, a
fitted exponent of **0.50443** against `1/2` and a peak compression of
**3.7653** against the strong-shock 6 — step 9's row, to every digit it
records. The shear layer renders 14848 cells in 232 blocks against 16384
uniformly fine, with `M(0) = 0.0100` growing to `M(1.5) = 0.12346` at a
fitted **2.58036** — step 10's row.

**Four things the implementation settled:**

- **`kh_run` needed an `observer` pass-through, and the design did not say
  so.** `evolve!` takes exactly one observer and `kh_run`
  installs it; the design had the viewer reading `kh_run`'s returned curves
  and never said how it would also get *frames*. A viewer that installed
  its own observer on `evolve!` would have displaced `kh_run`'s and taken
  `M` and `K` somewhere other than the one place this document says they
  may be taken. So `kh_run` gained `observer = nothing`, called after its
  own three diagnostics; a run that passes nothing is bit-identical to one
  from before the keyword. Asserted rather than assumed: the testset in
  `test/kelvinhelmholtz_tests.jl` sees the hook called **81 times** on the
  `t = 2/5` control, at the same times and the same 160 blocks the case's
  own hook saw, with `Ms`, `Ks`, `nbs`, `ts`, the drift, the step count and
  the mesh history all equal — and every one of this file's recorded
  numbers is unchanged, `M → 0.1234566379057999` and the rate
  `2.5803559556363127` included.
- **A tracked Sedov run floors nothing, and the figure has to say so.** The
  render reports `0` owned and `0` ghost floor hits, which is not a
  contradiction of step 9 but its central correction restated: tracking
  puts the refined region's boundary ahead of the shock, so a tracked run's
  coarse-fine faces stand in undisturbed ambient. The 4136 owned and 40
  ghost hits of step 9 are the *static* `sedov_forest(:center)` mesh's. The
  figure's title says which of the two it is showing, because a reader who
  knows the recorded number and sees a zero would otherwise conclude the
  floors had stopped working.
- **Two exported names collide with Makie.** TreeAMR
  exports `scatter!` (the state-vector one) and Makie exports the plot
  recipe; TreeHydro exports `density` and Makie's `@recipe` exports
  `density`/`density!` too. Julia errors on any *use* of an ambiguous
  name, not on the `using`, so the failure arrives at the first plot call
  and names neither package helpfully; `bin/` writes `CairoMakie.scatter!`
  in full and never writes `density` at all — it reads slot 1 of `P`
  directly. TreeWave met the first; the second is this package's own, and
  any new `bin/` script inherits both.
- **A viewer snapshot must *materialize* everything it keeps.**
  `hostcopy(fs)` returns `fs` **itself** on the CPU — deliberately, since
  the viewer only reads — and `regrid!` reuses and resizes the working
  array, so a frame that stored a view or a bare `Array(work)` comes back
  holding the *last* frame in every slot and the filmstrip shows four
  copies of the final one. `Float64.(interiorview(fs, b, v))` does the
  materializing and doubles as the one place a `Float32` run stops being
  one; everything below it is a figure. The same applies to the `τ` a
  viewer computes with `cell_tau`: take the number, not the array.

**Cost.** Locally, on a machine also running the suite: the tube renders in
**26 s**, the blast in **28 s**, and the shear layer in **53 s** — of which
roughly 20 s each is process start and `using CairoMakie`, and the rest is
the arithmetic (the shear layer runs *two* evolutions, the tracked one and
its uniform fine reference). A bare `visualize2d.jl`, which is
`--case=both`, does the pair in **66 s** rather than 81, that load being
paid once; CI still runs them as two steps, because a failure then names
which case failed. Instantiating `bin/` cold cost **98 s** of
precompilation on top of an already-warm depot; on a CI runner with nothing
cached, CairoMakie's stack is minutes and is expected to dominate the job.
**Measured on CI, cold, on the first run of the job** (PR #1, run
35367816414), and the prediction that precompilation would dominate is the
one thing it confirms:

| step | cold | warm |
|---|---|---|
| instantiate `bin/` | **7 m 31** | **5 s** |
| render the tube | 37 s | 35 s |
| render the tube at `Float32` | 36 s | 34 s |
| render Kelvin–Helmholtz | 1 m 49 | 1 m 31 |
| render Sedov | 48 s | 41 s |
| checkout, setup, cache, upload | ~20 s | ~28 s |
| **job total** | **11 m 43** | **3 m 57** |

So instantiating the environment is **64% of a cold run and 2% of a warm
one**: the cache is the whole story, and `julia-actions/cache` needs no
configuration to do it, its default key carrying the job name. (It has
since been given one, the CPU target in the key; see
[Testing](#testing).) The renders
are the same work either way, 3 m 50 cold against 3 m 21 warm, and cost
1.4–2.1× their local times — which is what a 2-vCPU runner does to this
arithmetic. The guard is the test job's `timeout-minutes: 30`, 2.5× a cold
draw and 7.6× a warm one.

**Two things this corrects.** The `--case=both` lever recorded above as the
fallback if the job ran long is the **wrong lever**: it saves one `using
CairoMakie`, which is ~20 s against a 451 s precompilation, under 3% of the
job. What actually governs this job's cost is the cache, and nothing in the
rendering. And the claim that the job "is not on the critical
path" because it runs beside the four test cells was **stated without a
cache state, which is the only thing that decides it**. Cold, the four
cells came in at 8 m 28, 9 m 52, 10 m 36 and 11 m 09 and the viewer's
11 m 43 was the *longest* job in the run. Warm, on the next run, the cells
came in at 7 m 55, 10 m 28, 12 m 34 and 10 m 37 and the viewer's 3 m 57 was
the *shortest* by a factor of two. So it is on the critical path only when
its cache is cold — a first run, or the first after a CairoMakie release
evicts the entry — and off it every other time. Note also the 4-thread cell
at 9 m 52 and then 12 m 34 on two consecutive runs of the same commit
range: 27%, and a reminder that none of these single draws is worth more
than an ordering.

And **the device path works through the viewer**. `bin/visualize1d.jl
--backend=metal --type=f32` renders, and it renders the *same run*: 200
cells in 25 blocks, 588 steps over 40 chunks and 9 regrids, L1 `4.54e-3`,
`tracking == 1`, zero floor hits — every figure on it indistinguishable
from the host `Float32` render. That exercises `withbackend`'s
`invokelatest`, and it exercises `hostcopy` doing the thing it exists for
rather than the CPU short-circuit it usually takes.

### A movie

`--movie` on `bin/visualize2d.jl` keeps every frame the observer hands over
instead of the filmstrip's four and writes them as a video —
`bin/output/kh_2d.mp4` beside `kh_2d.png`, from the same run. The shear
layer's `chunk = 1/200` over `t_end = 3/2` is **301 observer calls**, so the
movie is 301 frames at 30 fps: ten seconds, 1.17 MB. It works for
`--case=sedov` too, the drawing code being shared.

The strip shows four states; the movie shows the *order*, which on this
case is the whole point — the seeded mode decays while the ramp sheds its
transient, takes off near `t = 0.5`, and only then rolls up, and the
refined region thickens with the rolls rather than travelling with them.

**It costs `bin/Project.toml` nothing.** `FFMPEG_jll` arrives as a
dependency of Makie, so `Makie.record` encodes `.mp4` and `.gif` with no new
entry — verified by encoding both before any of this was written.

**The figure is byte-identical whether or not a movie is asked for**, which
is the one property the design exists to protect: `keptframes` takes the
*union* of the filmstrip's four picks and the movie's, so `--movie` retains
more frames and draws the identical four. Checked with `cmp` on both cases,
not by inspection.

**One heatmap over a uniform fine grid, built once.** Measured on a mesh of
200 blocks, per frame:

| | s/frame |
|---|---|
| one heatmap per block, rebuilt each frame, `px_per_unit = 2` | 0.290 |
| the same at `px_per_unit = 1` | 0.187 |
| plots built once, `Observable`s updated | 0.064 |
| **one heatmap over a uniform fine grid, `Observable`s** | **0.023** |

So the shipped path builds **four plot objects once** — one heatmap, one
outline polyline per level, one colorbar — and then only pushes new data.
The full Kelvin–Helmholtz movie takes **57 s**, against a
57.8 s baseline for the runs and the figure alone: the 301 frames cost
about as much as the noise. `px_per_unit` drops to 1 for the recording
(900×950 rather than 1800×1900, and 393 KB rather than 1.17 MB) and is put
back afterwards.

**The picture is identical, and that is exact rather than close.** A heatmap
is piecewise constant over each cell, so painting a level-`l` cell onto the
`2^(cap−l)` square of fine cells it covers puts the same colour on the same
pixels that one heatmap per block did; the mesh is a 2:1 quadtree, so that
ratio is always a whole number and the cells always line up. The figure
stays byte-identical through all of this — checked with `cmp` on both cases
before and after the rewrite, `outlinepoints` having been factored out of
`blockoutlines!` without changing the points or their order.

### Raising the level cap

`--cap=` and `--chunk=` expose what was hard-coded, because a movie is the
thing that makes a deeper hierarchy worth having. **The two must move
together.** `refinement_buffer` derives its margin from
`speed_headroom · λ · chunk` at the *cap's* spacing and refuses a margin
wider than one block, and the shear layer's `λ_max` is
`½ + √(γp/ρ) = 2.5412`. At `roots = 4, N = 8`:

| cap | `chunk = 1/200` | `chunk = 1/400` |
|---|---|---|
| 2 (default) | 3 cells | 2 cells |
| 3 | 5 cells | 3 cells |
| 4 | 8 cells — **the limit, with nothing to spare** | 5 cells |
| 5 | **throws**, 15 cells | 8 cells |

Verified at the top and bottom: the recorded default really is a 3-cell
margin, and `--cap=5` throws with *"a feature travelling 0.0127 between
regrids needs a 15-cell margin at level 5 … which exceeds the block width
N = 8"*. So the rule is **halve the chunk for each level added**, which
holds the margin where it was; a cap raised on its own widens the margin
instead, and the margin is what decides how much of the box is refined.

**Two corrections to that table, both learned by running it.** It is
computed from the initial data's `λ = 2.5412`, and the margin is derived at
each regrid from the `λ` *then current* — which on this case reaches
**2.6048**, 2.5% higher, so every entry is a lower bound rather than the
value. And the margin is `speed_headroom · λ · chunk`, so **the headroom
multiplies it too**: at `cap = 4, chunk = 1/200` the 8-cell entry is
exactly `N`, and asking for `--speed-headroom=1.05` there takes it to 9 and
throws. The two remedies therefore interact, which is the thing to know:
*raising the headroom spends the margin*. At cap 4 the combination that
works is `--chunk=1/400`, which buys a 5-cell margin and leaves room for
any headroom the CFL recheck needs.

It is worth doing, and the saving *improves* with depth because the feature
occupies less of the box as the resolution rises:

| cap | blocks | cells | uniform fine | share |
|---|---|---|---|---|
| 2 | 232 | 14848 | 16384 | 91% |
| 3 | 604 | 38656 | 65536 | 59% |
| 4 | 1564 | 100096 | 262144 | **38%** |

The cost runs the other way. The uniform fine reference is `scale = 2^cap`
and quadruples per level — at cap 4 it is a uniform 512² — and it exists
only for the figure's dashed overlay curves and the block-count line.
Nothing in the *movie* needs it, so `--no-reference` skips it: the cap-4
run above is 2 m 14 for 200 frames without it, against 3 m 36 for a 60-frame
cap-3 run with it.

One trap fixed while adding it: the artifact upload globbed
`bin/output/*.png`, so a movie rendered in CI would have been produced,
asserted non-empty by `test -s`, and then silently left out of the upload.
It is `bin/output/*` now.

**Measured in CI on PR #2, and the raw comparison lies.** The viewer job
came in at **2 m 58** warm with the movie, against 3 m 57 warm without it
on PR #1 — and the Sedov step that gained the movie took **36 s against
41 s**. Both numbers say the movie made the job faster, which it obviously
did not. The whole run was faster: the three steps this change does not
touch ran at 0.686, 0.735 and 0.703 of their previous times, a mean of
**0.708**, so the runner was about 30% quicker on this draw. Normalized
against those, the Sedov step would have been 29.0 s without the movie, so
twelve frames cost **≈ 7 s, about 0.58 s a frame** — against the ~5 s this
was sized for, and consistent with the 0.72 s/frame measured locally at 151
frames. This is the ±70% runner scatter doing exactly what "Testing" warns
it does, and it is why the untouched steps are worth reading before the
changed one.

The job was also the **fastest of the five** on that run (the next was
7 m 16), which confirms the PR #1 finding that it leads the run only when
its cache is cold, and leaves it at a tenth of its 30-minute guard.

**Why the job is ungated**, unlike the coverage step: coverage is a
*report* whose consumer reads only `main`, while this is a *check*, and a
pull request is exactly where a broken viewer should surface. `bin/` sits
outside `src/` and `test/` with its own environment, its own
`Manifest.toml` and its own TreeAMR compat bound, so nothing else in CI
would notice it breaking — which is how TreeWave's `bin/` went on building
against a TreeAMR older than its own tests until it failed on the removed
`cell_center`. The four renders run as four separate processes rather than
one, because both scripts define `main` and `const LEVELCOLORS` at top
level in `Main`, and the separate processes stay so that neither script
silently runs with the other's definitions.

### Bounds checking in the kernels

Handed over as a brief from TreeAMR's ghost-performance pass, which found
the same defect upstream. There was not a single `@inbounds` in `src/`, and
the three kernels of the right-hand side read a great many indices per
cell — `flux_kernel!` four stencil points of `D + 2` primitives per
direction, 60 checked reads a cell in `D = 3`; `divergence_kernel!`
`2·D·(D + 2)` = 30; `con2prim_kernel!` `D + 2` over the *stored* extent —
every one of them checked twice, once by the scheme's own index arithmetic
and once by Julia.

Measured on the two-level mesh, `D = 3`, `N = 16`, `roots = 3`, 34 blocks,
`EntropyWave`, `limiter = :none`, `riemann = :hlle`, one thread, Julia
1.13, best of 20 calls to `hydro_rhs!` and the best of seven interleaved
rounds, because this machine is shared and a single pair of runs does not
resolve the smaller effects:

| | ms | share of the available gain |
|---|---|---|
| as it was | 19.34 | — |
| the five closure reads alone | 18.17 | 21% |
| the `@inbounds for` blocks alone | 15.90 | 61% |
| **both — what is in the tree** | **15.63** | **66%** |
| every check off (`--check-bounds=no`) | 13.72 | 100% |

So the change is worth **19%** of a right-hand-side evaluation against a
ceiling of 29%. The brief predicted 21% against 32% and 65% of the
available gain; the share is confirmed exactly, and the two absolute
figures differ only because this machine is slower than the one the brief
was written on.

**The trap, and a correction to the brief's account of it.** `@inbounds`
propagates into an inlined callee only when that callee is marked
`@propagate_inbounds`, and an anonymous closure is not — so

```julia
P₋₂ = @inbounds ntuple(v -> prim[m2..., v, b], Val(D + 2))   # inert
P₋₂ = ntuple(v -> @inbounds(prim[m2..., v, b]), Val(D + 2))  # what works
```

differ, and the first removes nothing. This matters here more than
anywhere else, because reading `D + 2` values through
`ntuple(v -> …, Val(D + 2))` is the package's characteristic idiom: it is
how `con2prim`, `face_states` and `riemann_flux` all get their arguments,
and there are five such sites in the two cell kernels. The annotation that
is outside the closure is not wrong, merely *inert*, which is the dangerous
part — it looks done.

The brief priced that distinction at about a millisecond in sixteen
(15.88 against 14.89). **That is the right sign and roughly twice the
magnitude.** Paired across seven interleaved rounds the difference is
**0.51 ms**, negative in six of the seven, against a round-to-round scatter
of about 1.3 ms — which is why the first pair measured here came back
*inverted*, and why the claim is not one a stopwatch should be asked to
settle alone. It was settled instead by reading the IR: on the idiom in
isolation, `code_llvm` carries **5** bounds-error references with no
annotation, **5** with the annotation outside the closure, and **0** with
it inside. The checks are certainly removed; they are merely cheaper than
the brief's single pair of runs suggested, most of them being hoisted or
shared across the `D + 2` reads that differ only in the variable slot.
The larger half of the gain is in the `@inbounds for` blocks — above all
`divergence_kernel!`'s, which covers all 30 of its flux reads.

**Why this is safe.** Every index these kernels form comes from
`map_blocks!`, whose contract fixes the range — owned, closed, or under
`stored = true` the stored extent — and the offsets they then apply are
exactly what the ghost widths in "Field sets" are chosen to accommodate.
`flux_kernel!`'s `c[d] − 2` is the binding one and is why `U` and `P`
carry `G = 2`: at `I[d] ∈ 1 … N+1` and `GP = 2` the reads span
`1 … N+4`, which is the stored extent exactly.

That makes `@inbounds` an **assertion**, and an assertion wants to be
falsifiable. `--check-bounds=yes` overrides it package-wide and re-checks
every index, so `.github/workflows/CI.yml` now passes `check_bounds: 'yes'`
to `julia-actions/julia-runtest` *explicitly*. It was already the action's
default, so it changes nothing today; the point is that the package now
depends on it, and a default that silently changed would turn an unchecked
`@inbounds` into memory corruption rather than a test failure. TreeAMR
carries the same line for the same reason. **The two test runs prove
different things and neither covers the other:** the checked run proves the
assertion is true and, precisely because it disables `@inbounds`, never
runs the code the change produces, while the plain run is the only one that
exercises the optimized path and the only one that can catch a wrong
*answer*.

Both are green: **11622 tests passing with `@inbounds` live, and 11622
under `--check-bounds=yes`** (3 m 44.8 and 5 m 19.9). And the change moves
**not one bit** — all 136 `@info` lines the suite prints, every
conservation bound, convergence rate, drift and `Float32` Kelvin–Helmholtz
figure among them, are **byte-identical** to the unpatched run's.

The suite gets *shorter*, which removes the usual objection that an
assertion's benefit lands in production runs while its cost lands on
everyone reading the code. Measured back to back at one thread on a quiet
machine, **4 m 23.9 unpatched against 3 m 44.8 patched**, a **15%** saving
on every CI cell and every local `Pkg.test` — the brief predicted 13%. The
suite is itself a heavy user of the right-hand side.

**Where it stops.** After the patch a flat profile of `hydro_rhs!` shows
the residual spread thin across code the patch did not touch — other reads
in the RHS path and TreeAMR's own host-side code — with nothing in it a
single change worth making. Three kernels, five closures, four loops; the
brief's advice to stop there is taken.

### Step 13 — threads

`test/thread_workload.jl` prints twelve lines — a tracked Sod tube in
`D = 1` through four chunks and one regrid, a Kelvin–Helmholtz shear layer
through three chunks on its 160-block tracked mesh, and a static Sedov
blast on `sedov_forest(:center)` long enough (`t = 1/20`, 1280 resets, 128
ghost floor hits) that both limiter hooks fire and the injection is
nonzero — each with the state vector's hash, the block count, `λ`, both
floor counts and the conserved totals, or the run's summary.
`test/threading_tests.jl` compares them with a subprocess at another thread
count: **identical, character for character**, at one thread against four
and at four against one, in about twenty seconds. No line needed a
tolerance; the floating-point sums (the totals, the injection, the L1
error) are the ones `CODE.md` would allow one if upstream's fold changed,
and it has not.

`test/stepping_tests.jl` adds the two claims the digests cannot see: that
`state_partition` is TreeAMR's ownership — every block in partition range
`c` is in chunk `c` of `TreeAMR.threadchunks`, the chunk `map_blocks!`
runs on default-pool thread `c` (a kernel cannot name its thread, being
device code; TreeAMR's own tests check where its launches run) — and that the
by-owner and broadcast paths are bitwise the same on a two-level wave and
on a vacuum box where both hooks fire in every step. A partition that
covered the state but gave a block's entries to the wrong thread would
pass every value in the suite and fail the first.

### Step 14 — the benchmark and the device

`src/benchmark.jl` times a step and its parts on a `roots^D` forest of
`N^D` blocks — the entropy wave on a periodic box by default, the simple
setup a scan wants — and `bin/benchmark.jl` prints one tab-separated row
per phase. The numbers below are this machine's (an Apple M3 Pro, 6
performance and 6 efficiency cores, 18 GPU cores, unified memory), best of
three to five after a warm-up.

**What the first table found, and the two fixes.** Neither was a guess; both
are bit-identical, which the whole suite's `@info` lines confirm (identical
before and after, line for line).

- **The flux kernel slowed down as the state evolved.** On 64 blocks of
  `16³` at one thread it took 3.54 ms per direction on the entropy wave's
  exact initial data and **5.74 ms** forty-eight steps later, and the RHS
  29.7 ms and 40.1 ms, on states that differ in the last bit: the wave's
  `v` and `p` are uniform, exactly at first and to roundoff afterwards, and
  `:minmod`'s sign test on a roundoff-level difference is a coin flip the
  branch predictor loses. `slope(::Val{:minmod})` is now two `ifelse`s,
  which choose the same value in every case, NaN and signed zero included;
  the flux kernel holds at
  **3.64 ms** and the RHS at **30.9 ms** on the evolved state. Every
  uniform region pays this — Sedov's ambient, the shear layer's pressure —
  so the measurement's own initial data was the one state that hid it.
- **The divergence kernel's loop over directions was not unrolled.** It
  indexed the tuple of flux arrays with a runtime `d`, and took **6.35 ms**
  on the same mesh; written out per dimension it takes **1.38 ms**, the
  same additions in the same order. An `ntuple` closure with `foldl` did
  *not* fix it inside a kernel (11.5 ms), nor did recursion on `Val`
  (65 ms); explicit methods for `D = 1, 2, 3` did. A loop over `v` into an
  `isbits` tuple is fine. (A plain Julia loop with `i` innermost
  and `@simd` takes 0.69 ms: KernelAbstractions' CPU backend runs one work
  item at a time and does not vectorize across them, and that factor is
  left on the table deliberately, since `map_blocks!`'s contract is one
  kernel for every backend.)

**The integrator.** OrdinaryDiffEq against IMEXRungeKutta on the same
mesh, before the two kernel fixes, one step of `hydro_solve!` in ms:

| threads | 1 | 2 | 4 | 6 | 8 |
|---|---|---|---|---|---|
| OrdinaryDiffEq `SSPRK33` | 98.9 | 55.8 | 30.6 | 31.2 | 25.9 |
| IMEXRungeKutta `SSPRK33`, by owner | 96.4 | 49.8 | 27.9 | 26.5 | 25.0 |

A modest gain here, because a hydrodynamic RHS is expensive per cell and
three of them are 90% of a step; IMEXRungeKutta's own stage arithmetic,
measured with an empty right-hand side, costs **1.0–1.2 ms per step** at
any thread count on this mesh — twelve passes over 10.5 MB arrays, about
107 GB/s, which is this machine's memory bandwidth. So on a laptop the
integrator is bandwidth-bound rather than serial; on a NUMA node it is
where the ownership shows (see the Symmetry tables below).

**The thread scan**, 512 blocks of `16³` in `D = 3` (2.1M cells), ms:

| phase | 1 | 2 | 4 | 6 | 8 | 12 | speedup |
|---|---|---|---|---|---|---|---|
| step | 740.6 | 375.0 | 219.4 | 194.1 | 194.9 | 167.7 | 4.42 |
| rhs | 236.0 | 115.0 | 66.0 | 57.2 | 54.0 | 48.7 | 4.85 |
| flux | 99.9 | 49.7 | 26.0 | 21.4 | 21.1 | 17.9 | 5.59 |
| fill_ghosts | 92.0 | 40.2 | 23.6 | 19.7 | 19.4 | 15.7 | 5.86 |
| con2prim | 13.2 | 7.4 | 5.6 | 5.5 | 5.6 | 6.0 | 2.22 |
| divergence | 11.8 | 6.2 | 4.7 | 4.6 | 4.4 | 4.6 | 2.55 |
| scatter | 20.0 | 10.1 | 5.1 | 4.3 | 4.2 | 3.5 | 5.66 |
| reset | 12.8 | 6.3 | 3.2 | 2.5 | 2.9 | 2.3 | 5.60 |
| hydro_flags | 71.8 | 36.3 | 19.1 | 16.0 | 15.1 | 12.5 | 5.73 |

Linear to four threads (3.4× on the step), and little from the efficiency
cores after six. `con2prim` and the divergence stop at four threads, at
70–80 GB/s — bandwidth again. What is left of a step is the RHS, and of
the RHS the flux kernel (37%) and TreeAMR's ghost fill (32%); at `16³` a
block's ghosts are 95% of its owned cells, which is what the block-size
scan below prices.

**The device.** `Float32`, the same mesh, ms:

| phase | host, 8 threads | host, 12 threads | Metal |
|---|---|---|---|
| step | 133.5 | 115.6 | **79.3** |
| rhs | 39.1 | 49.9 | **23.2** |
| flux | 18.5 | 16.6 | **5.1** |
| fill_ghosts | 11.1 | 10.4 | 7.6 |
| scatter | 3.8 | 3.8 | 6.6 |
| con2prim | 3.1 | 3.7 | 2.3 |
| divergence | 2.3 | 2.4 | 1.6 |
| integrator | 8.0 | — | 4.7 |
| problem (after a regrid) | 1.0 | 1.4 | 27.6 |

The prediction under [Running on a device](#running-on-a-device) holds:
the hydro kernels are 1.4–3.3× faster on the device and the step 1.5–1.7×.
What holds the device back is TreeAMR's — `scatter!` and the ghost fill are
61% of its RHS, `scatter!` at about 13 GB/s — and the schedule
construction after a regrid, 27.6 ms against a millisecond on the host.
Those three are the upstream candidates this step turned up, beside the
CPU one: `scatter!` on the host runs at 1.8 ns per entry where a
`copyto!` of the same state runs at 0.16, because it is a one-entry-per-
work-item kernel on a backend that does not vectorize across work items.

`test/device_tests.jl`, run with `TREEHYDRO_TEST_BACKEND=metal` in an
environment that has Metal, reproduces the host `Float32` run **exactly**:
the tracked Sod tube's L1 (4.172509e-3, on both), step count (138) and mesh
history, and the static Sedov blast's 1280 resets, 128 ghost hits, shock
radius and peak. Without the variable the CPU stands in for the device.

**Symmetry: one AMD EPYC 7543 node** (64 cores in 8 NUMA domains, no SMT;
job 564138, `bin/symmetry_cpu.sh`, Julia 1.13, threads pinned by Julia with
`JULIA_EXCLUSIVE=1` and `srun --cpu-bind=none`). The entropy wave in
`D = 3` on a uniform periodic forest, at 64 threads, per `SSPRK33` step:

| `N` | blocks | cells | step (ms) | Mcell·updates/s | broadcast ÷ by owner |
|---|---|---|---|---|---|
| 8 | 512 | 262144 | 20.6 | 12.7 | 1.45 |
| 8 | 4096 | 2.1M | 68.1 | 30.8 | 1.89 |
| 8 | 32768 | 16.8M | 637 | 26.3 | 1.69 |
| 12 | 512 | 885k | 21.4 | 41.4 | 3.18 |
| 12 | 13824 | 23.9M | 697 | 34.3 | 1.98 |
| 16 | 64 | 262144 | 15.6 | 16.8 | 1.73 |
| 16 | 512 | 2.1M | 49.3 | 42.5 | 2.38 |
| 16 | 4096 | 16.8M | 409 | 41.0 | 2.02 |
| 16 | 32768 | 134M | 2724 | 49.3 | 2.16 |
| 24 | 512 | 7.1M | 160 | 44.2 | 2.07 |
| 24 | 4096 | 56.6M | 1086 | 52.1 | 2.27 |
| 32 | 8 | 262144 | 22.9 | 11.5 | 1.49 |
| 32 | 64 | 2.1M | 45.6 | 45.9 | 2.44 |
| 32 | 512 | 16.8M | 345 | 48.6 | 2.44 |
| 32 | 4096 | 134M | 2174 | **61.7** | 2.59 |
| 48 | 64 | 7.1M | 136 | 51.9 | 2.36 |
| 48 | 512 | 56.6M | 964 | 58.7 | 2.62 |
| 64 | 8 | 2.1M | 204 | 10.3 | 1.05 |
| 64 | 64 | 16.8M | 305 | 54.9 | 2.48 |
| 64 | 512 | 134M | 2027 | **66.2** | 2.65 |

Three findings, in order of how much they matter.

- **The ownership partition is worth 2–2.7× on a NUMA node**, where it was
  worth 1.0–1.2× on the laptop. The broadcast path — which is what
  OrdinaryDiffEq's serial stage arithmetic amounted to — forms every stage
  combination on one core over pages spread across eight domains; at
  `32³ × 512` it costs 402 ms of a 746 ms step, and by owner the same
  combinations are 4 ms. This is the measurement that justifies the move
  to IMEXRungeKutta for this package, and it is invisible on unified
  memory.
- **Bigger blocks are faster, and fewer blocks than threads wastes the
  node.** At a fixed count of 512 blocks throughput rises from 12.7 (`8³`)
  to 66.2 (`64³`) million cell updates per second, because a block's
  ghosts fall from 2.4 times its owned cells at `N = 8` to 0.20 times at
  `N = 64` and the ghost fill falls from 22–40% of the RHS to 4–7%; the
  flux kernel is 30–45% of the RHS at every large `N`. Eight blocks leave 56
  of 64 threads idle (10–11 M/s whatever their size), and 64 blocks come
  within 10–20% of 512 once `N ≥ 32`. For production on this node: **`N = 32` to `64`
  with at least a few hundred blocks**, 55–66 M cell updates per second —
  about 15–18 ns per cell and step at `Float64`, against 80 ns on the M3
  Pro at 12 threads.
- **Everything but the stage combination scales.** The thread scan at
  `32³ × 512` (16.8M cells), ms:

  | phase | 1 | 2 | 4 | 8 | 16 | 32 | 64 | speedup |
  |---|---|---|---|---|---|---|---|---|
  | step, by owner | 8911 | 4628 | 2762 | 1887 | 938 | 486 | 344 | **25.9** |
  | step, broadcast | 8941 | 4691 | 2816 | 1848 | 1158 | 979 | 746 | 12.0 |
  | rhs | 2684 | 1382 | 779 | 513 | 258 | 134 | 97 | 27.6 |
  | flux | 1420 | 706 | 354 | 190 | 95 | 51 | 26 | 54.6 |
  | fill_ghosts | 421 | 225 | 129 | 83 | 41 | 19 | 8.3 | 50.6 |
  | scatter | 401 | 198 | 99 | 57 | 28 | 16 | 7.8 | 51.6 |
  | con2prim | 252 | 119 | 99 | 97 | 49 | 23 | 11 | 22.3 |
  | divergence | 175 | 108 | 94 | 87 | 44 | 22 | 11 | 15.4 |
  | hydro_flags | 1020 | 505 | 258 | 134 | 72 | 41 | 23 | 44.6 |

  The bandwidth-bound passes (`con2prim`, the divergence) stall from four
  to eight threads, which is one NUMA domain's worth of cores sharing one
  domain's memory, and resume doubling once the threads — and the pages
  they first-touched — spread across domains. A single EPYC core does 1.9M
  cell updates per second, an M3 Pro performance core 2.8M.
  (The `reset` row of this job, 12× at 64 threads, timed the reset on a
  `copy(u)` whose pages the calling thread had placed in one domain; the
  benchmark now resets an owner-placed state vector, as a run does.)

The same `32³ × 512` step on the static two-level mesh (960 blocks) is
**642 ms** for 49.0 M/s — the interface flux restriction is 1.6 ms of it —
and on the Sedov blast with its boundary hook and floors **639 ms**, 49.2
M/s: neither the coarse-fine faces nor the physics changes the answer to
"what block size". The whole tracked 3D blast of `test/sedov_tests.jl`
(`N = 4`, 64 root blocks) through `evolve!` runs at 1.2 M/s on the node —
test-sized blocks of 64 cells, and the reason the scan exists.

**Symmetry: one H200** (job 564146, `bin/symmetry_gpu.sh`, the same scan
on CUDA, 16 host cores on the node for the comparison), million cell
updates per second per `SSPRK33` step:

| `N` | blocks | cells | `Float64` | `Float32` | ghost fill ÷ RHS (`Float64`) |
|---|---|---|---|---|---|
| 8 | 512 | 262144 | 126 | 125 | 51% |
| 8 | 32768 | 16.8M | 378 | 506 | 42% |
| 16 | 512 | 2.1M | 416 | 522 | 34% |
| 16 | 4096 | 16.8M | 546 | 735 | 29% |
| 16 | 32768 | 134M | 568 | 791 | 29% |
| 24 | 4096 | 56.6M | 624 | 802 | 22% |
| 32 | 64 | 2.1M | 480 | 592 | 24% |
| 32 | 512 | 16.8M | 657 | 932 | 17% |
| 32 | 4096 | 134M | 695 | **1006** | 15% |
| 48 | 512 | 56.6M | **715** | 981 | 12% |
| 64 | 64 | 16.8M | **715** | 953 | 11% |

- **About 11× the 64-core node at `Float64`**, block size for block size
  (657 against 48.6 at `32³ × 512`; 695 against 61.7 at `32³ × 4096`), and
  **49×** the GPU node's own 16 host cores on the step and on the RHS
  alike (25.5 ms against 1256 ms, 7.1 against 347). TreeWave measured 74×
  on the step and 36× on the RHS against the same 16 cores; the hydro RHS
  gains more than the wave equation's, as predicted, and the step less,
  because TreeWave's host step still carried OrdinaryDiffEq's serial stage
  arithmetic and this one does not.
- **The same shape as the CPU's, for a different reason.** Throughput rises
  with `N` because the ghost fill falls from half the RHS at `8³` to a
  tenth at `64³`; but on the device it also rises with the *number* of
  cells until the GPU is full — 2.1M cells is not (416–480), 16.8M nearly
  is (546–715). A device wants `N ≥ 32` and at least ten million cells per
  GPU. `Float32` buys 1.3–1.45× at the large sizes, short of the 2× that
  halving every byte would give; which kernel keeps it short was not
  measured.
- **What the device spends on TreeAMR.** `scatter!` is 15–25% of the
  device's RHS and the ghost fill 11–50%, and the schedule construction
  after a regrid costs 390 ms at 32768 blocks (6 ms at 512) — the same three
  upstream items the Metal table named, now with the sizes at which they
  matter. The integrator's stage arithmetic is 8% of a step (2.0 of 25.5 ms
  at `32³ × 512`), at the device's bandwidth.
- **The device reproduces the host.** `test/device_tests.jl` passes under
  `TREEHYDRO_TEST_BACKEND=cuda` (14 of 14): the tracked Sod tube at
  `Float32` builds the same mesh history in the same 138 steps with L1
  4.1725147e-3 against the host's 4.1725063e-3 (before step 12 moved the
  `Float32` run's last chunk end onto `t_end`) — 2e-6 relative, the device
  contracting to `fma` where the host does not, which is what the test's
  1% tolerance is for — and the static Sedov blast floors the same 1280
  owned cells and 128 ghost entries with the same shock radius. (Metal
  reproduced the host bit for bit; why the two devices differ there was
  not investigated.)
- The Sedov blast on the two-level `32³` mesh (960 blocks) runs at 539 M/s
  on the device, against 657 for the uniform wave at 512 blocks: the
  boundary hook and the floors cost the device about what they cost the
  host.

**The device tests, widened.** The file runs **every
driver the suite measures with** — `entropywave_errors`, `sod_errors`,
`sedov_static`, `evolve!` on the tube, the blast and through `kh_run` —
in `D = 1, 2, 3`, on uniform, static two-level and tracked meshes, with and
without the fixup, under both reset cadences, each against the same run on
the host. It is the drivers and not the suite's files that go on the
device, and deliberately: the files make their claims at `Float64`, which
Metal does not have, and read single cells on the host. On CUDA the file
runs at `Float64` as well, so there the device answers the suite's own
runs rather than their single-precision shadows. **Metal: 61 of 61, and
bit for bit** in everything except the shear layer. **H200 (job 564514):
124 of 124**, `Float32` and `Float64`, 4 m 23 for the file. Four findings:

- **Metal reproduces the host exactly wherever no transcendental function
  is involved**: every L1, drift, mesh history and floor count, the
  three-dimensional ones included. The shear layer differs at `4.1e-7` of
  `M` because its seeded `S_y` is `sin(4πx)`, and Metal's `Float32` `sin`
  differs from Julia's in the last bit on **42%** of arguments (4187 of
  10001 on `[0, 4π]`; `exp` on 30%). The initial states differ in `S_y`
  alone — 480 of 9216 entries, `1.8e-7` at worst — and nowhere else.
- **CUDA contracts, and at `Float64` that is invisible**: the tracked tube's
  L1 agrees to `2.4e-15` relative, the two-level entropy wave's to `6e-14`,
  `M(t)` to `3.1e-15` over every sample, every mesh history exactly. At
  `Float32` an *error norm* moves by up to **4.3e-5 of itself** (the
  two-level entropy wave, `1.0712811e-3` against `1.0712354e-3`) — not a
  defect but the relative noise `eps/err` of a difference of order-one
  states, which is why the file compares continuous results at
  `sqrt(eps(T))` and not at a few `eps`.
- **The host keeps planar symmetry exactly and CUDA does not**: across the
  two-dimensional tube the host's `S_y` total is `0.0` and the device's
  `1.5e-36` at `Float64` (the cells carry `Σ hᴰ|S_y| = 1.8e-11` at
  `Float32`). So step 4's claim that the planar tube has `S_y` *exactly*
  zero is a host claim; on CUDA it holds to roundoff of a quantity that is
  zero, which a drift bound with a zero scale cannot express — the file
  lends such a total the largest scale of the state.
- **The floor flag is not a device invariant, and the cells that differ are
  exactly the ones it cannot decide.** On the three-dimensional blast the
  owned cells the *reset* writes back agree exactly (8520 and 2856), while
  the RHS's owned floor hits and the ghost entries came back **23 and 4339
  against 48 and 4464** (`Float32`, `:step`) and **53 and 4441 against 25
  and 4301** (`Float64`, `:stage`). Every one of those differences lies
  inside the population whose recovered pressure is within **4 ulp** of
  `p_floor` — 48 owned cells and 240 ghost entries in both runs — and where
  that population is nearly empty (`Float64`, `:step`: 1 and 5) the counts
  are equal. These are cells the reset put *at* the floor, recovering a
  pressure a fraction of an ulp from it: step 8's finding that the flag is
  not idempotent, now with an `fma` deciding which way it falls. The file
  asserts exactly that, with `borderline_floor_cells` recounting the
  population from the final state (which reproduces the driver's own counts
  when run on the host). Metal, contracting nothing here, matched every
  count.

### Step 12 — precision

`test/type_tests.jl` runs four drivers —
the tracked tube in `D = 1` and `D = 2`, the static two-level blast and the
tracked blast — at `Float64`, `Float32` and `Float32x2`, and the entropy
wave at `Float32`; the measured table is under
[Precision](#precision). The step was the three things a change of type
shook out, none of which a `Float64` run could have shown.

- **`Float32` gave the two-dimensional tube one chunk too many.** `evolve!`
  counted its chunks as `ceilint(t_end / chunk)`, and at `Float32` the
  tube's `3//20 / 1//200` is `30.000002f0`: a 31st chunk ran from `30 ·
  chunk` — an ulp below `t_end` — to `t_end`, one step long, with a regrid
  of its own, so the `Float32` run's mesh history was one entry longer than
  the `Float64` run's and its step count one higher (432 against 431). The
  count is now `chunk_count`, IMEXRungeKutta's step-count rule applied to
  the regrid cadence — a quotient within a few ulp of an integer is that
  integer — and the last chunk ends at `t_end` exactly. **Not one `Float64`
  number moved**: the suite's 145 `@info` lines before and after are
  identical in every `Float64` line. Three `Float32` lines moved, all in
  the last digits and all for the same reason, a run that now ends *at*
  `t_end` rather than an ulp before it — which is why the device tests'
  tracked-tube L1 reads 4.172509e-3 where step 14 recorded 4.1725063e-3.
- **`Float32x2` needed `round(Int, ·)` gone from the floor counts.**
  `floor_hits` and `ghost_floor_hits` closed their sums of flags with
  `round(Int, x)`, which MultiFloats does not provide; they use `roundint`
  now, beside `ceilint` and `floorint` in `precision.jl`, and the entropy
  wave's step count went from `ceil(Int, ·)` to `ceilint` for the same
  hygiene. Bit-identical at every hardware float.
- **And the integrator's step count, upstream.** IMEXRungeKutta 1.2's
  `step_count` ended in `Int(n)`, the same missing method, so no
  `Float32x2` run got past `init`. That was reported upstream rather than
  worked around here, and fixed there: IMEXRungeKutta **1.3** supports
  MultiFloats as state and time type, and this package's compat bound is
  `1.3` for that reason.

Two properties of the software float, recorded because a test at
`Float32x2` has to allow for them and a test at a hardware float must not:
`tracking` on the tracked blast comes back as `1 − 3.6e-15` rather than
`1`, MultiFloats' division not being correctly rounded (TreeWave met the
same); and the static blast's momentum injections are `−5.8e-21` and
`−1.5e-19` (`S_x` and `S_y`) where every hardware float gives exactly zero, the pressure floors being symmetric only
to its rounding. Neither is a defect of the run. `Float32x2` is also not a
leak detector — MultiFloats promotes `Float64` *downward* — which is why
`Float32` carries the type assertions and `Float32x2` the claim that
nothing needs a hardware float at all.

### Checkpoint and restart, measured

The claims are all equalities, and `test/checkpoint_tests.jl` makes every
one of them in the gate tier (the `Float32x2` and `D = 2` restarts are not in
the quick tier, and the restart at another thread count is in
`test/threading_tests.jl`):

- **A chain of restarts is the uninterrupted run, bit for bit.** The
  tracked tube of step 7, shortened to ten chunks and run as ten one-chunk
  jobs (`max_walltime_seconds = 1e-9`, each restarting from
  `latest_checkpoint`), returns the uninterrupted run's state vector, leaf
  list, drift, scales, totals, floor counts, injection, step, chunk, regrid
  and pass counts, tracking, `λ` histories, block and buffer histories and
  L1 and L∞ errors, compared with `isequal` field by field, across a regrid
  that changed the mesh. The observer's calls over the chain, concatenated,
  are the uninterrupted run's — one call at `t = 0`, then one per chunk.
- **At `Float32x2`**, the same chain over four chunks, with the run state's
  reals stored as `(2, n)` matrices of `Float32` limbs.
- **In `D = 2` with the floors firing**: a tracked Sedov blast at
  `maxlevel_cap = 2` with `buffer = 0`, so that the shock reaches its
  coarse-fine faces — 328 owned resets, 152 ghost entries and a nonzero
  energy injection by `t = 1/50` — run as eight one-chunk jobs.
- **At another thread count**: that blast, checkpointed at chunk 4 of 8 at
  the suite's thread count and continued in a subprocess at the other, prints
  the uninterrupted run's digest character for character. Writing the
  checkpoint changes nothing about the run that writes it.
- **With a larger `t_end`**: the tube run to `1/50`, continued from its
  checkpoint at chunk 3 to `1/20`, is the run to `1/20`. A restart spelled
  `refine_tol = 0.08, chunk = 0.005` continues one written with `2//25` and
  `1//200`, the two being the same `Float64`s, and reports no criterion
  changed.

- **From a finished run.** The tube run to `1/50` — four chunks of `1/200`
  exactly — writes a checkpoint at its last chunk too, holding its own
  returned state and mesh, unregridded; continued from it to `1/20`, it is
  the run to `1/20`, bit for bit. A run to `7/400`, three and a half
  chunks, writes at chunks 1–3 only.
- **With another criterion.** The tube's mesh first moves at chunk 3's
  regrid, from 12 blocks to 16. Restarted from chunk 3's checkpoint with
  `coarsen_tol = 1/20` in place of `1/50`, the restart's first regrid —
  before its first step — leaves **14** blocks, and the run goes on with one
  regrid more to another L1 error in as many steps; with `buffer = 0`
  in place of the derived 7 cells, it records a margin of 0 at chunk 3 and
  refines nothing there (12 blocks). The histories up to the checkpoint
  are the uninterrupted run's, and `criterion_changed` names the field.

**The cost, on one run** (measured 2026-09-29, one thread, the development
machine, shared; not in the suite). The configuration is `README.md`'s
job-chain example: a Sedov blast in `D = 3`, `r₀ = 1/8`, `N = 8`, four roots
per dimension, `maxlevel_cap = 2`, `chunk = 1/600` to `t_end = 1/20` — 30
chunks, 1005 steps, 960 blocks growing to 2136, in 595 s. The checkpoint at
chunk 29 holds 2136 blocks of `8³` cells in five `Float64` variables, a
state of 43.7 MB; the file is **43.83 MB**, the forest, the provenance and
the plain data adding 0.2%. Best of five after one that compiles, through
`save_run` and `load_run`:

| filter | file | ratio | save, `sync = false` | save, `sync = true` | load |
|---|---|---|---|---|---|
| none | 43.83 MB | 1.00 | 8.8 ms (4.96 GB/s) | 17.3 ms (2.53 GB/s) | 57.2 ms (0.77 GB/s) |
| `Shuffle` + H5Zzstd `ZstdFilter(1)` | 27.65 MB | 1.58 | 177.5 ms (0.25 GB/s) | 191.3 ms (0.23 GB/s) | 104.5 ms (0.42 GB/s) |

H5Zzstd was added to a scratch environment for this, not to the package's
or the tests'. **A checkpoint is free at this size**: the durable write is
17 ms against a chunk of about 20 s, under a tenth of a percent even if one
were written every chunk, and the load, which includes building the forest,
the field set and the state vector, is 57 ms. The compression ratio is
**1.58**, not the 6× TreeAMR measured on its atmosphere-dominated blast: at
`t = 29/600` this blast has swept much of the box, and at cap 2 the
refined region is most of what is stored, so there is less uniform ambient
to compress — and the filter costs twenty times the save. So TreeAMR's
recommendation stands here too: **no filter**, unless the disk is what is
short. A restart from the filtered copy continued to `t_end` exactly as one
from the unfiltered file.

### Reflecting walls, measured

`test/reflecting_tests.jl` makes each claim in the quick tier, on the
shear layer under the mirrored seed to `t = 1/5` (`N = 8`, four roots, the
calibrated thresholds, `chunk = 1/200`, HLLC, minmod):

- **The half box is the full box's lower half, to roundoff and not bit for
  bit, and the reason is the full box.** The step counts, the chunk counts,
  the mesh (every lower-half block, level and extent) and the block count
  at every sample are equal exactly — `λ_max` and the indicator's
  references are maxima, which do not reassociate. The state is not: the
  worst difference over the four variables is **4.0e-15** on the uniform
  `32²` mesh after 120 steps and **7.5e-15** on the tracked cap-2 mesh after
  360, against roundoff bounds `8 eps · nsteps · max|U_v|` of 4.3e-13 and
  1.3e-12 in the density. The full box's own asymmetry — its lower half
  against its upper half mirrored — is **3.6e-15** and **6.4e-15**, the same
  size: the initial data is exactly symmetric (the seed is written to be),
  but HLLC's star state sums `A + X_L − X_R` in one order at a face and in
  another at its mirror image, and floating-point addition does not
  reassociate. So it is the *periodic* box that breaks the symmetry, by a
  few ulp per step, while the half box's mirrors are exact. `M(t)` agrees to
  4.2e-17 and 3.9e-16. A parity with a sign in the wrong slot would be an
  O(1) difference at the walls.
- **A wall conserves mass, `S_x` and energy** to the roundoff bound of the
  periodic case, on both meshes, and floors nothing. **`S_y` is not
  conserved and is not asserted**: the walls push on the gas with their
  pressures, which differ once the layer moves.
- **Every field set a run builds carries its parity** — `evolve!`'s `U`,
  the scratch primitives of the adaptation cycle, the problem's `P` and
  fluxes, the host copy — and a forest without a reflecting face gets
  `nothing`, so every other case builds exactly what it built before.
- **A restart of the half box is the uninterrupted run, bit for bit**, with
  the walls in the file's forest and in its recipe; a recipe written before
  the field existed is a version-1 file, which is refused — see [Checkpoint
  and restart](#checkpoint-and-restart) — and the test asserts the refusal
  (`test/checkpoint_tests.jl`).
- **On a device**, the half box through `kh_run` builds the host's mesh in
  the host's steps with `M(t)` at `sqrt(eps)` (`test/device_tests.jl`, the
  CPU standing in unless a device is named).

### The zoom showcase

`showcase/` makes a 1080p movie of the shear layer in
its reflecting half box, zooming through the refinement levels:

- level `ℓ` is allowed only in a box about the camera, sized for the largest
  view that needs it;
- the clock is slowed by the zoom factor, `dt/dτ = V₀/Z`, so pixel speeds
  stay fixed;
- the frames are sampled by TreeAMR's `interpolate` and written as files for
  a separate renderer.

Its loop is a second one on purpose. `evolve!` fixes `chunk` and
`maxlevel_cap` for a run, and the zoom needs both per chunk. The loop follows
`evolve!`'s order. `showcase/README.md` has the design, the commands and every
number.

The order it follows is: step, CFL recheck, observe, regrid, rebuild the
problem, `gather!`, `integ_prev = nothing`, `reset_atmosphere!`. The
window is sized for the zoom-out, not the zoom-in: level `ℓ` is allowed in
a box covering the *largest* view that needs it — twice the height of the
smallest — because the zoom-out reads the final mesh at every zoom, and a
box sized for the current view would leave its outer part at the level
below. The zoom-out stays centred on the anchor for the same reason; the
pan home happens at zoom 1, where the floor level covers the whole box.

**The pilot's finding decides what the movie can be.** The coarse pilot ran
at 128–256 finest cells across the view, levels 3 → 12 over nine doublings,
on the CPU, in 10–13 min, with no floor hit and exactly zero injection. It
zoomed into a braid and a vortex core of the `L = 1/160` layer at `t = 1.5`.
The Löhner criterion stopped asking for levels at **9** on the braid and at
**7** on the core. Beyond a zoom of about 64 the view is a smooth ramp.

- Under the slowed clock each level gets half the simulated time of the one
  before: level 9 appears at `t = 2.713`, 0.016 time units before the end.
- A contact smeared at one resolution does not re-steepen at the next, and
  strain thins a sheet only at an order-one rate. So no feature thinner than
  what level 9 resolved ever forms, and the criterion — correctly — refines
  nothing finer.
- The argument that makes the slowed clock self-similar is true of a
  disturbance *growing* on a sheet and false of the sheet *thinning*, and
  the thinning is what feeds each new level.

On the core, the diffused centre is a smooth extremum where `τ ∝ h²`: the
factor of 4 per level equals the criterion's 0.08/0.02 hysteresis band, and
level-8 blocks refine and coarsen on alternate frames.

**On the H200 (2026-09-29).**

- **The uncut run** (512–1024 cells across the view, levels 4 → 16) took
  24.8 min for 88328 steps. It also stopped creating levels at 9, reached at
  ×32; beyond that each frame cost 1–9 steps.
- **The cut run** stops the zoom at level 10, ×64. Its target is a secondary
  billow picked in the uncut run's frame at `t = 2.5947`: up to then the
  level windows cover the whole box, so the flow does not depend on the
  camera. The run took 20.0 min for 92621 steps and up to 9.9M cells. Every
  level kept pace with the view.
- Both runs had no floor hit and exactly zero injection.

So the slowed clock carries about **ten levels** of real detail at this
resolution, and a target that sits in the secondary structure is worth one
of them.

**The strain-matched clock (2026-09-30/10-01).** The fix is a clock that
does not slow with the zoom: one doubling per `ln 2/σ` of simulated time,
with the braid's strain `σ ≈ 4` measured on the pilot's checkpoints. A sheet
then thins as fast as the camera closes in.

- **The pilot** kept every level busy to ×512, against ×32 under the slowed
  clock. But the braid's stagnation point holds one straight contact.
- **At production resolution, aimed at a tertiary spiral** picked from a run's
  own frames, every level kept pace through eight doublings to level 12 at
  ×256.
- **The price.** The steps double per level: 1.1M steps and about 7 h on one
  H200 with a 2 s hold, 10.4 h with 5 s.
- **The camera.** It follows the mean gas velocity over the view rather than
  one tracer, which cut its swing 3.6×.

`showcase/README.md` has every run.

## Possible extensions

Not planned, listed because they are the obvious next questions:

- **Higher-order reconstruction** (the optional milestone H7). PPM or
  WENO-Z at `G = 3`, and the interface-order rule re-measured against it.
  Not planned, and not started: the package is complete at H6. Step 10's
  comparison with the paper's curves is the one measurement that points at
  it — at 128² this second-order scheme reaches about half the published
  `M(1.5)`, where the codes on the reference are piecewise-parabolic or
  sixth-order.
- **A criterion that produces a Sedov *shell* rather than a disk**
  (measured, and deliberately not built). The Löhner indicator on
  `ρ` fires throughout the blast's interior, correctly — the similarity
  solution's `G(λ) ∼ λ^{D/(γ−1)}` is a steep, under-resolved ramp and not a
  flat bubble — so the refined region is a growing disk and the block count
  rises monotonically. Getting a shell means telling the criterion that a
  monotone ramp behind a shock does not need resolving, which a
  second-difference indicator cannot be told; it wants a different
  criterion (a shock detector, or a relative-amplitude threshold on the
  second difference) and a calibration of its own. The disk still tracks
  the blast and still saves cells, so this is an economy rather than a
  defect.
- **A limited, positivity-preserving prolongation** — `p = 3` accuracy with
  `p = 1`'s floor count. [Step 9](#step-9--the-sedov-blast) put a number on
  what it would buy: on a strong shock crossing a coarse-fine face,
  `p = 1` floors nothing where `p = 3` floors 4136 owned cells and 40 ghost
  entries, and costs 0.47% of L1 for it. It is not a fixed-weight
  tensor-product stencil, so it is an upstream request rather than a
  keyword; it is still not made, because the repairs `p = 3` needs are ones
  the reset makes correctly and accounts for exactly.
- The Sedov radial profile *at a given radius*, making the radial-scatter
  figure quantitative. The parametric profile `(λ, G, V, Z)` came for free
  with the energy integral and is in `sedov_profile`; what is missing is the
  inversion `λ ↦ V`, which is a root find nothing in the acceptance needs.
- Positivity-preserving flux limiting (Zhang–Shu, Hu–Adams–Shu), the
  conservative complement to the atmosphere reset; see
  [Floors and the atmosphere](#floors-and-the-atmosphere) for why it is
  a complement and not a replacement, and for its interaction with the
  coarse-fine fixup.
- **Upstream, from [Step 14](#step-14--the-benchmark-and-the-device)'s
  tables** (TreeAMR's, and listed here because this package measured them):
  `scatter!` runs one entry per work item and is 1.8 ns per entry on the
  host against 0.16 for a `copyto!`, and 15–25% of an H200's RHS; the ghost
  fill is 30% of the RHS at `16³` blocks on every backend; and the schedule
  construction after a regrid is 390 ms at 32768 blocks on an H200 against
  a few on the host. A per-cell kernel that vectorized across `i` on the
  CPU would be worth another 2× on the divergence (0.69 ms against 1.38),
  which is `map_blocks!`'s contract to change or not.
- **HLLC on the entropy wave and on Sod.** Both were named as the place
  HLLC would first be measured — "the HLLE/HLLC comparison has its first
  number here" and Sod's `:mc` rate of 0.945 as "the number to beat" — and
  neither was run: the comparison was made where it decides something, on
  the shear layer, and there it is not close. Every entropy-wave and Sod
  number in this file is HLLE's.
- **A 3D Sedov render in `bin/`.** The Sedov viewer is `D = 2` only,
  because a 3D render needs a midplane slice, and nothing asked for one.
- **An observation recorded and not investigated**: which kernel keeps
  `Float32` on the H200 at 1.3–1.45× of `Float64` rather than the 2× that
  halving every byte would give
  ([Step 14](#step-14--the-benchmark-and-the-device), "Symmetry: one
  H200"). It does not move a claim, and rests on one job.
- The 2D Sedov in a quadrant, which would need only its case — reflecting
  low faces, the ambient Dirichlet hook on the high ones.
- The isentropic vortex, a second exact smooth solution in 2D that is
  stationary and would isolate the limiter's clipping from advection.
- The next package: constrained-transport MHD, which is where the
  several-set state vector and the divergence-preserving prolongation
  become necessary and where every method chosen here is meant to carry
  over.

## Open questions

**Nothing is open.** The one question this package was expected to take
upstream — a limited, positivity-preserving prolongation — was measured
and not made, with its price recorded; it, and every other thing measured
and not built, is under [Possible extensions](#possible-extensions). The
questions that were once open, and the decisions taken in review, are in
[HISTORY.md](HISTORY.md#open-questions).
