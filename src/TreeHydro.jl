"""
    TreeHydro

Newtonian ideal hydrodynamics with a high-resolution shock-capturing
finite-volume scheme, as the *conservative* sample application for
[TreeAMR](https://github.com/eschnett/TreeAMR.jl):

    ∂ₜ ρ   + ∂_d (ρ v_d)             = 0
    ∂ₜ S_i + ∂_d (S_i v_d + p δ_id)  = 0
    ∂ₜ E   + ∂_d ((E + p) v_d)       = 0

TreeAMR supplies the mesh and contains no physics.
[TreeWave](https://github.com/eschnett/TreeWave.jl) shows that mesh under
a second-order finite-difference scheme, which needs nothing special at a
coarse-fine face; this package shows it under a finite-volume scheme,
which needs everything TreeAMR's M8 milestone added — the conservative
operator family, per-field-set ghost widths, ghost-free face-centered
flux fields, and the interface flux restriction that makes the scheme
conserve across refinement boundaries.

Every numerical method here is chosen to have a direct counterpart in a
relativistic MHD code, which is what the package rehearses: primitive
recovery as an explicit fallible step, an atmosphere reset, HLL-family
fluxes, MUSCL reconstruction of primitives, SSPRK33 in time. Methods that
only work for Newtonian hydrodynamics are avoided even where they would be
better here.

Every driver takes the floating-point type it computes in as a leading
positional argument and the KernelAbstractions backend it runs on as a
keyword, so the same study runs at `Float32` on a device as at `Float64`
on the host, and the answer is bit-identical at any thread count.

*Status: complete — milestones H0 to H6 done. The
scheme runs and conserves
on a mesh that follows the solution: the equation of state, the two state
conversions and the floors, the MUSCL reconstruction with its three
limiters, the three Riemann solvers, the seven-step right-hand side with its
three kernels, SSPRK33 in time with the atmosphere reset in its limiter
hook, the interface flux restriction that makes
a coarse-fine face conserve, the Löhner refinement criterion with its
calibrated thresholds, and the one chunked evolve-and-regrid driver that a
case is data for — with the entropy wave measuring second order and
conservation to roundoff, Sod's shock tube tracked against the exact
Riemann solution through the Dirichlet boundary hook, the Sedov blast
expanding as its similarity law says it must in one, two and three
dimensions, firing the pressure floor where a strong shock crosses a
coarse-fine face and running the boundary hook where two Dirichlet faces
meet, and McNally's Kelvin–Helmholtz shear layer growing at a rate below
both incompressible bounds on a mesh that follows a feature which grows
rather than travels — and the viewers in `bin/` drawing the last three of
those, rendered in CI on every push. Every run is bit-identical at any
thread count, reproduces the host on Metal and CUDA, and builds the same
mesh and floors the same cells at `Float32` and `Float32x2` as at
`Float64`. And since 2026-09-29 a run writes checkpoints and restarts from
them through TreeIOHDF5, TreeAMR's checkpoint package, bit-identically.*

See `CODE.md` in the package root for the design document — what each
piece is for, why it is that way, and every measured number.
"""
module TreeHydro

using TreeAMR
# TreeAMR's checkpoints: `save_checkpoint` and `load_checkpoint`, which TreeAMR
# 0.2 moved out of its HDF5 extension into this companion package.
using TreeIOHDF5

using KernelAbstractions: Backend, CPU, allocate, get_backend, synchronize
using KernelAbstractions: @kernel, @index, @Const
# Imported under a prefix: `SSPRK33`, `init` and `solve!` are names a
# reader knows from OrdinaryDiffEq and CommonSolve, and `IRK.` says which
# integrator is meant.
import IMEXRungeKutta as IRK

# Devices
export hostcopy

# Floors and the atmosphere: the two rules, the reset of the conserved
# state that applies them from the integrator's limiter hook, and the
# host-side record of what it injected
export Floors, apply_floors
export ResetAccounting, reset_atmosphere!

# Equation of state and the two state conversions
export EquationOfState, IdealGas
export pressure, internal_energy, soundspeed
export statedims, density, velocity, momentum, pressure_of, energy
export prim2con, con2prim

# Reconstruction
export slope, face_states

# The physical flux and the three approximate Riemann solvers
export physical_flux, signal_speed, riemann_flux

# The right-hand side and what a driver needs around it, and the parity of
# each field set's variables across a reflecting face
export HydroProblem, hydro_rhs!, update_primitives!
export state_parity, flux_parity
export max_signal_speed, floor_hits, ghost_floor_hits, hydro_dt
export conserved_totals, conserved_scales, hydro_solve!
export forest_levels, convergence_rate

# The refinement criterion: the indicator, its two global references, the
# flag vector `regrid!` takes, and the buffer width around what fired
export lohner, cell_tau, indicator_scales, hydro_flags, refinement_buffer

# The driver: a case as data, the one evolve-and-regrid loop, the uniform
# reference it is judged against, and the three measurements around them
export HydroCase, evolve!, uniform_run
export check_cfl, tracked_share, reduce_to_grid, l1_difference

# Checkpoint and restart: the one helper a job script needs beside `evolve!`'s
# keywords, the newest checkpoint of a prefix or `nothing`
export latest_checkpoint

# The entropy wave: the mesh, the exact cell averages, the study
export EntropyWave, hydro_forest
export fill_entropywave_averages!, entropywave_reference, entropywave_errors

# The exact Riemann solution: the shock tube's reference, and not a flux
export ExactRiemann, exact_riemann, sample

# Sod's shock tube: the case, its Dirichlet boundary, the study
export SodTube, sod_initial, sod_conserved, sod_boundary
export sod_forest, sod_reference, assert_no_arrival, sod_errors

# The Sedov–Taylor similarity law: the blast's reference, and not a method
export SedovSimilarity, sedov_alpha, sedov_exponent, sedov_radius
export sedov_profile, exponent_fit

# The Sedov blast: the case, its Dirichlet boundary on every face, and the
# three things a run of it is read for
export SedovBlast, sedov_state, ambient_state, sedov_initial, sedov_conserved
export sedov_boundary, sedov_forest, sedov_similarity
export measured_E₀, shock_radius, peak_compression, sedov_static

# The Kelvin–Helmholtz shear layer: the case, McNally's two diagnostics, the
# fit over the linear phase, and the two runs the comparison is made of
export KelvinHelmholtz, kh_state, kh_initial, kh_conserved
export mode_amplitude, max_y_kinetic_energy, growth_rate
export kh_run, kh_uniform

# Where a step's time goes: the phase table and the end-to-end driver run
# that `bin/benchmark.jl` formats
export benchmark_phases, benchmark_driver

include("precision.jl")
include("device.jl")
# What a run over MPI must make global itself, beside what TreeAMR does:
# the cross-rank step of the numbers this package combines on the host, and
# the agreement of decisions a rank's own clock or file system would take
# alone. Before everything that reduces.
include("distributed.jl")
# `floors.jl` before `eos.jl`: `con2prim` takes a `Floors` and says so in
# its signature, and a signature is evaluated where the method is defined.
# The reverse dependency — `apply_floors` reading a state through the
# accessors `eos.jl` defines — is resolved when it is called, not when it
# is compiled.
include("floors.jl")
include("eos.jl")
# The two halves of the flux kernel of step 3, in the order it calls them:
# `face_states` builds the pair of primitive states at a face, and
# `riemann_flux` turns that pair into the flux through it.
include("reconstruction.jl")
include("riemann.jl")
# The right-hand side that calls all of the above over a mesh, and the
# first case to run on it.
include("evolution.jl")
# The time integrator around that right-hand side: IMEXRungeKutta's
# `SSPRK33` with its stage arithmetic by block owner and the atmosphere reset
# in its two limiter hooks.
include("stepping.jl")
# The refinement criterion reads the primitive set a `HydroProblem` holds
# and takes the problem itself, so it follows the file that defines one.
# It is the mesh's other half of the driver, and nothing in the cases
# below needs it.
include("refinement.jl")
# The one time-stepping loop, and the case struct that is its only
# argument. It follows the criterion because it calls it, and precedes the
# cases because each of them constructs a `HydroCase` of its own — which is
# the direction the dependency has to run if the driver is to know nothing
# case-specific.
include("driver.jl")
# What `evolve!` writes at a chunk boundary and reads back on a restart: the
# recipe, the run state, the file names and their rotation, all over TreeIOHDF5's
# `save_checkpoint` and `load_checkpoint`. After the driver, because its
# recipe reads a `HydroCase` and says so in its signature; `evolve!` reaches
# it only when it runs, which is resolved then and not when it is compiled.
include("checkpoint.jl")
include("entropywave.jl")
# The shock tube and the host `Float64` reference it is judged against. The
# solver comes first because the case reads it: `λ` and the reference both
# come out of one `ExactRiemann`.
include("exact_riemann.jl")
include("sod.jl")
# The blast and the similarity law it is judged against, in the same order and
# for the same reason: the case reads the reference — `λ`'s bound, the arrival
# check and the exponent all come out of one `SedovSimilarity`.
include("sedov_reference.jl")
include("sedov.jl")
# The shear layer, last, because it is the only case with no reference of its
# own: the uniform fine run of this code is what it is judged against, so it
# needs the driver and nothing else, and it is the case the viewers of step 11
# are written for.
include("kelvinhelmholtz.jl")
# The benchmark, after every case, because it builds the entropy wave's and
# the blast's meshes and runs the blast through the driver.
include("benchmark.jl")

end # module TreeHydro
