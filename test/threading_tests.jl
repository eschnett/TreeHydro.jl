# Thread-count independence (step 13, H6b).
#
# There is no switch to test. TreeAMR's kernels and host-side passes thread
# themselves and place every block on the thread that owns it; the
# integrator's stage arithmetic follows the same ownership; and this package
# adds no threaded loop of its own. What has to be guarded is the
# *invariant* that makes that safe to rely on — the answer does not move
# when the thread count does, to the last bit — because nothing else in the
# suite would notice if it did (`CODE.md`, "Multi-threading"; `CLAUDE.md`,
# "Never thread anything a TreeAMR callback can reach").
#
# Every assertion here is exact equality, never `≈`. Roundoff-level
# agreement is what a *reassociated* sum gives, and a reassociated sum is
# exactly the bug.

include("thread_workload.jl")
include("restart_workload.jl")

@testset "A run is bit-identical across thread counts" begin
    # The acceptance test. The thread count is a command-line argument to
    # Julia and cannot be changed from inside a running session, so the
    # comparison is against a subprocess started at a different count. A
    # reduction partitioned by thread rather than by block, or a stage
    # combination written from a thread other than the block's owner with a
    # different association, would pass every other test in this suite and
    # fail here.
    reference = thread_digests()
    # Sod: the setup and four chunks, then its summary; the shear layer:
    # the setup and three chunks, then its summary; the blast's one line.
    @test length(reference) == 5 + 1 + 4 + 1 + 1
    # A run that regridded, and a run in which the floors fired — without
    # both, the digests would be a claim about a quiet static mesh.
    @test !occursin("regrids=0", reference[6])
    @test !occursin("resets=0", reference[end])

    # The other thread count is sized by the core budget, not by the
    # machine: this process only waits while the subprocess runs, so the
    # subprocess may keep the budget busy, up to four threads
    # (`SPAWNING_CORES` in `test_groups.jl`), and at least two.
    other = Threads.nthreads() == 1 ? clamp(core_budget(), 2, 4) : 1
    script = joinpath(@__DIR__, "thread_workload.jl")
    # The *active* project, not `test/`: under `Pkg.test` the tests run in a
    # sandbox and `test/Project.toml` has no manifest of its own.
    project = Base.active_project()
    out = read(`$(Base.julia_cmd()) --threads=$other --project=$project $script`,
               String)
    lines = split(chomp(out), '\n')
    @test lines == reference
    # Said line by line where they differ, so that a failure names the run
    # and the chunk rather than two long outputs.
    for (a, b) in zip(lines, reference)
        a == b || @info "digest differs at $other thread(s)" subprocess = a here = b
    end
end

# Moved here from `checkpoint_tests.jl`, so that the files that start a
# subprocess are this one and `mpi_tests.jl` ("Testing" in `CODE.md`). The
# gate tier's: the quick tier keeps the restart (`checkpoint_tests.jl`) and
# the thread-count independence (above) at their cheapest, and this is
# their product, a second two-dimensional blast and a second subprocess.
@tier :gate @testset "A restart at another thread count is the uninterrupted run" begin
    # Guards a continuation that depends on the thread count — a load placed
    # differently, a schedule rebuilt in another order — which no in-process
    # test can see. The subprocess restarts from this process's file, and
    # its digest must be this process's uninterrupted run's, character for
    # character.
    ref = restart_run()
    prefix = joinpath(mktempdir(), "sedov")
    r = restart_run(; checkpoint_path_prefix=prefix, checkpoint_every_chunks=4,
                    checkpoint_sync_to_disk=false)
    # Writing a checkpoint changes nothing about the run that writes it.
    @test restart_lines(r) == restart_lines(ref)
    # Chunks 4 and 8, the last on a chunk boundary; the subprocess continues
    # from the first.
    @test length(r.checkpoints_written) == 2
    file = first(r.checkpoints_written)
    # The other thread count is sized by the core budget, not by the
    # machine: this process only waits while the subprocess runs, so the
    # subprocess may keep the budget busy, up to four threads
    # (`SPAWNING_CORES` in `test_groups.jl`), and at least two.
    other = Threads.nthreads() == 1 ? clamp(core_budget(), 2, 4) : 1
    script = joinpath(@__DIR__, "restart_workload.jl")
    project = Base.active_project()
    out = read(`$(Base.julia_cmd()) --threads=$other --project=$project $script $file`,
               String)
    lines = split(chomp(out), '\n')
    @test lines == restart_lines(ref)
    for (a, b) in zip(lines, restart_lines(ref))
        a == b || @info "restart differs at $other thread(s)" subprocess = a here = b
    end
end
