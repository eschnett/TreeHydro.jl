# The `mpiexec` job of the MPI test (added 2026-10-02), as a helper rather
# than a test: `mpi_tests.jl` includes it. TreeAMR's `test/mpi_jobs.jl` is
# the pattern.
#
# The job runs `mpi_workload.jl` under `mpiexec -n 3` and is
# compilation-bound — about 80 s of wall clock on the laptop, most of it
# three ranks compiling the drivers. Its three ranks count against the
# core budget while the test process waits for them, which is why
# `mpi_tests.jl` is a file that spawns (`test/test_groups.jl`).

using MPI: MPI

const MPI_WORKLOAD = joinpath(@__DIR__, "mpi_workload.jl")

# The workload under `mpiexec -n 3`, started and not waited for. The
# command is built from `MPI.mpiexec()` with its environment set on it:
# interpolating `mpiexec()` into a larger command drops the library paths
# it carries (TreeAMR's finding). The *active* project, not `test/`: under
# `Pkg.test` the tests run in a sandbox.
function launch_mpi_workload(; timeout=1800)
    out = mktempdir()
    mpi = MPI.mpiexec()
    project = Base.active_project()
    cmd = `$mpi -n 3 $(Base.julia_cmd()) --threads=1 --project=$project
           $MPI_WORKLOAD $out`
    err = IOBuffer()
    proc = run(pipeline(setenv(cmd, mpi.env); stdout=devnull, stderr=err); wait=false)
    return (; proc, out, err, start=time(), timeout)
end

# The job's four files of lines, with the deadline from its start: a rank
# waiting for a message never sent would otherwise hang the suite.
function finish_mpi_workload(job)
    (; proc, out, err, start, timeout) = job
    left = max(1.0, timeout - (time() - start))
    if timedwait(() -> process_exited(proc), left) !== :ok
        kill(proc)
        error("the MPI workload did not finish in $timeout s; its stderr:\n" *
              String(take!(err)))
    end
    success(proc) || error("the MPI workload failed; its stderr:\n" *
                           String(take!(err)))
    return Dict(n => readlines(joinpath(out, "n$n.txt")) for n in 0:3)
end
