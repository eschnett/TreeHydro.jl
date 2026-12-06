# The test suite (TreeAMR's TESTING.md has the rules; "Testing" in CODE.md
# what is in which tier). With no arguments it runs the files of this
# run's tier, `TREEHYDRO_TEST_TIER` (`quick` unless set; `gate`, `full`),
# split over as many processes as the core budget allows,
# `TREE_TEST_CORES` (3 unless set), holding the machine-wide test lock.
# With test file names as arguments it runs those, in this process:
#
#     julia --project=test test/runtests.jl sod_tests driver_tests
#
# which is also how each process of the suite is started. `--plain` and
# `--subprocesses` narrow the suite to the files that start no subprocess
# of their own, or to the two that do (the thread-independence test, with
# the restart at another thread count, and the MPI test): the two halves CI
# runs as two jobs. `TREE_TEST_VERBOSE=1` prints every testset's time.
#
# The suite is expected to pass, with identical numbers, at any thread
# count. `Pkg.test` does not inherit `-t`, so the thread count has to be
# passed explicitly (`CLAUDE.md`).
#
# The one thing CI must not turn on under threads is code coverage. Julia
# implements a coverage hit as an atomic increment of one counter per
# source line, and threads running the same kernel contend on the same
# cache line, which costs a factor of 100 on the two-dimensional runs here
# ("Testing" in `CODE.md`).
#
# The shared test code, `TreeTests`, comes from the TreeAMR this suite
# tests against, which ships its `test/` directory.

using Test
using TreeAMR

include(joinpath(pkgdir(TreeAMR), "test", "shared", "TreeTests.jl"))
using .TreeTests

const TIER = set_tier!("TreeHydro")
include("test_groups.jl")

const VERBOSE = get(ENV, "TREE_TEST_VERBOSE", "") == "1"

const START = time()
const PASSED = Ref(false)

const OPTIONS = filter(startswith("--"), ARGS)
const NAMED = filter(!startswith("--"), ARGS)
issubset(OPTIONS, ("--plain", "--subprocesses")) ||
    throw(ArgumentError("the options are --plain (the files that start no subprocess) " *
                        "and --subprocesses (the two that do); got " *
                        join(OPTIONS, " ")))

# The top-level constants the test and helper files define, and the files
# that define each: every process includes its helpers and its test files
# into one module, so a name defined in two of them is one name. Julia
# quietly allows a `const` to be redefined, so a collision passes every
# run, the second file's value replacing the first's — which is how the
# blast's `TRACKED_1D` reached `main` in step 10. Read from the source
# text, before anything is included.
function duplicated_constants(dir)
    files = [filter(endswith("_tests.jl"), readdir(dir));
             joinpath.("helpers", readdir(joinpath(dir, "helpers")))]
    defined = Dict{String,Vector{String}}()
    for f in files, line in eachline(joinpath(dir, f))
        m = match(r"^const\s+([^\s=]+)", line)
        m === nothing && continue
        push!(get!(defined, m.captures[1], String[]), f)
    end
    return sort([name => fs for (name, fs) in defined if length(fs) > 1])
end

if isempty(NAMED)
    # The suite: this process starts the others and waits for them.
    const PLAN = suite_plan(filter(f -> f.spawns ? !("--plain" in OPTIONS) :
                                        !("--subprocesses" in OPTIONS),
                                   tier_files(TEST_FILES));
                            spawning_cores=SPAWNING_CORES, group_seconds=GROUP_SECONDS)
    const NPROCESSES = suite_processes(PLAN)
    @info "Running the $TIER tier of the tests in $(length(PLAN.groups)) process(es) " *
          "of $(PLAN.threads) thread(s), on a budget of $(PLAN.budget) cores"
    try
        with_test_lock() do
            @testset "TreeHydro.jl" begin
                @testset "Every test file is in a tier" begin
                    # A file that `TEST_FILES` does not name runs in no
                    # tier, and nothing else would notice.
                    @test isempty(unlisted_test_files(TEST_FILES, @__DIR__))
                end
                @testset "No two test files define the same top-level constant" begin
                    # Checked here, once, since a group's files share a
                    # module whichever way the suite is split; it is the
                    # only thing that catches it.
                    duplicates = duplicated_constants(@__DIR__)
                    @test isempty(duplicates)
                    isempty(duplicates) || @info "duplicated top-level constants" duplicates
                end
                run_suite(PLAN, @__FILE__)
            end
        end
        PASSED[] = true
    finally
        report_left_out(; files=left_out_files(TEST_FILES))
        println("\nAt most $NPROCESSES test process(es) at a time.")
        report_outcome("TreeHydro", PASSED[], time() - START)
    end
else
    foreach(f -> include(joinpath(@__DIR__, f)), TEST_HELPERS)

    const SELECTED = selected_test_files(TEST_FILES, NAMED)
    @info "Running $(length(SELECTED)) test file(s) in the $TIER tier on " *
          "$(Threads.nthreads()) thread(s)"

    try
        with_test_lock() do
            @testset verbose = VERBOSE "TreeHydro.jl" begin
                for file in SELECTED
                    timed(file) do
                        include("$file.jl")
                    end
                end
            end
        end
        PASSED[] = true
    finally
        report_times()
        report_left_out()
        report_outcome("TreeHydro", PASSED[], time() - START)
    end
end
