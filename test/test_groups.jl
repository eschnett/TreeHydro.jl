# The test files and the tier of each ("Testing" in CODE.md, TreeAMR's
# TESTING.md for the rules). Every test file runs on its own after the
# helper files, so any split of them over processes is a correct one: the
# weights below only balance it. The split itself is the shared module's
# (`suite_plan` in TreeAMR's `test/shared/TreeTests.jl`).

# The helper files every test process includes: the packages every test
# file uses, and what more than one test file builds on.
const TEST_HELPERS = ["helpers/common.jl"]

# Every test file in the order a single process runs them, each a
# `testfile`: its seconds at one thread, the first tier that runs it, and
# whether it starts subprocesses of its own. Every file is in the quick
# tier, and leaves testsets and instances to the gate (`@tier`,
# `@tier_each`; "Testing" in `CODE.md` says which). The seconds are each
# file's quick tier alone on the laptop (no forced bounds checks, three at
# a time, 2026-12-06); they need refreshing only when the groups come out
# badly unbalanced.
const TEST_FILES = [testfile("precision_tests", 3),
                    testfile("prerequisite_tests", 6),
                    testfile("eos_tests", 6),
                    testfile("riemann_tests", 10),
                    testfile("evolution_tests", 17),
                    testfile("reset_tests", 24),
                    testfile("stepping_tests", 22),
                    testfile("entropywave_tests", 15),
                    testfile("exact_riemann_tests", 3),
                    testfile("sod_tests", 21),
                    testfile("interface_tests", 20),
                    testfile("refinement_tests", 22),
                    testfile("driver_tests", 42),
                    testfile("sedov_tests", 47),
                    testfile("kelvinhelmholtz_tests", 55),
                    testfile("reflecting_tests", 18),
                    testfile("type_tests", 72),
                    testfile("device_tests", 31),
                    testfile("checkpoint_tests", 54),
                    testfile("threading_tests", 53; spawns=true),
                    testfile("mpi_tests", 65; spawns=true)]

# The cores set aside for the process that runs the two files that spawn,
# where it runs beside the groups: the thread-independence test's
# subprocess of up to four threads, or the MPI test's three ranks, one
# after the other, while that process waits.
const SPAWNING_CORES = 4
# A group lighter than this is not worth a process of its own, which
# pays the shared compilation again.
const GROUP_SECONDS = 30
