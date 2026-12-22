# Pkg.test() runs the focused suite; test_args=["full"] runs reference validation.
# Names of test files run only these files, for example
# Pkg.test(test_args=["test_gap_sources.jl"]).
using Test
include("report_failures.jl")

if isempty(ARGS)
    # The outer test set collects the failures of all files.
    report_failures() do
        @testset "Focused suite" begin
            include("focused_suite.jl")
        end
    end
elseif ARGS == ["full"]
    include("full_validation.jl")
elseif all(name -> occursin(r"^test_\w+\.jl$", name) && isfile(joinpath(@__DIR__, name)), ARGS)
    run(`$(Base.julia_cmd()) --startup-file=no --project=$(dirname(Base.active_project()))
         --threads=$(Threads.nthreads()) $(joinpath(@__DIR__, "full_validation_worker.jl")) $ARGS`)
else
    throw(ArgumentError(
        "use no argument, \"full\", or names of files in the test folder"))
end
