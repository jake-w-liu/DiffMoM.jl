# Each full-validation group owns a fresh process and releases its compiler state.
using LinearAlgebra, SparseArrays, StaticArrays, Statistics, Random, Test
using SpecialFunctions: erfc, sphericalbesselj, sphericalbessely
using CSV, DataFrames, DiffMoM

files = copy(ARGS)
empty!(ARGS)
include("report_failures.jl")
# One test set per file, so that one run reports the failures of all files.
report_failures() do
    @testset "Full validation group" begin
        for file in files
            println("\nFull validation file: ", file)
            @testset "$file" begin
                include(joinpath(@__DIR__, file))
            end
        end
    end
end
println("Full validation group passed; peak RSS bytes: ", Sys.maxrss())
