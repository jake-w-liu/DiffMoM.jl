# Full scientific, native-reference, stress and regression validation.
# Run: julia --project=. --startup-file=no -e 'using Pkg; Pkg.test(test_args=["full"])'
# Sequential processes release compiler state between groups. All groups run,
# and a failed group makes Pkg.test fail at the end. The success banner is
# printed only if every group passed.
include("full_reference_files.jl")

function run_full_validation_group(files)
    worker = joinpath(@__DIR__, "full_validation_worker.jl")
    project = dirname(Base.active_project())
    run(`$(Base.julia_cmd()) --startup-file=no --project=$project
         --threads=$(Threads.nthreads()) --heap-size-hint=1G $worker $files`)
end

shard=parse(Int,get(ENV,"DIFFMOM_FULL_SHARD","1"))
shards=parse(Int,get(ENV,"DIFFMOM_FULL_SHARDS","1"))
groups=full_reference_groups()
1<=shard<=shards<=length(groups) || throw(ArgumentError("invalid full-validation shard selection"))
# The quality checks concern the whole package, so one shard runs them.
shard==1 && include("test_quality.jl")
failed_groups=Int[]
group_times=String[]
for (index,files) in enumerate(groups)
    mod(index-1,shards)+1==shard || continue
    println("\nFull validation group $index/$(length(groups)), shard $shard/$shards")
    start=time()
    try
        run_full_validation_group(files)
    catch err
        err isa ProcessFailedException || rethrow()
        push!(failed_groups,index)
        println("Full validation group $index FAILED")
    end
    push!(group_times,"group $index: $(round((time()-start)/60;digits=1)) min")
end
# Everyone can read the notices of a run, but only signed-in users its log.
get(ENV,"GITHUB_ACTIONS","false")=="true" &&
    println("::notice::",join(group_times,", "))
isempty(failed_groups) ||
    error("full-validation groups failed: ",join(failed_groups,", "))
println(shards==1 ? "\nFULL VALIDATION PASSED" : "\nFULL VALIDATION SHARD $shard/$shards PASSED")
