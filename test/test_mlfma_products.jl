using Test, LinearAlgebra, Random, SparseArrays

@testset "Level transitions keep the spherical harmonics of low degree" begin
    # (c⋅k̂)^l is a spherical harmonic of degree l if c⋅c = 0. This c mixes all
    # azimuthal orders.
    c = [1.0, 2.0, 2.0] / 3 + im * [2.0, 1.0, -2.0] / 3
    harmonics(sampling, degrees) =
        [sum(c .* sampling.khat[:, q])^l for l in degrees, q in 1:sampling.npts]
    child, parent = DiffMoM.make_sphere_sampling(5), DiffMoM.make_sphere_sampling(9)
    rng = Xoshiro(81)
    for (source, target) in ((parent, child), (child, parent))
        filters = DiffMoM._build_disagg_filters_all_m(source, target, 5)
        scratch = DiffMoM.DisaggFilterScratch(source, target, length(filters) - 1)
        filtered = zeros(ComplexF64, 4, target.npts)
        kept = (0, 2, 4, 5)
        DiffMoM._apply_disagg_filter!(filtered, harmonics(source, kept), filters, scratch)
        @test filtered ≈ harmonics(target, kept) rtol=1e-12
        if source === parent
            DiffMoM._apply_disagg_filter!(filtered, harmonics(source, 6:9), filters, scratch)
            @test maximum(abs, filtered) < 1e-12
        end
        x, y = randn(rng, ComplexF64, 4, source.npts), randn(rng, ComplexF64, 4, target.npts)
        back = zeros(ComplexF64, 4, source.npts)
        DiffMoM._apply_disagg_filter!(filtered, x, filters, scratch)
        DiffMoM._apply_disagg_filter_adjoint!(back, y, filters, scratch)
        for component in 1:4
            @test dot(y[component, :], filtered[component, :]) ≈
                  dot(back[component, :], x[component, :]) rtol=1e-12
        end
    end
end

@testset "Multilevel products agree with the dense matrix" begin
    rng = Xoshiro(82)
    # A strip of four wavelengths with five levels, and a plate of two wavelengths
    for (mesh, leaf_lambda, error) in ((make_rect_plate(4.0, 0.5, 32, 4), 0.25, 2e-3),
                                       (make_rect_plate(2.0, 2.0, 14, 14), 0.5, 1e-4))
        rwg = build_rwg(mesh)
        A = build_mlfma_operator(mesh, rwg, 2pi; leaf_lambda)
        Z = assemble_Z_efie(mesh, rwg, 2pi)
        x, y = randn(rng, ComplexF64, rwg.nedges), randn(rng, ComplexF64, rwg.nedges)
        # Buffers of the levels above the coarsest translation are not used.
        idle = findfirst(plan -> !isempty(plan.src_idx), A.trans_plans) - 1
        foreach(buffer -> fill!(buffer, NaN), Iterators.flatten(A.workspace.agg[1:idle]))
        @test A * x ≈ Z * x rtol=error
        @test A' * y ≈ Z' * y rtol=error
        @test dot(y, A * x) ≈ dot(A' * y, x) rtol=1e-12
        @test all(buffer -> all(isnan, buffer), Iterators.flatten(A.workspace.agg[1:idle]))
        # The limit of the setup covers what the operator keeps.
        estimate = DiffMoM._estimated_mlfma_setup_bytes(
            A.octree, [sampling.L for sampling in A.samplings], rwg.nedges)
        @test Base.summarysize(A) - Base.summarysize(A.Z_near) <= estimate
    end
end

# Threads are used above 1000 unknowns.
@testset "Products of a cube with any number of tasks: $formulation" for formulation in
        (:efie, :cfie)
    cube = TriMesh(1.2 * [0 1 1 0 0 1 1 0; 0 0 1 1 0 0 1 1; 0 0 0 0 1 1 1 1],
                   [1 1 5 5 1 1 2 2 3 3 4 4; 3 4 6 7 2 6 3 7 4 8 1 5; 2 3 7 8 6 5 7 6 8 7 5 8])
    mesh = refine_mesh_to_target_edge(cube, 0.24).mesh
    rwg = build_rwg(mesh)
    N = rwg.nedges
    @test N > 1000
    A = build_mlfma_operator(mesh, rwg, 2pi; leaf_lambda=0.3, formulation, cfie_alpha=0.3)
    Z = formulation == :efie ? assemble_Z_efie(mesh, rwg, 2pi) :
        assemble_Z_cfie(mesh, rwg, 2pi; alpha=0.3)
    rows, columns, values = findnz(A.Z_near)
    @test length(values) < 0.6N^2
    @test values ≈ [Z[m, n] for (m, n) in zip(rows, columns)] rtol=1e-13

    x, scratch = randn(Xoshiro(83), ComplexF64, N), A.workspace.scratch
    @test A * x ≈ Z * x rtol=1e-3
    @test A' * x ≈ Z' * x rtol=1e-3
    @test length(scratch) == Threads.nthreads()
    @test Base.summarysize(A) - Base.summarysize(A.Z_near) <=
          DiffMoM._estimated_mlfma_setup_bytes(A.octree, [s.L for s in A.samplings], N;
              separate_receive_patterns=formulation == :cfie)
    products = map((1, 3, 8)) do tasks
        resize!(scratch, 1)
        append!(scratch, [DiffMoM._another_scratch.(scratch[1]) for _ in 2:tasks])
        return A * x, A' * x
    end
    @test allequal(products)
end
