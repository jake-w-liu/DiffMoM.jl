module DDAWideScratchResourceTests
using DiffMoM, Test, LinearAlgebra, StaticArrays, Random

@testset "DDA reusable 2304-bit scratch matches immutable physical kernels" begin
    grid = VoxelGrid3D((-.2, .2), (-.2, .2), (-.2, .2), 2, 2, 2)
    rng = MersenneTwister(29184)
    normal = randn(rng, ComplexF64, 3grid.nvoxels)
    tensor = SMatrix{3,3,ComplexF64}(
        [1e-4-2e-5im 3e-6im 1e-6;
         3e-6im 1.2e-4-1e-5im -2e-6im;
         1e-6 -2e-6im 9e-5-1e-5im])
    materials = (ComplexF64[isodd(j) ? 1e-4-2e-5im : 0 for j in 1:grid.nvoxels],
        [isodd(j) ? tensor : zero(tensor) for j in 1:grid.nvoxels])
    work = DiffMoM._dda_wide_scratch()
    @test all(x -> precision(x) == 2304, work)
    for alpha in materials
        A = DDAOperator3D(grid, 2pi, fill(2.5-.05im, grid.nvoxels), alpha, false)
        for scale in (1., 0x1p-1000, 0x1p900),
                voxel in 1:grid.nvoxels
            x = scale .* normal
            expected = DiffMoM._dda_operator_field_bigfloat_3d(A, x, voxel)
            @test DiffMoM._dda_operator_wide_3d!(work, A, x, voxel) == expected
        end
        tiny = fill(ComplexF64(nextfloat(0.), -nextfloat(0.)), 3grid.nvoxels)
        for voxel in 1:grid.nvoxels
            @test DiffMoM._dda_operator_wide_3d!(work, A, tiny, voxel) ==
                DiffMoM._dda_operator_field_bigfloat_3d(A, tiny, voxel)
        end
    end

    # A solved field, with one component that vanishes in every voxel, and a
    # random field are both ordinary products without the scratch numbers.
    incident = planewave_dda_3d(grid, Vec3(0, 0, 2pi), 1+.2im, Vec3(1, .3, 0))
    solved = solve_dda_3d(grid, 2pi, 2.5-.05im, incident)
    A = dda_operator_3d(grid, 2pi, 2.5-.05im)
    x = reduce(vcat, solved.E_total)
    output = A*x
    @test output ≈ reduce(vcat, incident) rtol=1e-12 atol=1e-14
    saved = copy(x)
    alpha, beta = .7+.2im, -.1+.3im
    aliased = copy(x)
    mul!(aliased, A, aliased, alpha, beta)
    @test aliased ≈ alpha .* output .+ beta .* x rtol=32eps(Float64)
    tasks = [Threads.@spawn(A*x) for _ in 1:4]
    @test all(task -> fetch(task) == output, tasks)
    @test x == saved
    for input in (x, randn(rng, ComplexF64, length(x)))
        mul!(output, A, input)
        @test (@allocated mul!(output, A, input)) < 1024
    end
end
end
