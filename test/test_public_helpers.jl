module PublicHelperTests

using Test
using DiffMoM
using LinearAlgebra
using Random

# Exported functions that the other tests reach only through their callers.

@testset "Diameter of a cluster" begin
    points = [Vec3(x, y, 0.1x) for x in 0.0:0.5:3.0 for y in 0.0:0.5:2.0]
    tree = build_cluster_tree(points; leaf_size=4)
    @test cluster_diameter(tree, 1) == 3.0
    for (i, node) in enumerate(tree.nodes)
        own = points[tree.perm[node.indices]]
        extents = [maximum(p[c] for p in own) - minimum(p[c] for p in own) for c in 1:3]
        @test cluster_diameter(tree, i) ≈ maximum(extents)
    end
end

# These run when the package is compiled, which hides their errors.
@testset "Workflows that are compiled with the package" begin
    @test DiffMoM._usual_workflows() === nothing
end

@testset "Second names of a constructor and an adjoint" begin
    arguments = ((0.0, 1.0), (0.0, 2.0), (-1.0, 1.0), 2, 3, 4)
    grid = make_voxel_grid_3d(arguments...)
    @test grid.centers == VoxelGrid3D(arguments...).centers
    @test sum(grid.volumes) ≈ 4
    mesh = make_rect_plate(1.0, 0.8, 3, 3)
    rwg = build_rwg(mesh)
    A = matrixfree_efie_operator(mesh, rwg, 2.0)
    Z = assemble_Z_efie(mesh, rwg, 2.0)
    x = randn(MersenneTwister(1), ComplexF64, rwg.nedges)
    @test matrixfree_efie_adjoint_operator(A) * x ≈ Z' * x rtol=1e-12
end

@testset "Coupled lines, their extent and their ports" begin
    pair = planar_coupled_lines(length=2.0, width=0.3, gap=0.1, width2=0.2,
                                level=1, metal="m")
    @test length(pair.polygons) == 2
    @test all(planar_layout_bbox([pair]) .≈ (0.0, -0.35, 2.0, 0.25))
    @test_throws ArgumentError planar_layout_bbox(PlanarShape[])
    pin = first(pair.pins)
    port = planar_pin_port_dict(pin; number=2, resistance=75.0)
    @test port == Dict("number" => 2, "type" => "box_wall", "resistance" => 75.0,
                       "polygon" => pin.polygon, "edge" => pin.edge)
    @test_throws ArgumentError planar_pin_port_dict(pin; number=0)
end

@testset "Wavenumber of a layer" begin
    omega = 2pi * 3e9
    @test planar_k0_layer(omega, PlanarLayer(4.0, 1.0, 1e-3)) ≈ 2omega / 299792458
end

end # module PublicHelperTests
