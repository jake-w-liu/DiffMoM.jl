# Volume solver: accepted materials, polarizabilities, solver modes and gradients.
module VolumeSolverTests

using Test, LinearAlgebra
using DiffMoM

@testset "Evaluated models of diagonal materials" begin
    k = 1.5
    grid = VoxelGrid3D((0, 0.3), (0, 0.1), (0, 0.1), 3, 1, 1)
    E_inc, H_inc = planewave_em_dda_3d(grid, Vec3(0, 0, k), 1.0, Vec3(1, 0, 0))
    eps_r = material_epsr_3d(
        DiagonalAnisotropicMaterial3D((2.0 - 0.1im, 3.0 - 0.2im, 4.0)), 1e9)
    mu_r = material_mur_3d(DiagonalPermeability3D((1.2 - 0.1im, 1.4, 1.0)), 1e9)
    each(value) = fill(value, grid.nvoxels)
    # A static vector is one tensor, also in a grid of three voxels.
    expected = solve_dda_3d(grid, k, Matrix(Diagonal(eps_r)), E_inc)
    for material in (eps_r, each(eps_r))
        @test solve_dda_3d(grid, k, material, E_inc).E_exc == expected.E_exc
    end
    expected = solve_em_dda_3d(
        grid, k, Matrix(Diagonal(eps_r)), Matrix(Diagonal(mu_r)), E_inc, H_inc)
    for materials in ((eps_r, mu_r), (each(eps_r), each(mu_r)))
        @test solve_em_dda_3d(grid, k, materials..., E_inc, H_inc).H_exc == expected.H_exc
    end
end

end # module VolumeSolverTests
