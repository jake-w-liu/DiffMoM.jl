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

@testset "Radiation reaction of explicit polarizabilities" begin
    k, eta = 2.0, 376.730313668
    grid = VoxelGrid3D((0, 0.3), (0, 0.3), (0, 0.3), 1, 1, 1)
    coupling = [0.3 0.1im 0; 0 0.2 0.1; 0.1im 0 0.4]
    lossless = grid.volumes[1] .* [2I(3) coupling; coupling' 1.5I(3)]
    units = Diagonal([1, 1, 1, eta, eta, eta])
    E, H = CVec3(1, 0.2im, -0.3), CVec3(0.1, -0.4im, 0.5) / eta
    for solver in (:direct, :gmres, :fft_gmres)
        result = solve_em_dda_3d(grid, k, units \ lossless * units, [E], [H];
                                 radiative_correction=true, solver)
        q, m = only.(induced_dipoles_em_dda_3d(result))
        # The field does as much work on a lossless voxel as its dipoles radiate.
        @test -imag(dot(E, q)) - eta^2 * imag(dot(H, m)) ≈
              k^3 / (6pi) * (norm(q)^2 + eta^2 * norm(m)^2) rtol=1e-12
    end
    materials = (2.5 - 0.3im, 1.4 - 0.1im)
    static = em_dda_polarizabilities(grid, k, materials...)
    @test em_dda_polarizabilities(grid, k, static; radiative_correction=true) ≈
          em_dda_polarizabilities(grid, k, materials...; radiative_correction=true) rtol=1e-12
end

@testset "Gradient of a quadratic objective" begin
    k = 1.3
    grid = VoxelGrid3D((0, 0.4), (0, 0.4), (0, 0.2), 2, 2, 1)
    incident = planewave_dda_3d(grid, Vec3(0, 0, k), 1.0, Vec3(1, 0, 0))
    count = 3grid.nvoxels
    # Neither Hermitian nor symmetric.
    Q = [cis(i + 0.3j^2) / (1 + abs(i - j)) for i in 1:count, j in 1:count]
    solve(eps_r) = solve_dda_3d(grid, k, eps_r, incident)
    exciting(result) = reduce(vcat, result.E_exc)
    objective(eps_r) = (E = exciting(solve(eps_r)); real(dot(E, Q, E)))
    eps_r = [2.0, 2.6, 3.1, 1.7]
    result = solve(eps_r)
    lambda = solve_dda_adjoint_3d(result, (Q + Q') / 2 * exciting(result))
    gradient = gradient_epsr_dda_3d(result, lambda)
    for j in eachindex(eps_r)
        step = 1e-4 .* (eachindex(eps_r) .== j)
        @test gradient[j] ≈ (objective(eps_r + step) - objective(eps_r - step)) / 2e-4 rtol=1e-6
    end
end

end # module VolumeSolverTests
