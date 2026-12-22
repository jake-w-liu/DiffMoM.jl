module VoxelFieldTests

using Test, LinearAlgebra
using DiffMoM

small_k = 1e-3
wave(grid, k) = planewave_dda_3d(grid, Vec3(0, 0, k), 1.0, Vec3(1, 0, 0))
flat(fields) = reduce(vcat, fields)

# Around a cube-shaped set of cells the field of the dipoles outside is that of
# the surface charge of the set, which is known in closed form.
function summed_depolarization(edges; cells=20)
    sums = map((cells ÷ 2, cells)) do reach
        total = zeros(3)
        for index in CartesianIndices((-reach:reach, -reach:reach, -reach:reach))
            r = collect(Tuple(index)) .* edges
            iszero(r) || (total .+= (3r.^2 .- sum(abs2, r)) ./ (4pi * norm(r)^5))
        end
        prod(edges) .* total
    end
    box = [2 / pi * atan(prod(edges) / (edge^2 * norm(edges))) for edge in edges]
    weight = ((2cells + 1) / (2(cells ÷ 2) + 1))^2
    return box .+ (weight .* sums[2] .- sums[1]) ./ (weight - 1)
end

@testset "Depolarization factors of a lattice of box voxels" begin
    factors = DiffMoM._lattice_depolarization_3d
    @test factors(Vec3(0.2, 0.2, 0.2)) ≈ fill(1 / 3, 3) rtol=1e-14
    for edges in ([1.0, 1.0, 2.0], [2.0, 2.0, 1.0], [1.0, 1.2, 1.5], [0.1, 0.3, 0.2])
        @test sum(factors(Vec3(edges))) ≈ 1 rtol=1e-13
        @test factors(Vec3(edges)) ≈ summed_depolarization(edges) atol=2e-7
        @test factors(Vec3(1e-9edges)) ≈ factors(Vec3(edges)) rtol=1e-12
    end
end

# Field of rows of unit dipoles along `axis` at one of them, for rows that alternate
# in sign. Such rows decouple fast with their distance.
function alternating_rows(edges, axis; length=4000)
    a, (b, c) = edges[axis], edges[setdiff(1:3, axis)]
    total = 0.0
    for n in -length:length, j in -6:6, l in -6:6
        n == j == l == 0 && continue
        along, r2 = (n * a)^2, (n * a)^2 + (j * b)^2 + (l * c)^2
        total += (-1)^(j + l) * (3along - r2) / (4pi * r2^2 * sqrt(r2))
    end
    return prod(edges) * total
end

@testset "Voxel shapes with resonant rows" begin
    for edges in ([1.0, 1.0, 1.0], [2.0, 2.0, 1.0], [1.0, 1.0, 1.5]), axis in 1:3
        phase = Vec3((1:3 .!= axis) ./ 2)
        @test DiffMoM._lattice_depolarization_3d(Vec3(edges), phase)[axis] ≈
              alternating_rows(edges, axis) atol=1e-6
    end
    # Rows of 2:2:1 voxels resonate from a relative constant of 2.15 on.
    flat_voxels = VoxelGrid3D((0, 1), (0, 1), (0, 1), 2, 2, 4)
    warning = (:warn, r"up to about 2\.2\. ")
    tensor = Matrix(Diagonal([2.5, 1.0, 1.0]))
    magnetic = BianisotropicMaterial3D(Matrix(Diagonal(ComplexF64[1, 1, 1, 1, 2.5, 1])))
    for eps_r in (2.5, 2.5 - 0.1im, tensor)
        @test_logs warning dda_polarizabilities(flat_voxels, small_k, eps_r)
    end
    @test_logs warning em_dda_polarizabilities(flat_voxels, small_k, 1.0, 2.5)
    @test_logs warning em_dda_polarizabilities(flat_voxels, small_k, magnetic)
    @test_logs warning em_dda_polarizabilities(flat_voxels, small_k, fill(magnetic, 16))
    for eps_r in (2.0, 4.0 - 3.0im, -5.0 - 0.5im)
        @test_logs dda_polarizabilities(flat_voxels, small_k, eps_r)
    end
    cubes = VoxelGrid3D((0, 1), (0, 1), (0, 1), 2, 2, 2)
    @test_logs dda_polarizabilities(cubes, small_k, 12.0)
end

# The same cube of permittivity 2 made of cubic and of flat voxels. Its static
# polarizability is 0.760 times its volume in every direction.
@testset "Voxels with unequal edges describe the same body" begin
    function polarizability(nx, ny, nz, axis, direction)
        grid = VoxelGrid3D((-0.5, 0.5), (-0.5, 0.5), (-0.5, 0.5), nx, ny, nz)
        field = planewave_dda_3d(grid, small_k * direction, 1.0, axis)
        moment = sum(induced_dipoles_dda_3d(solve_dda_3d(grid, small_k, 2.0, field)))
        return real(dot(axis, moment))
    end
    x, z = Vec3(1, 0, 0), Vec3(0, 0, 1)
    @test polarizability(8, 8, 8, x, z) ≈ 0.760 rtol=2e-3
    @test polarizability(8, 8, 4, x, z) ≈ 0.760 rtol=0.05
    @test polarizability(8, 8, 4, z, x) ≈ 0.760 rtol=0.11
    # Voxels twice as long as wide cannot carry this permittivity along z.
    @test_throws ArgumentError dda_polarizabilities(
        VoxelGrid3D((0, 1), (0, 1), (0, 2), 1, 1, 1), small_k, 4.0)
    grid = VoxelGrid3D((0, 1), (0, 1), (0, 1.5), 1, 1, 1)
    coupled = only(em_dda_polarizabilities(grid, small_k, 2.0, 3.0))
    electric = only(dda_polarizabilities(grid, small_k, 2.0))
    magnetic = only(dda_polarizabilities(grid, small_k, 3.0))
    @test coupled ≈ [electric zeros(3, 3); zeros(3, 3) magnetic] rtol=1e-14
    material = BianisotropicMaterial3D(Matrix(Diagonal(ComplexF64[2, 2, 2, 3, 3, 3])))
    @test only(em_dda_polarizabilities(grid, small_k, material)) ≈ coupled rtol=1e-14
end

@testset "The field inside a dielectric sphere" begin
    grid = VoxelGrid3D((-1, 1), (-1, 1), (-1, 1), 10, 10, 10)
    inside = [norm(center) < 1 for center in grid.centers]
    core = findall(center -> norm(center) < 0.5, grid.centers)
    for eps_r in (4.0, 2.0 - 1.0im)
        material = [in ? ComplexF64(eps_r) : 1.0 + 0im for in in inside]
        result = solve_dda_3d(grid, small_k, material, wave(grid, small_k); solver=:gmres)
        field = total_field_dda_3d(result)
        @test sum(field[core]) / length(core) ≈ [3 / (eps_r + 2), 0, 0] rtol=0.05
        # Outside the material nothing is subtracted.
        @test field[.!inside] == result.E_exc[.!inside]
        # The dipole moment is the volume integral of (eps_r - 1) E.
        @test induced_dipoles_dda_3d(result) ≈
              grid.volumes .* (material .- 1) .* field rtol=1e-12
    end
end

@testset "Fields inside coupled voxels" begin
    grid = VoxelGrid3D((0, 0.3), (0, 0.2), (0, 0.12), 3, 2, 1)
    k, eps_r, mu_r = 2.0, 2.5 - 0.3im, 1.4 - 0.1im
    E_inc, H_inc = planewave_em_dda_3d(grid, Vec3(0, 0, k), 1.0, Vec3(1, 0, 0))
    for radiative_correction in (false, true)
        result = solve_em_dda_3d(grid, k, eps_r, mu_r, E_inc, H_inc; radiative_correction)
        E, H = total_fields_em_dda_3d(result)
        q, m = induced_dipoles_em_dda_3d(result)
        @test q ≈ grid.volumes .* (eps_r - 1) .* E rtol=1e-12
        @test m ≈ grid.volumes .* (mu_r - 1) .* H rtol=1e-12
        electric = solve_dda_3d(grid, k, eps_r, E_inc; radiative_correction)
        nonmagnetic = solve_em_dda_3d(grid, k, eps_r, 1.0, E_inc, H_inc; radiative_correction)
        @test total_field_dda_3d(electric) ≈ first(total_fields_em_dda_3d(nonmagnetic)) rtol=1e-12
    end
end

@testset "Permittivity gradient of both fields, cubic and box voxels" begin
    k = 1.3
    for ranges in (((0, 0.4), (0, 0.4), (0, 0.2)), ((0, 0.4), (0, 0.5), (0, 0.3)))
        grid = VoxelGrid3D(ranges..., 2, 2, 1)
        eps_r = [2.0, 2.6, 3.1, 1.7]
        incident = wave(grid, k)
        weights = collect(range(0.4, 1.5; length=3grid.nvoxels))
        solve(values) = solve_dda_3d(grid, k, values, incident)
        for (kind, unknown) in ((:exciting, result -> result.E_exc), (:total, total_field_dda_3d))
            objective(values) = sum(weights .* abs2.(flat(unknown(solve(values)))))
            result = solve(eps_r)
            derivative = weights .* flat(unknown(result))
            lambda = solve_dda_adjoint_3d(result, derivative; field=kind)
            gradient = gradient_epsr_dda_3d(result, lambda;
                grad_E_total=kind === :total ? derivative : nothing)
            for j in eachindex(eps_r)
                step = 1e-4 .* (eachindex(eps_r) .== j)
                expected = (objective(eps_r + step) - objective(eps_r - step)) / 2e-4
                @test gradient[j] ≈ expected rtol=1e-6 atol=1e-7
            end
        end
        @test_throws ArgumentError solve_dda_adjoint_3d(solve(eps_r), incident; field=:local)
    end
end

end # module
