# Terms that cancel are common in symmetric problems: a plane wave at normal
# incidence leaves two field components of a symmetric body without excitation,
# and the equation of a fed antenna has a zero right-hand side outside the gap.
# Such a row returns the rounding error of an ordinary Float64 sum, a few eps
# times the sizes of its terms, and costs no more than any other row. The same holds
# if some terms vanish because of losses. Extended precision is kept for numbers that
# leave the Float64 range.
module SymmetricProductTests

using DiffMoM
using LinearAlgebra
using Random
using Test

const ETA0 = 376.730313668

# A row that is repeated in extended precision allocates far more than this.
const EXTRA_BYTES = 4096

function product_bytes(operator, input)
    output = zeros(ComplexF64, size(operator, 1))
    mul!(output, operator, input)
    return @allocated mul!(output, operator, input)
end

function call_bytes(f, arguments...)
    f(arguments...)
    return @allocated f(arguments...)
end

# Three field components belong together. The size of their terms is the norm of
# each 3x3 block times the norm of its three inputs, summed over the blocks.
triples(count) = [first:(first + 2) for first in 1:3:count]
term_sizes(matrix, input) =
    [sum(norm(matrix[rows, columns]) * norm(input[columns])
         for columns in triples(length(input))) for rows in triples(size(matrix, 1))]
triple_errors(value, reference) =
    [norm(value[rows] - reference[rows]) for rows in triples(length(value))]

@testset "Plane wave on a symmetric dielectric cube" begin
    grid = VoxelGrid3D((-0.15, 0.15), (-0.15, 0.15), (-0.15, 0.15), 3, 3, 3)
    count = grid.nvoxels
    k = 2.0pi
    permittivity, permeability = 2.5 - 0.1im, 1.4 - 0.05im
    electric, magnetic = planewave_em_dda_3d(
        grid, Vec3(0, 0, k), 1.0 + 0.2im, Vec3(1, 0, 0))
    unknowns(fields...) = ComplexF64[
        value for voxel in 1:count for field in fields for value in field[voxel]]
    rounding = (16 + count) * eps(Float64)

    dda_result = solve_dda_3d(grid, k, permittivity, electric)
    em_result = solve_em_dda_3d(
        grid, k, permittivity, permeability, electric, magnetic)
    dda = dda_operator_3d(grid, k, permittivity)
    em = em_dda_operator_3d(grid, k, permittivity, permeability)
    cases = (
        (dda, fft_dda_operator_3d(grid, k, permittivity),
         unknowns(dda_result.E_exc), unknowns(electric),
         DiffMoM._dda_operator_field_bigfloat_3d),
        (em, fft_em_dda_operator_3d(grid, k, permittivity, permeability),
         unknowns(em_result.E_exc, em_result.H_exc),
         unknowns(electric, magnetic),
         DiffMoM._em_dda_operator_field_bigfloat_3d))
    for (direct, transformed, input, excitation, exact_row) in cases
        @testset "$(size(direct, 1) ÷ count) unknowns per voxel" begin
            random = randn(Xoshiro(41), ComplexF64, length(input))
            exact = reduce(vcat, [collect(exact_row(direct, input, voxel))
                                  for voxel in 1:count])
            sizes = term_sizes(Matrix(direct), input)
            product = direct * input
            # At least two of three components have no excitation.
            silent = findall(iszero, excitation)
            @test length(silent) >= 2length(input) ÷ 3
            @test maximum(abs, product[silent]) <= 1e-12 * maximum(sizes)
            @test all(triple_errors(product, exact) .<= rounding .* sizes)
            @test product_bytes(direct, input) <=
                  product_bytes(direct, random) + EXTRA_BYTES

            # The FFT spreads its rounding error over all voxels. Electric and
            # magnetic components have different units.
            product = transformed * input
            # The work array holds the fields after the FFT product only.
            @test first(transformed.qhat) ≈ first(input) - first(product)
            errors = triple_errors(product, exact)
            kinds = length(sizes) ÷ count
            for kind in 1:kinds
                @test maximum(errors[kind:kinds:end]) <=
                      100eps(Float64) * maximum(sizes[kind:kinds:end])
            end
            @test product_bytes(transformed, input) <=
                  product_bytes(transformed, random) + EXTRA_BYTES
        end
    end

    @testset "Adjoint product" begin
        matrix = Matrix(dda)
        excitation = unknowns(electric)
        input = matrix' \ excitation
        random = randn(Xoshiro(42), ComplexF64, length(input))
        exact = reduce(vcat, [
            collect(DiffMoM._dda_adjoint_operator_field_bigfloat_3d(
                dda, input, voxel)) for voxel in 1:count])
        product = adjoint(dda) * input
        @test norm(product - excitation) <= 1e-12 * norm(excitation)
        @test all(triple_errors(product, exact) .<=
                  rounding .* term_sizes(matrix', input))
        @test product_bytes(adjoint(dda), input) <=
              product_bytes(adjoint(dda), random) + EXTRA_BYTES
    end

    @testset "Fields in the symmetry planes" begin
        point, oblique_point = Vec3(0, 0, 0.7), Vec3(0.4, -0.3, 0.6)
        axis, oblique = Vec3(0, 0, 1), Vec3(0.36, -0.48, 0.8)
        green = [norm(electric_dipole_dyadic_3d(point, center, k))
                 for center in grid.centers]

        moments = norm.(induced_dipoles_dda_3d(dda_result))
        near = only(scattered_field_dda_3d(dda_result, [point]))
        @test norm(near - DiffMoM._scattered_field_sum_bigfloat_dda_3d(
            dda_result, point)) <= rounding * dot(green, moments)
        far = farfield_dda_3d(dda_result, axis)
        @test norm(far - DiffMoM._farfield_sum_bigfloat_dda_3d(
            dda_result, axis)) <= rounding * k^2 / 4pi * sum(moments)
        # Only the component along the incident field remains.
        @test max(abs(near[2]), abs(near[3])) <= 1e-12 * abs(near[1])
        @test max(abs(far[2]), abs(far[3])) <= 1e-12 * abs(far[1])
        @test call_bytes(farfield_dda_3d, dda_result, axis) <=
              call_bytes(farfield_dda_3d, dda_result, oblique) + EXTRA_BYTES
        @test call_bytes(scattered_field_dda_3d, dda_result, [point]) <=
              call_bytes(scattered_field_dda_3d, dda_result,
                         [oblique_point]) + EXTRA_BYTES

        q, m = induced_dipoles_em_dda_3d(em_result)
        moments = norm.(q) + ETA0 * norm.(m)
        near = only.(scattered_fields_em_dda_3d(em_result, [point]))
        exact_near = DiffMoM._scattered_fields_sum_bigfloat_em_dda_3d(
            em_result, point)
        far = farfield_em_dda_3d(em_result, axis)
        exact_far = DiffMoM._em_farfield_sum_bigfloat_3d(
            em_result, axis, ETA0)
        for (index, unit) in ((1, 1.0), (2, inv(ETA0)))
            @test norm(near[index] - exact_near[index]) <=
                  rounding * unit * dot(green, moments)
            @test norm(far[index] - exact_far[index]) <=
                  rounding * unit * k^2 / 4pi * sum(moments)
        end
        @test call_bytes(farfield_em_dda_3d, em_result, axis) <=
              call_bytes(farfield_em_dda_3d, em_result, oblique) + EXTRA_BYTES
        @test call_bytes(scattered_fields_em_dda_3d, em_result, [point]) <=
              call_bytes(scattered_fields_em_dda_3d, em_result,
                         [oblique_point]) + EXTRA_BYTES
    end
end

@testset "Field sums against closed forms" begin
    # Three unit voxels with z dipoles, seen from a point in their plane. The
    # field of such a dipole has one component, k = 1.
    grid = VoxelGrid3D((0.0, 3.0), (0.0, 1.0), (0.0, 1.0), 3, 1, 1)
    field_of(R) = (1 - inv(R^2) - im / R) * cis(-R) / (4pi * R)
    amplitudes, distances = (1.0, 3.0, -0.5), (sqrt(2), 1.0, sqrt(2))
    alpha = 3 * (2.0 - 1) / (2.0 + 2)
    point, direction = Vec3(1.5, 1.5, 0.5), Vec3(0, 1, 0)
    still = fill(zero(CVec3), 3)
    for phase in (1.0 + 0im, 0.0 + 1im, 1.0 + 0.5im)
        fields = [CVec3(0, 0, amplitude * phase) for amplitude in amplitudes]
        near = phase * alpha * sum(amplitudes .* field_of.(distances))
        far = phase * alpha * sum(amplitudes) * cis(0.5) / 4pi
        operator = dda_operator_3d(grid, 1.0, 2.0)
        result = DDAResult3D(fields, copy(fields), operator.eps_r,
            operator.alpha, operator, nothing, :gmres, nothing, grid, 1.0, false)
        @test only(scattered_field_dda_3d(result, [point])) ≈
              CVec3(0, 0, near) rtol=1e-14
        @test farfield_dda_3d(result, direction) ≈ CVec3(0, 0, far) rtol=1e-14

        operator = em_dda_operator_3d(grid, 1.0, 2.0, 1.0)
        result = EMDDAResult3D(fields, still, copy(fields), copy(still),
            operator.alpha, operator, nothing, :gmres, nothing, grid, 1.0, false)
        electric, _ = scattered_fields_em_dda_3d(result, [point])
        @test only(electric) ≈ CVec3(0, 0, near) rtol=1e-14
        electric, magnetic = farfield_em_dda_3d(result, direction)
        @test electric ≈ CVec3(0, 0, far) rtol=1e-14
        @test magnetic ≈ CVec3(far / ETA0, 0, 0) rtol=1e-14
    end

    # One voxel with crossed electric and magnetic moments radiates more to one
    # side than to the other.
    grid = VoxelGrid3D((-0.5, 0.5), (-0.5, 0.5), (-0.5, 0.5), 1, 1, 1)
    q, m = 1.0, -0.5 / ETA0
    result = solve_em_dda_3d(grid, 1.0, Matrix{ComplexF64}(I, 6, 6),
                             [CVec3(0, 0, q)], [CVec3(m, 0, 0)])
    for side in (1, -1)
        electric, magnetic = farfield_em_dda_3d(result, Vec3(0, side, 0))
        expected = (q + side * ETA0 * m) / 4pi
        @test electric ≈ CVec3(0, 0, expected) rtol=1e-14
        @test magnetic ≈ CVec3(side * expected / ETA0, 0, 0) rtol=1e-14
    end
end

@testset "Rows outside the gap of a fed plate" begin
    k = 2.0pi
    mesh = make_rect_plate(0.5, 0.5, 6, 6)
    rwg = build_rwg(mesh)
    count = rwg.nedges
    source = zeros(ComplexF64, count)
    source[count ÷ 2] = 1
    random = randn(Xoshiro(43), ComplexF64, count)
    matrix = assemble_Z_efie(mesh, rwg, k)
    current = matrix \ source
    rounding = (8 + count) * eps(Float64)

    @testset "Matrix-free operator" begin
        free = matrixfree_efie_operator(mesh, rwg, k)
        for (operator, dense, input, exact_row) in (
                (free, matrix, current,
                 DiffMoM._matrixfree_efie_row_bigfloat),
                (adjoint(free), matrix', matrix' \ source,
                 DiffMoM._matrixfree_efie_adjoint_row_bigfloat))
            product = operator * input
            sizes = abs.(dense) * abs.(input)
            @test all(abs(product[row] - exact_row(operator, input, row)) <=
                      rounding * sizes[row] for row in 1:count)
            @test product_bytes(operator, input) <=
                  product_bytes(operator, random) + EXTRA_BYTES
        end
    end

    @testset "Compressed operator" begin
        compressed = build_aca_operator(
            mesh, rwg, k; leaf_size=8, aca_tol=1e-8)
        @test !isempty(compressed.lowrank_blocks)
        stored = Matrix(compressed)
        for (operator, dense) in ((compressed, stored),
                                  (adjoint(compressed), stored'))
            input = dense \ source
            @test all(abs.(operator * input - source) .<=
                      1e-12 .* (abs.(dense) * abs.(input)))
            @test product_bytes(operator, input) <=
                  product_bytes(operator, random) + EXTRA_BYTES
        end
    end

    @testset "A wave that vanishes along a strip in a lossy medium" begin
        lossy = 2.0pi * (1 - 2.0im)
        strip = make_rect_plate(8.0, 0.4, 48, 2)
        edges = build_rwg(strip)
        dense = assemble_Z_efie(strip, edges, lossy)
        @test minimum(abs, dense) < 2.0^-140 < 1e-30 * maximum(abs, dense)
        noise = randn(Xoshiro(44), ComplexF64, edges.nedges)
        fading = noise .* exp.(-range(0, 600, length=edges.nedges))
        # With forced bounds checks the pairs of neighbours allocate as well.
        neighbours = product_bytes(matrixfree_efie_operator(strip, edges, 2.0pi), noise)
        for (operator, error) in (
                (matrixfree_efie_operator(strip, edges, lossy), 1e-13),
                (build_aca_operator(strip, edges, lossy; leaf_size=8), 1e-6))
            for (A, Z) in ((operator, dense), (adjoint(operator), dense')),
                input in (noise, fading)

                @test norm(A * input - Z * input) <= error * norm(Z * input)
                @test product_bytes(A, input) <= neighbours + EXTRA_BYTES
            end
        end
    end

    @testset "Resistive coating" begin
        patches = PatchPartition([1 + t % 2 for t in 1:ntriangles(mesh)], 2)
        masses = precompute_patch_mass(mesh, rwg, patches)
        resistance = [30.0, 80.0]
        load = sum(resistance .* Matrix.(masses))
        for base in (matrix, matrixfree_efie_operator(mesh, rwg, k))
            loaded = ImpedanceLoadedOperator(base, masses, resistance, false)
            for (operator, dense) in ((loaded, matrix - load),
                                      (adjoint(loaded), (matrix - load)'))
                input = dense \ source
                @test all(abs.(operator * input - source) .<=
                          1e-12 .* (abs.(dense) * abs.(input)))
                @test product_bytes(operator, input) <=
                      product_bytes(operator, random) + EXTRA_BYTES
            end
        end
    end

    @testset "Current that does not radiate" begin
        directions = make_sph_grid(4, 6)
        polarization = pol_linear_x(directions)
        radiation = radiation_vectors(mesh, rwg, directions, k)
        projection = ComplexF64[
            dot(polarization[:, q], radiation[(3q - 2):(3q), edge])
            for q in eachindex(directions.w), edge in 1:count]
        silent = random - pinv(projection) * (projection * random)
        @test norm(silent) > 0.5norm(random)
        operator = build_Q_operator(radiation, directions, polarization)
        sizes = transpose(abs.(projection)) *
                (directions.w .* (abs.(projection) * abs.(silent)))
        for product in (operator * silent,
                        build_Q(radiation, directions, polarization) * silent,
                        apply_Q(radiation, directions, polarization, silent))
            @test all(abs.(product) .<= 1e-12 .* sizes)
        end
        @test product_bytes(operator, silent) <=
              product_bytes(operator, random) + EXTRA_BYTES
        @test call_bytes(apply_Q, radiation, directions, polarization, silent) <=
              call_bytes(apply_Q, radiation, directions, polarization, random) +
              EXTRA_BYTES
    end
end

end # module
