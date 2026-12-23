# Mass preconditioning with impedance patches, and the check of dense solutions.
using Test, LinearAlgebra, Random, DiffMoM

# Row error of a solution in high precision, with the same two denominators as
# the package: the terms of the row, or the row sum times the largest unknown
# where all terms are negligible beside it.
function reference_row_error(matrix, solution, rhs, epsilon)
    size1(value) = abs(real(value)) + abs(imag(value))
    A, x, b = Complex{BigFloat}.(matrix), Complex{BigFloat}.(solution), Complex{BigFloat}.(rhs)
    residual = size1.(A * x - b)
    terms = size1.(A) * size1.(x) + size1.(b)
    scale = vec(sum(size1, A; dims=2)) * maximum(size1, x)
    small = terms .<= 1000 * length(b) * epsilon .* scale
    return Float64(maximum(residual ./ (terms .+ small .* scale)))
end

no_extended_precision() = error("a dense solve used extended precision")

@testset "Patch matrices with a mass preconditioner" begin
    # A mass matrix couples only neighbouring functions. The transformed matrix
    # of a patch decays to practically zero away from the patch, where every
    # solution has a residual that is large relative to the terms of its rows.
    # The second mesh has more unknowns than the extended-precision solver takes.
    for (cells, patches) in ((8, 2), (20, 3))
        mesh = make_rect_plate(0.1, 0.1, cells, cells)
        rwg = build_rwg(mesh)
        Mp = precompute_patch_mass(
            mesh, rwg, assign_patches_grid(mesh; nx=patches, ny=patches, nz=1))
        M, enabled, _ = select_preconditioner(Mp; mode=:on)
        @test enabled
        transformed, factor = transform_patch_matrices(
            Mp; preconditioner_M=M, exact_fallback_check=no_extended_precision)
        @test all(zip(transformed, Mp)) do (matrix, original)
            norm(M * matrix - original) <= 1e-11 * norm(original)
        end
        @test norm(M * (factor \ Matrix{ComplexF64}(I, size(M)...)) - I) <= 1e-9
    end
end

@testset "Gradients of a preconditioned system" begin
    wavelength = 0.1
    k = 2pi / wavelength
    mesh = make_rect_plate(wavelength, wavelength, 6, 6)
    rwg = build_rwg(mesh)
    N = rwg.nedges
    patches = ntriangles(mesh)
    Mp = precompute_patch_mass(
        mesh, rwg, PatchPartition(collect(1:patches), patches))
    Z = assemble_Z_efie(mesh, rwg, k)
    v = Vector{ComplexF64}(assemble_excitation(
        mesh, rwg, make_plane_wave(Vec3(0.0, 0.0, -k), 1.0, Vec3(1.0, 0.0, 0.0))))
    grid = make_sph_grid(12, 24)
    fields = radiation_vectors(mesh, rwg, grid, k)
    polarization = pol_linear_x(grid)
    Q_total = Matrix(build_Q(fields, grid, polarization))
    Q_cone = Matrix(build_Q(
        fields, grid, polarization; mask=cap_mask(grid; theta_max=pi / 6)))
    theta = [100.0 + 20.0 * sin(p) for p in 1:patches]
    M, _, _ = select_preconditioner(Mp; mode=:on)

    # The gradient from the original matrices and the adjoint solution mapped
    # back through the preconditioner equals the one from transformed matrices
    # and the one of the original system.
    system = assemble_full_Z(Z, Mp, theta)
    conditioned, rhs, factor = prepare_conditioned_system(
        system, v; preconditioner_M=M)
    current = solve_forward(conditioned, rhs)
    adjoint_solution = solve_adjoint(conditioned, Q_cone, current)
    transformed, _ = transform_patch_matrices(Mp; preconditioner_factor=factor)
    gradient = gradient_impedance(transformed, current, adjoint_solution)
    mapped = gradient_impedance(Mp, current, adjoint(factor) \ adjoint_solution)
    original_current = solve_forward(system, v)
    original = gradient_impedance(
        Mp, original_current, solve_adjoint(system, Q_cone, original_current))
    @test mapped ≈ gradient rtol=1e-9
    @test mapped ≈ original rtol=1e-9

    # Extended precision for the derivative of a ratio, with and without
    # preconditioning.
    ratio, ratio_gradient = DiffMoM._directivity_ratio_gradient_bigfloat(
        system, Mp, Q_cone, Q_total, original_current, "original system";
        reactive=false)
    conditioned_ratio, conditioned_gradient =
        DiffMoM._directivity_ratio_gradient_bigfloat(
            conditioned, Mp, Q_cone, Q_total, original_current,
            "preconditioned system"; reactive=false, preconditioner_M=M)
    @test conditioned_ratio == ratio
    @test conditioned_gradient ≈ ratio_gradient rtol=1e-9

    # Preconditioning changes neither the objective nor the steps, and the
    # optimizers do not store a dense matrix for each of the 72 patches.
    budget = 20 * 16 * N^2
    @test budget < patches * 16 * N^2 / 3
    for solver in (:direct, :gmres)
        options = (maxiter=4, tol=0.0, verbose=false, lb=zeros(patches),
                   ub=fill(400.0, patches), solver=solver,
                   gmres_tol=1e-11, gmres_maxiter=2000, gmres_memory=N)
        power(; more...) = optimize_lbfgs(
            Z, Mp, v, Q_cone, theta; maximize=true, options..., more...)
        directivity(; more...) = optimize_directivity(
            Z, Mp, v, Q_cone, Q_total, theta; options..., more...)
        for optimize in (power, directivity)
            _, plain = optimize()
            _, mass = optimize(
                preconditioning=:on, max_workspace_bytes=budget)
            @test length(mass) == length(plain) == 5
            @test [step.J for step in mass] ≈ [step.J for step in plain] rtol=1e-6
            @test [step.gnorm for step in mass] ≈
                  [step.gnorm for step in plain] rtol=1e-6
        end
    end
end

@testset "Regularization adds sheet resistance" begin
    # With the sum of the patch matrices, alpha ohms are added to the resistance
    # of every patch. The current then absorbs power, and the matrix moves away
    # from singularity.
    wavelength = 0.1
    k = 2pi / wavelength
    mesh = make_rect_plate(wavelength, wavelength, 6, 6)
    rwg = build_rwg(mesh)
    Mp = precompute_patch_mass(
        mesh, rwg, assign_patches_grid(mesh; nx=2, ny=2, nz=1))
    patches = length(Mp)
    Z = assemble_Z_efie(mesh, rwg, k)
    v = Vector{ComplexF64}(assemble_excitation(
        mesh, rwg, make_plane_wave(Vec3(0.0, 0.0, -k), 1.0, Vec3(1.0, 0.0, 0.0))))
    R = make_mass_regularizer(Mp)
    alpha = 100.0
    regularized, rhs, _ = prepare_conditioned_system(
        Z, v; regularization_alpha=alpha, regularization_R=R)
    @test rhs == v
    @test regularized ≈ assemble_full_Z(Z, Mp, fill(alpha, patches)) rtol=1e-14
    @test cond(regularized) < cond(Z) / 2

    # The wave supplies the radiated power and the loss in alpha ohms.
    current = regularized \ v
    grid = make_sph_grid(24, 48)
    fields = radiation_vectors(mesh, rwg, grid, k)
    radiated = radiated_power(
        compute_farfield(fields, current, length(grid.w)), grid)
    lost = alpha * real(dot(current, R, current)) / 2
    @test lost > 0.1 * radiated
    @test radiated + lost ≈ input_power(current, v) rtol=1e-2

    # The optimizers solve the same system. Its objective and its gradient come
    # from own solutions and central differences here.
    polarization = pol_linear_x(grid)
    Q_total = Matrix(build_Q(fields, grid, polarization))
    Q_cone = Matrix(build_Q(
        fields, grid, polarization; mask=cap_mask(grid; theta_max=pi / 6)))
    theta = [50.0, 80.0, 120.0, 200.0]
    for reactive in (false, true)
        solution(x) = (assemble_full_Z(Z, Mp, x; reactive=reactive) - alpha * R) \ v
        power(x) = (I = solution(x); real(dot(I, Q_cone, I)))
        ratio(x) = (I = solution(x); real(dot(I, Q_cone, I)) / real(dot(I, Q_total, I)))
        options = (regularization_alpha=alpha, reactive=reactive,
                   maxiter=1, verbose=false)
        _, power_trace = optimize_lbfgs(Z, Mp, v, Q_cone, theta; options...)
        _, ratio_trace = optimize_directivity(
            Z, Mp, v, Q_cone, Q_total, theta; options...)
        for (objective, trace) in ((power, power_trace), (ratio, ratio_trace))
            slope = [fd_grad(objective, theta, p; h=1e-3) for p in 1:patches]
            @test trace[1].J ≈ objective(theta) rtol=1e-10
            @test trace[1].gnorm ≈ norm(slope) rtol=1e-6
        end
    end
end

@testset "Check of dense solutions" begin
    row_error = DiffMoM._direct_backward_error
    rng = Xoshiro(41)
    for T in (Float64, ComplexF64)
        matrix = randn(rng, T, 30, 30)
        # More columns than one block of the matrix version.
        rhs = randn(rng, T, 30, 70)
        solution = randn(rng, T, 30, 70)
        references = [reference_row_error(matrix, solution[:, column],
                                          rhs[:, column], eps()) for column in 1:70]
        @test [row_error(matrix, solution[:, column], rhs[:, column], T)
               for column in 1:70] ≈ references rtol=1e-12
        @test row_error(matrix, solution, rhs, T) ≈ maximum(references) rtol=1e-12
        # Adjoint and transposed systems, whole and by column.
        for flipped in (adjoint(matrix), transpose(matrix))
            reference = maximum(
                reference_row_error(Matrix(flipped), solution[:, column],
                                    rhs[:, column], eps()) for column in 1:70)
            @test row_error(flipped, solution, rhs, T) ≈ reference rtol=1e-12
            @test maximum(row_error(flipped, solution[:, column], rhs[:, column], T)
                          for column in 1:70) ≈ reference rtol=1e-12
        end
        # Magnitudes at which ordinary products overflow or vanish.
        for factor in (1e-200, 1e200)
            @test row_error(factor .* matrix, factor .* solution[:, 1],
                            rhs[:, 1], T) ≈
                  reference_row_error(factor .* matrix, factor .* solution[:, 1],
                                      rhs[:, 1], eps()) rtol=1e-12
        end
    end

    # The solution of this chain falls by a factor of 20 per row, down to
    # subnormal numbers, far below the rounding error of its first rows.
    chain = Matrix(Tridiagonal(fill(1.0, 299), fill(20.0, 300), fill(1.0, 299)))
    local_rhs = [Float64(row == 1) for row in 1:300]
    limit = DiffMoM._direct_backward_error_limit(Float64, 300)
    decaying = chain \ local_rhs
    @test 0 < minimum(abs, decaying[1:200]) < 1e-250
    @test row_error(chain, decaying, local_rhs, Float64) <= limit
    @test DiffMoM._solve_factored_linear_system(
        lu(chain), chain, local_rhs, "decaying solution";
        exact_fallback_check=no_extended_precision) == decaying
    # An error in a large component, or one far above the rounding error of the
    # largest one, is still found.
    for (row, change) in ((1, 1e-11), (150, 1e-9))
        wrong = copy(decaying)
        wrong[row] += change
        @test row_error(chain, wrong, local_rhs, Float64) > limit
    end
    @test row_error(chain, zeros(300), local_rhs, Float64) == 1.0
    @test row_error(chain, zeros(300), zeros(300), Float64) == 0.0
    @test row_error(zeros(2, 2), [1.0, 2.0], [0.0, 1.0], Float64) == 1.0
end

@testset "Check of many dense solutions" begin
    row_error = DiffMoM._direct_backward_error
    check_bytes = DiffMoM._direct_check_work_bytes
    rng = Xoshiro(43)
    N, columns = 300, 257
    matrix = randn(rng, ComplexF64, N, N) + 60I
    rhs = randn(rng, ComplexF64, N, columns)
    solution = matrix \ rhs
    for (system, values) in ((matrix, solution), (adjoint(matrix), adjoint(matrix) \ rhs))
        @test row_error(system, values, rhs, ComplexF64) < 1e-13
        @test row_error(system, values, rhs, ComplexF64) ≈
              maximum(row_error(system, values[:, column], rhs[:, column], ComplexF64)
                      for column in 1:columns) atol=1e-14
        # The corners of the tiles, and the last row and column.
        for (row, column) in ((1, 1), (128, 64), (129, 65), (257, 256), (N, columns))
            wrong = copy(values)
            wrong[row, column] += 1e-6
            @test row_error(system, wrong, rhs, ComplexF64) > 1e-10
        end
    end
    zero_column = copy(solution)
    zero_column[:, 200] .= 0
    @test row_error(matrix, zero_column, rhs, ComplexF64) == 1.0
    zero_rhs = copy(rhs)
    zero_rhs[:, 200] .= 0
    @test row_error(matrix, zero_column, zero_rhs, ComplexF64) < 1e-13
    @test row_error(1e-200 .* matrix, 1e200 .* solution, rhs, ComplexF64) < 1e-13

    # The memory of the check does not grow with the matrix and is what the
    # documented limits count. macOS rounds a large array up to 16 kB pages.
    allocated(system, values, right) =
        @allocated row_error(system, values, right, ComplexF64)
    for count in (1, 12, columns)
        values, right = solution[:, 1:count], rhs[:, 1:count]
        allocated(matrix, values, right)
        used = allocated(matrix, values, right)
        @test check_bytes(N, count, ComplexF64) <= used <=
              check_bytes(N, count, ComplexF64) + 2^14 + 4096
    end
    # Up to seven solutions share one small block, more are checked in tiles.
    @test check_bytes(100_000, 1, ComplexF64) < 60_000
    @test check_bytes(100_000, 7, ComplexF64) == 131_072
    @test check_bytes(N, columns, ComplexF64) ==
          check_bytes(100_000, 100_000, ComplexF64) < 1.4e6
    conditioning(; options...) = @allocated prepare_conditioned_system(
        matrix, rhs[:, 1]; preconditioner_M=matrix, options...)
    # The conditioned system and a copy of the original one for the check, and
    # without given factors also the retained preconditioner and its factors.
    # Half a matrix is left for the rounding of large arrays, which differs between
    # systems (98 kB on macOS). A further copy of the matrix exceeds the limit.
    for (matrices, options) in ((4, (;)), (2, (; preconditioner_factor=lu(matrix))))
        conditioning(; options...)
        used, matrix_bytes = conditioning(; options...), 16 * N^2
        limit = matrices * matrix_bytes + matrix_bytes ÷ 2 +
                check_bytes(N, N, ComplexF64) + 200 * N
        @test used <= limit < used + matrix_bytes
    end
end

@testset "Mass preconditioner of small structures" begin
    # The same plate with sides of 1 m and 0.1 mm has the same preconditioned
    # system. A fixed shift would turn the small preconditioner into an identity.
    conditioned = map((1.0, 1e-4)) do side
        mesh = make_rect_plate(side, side, 4, 4)
        rwg = build_rwg(mesh)
        masses = precompute_patch_mass(
            mesh, rwg, assign_patches_grid(mesh; nx=2, ny=2, nz=1))
        system = assemble_full_Z(
            assemble_Z_efie(mesh, rwg, 2π / (1.5 * side)), masses, fill(200.0, 4))
        mass = Matrix(sum(masses))
        preconditioner = make_left_preconditioner(masses; eps_rel=1e-6)
        @test preconditioner ≈ mass + 1e-6 * tr(mass) / rwg.nedges * I rtol=1e-12
        cond(preconditioner \ system)
    end
    @test conditioned[1] ≈ conditioned[2] rtol=1e-6
    @test make_left_preconditioner([zeros(2, 2)]; eps_rel=1e-6) == 1e-6 * I(2)
end
