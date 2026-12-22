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
            @test length(mass) == length(plain)
            # The power has its maximum where all resistances reach the lower
            # bound. Only such an optimum may end the search early.
            @test length(plain) == 5 || iszero(plain[end].gnorm)
            @test [step.J for step in mass] ≈ [step.J for step in plain] rtol=1e-6
            @test [step.gnorm for step in mass] ≈
                  [step.gnorm for step in plain] rtol=1e-6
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
