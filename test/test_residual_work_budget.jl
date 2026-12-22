using Test, LinearAlgebra, Random, SparseArrays, DiffMoM

@testset "configurable exact residual work" begin
    default = DiffMoM._DEFAULT_MAX_TRUE_RESIDUAL_EXACT_TERMS
    @test DiffMoM._enforce_true_residual_exact_work(3, 1, "budget";
        max_true_residual_exact_terms=4) == 4
    @test_throws ArgumentError DiffMoM._enforce_true_residual_exact_work(3, 1, "budget";
        max_true_residual_exact_terms=3)
    @test DiffMoM._enforce_true_residual_exact_work(0, 0, "budget";
        max_true_residual_exact_terms=0) == 0
    @test_throws ArgumentError DiffMoM._enforce_true_residual_exact_work(default+1, 0, "default")
    @test DiffMoM._enforce_true_residual_exact_work(default+1, 0, "override";
        max_true_residual_exact_terms=default+1) == default+1
    @test_throws ArgumentError DiffMoM._enforce_true_residual_exact_work(0, 0, "invalid";
        max_true_residual_exact_terms=-1)

    A = ComplexF64[3.1 0.4 0.2; 0.7 2.3 0.1; 0.2 0.4 1.8]
    b = ComplexF64[1+1im, 2-0.5im, -1+0.25im]
    expected, expected_adjoint = setprecision(BigFloat, 4352) do
        high_A, high_b = Complex{BigFloat}.(A), Complex{BigFloat}.(b)
        ComplexF64.(high_A \ high_b), ComplexF64.(adjoint(high_A) \ high_b)
    end
    @test_throws ArgumentError DiffMoM._true_residual_ratio(A, expected, b, "zero budget";
        max_true_residual_exact_terms=0)
    @test DiffMoM._true_residual_ratio(A, expected, b, "bounded residual";
        max_true_residual_exact_terms=12) < 1e-14
    # Rounding errors decide whether a residual passes the limit 1e-15.
    S = sparse(A)
    for solver in (solve_gmres, solve_gmres_adjoint)
        strict = (; tol=1e-12, true_residual_factor=1e-3, memory=3)
        @test_throws ArgumentError solver(S, b; strict..., max_true_residual_exact_terms=0)
        values, _ = solver(S, b; strict..., max_true_residual_exact_terms=12)
        oracle = solver === solve_gmres ? expected : expected_adjoint
        @test isapprox(values, oracle; rtol=1e-11, atol=0)
    end
    for solver in (solve_forward, solve_system)
        strict = (; solver=:gmres, gmres_tol=1e-12, true_residual_factor=1e-3, gmres_memory=3)
        @test_throws ArgumentError solver(S, b; strict..., max_true_residual_exact_terms=0)
        @test isapprox(solver(S, b; strict..., max_true_residual_exact_terms=12),
            expected; rtol=1e-11, atol=0)
        @test_throws ArgumentError solver(A, b; max_true_residual_exact_terms=-1)
    end

    mesh = make_rect_plate(0.08, 0.06, 2, 1)
    rwg = build_rwg(mesh)
    @test rwg.nedges == 3
    options = (; tol=1e-12, maxiter=200, check_gmres_convergence=true,
        check_true_residual=true, true_residual_factor=1e-3,
        max_true_residual_exact_terms=0)
    state = DiffMoM._retain_scattering_state(mesh, rwg, S, nothing, nothing,
        copy(b), copy(expected), 3e9, 299792458.0, 3, :dense_gmres,
        options, 2_000_000_000)
    previous_rhs, previous_current = copy(state.rhs), copy(state.I_coeffs)
    @test_throws ArgumentError solve_prepared!(state)
    @test state.rhs == previous_rhs
    @test state.I_coeffs == previous_current
    @test state.rhs_revision == 0
    @test isapprox(solve_prepared!(state; max_true_residual_exact_terms=12),
        expected; rtol=1e-13, atol=0)
    @test state.last_solve.max_true_residual_exact_terms == 12
    @test state.solver_options.max_true_residual_exact_terms == 0
    @test isapprox(solve_prepared_adjoint!(state, b; max_true_residual_exact_terms=12),
        expected_adjoint; rtol=1e-13, atol=0)
    @test state.rhs_revision == 1

    k = 2pi * 3e9 / 299792458.0
    wave = make_plane_wave(Vec3(0.0, 0.0, -k), 1.0, Vec3(1.0, 0.0, 0.0))
    _, physical = solve_scattering(mesh, 3e9, wave; method=:dense_direct,
        return_state=true, check_resolution=false, verbose=false,
        max_true_residual_exact_terms=12)
    @test physical.solver_options.max_true_residual_exact_terms == 12
    pair = build_nested_rwg_pair(mesh)
    _, fine = solve_scattering(pair.fine_mesh, 3e9, wave; method=:dense_direct,
        return_state=true, check_resolution=false, verbose=false)
    system = prepare_galerkin_error(physical, pair, fine.operator, fine.rhs)
    @test system.coarse.solver_options.max_true_residual_exact_terms == 12
    @test system.coarse.last_solve.max_true_residual_exact_terms == 12
end

@testset "A residual check uses exact work only where rounding errors decide" begin
    exact(A, x, b) = setprecision(BigFloat, 400) do
        high = Complex{BigFloat}.(b)
        Float64(norm(Complex{BigFloat}.(A) * Complex{BigFloat}.(x) - high) / norm(high))
    end
    rng = MersenneTwister(5)
    decided = Dict(:dense => 0, :sparse => 0)
    for trial in 1:400
        n = rand(rng, 2:9)
        A = randn(rng, ComplexF64, n, n) + n * I
        b = randn(rng, ComplexF64, n) * 10.0^rand(rng, -20:20)
        adjoint_system = isodd(trial ÷ 2)
        x = adjoint_system ? A' \ b : A \ b
        iseven(trial) && (x .+= norm(x) * 10.0^rand(rng, -15:-9) .* randn(rng, ComplexF64, n))
        ratio = exact(adjoint_system ? A' : A, x, b)
        limit = ratio * 2.0^rand(rng, (-20, -3, -0.01, 0.01, 3, 20))
        # With an empty work budget every decision has to be right or refused.
        for (kind, operator) in (:dense => A, :sparse => sparse(A))
            result = try
                DiffMoM._assert_true_residual(adjoint_system ? operator' : operator,
                    x, b, "decision"; tol=limit, factor=1.0, max_true_residual_exact_terms=0)
            catch err
                err
            end
            result isa ArgumentError && continue
            decided[kind] += 1
            @test result isa (ratio <= limit ? Float64 : GMRESConvergenceError)
            result isa Float64 && @test abs(result - ratio) <= limit
        end
    end
    @test decided[:dense] == 400 && 100 < decided[:sparse] < 400

    # All rows of a good solution cancel to the level of their rounding errors.
    n = 1500
    A = Matrix{ComplexF64}(2I, n, n) + randn(rng, ComplexF64, n, n) / sqrt(n)
    b = randn(rng, ComplexF64, n)
    for (solver, operator) in ((solve_gmres, A), (solve_gmres_adjoint, A'))
        x, stats = solver(A, b; tol=1e-12, memory=80)
        @test stats.solved && norm(operator * x - b) <= 1e-10norm(b)
        @test_throws GMRESConvergenceError solver(A, b; tol=1e-12, memory=80,
            true_residual_factor=1e-6)
    end
end

@testset "Electrically small bodies and repeated solves with more than 1414 unknowns" begin
    mesh = make_rect_plate(0.05, 0.05, 23, 23)
    k = 2pi * 3e9 / 299792458.0
    wave = make_plane_wave(Vec3(0.0, 0.0, -k), 1.0, Vec3(1.0, 0.0, 0.0))
    options = (; return_state=true, check_resolution=false, verbose=false)
    result, state = solve_scattering(mesh, 3e9, wave; method=:dense_gmres, options...)
    @test result.N == 1541 && result.gmres_residual < 1e-10
    direct = DiffMoM._retain_scattering_state(state.mesh, state.rwg, state.operator,
        lu(state.operator), nothing, copy(state.rhs), copy(state.I_coeffs),
        3e9, 299792458.0, 3, :dense_direct, (;), 2_000_000_000)
    b = randn(MersenneTwister(6), ComplexF64, result.N)
    for retained in (state, direct)
        @test norm(state.operator * solve_prepared!(retained; rhs=b) - b) <= 1e-9norm(b)
        @test norm(state.operator' * solve_prepared_adjoint!(retained, b) - b) <= 1e-9norm(b)
        @test only(retained.last_solve.true_residuals) < 1e-9
    end
    unchecked = solve_scattering(mesh, 3e9, wave; method=:dense_gmres,
        check_true_residual=false, check_resolution=false, verbose=false)
    @test unchecked.gmres_residual < 1e-10
end

@testset "GMRES reports its residuals" begin
    A = Matrix(Diagonal(range(1.0, 5.0, 40) .+ 0.5im))
    b = ComplexF64.(1:40)
    # GMRES minimizes the residual over the Krylov space.
    residual(M, steps) = begin
        products = reduce(hcat, [M^p * b for p in 1:steps])
        norm(b - products * (products \ b)) / norm(b)
    end
    for (solve, M) in ((solve_gmres, A), (solve_gmres_adjoint, A'))
        failure = try
            solve(A, b; tol=1e-10, maxiter=4)
        catch err
            err
        end
        @test failure isa GMRESConvergenceError
        reported = match(r"relative_residual=([^,]+),", failure.message)
        @test parse(Float64, reported[1]) ≈ residual(M, 4) rtol=1e-8
        _, stats = solve(A, b; tol=1e-10)
        @test stats.residuals[1:5] / stats.residuals[1] ≈
              [1; [residual(M, steps) for steps in 1:4]] rtol=1e-8
    end
end
