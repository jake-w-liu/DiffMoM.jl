module ResidualWorkspaceTests

using DiffMoM, SparseArrays, Test

@testset "Exact residual workspace and component guards" begin
    for R in (Float32, Float64)
        e = R === Float32 ? 16 : 128
        lo, hi = ldexp(one(R), -e), ldexp(one(R), e + 1)
        for v in (prevfloat(lo), lo, prevfloat(hi), hi, nextfloat(zero(R)),
                  -zero(R), R(Inf), R(NaN))
            extreme = !isfinite(v) || (!iszero(v) && abs(exponent(abs(v))) > e)
            @test DiffMoM._ieee_dense_extreme_factor(complex(one(R), v), R) == extreme
        end
    end
    @test DiffMoM._gmres_max_component_exponent([0.0, -0.0]) == typemin(Int)
    @test DiffMoM._gmres_max_component_exponent([0.5im, nextfloat(0.)]) == -1
    # The ordinary product needs the full imaginary sum even when a real
    # operation has already lost exactness.
    A = ComplexF64[0.1 2 4; 1 2 4; 1 1 0]
    x = ComplexF64[0.1, im, 2im]
    _, si, er, ei = DiffMoM._ieee_dense_row_exact_reduction(A, x, 1, Float64, true)
    @test !er && ei && si == 10
    @test DiffMoM._true_residual_dense_fallback_rows(A, x, A*x).exact == [false, true, true]

    function ratio(M, a, b)
        DiffMoM._mixed_true_residual_ratio_bigfloat(M, a, b, zeros(ComplexF64, 1), trues(1))
    end
    state = (precision(BigFloat), rounding(BigFloat))
    for mode in (RoundNearest, RoundDown, RoundUp, RoundToZero, RoundFromZero)
        setrounding(BigFloat, mode) do
            setprecision(BigFloat, 192) do
                for R in (Float32, Float64)
                    # Extremal products cancel, leaving the smallest subnormal.
                    hi, lo = floatmax(R), nextfloat(zero(R))
                    M = sparse(Complex{R}[hi lo -hi])
                    @test ratio(M, Complex{R}[hi, im, hi], ComplexF64[lo]) == Float64(sqrt(BigFloat(2)))
                    @test DiffMoM._true_residual_exact_term_count(M, trues(1)) == 3
                    @test_throws ArgumentError DiffMoM._preflight_true_residual_exact_work(
                        M, trues(1), "test"; max_true_residual_exact_terms=3)
                end
                # Each operand in turn carries a bit invisible to Float64.
                n = big(1) << 70
                for T in (BigInt, BigFloat)
                    @test ratio(sparse(T[n+1 -n]), ones(2), [1.0]) == 0
                    @test ratio(sparse([1.0 -1.0]), T[n+1, n], [1.0]) == 0
                    @test ratio(sparse([0x1p70 1.0]), ones(2), T[n+1]) == 0
                end
                @test precision(BigFloat) == 192 && rounding(BigFloat) === mode
            end
        end
    end
    @test (precision(BigFloat), rounding(BigFloat)) == state
end

end

module SolverRangeRegressionTests

using DiffMoM, LinearAlgebra, SparseArrays, Test

@testset "A true residual remains relative at the limits of Float64" begin
    d = Diagonal(ones(ComplexF64, 2))
    for a in (floatmax(), nextfloat(0.0))
        b = ComplexF64[a, a]
        @test DiffMoM._true_residual_ratio(d, ComplexF64[0, a], b, "diagonal") ≈
              inv(sqrt(2)) rtol=2eps()
        for matrix in (Matrix(d), sparse(d), d)
            @test DiffMoM._true_residual_ratio(matrix, zeros(ComplexF64, 2), b, "zero") == 1.0
        end
    end
    b = fill(ComplexF64(1.35e308), 2)
    @test DiffMoM._true_residual_ratio(d, -b, b, "opposite") == 2.0
    @test DiffMoM._true_residual_ratio(d, ComplexF64[0, -b[2]], b, "late overflow") ≈ sqrt(2.5)
    # A small preconditioned residual does not certify the physical equation.
    P = DiagonalPreconditionerData(ComplexF64[1, 1e-10], Inf, 0.5)
    for solve in (solve_gmres, solve_gmres_adjoint)
        x, stats = solve(d, b; preconditioner=P, check_true_residual=false)
        @test stats.solved && norm(x ./ b .- 1) / sqrt(2) > 0.7
        @test_throws GMRESConvergenceError solve(d, b; preconditioner=P)
        for value in (big(2.0)^1100, big(2.0)^(-1090))
            @test_throws ArgumentError solve(d, [one(value), value])
        end
    end
end

@testset "Krylov normalization respects operator storage and inverse units" begin
    tiny = 0x1p-680
    M = ComplexF64[tiny 0; 0 2tiny]
    local_mass = LocalMassMatrix(2, [2, 1], [2, 1], ComplexF64[2tiny, tiny])
    expected = ComplexF64[2-im, -1+im]
    for A in (adjoint(M), transpose(sparse(M)), Hermitian(M), Symmetric(M),
              Diagonal(diag(M)), local_mass)
        b = M * expected
        @test first(solve_gmres(A, b)) ≈ expected rtol=1e-13
    end
    for s in (1e-10, 0x1p690)
        A = s .* ComplexF64[2+im 0.1; 0.1im 3-im]
        original = copy(A)
        P = build_nearfield_preconditioner(sparse(A); factorization=:diag)
        inverse = copy(P.dinv)
        for side in (:left, :right), solve in (solve_gmres, solve_gmres_adjoint)
            b = (solve === solve_gmres ? A : adjoint(A)) * expected
            x, stats = solve(A, b; preconditioner=P, precond_side=side,
                             memory=1, tol=1e-11, maxiter=100)
            @test stats.solved && stats.niter > 1
            @test x ≈ expected rtol=1e-10
        end
        @test A == original && P.dinv == inverse
    end
end

@testset "ILU requires finite triangular factors with populated, nonzero pivots" begin
    for A in (spzeros(ComplexF64, 2, 2), sparse(ComplexF64[1 1; 0 0]),
              sparse(ComplexF64[1 1; 1 1]))
        @test_throws SingularException build_nearfield_preconditioner(A; factorization=:ilu)
    end
    # Elimination creates the second pivot although the input stores none.
    A = sparse(ComplexF64[1 1; 1 0])
    P = build_nearfield_preconditioner(A; factorization=:ilu)
    @test nnz(A) == 3
    @test NearFieldOperator(P) * ComplexF64[1, 2] == ComplexF64[2, -1]
    @test NearFieldAdjointOperator(P) * ComplexF64[2, 1] == ComplexF64[1, 1]
end

@testset "Adjoint reductions preserve the signed derivative and input precision" begin
    for reactive in (false, true)
        s = reactive ? -1 : 1
        for (m, x, y, expected) in ((nextfloat(0.0), 0.5, 1., nextfloat(0.0)),
                                  (Float32(0x1p70), Float32(0x1p70), Float32(0x1p70), 0x1p211),
                                  (Float32(0x1p-70), Float32(0x1p-70), Float32(0x1p-70), 0x1p-209))
            current = [reactive ? complex(zero(x), x) : complex(x)]
            @test gradient_impedance([fill(m, 1, 1)], current, [y]; reactive) == [s*expected]
        end
    end
    cfg = DensityConfig(3.0, 1., 0.5)
    @test gradient_density([fill(0x1p60, 1, 1)], [1.], [1.], [0x1p-540], cfg) ==
          [-6 * 0x1p-1020]
    vals = Float32[2^25, 1, -2^25, 1]
    x = ones(Float32, 4)
    for M in (Matrix(Diagonal(vals)), sparse(Diagonal(vals)),
              LocalMassMatrix(4, collect(1:4), collect(1:4), vals))
        @test gradient_density([M], x, x, [1.], DensityConfig(1., 1., 0.5)) == [-4.0]
        @test gradient_impedance([M], x, x) == [4.0]
    end
    a = Int64(1) << 34
    @test compute_objective([a], [a;;]) == big(2)^102
    @test solve_adjoint(ComplexF64[1;;], [a;;], [a]) == [0x1p68]
end

@testset "Verbose GMRES optimizers accept block and permuted preconditioners" begin
    A = Matrix{ComplexF64}(I, 2, 2)
    b = ones(ComplexF64, 2)
    block = BlockDiagPrecondData([lu(A)], [[1, 2]], 2, 1.)
    d = DiagonalPreconditionerData(b, Inf, 0.5)
    permuted = PermutedPrecondData(d, [2, 1], [2, 1], 2, 0.5)
    for P in (block, permuted)
        opts = (; solver=:gmres, maxiter=1, nf_preconditioner=P)
        (theta, opt), (_, dir) = redirect_stdout(devnull) do
            (optimize_lbfgs(2A, [A], b, A, [0.]; opts...),
             optimize_directivity(2A, [A], b, A, 2A, [0.]; opts...))
        end
        @test last(opt).J ≈ 2 / (2 - only(theta))^2
        @test only(dir).J ≈ 0.5
    end
end

end

module SolverMixedPrecisionTests

using DiffMoM, LinearAlgebra, SparseArrays, Test

@testset "Exact residual checks see bits omitted by ComplexF64" begin
    gap = 0x1p-70
    for v in (big(1.) + gap, (big(1) << 70) + 1)
        b = ComplexF64[v]
        x = ComplexF64[1]
        for A in (fill(v, 1, 1), sparse(fill(v, 1, 1)), LocalMassMatrix(1,[1],[1],[v]))
            @test DiffMoM._true_residual_ratio(A, x, b, "mixed") == gap
            @test_throws ArgumentError DiffMoM._true_residual_ratio(
                A, x, b, "budget"; max_true_residual_exact_terms=0)
        end
        @test_throws GMRESConvergenceError DiffMoM._assert_true_residual(
            ComplexF64[1;;], b, [v], "original RHS"; tol=gap/2, factor=1.)
    end
    for v in (big(2.)^1090, big(2.)^(-1090))
        @test solve_adjoint_rhs([v;;], [v]) == [1]
    end
    tiny = 0x1p-700
    S = sparse(ComplexF64[2tiny tiny; 0 3tiny])
    for op in (Hermitian(S),Symmetric(S))
        b = op * ComplexF64[1,-1]
        @test first(solve_gmres(op,b)) ≈ ComplexF64[1,-1] rtol=1e-13
    end
end

@testset "Angle masks and normalized log power near ties" begin
    δ = 1e-9
    grid = SphGrid(reshape([cos(δ),sin(δ),0.], 3,1), [π/2], [δ], [1.])
    for α in (0., δ/10, 2δ)
        @test only(direction_mask(grid, Vec3(1,0,0); half_angle=α)) == (α >= δ)
    end
    g = make_sph_grid(9,12)
    @test all(i -> direction_mask(g, Vec3(g.rhat[:,i]); half_angle=0.)[i], eachindex(g.w))

    a = 1e25
    b = prevfloat(a)
    reference = Float64(log(big(a) / big(b)))
    for kind in (:smoothmax_log, :sum_log)
        value, _ = DiffMoM._multiangle_objective_scales([a],[1.],kind,[b],1.)
        @test value ≈ reference rtol=2eps()
    end
    value, scales = DiffMoM._multiangle_objective_scales(
        [a,a], ones(2), :smoothmax_log, [a,b], 1e20)
    @test value ≈ reference rtol=2eps()
    @test scales == [0.,inv(a)]
    value, _ = DiffMoM._multiangle_objective_scales(
        [10.,0.1],ones(2),:sum_log,ones(2),1.)
    @test value ≈ Float64(log(10 * big(0.1))) rtol=2eps()
end

end

module SolverReuseTests

using DiffMoM, LinearAlgebra, SparseArrays, Test

struct CountingOperator <: AbstractMatrix{ComplexF64}
    A::Matrix{ComplexF64}
end
const calls = Ref(0)
Base.size(o::CountingOperator) = size(o.A)
Base.getindex(o::CountingOperator, i::Int, j::Int) = o.A[i,j]
function LinearAlgebra.mul!(y::AbstractVector{ComplexF64}, o::CountingOperator,
                            x::AbstractVector{ComplexF64})
    calls[] += 1
    return mul!(y,o.A,x)
end

@testset "Retained GMRES checks and reports the same residual" begin
    mesh = make_rect_plate(0.08,0.06,2,1)
    rwg = build_rwg(mesh)
    A = ComplexF64[3.1 0.4 0.2; 0.7 2.3 0.1; 0.2 0.4 1.8]
    b = ComplexF64[1+im, 2-0.5im, -1+0.25im]
    function run(check)
        opts = (; tol=1e-12, check_true_residual=check)
        state = DiffMoM._retain_scattering_state(mesh, rwg, CountingOperator(A),
            nothing, nothing, copy(b), A \ b, 3e9, 299792458.0, 3,
            :dense_gmres, opts, 2_000_000)
        calls[] = 0
        currents = solve_prepared!(state; rhs=hcat(b,2b))
        @test currents ≈ A \ hcat(b,2b) rtol=1e-12
        @test maximum(state.last_solve.true_residuals) < 1e-12
        return calls[]
    end
    @test run(true) == run(false)
    opts = (; tol=1e-8, maxiter=1, check_gmres_convergence=false,
            check_true_residual=true)
    state = DiffMoM._retain_scattering_state(mesh,rwg,A,nothing,nothing,copy(b),
        A \ b, 3e9, 299792458.0, 3, :dense_gmres, opts, 2_000_000)
    @test_throws GMRESConvergenceError solve_prepared!(state; rhs=hcat(zero(b),b))
    @test iszero(state.rhs_revision) && state.rhs == b && state.last_solve === nothing
end

@testset "Iterations of an operator without stored entries do not depend on its scale" begin
    A = ComplexF64[4-2im 1 0 0.5im 0; 0 3 1im 0 1; 1 0 5+im 1 0; 0 0.5 0 2-3im 1; 1im 0 1 0 6]
    b = ComplexF64[1, 2im, -1, 0.5, 3-im]
    for (solve, M) in ((solve_gmres, A), (solve_gmres_adjoint, A'))
        reference, stats = solve(CountingOperator(A), b; tol=1e-10)
        @test reference ≈ M \ b rtol=1e-9
        for scale in (0x1p-40, 0x1p-600, 0x1p300)
            x, scaled_stats = solve(CountingOperator(scale * A), b; tol=1e-10)
            @test scaled_stats.niter == stats.niter
            @test x == reference / scale
        end
    end
    mesh = make_rect_plate(0.8e-6, 0.8e-6, 6, 6)
    rwg = build_rwg(mesh)
    k = 2pi / 1e-6
    v = assemble_v_plane_wave(mesh, rwg, Vec3(0,0,-k), 1.0, Vec3(1,0,0))
    current = assemble_Z_efie(mesh, rwg, k) \ v
    for operator in (build_aca_operator(mesh, rwg, k; leaf_size=16, aca_tol=1e-9),
                     matrixfree_efie_operator(mesh, rwg, k))
        @test first(solve_gmres(operator, v; tol=1e-8, memory=96)) ≈ current rtol=1e-5
    end
end

@testset "Returned currents are independent of the retained state" begin
    mesh = make_rect_plate(0.08,0.06,2,1)
    k = 2pi * 3e9 / 299792458.0
    wave = make_plane_wave(Vec3(0,0,-k), 1.0, Vec3(1,0,0))
    result, state = solve_scattering(mesh, 3e9, wave; method=:dense_direct,
        return_state=true, check_resolution=false, verbose=false)
    current = copy(result.I_coeffs)
    result.I_coeffs ./= maximum(abs, result.I_coeffs)
    again = solve_prepared!(state)
    @test again ≈ current rtol=1e-12
    again .*= 2
    @test solve_prepared!(state; rhs=2state.rhs) ≈ 2current rtol=1e-12
    @test state.I_coeffs ≈ 2current rtol=1e-12
end

@testset "Independent preconditioner and angular input scales" begin
    A = ComplexF64[1 2;0 1]
    P = DiagonalPreconditionerData(fill(ComplexF64(0x1p-400), 2), Inf, 0.5)
    for side in (:left,:right)
        x,_ = solve_gmres(A,ComplexF64[5,2]; preconditioner=P,precond_side=side)
        @test x ≈ ComplexF64[1,2] rtol=2e-14
    end
    δ = 1e-5
    grid = SphGrid(reshape([cos(δ),sin(δ),0.], 3,1), [π/2], [δ], [1.])
    @test only(direction_mask(grid,Vec3(1,0,0); half_angle=Float32(2δ)))
end

@testset "The residual uses the stored coefficients and original RHS" begin
    x = ComplexF64[nextfloat(0.)]
    d = Diagonal(ComplexF64[1.25])
    @test DiffMoM._true_residual_ratio(d,x,x,"diagonal";
        max_true_residual_exact_terms=2) == 0.25
    @test_throws ArgumentError DiffMoM._true_residual_ratio(d,x,x,"diagonal";
        max_true_residual_exact_terms=1)
    for solve in (solve_gmres,solve_gmres_adjoint)
        @test_throws GMRESConvergenceError solve(d,x)
    end
    a = ComplexF64[1;;]
    for A in (a, sparse(a), Diagonal(vec(a)), LocalMassMatrix(1,[1],[1],vec(a)),
              CountingOperator(a))
        small = [big(1.25)*big(nextfloat(0.))]
        @test DiffMoM._true_residual_ratio(A,x,x,"small"; original_rhs=small) == 0.2
        large = ComplexF64[0x1p60]
        @test DiffMoM._true_residual_ratio(A,large,large,"large";
            original_rhs=[(Int64(1)<<60)+1]) == 0x1p-60
        @test_throws GMRESConvergenceError solve_gmres(A,[(1-big(1e-6))*big(nextfloat(0.))])
    end
    mesh = make_rect_plate(0.08,0.06,1,1)
    rwg = build_rwg(mesh)
    opts = (;tol=0x1p-71,true_residual_factor=1.)
    state = DiffMoM._retain_scattering_state(mesh,rwg,a,nothing,nothing,
        ComplexF64[1],ComplexF64[1],3e9,299792458.0,3,:dense_gmres,opts,2_000_000)
    b = [big(1.)+0x1p-70]
    for rhs in (b,hcat(ones(1),b))
        @test_throws GMRESConvergenceError solve_prepared!(state;rhs)
        @test_throws GMRESConvergenceError solve_prepared_adjoint!(state,rhs)
        @test iszero(state.rhs_revision) && state.last_solve === nothing
    end
end

@testset "Mixed precision in either first product of a sensitivity" begin
    for (left,values,right,expected) in (
            ([Int64(1)<<32], [Int64(5)<<30], [1.], 5*0x1p63),
            (Float32[2^20+1,1], Float32[2^20-1,1], [1.,-0x1p40+100], 198.))
        n = length(values)
        local_mass = LocalMassMatrix(n,collect(1:n),collect(1:n),values)
        for M in (Matrix(Diagonal(values)),sparse(Diagonal(values)),local_mass,Diagonal(values)),
            (λ,x) in ((left,right),(right,left))
            @test only(gradient_impedance([M],x,λ)) == expected
            @test only(gradient_density([M],x,λ,[1.],DensityConfig(1.,1.,0.5))) == -expected
        end
    end
end

@testset "Banded and triangular residuals retain products below the rounding threshold" begin
    x = ComplexF64[nextfloat(0.)]
    for assemble in (
            d -> Bidiagonal(d,ComplexF64[],:U),
            d -> Tridiagonal(ComplexF64[],d,ComplexF64[]),
            d -> SymTridiagonal(d,ComplexF64[]),
            d -> UpperTriangular(reshape(d,1,1)),
            d -> LowerTriangular(sparse(reshape(d,1,1))),
            d -> Hermitian(Diagonal(d)))
        A = assemble(ComplexF64[1.25])
        @test DiffMoM._true_residual_ratio(A,x,x,"structured") == 0.25
        @test_throws GMRESConvergenceError solve_gmres(A,x)
        tiny = assemble(ComplexF64[1.25e-220])
        @test first(solve_gmres(tiny,ComplexF64[1e-220])) ≈ [0.8] rtol=1e-14
    end
    s = 0.75*0x1p-1023
    A = ComplexF64[s;;]
    P = build_nearfield_preconditioner(sparse(A);factorization=:diag)
    for solver in (solve_gmres,solve_gmres_adjoint), side in (:left,:right)
        y,_ = solver(A,ComplexF64[2.25s];preconditioner=P,precond_side=side)
        @test y ≈ [2.25] rtol=1e-14
    end
end

@testset "Integer adjoints and sensitivities guard against conjugation overflow" begin
    w = ComplexF64[im]
    cfg = DensityConfig(1.,1.,0.5)
    for q in (complex(UInt8(0),UInt8(1)),complex(Int64(0),typemin(Int64)))
        A = fill(q,1,1)
        expected = Float64(2*big(imag(q)))
        @test only(gradient_impedance([A],[1.],w)) == expected
        @test only(gradient_density([A],[1.],w,[1.],cfg)) == -expected
        @test only(gradient_impedance([sparse([1.;;])],w,[q])) == expected
        @test only(gradient_density([sparse([1.;;])],w,[q],[1.],cfg)) == -expected
        target = inv(conj(big(q)))
        @test only(solve_adjoint_rhs(A,ComplexF64[1])) ≈ target rtol=1e-14
        for M in (A, sparse(A), LocalMassMatrix(1,[1],[1],[q]), Diagonal([q]))
            y,_ = solve_gmres_adjoint(M,ComplexF64[1])
            @test only(y) ≈ target rtol=1e-14
        end
        Q = [zero(q) q;conj(q) zero(q)]
        @test_throws ArgumentError compute_objective(ComplexF64[1,im],Q)
        @test_throws ArgumentError solve_adjoint(Matrix{ComplexF64}(I,2,2),Q,ComplexF64[1,im])
    end
    n = Int64(1)<<60
    for Z in (Complex{Int64}[1 0;n 1],Complex{BigFloat}[1 0;n 1]),
        rhs in ([n+1,1],Complex{Int64}[n+1,1])
        @test solve_adjoint_rhs(Z,rhs) == [1,1]
    end
    for (T,k) in ((Float32,Int64(1)<<29),(Float64,n))
        rhs = [k+1,1]
        @test solve_forward(T[1 k;0 1],rhs) == [1,1]
        @test solve_forward(Int64[1 k+1;0 1],T[k,1]) == [-1,1]
        @test solve_adjoint(T[1 0;k 1],T[1 0;0 1],rhs) == [1,1]
    end
end

@testset "Fixed-pattern CSC does not re-enter sparse materialization" begin
    for s in (1.0,0x1p-550)
        A = SparseArrays.fixed(sparse(ComplexF64[s;;]))
        budget = DiffMoM._gmres_workspace_bytes(1,1) + 56
        x,_ = solve_gmres(A,ComplexF64[s]; memory=1, max_workspace_bytes=budget)
        @test x == [1]
        @test A[1,1] == s
    end
end

@testset "Small smooth maximum corrections retain their effective weights" begin
    for (powers,weights,beta) in (
            ([1.,exp(-40.)],ones(2),1.),
            ([1.,exp(-40.)],[0.5,0.5],1e-12),
            ([1.,1.001],[0.5,0.5],1e-12))
        value, scales = DiffMoM._multiangle_objective_scales(
            powers,weights,:smoothmax_log,ones(2),beta)
        terms = big.(weights) .* big.(powers).^big(beta)
        @test value ≈ Float64(log(sum(terms))/beta) rtol=2eps()
        @test scales ≈ Float64.(terms ./ (sum(terms) .* powers)) rtol=2eps()
    end
end

end
