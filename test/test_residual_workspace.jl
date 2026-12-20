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
