module WeightedVoltageRangeTests
using DiffMoM, Test

@testset "Weighted residuals must retain a finite relative voltage" begin
    residual=DiffMoM._planar_projection_voltage_residual
    @test residual(ComplexF64[1e-200],[1.],1.)>1e-210
    for s in (1e-200,1.,1e200)
        x=ComplexF64[(3+4im)*s,-12im*s]
        @test residual(x,[2.,2.],sqrt(2.))≈s*(13/sqrt(8.)) rtol=8eps(Float64)
    end
    @test residual(ComplexF64[1e308],[.5],2.)==1e308
    tiny=nextfloat(0.)
    @test residual(fill(complex(tiny),4),fill(2.,4),1.)==tiny
    for norm in (tiny,1e-320,1e-300,1e300,floatmax(Float64))
        @test residual(ComplexF64[norm],[1.],norm)==1.
    end
    @test !isfinite(residual(ComplexF64[Inf],[1.],1.))
end
end
