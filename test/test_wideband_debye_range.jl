using DiffMoM,Test

@testset "Wideband Debye finite products and coherent pole sums" begin
    oracle(f,epsi,delta,tau)=setprecision(BigFloat,8192) do
        ComplexF64(Complex{BigFloat}(epsi)+sum(BigFloat(d)/
            complex(one(BigFloat),2BigFloat(pi)*BigFloat(f)*BigFloat(t)) for (d,t) in zip(delta,tau);init=zero(Complex{BigFloat})))
    end
    for (f,t) in ((1e308,1e-308),(1e-308,1e308),(1e200,1e-200),(0.,1e308))
        expected=oracle(f,1.,[1.],[t])
        @test wideband_debye_epsr_3d(f;eps_inf=1,delta=[1.],tau=[t]) ≈ expected rtol=4eps(Float64)
        model=WidebandDebyePermittivity3D(1,[1.],[t])
        @test material_epsr_3d(model,f) ≈ expected rtol=4eps(Float64)
    end
    for f in (0.,1e9)
        d=[1e16,3.,-1e16];t=fill(1e-9,3)
        @test wideband_debye_epsr_3d(f;eps_inf=0,delta=d,tau=t,passive=false) ≈ oracle(f,0,d,t) rtol=4eps(Float64)
    end
    @test_throws OverflowError wideband_debye_epsr_3d(0.;eps_inf=1e308,delta=[1e308],tau=[1.],passive=false)
    @test_throws ErrorException wideband_debye_epsr_3d(1e308;eps_inf=1,delta=[1.,NaN],tau=[1e-308,1.])
    d=[1.,2.,3.];t=[1e-10,1e-9,1e-8]
    wideband_debye_epsr_3d(1e9;eps_inf=1,delta=d,tau=t)
    @test (@allocated wideband_debye_epsr_3d(1e9;eps_inf=1,delta=d,tau=t)) <= 256
end

@testset "Largest loss tangent of the wideband Debye fit" begin
    # Closed form for a continuum of poles in place of their sum: eps_inf
    # vanishes at this loss tangent.
    largest_loss(half_decades) =
        (2atan(exp10(half_decades)) - pi / 2) / (half_decades * log(10))
    for half_decades in 1:3
        fit(loss) = wideband_debye_3d(4.3, loss, 1e9; half_decades=half_decades)
        limit = largest_loss(half_decades)
        @test real(fit(0.99limit).eps_inf) ≈ 0.01 * 4.3 rtol=0.05
        @test_throws "reduce half_decades or tand_ref" fit(1.01limit)
    end
    # The advice of the message helps.
    @test_throws "reduce half_decades or tand_ref" wideband_debye_3d(4.3, 0.3, 1e9)
    @test material_epsr_3d(wideband_debye_3d(4.3, 0.3, 1e9; half_decades=2), 1e9) ≈
          4.3 * (1 - 0.3im)
end
