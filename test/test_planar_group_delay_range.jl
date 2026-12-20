module PlanarGroupDelayRangeTests
using DiffMoM, Test

samples(phases)=[ComplexF64[0 cis(phase);cis(phase) 0] for phase in phases]

@testset "Group delay retains distinct Hz knots and stable quadratic differences" begin
    close=[1e9,nextfloat(1e9),nextfloat(nextfloat(1e9))]
    @test length(unique(2pi.*close))<length(close)
    for phase in (0.,.5,-2.),count in (2,3)
        data=PlanarNetworkData(close[1:count],samples(fill(phase,count)))
        @test planar_equation_curves(data).group_delay_s==zeros(count)
    end
    for scale in (1e-200,1.,1e200),nodes in ([1.,2.,4.],[1.,1.2,1.4,2.3,3.7])
        frequencies=scale.*nodes
        phases=0.1 .* nodes
        data=PlanarNetworkData(frequencies,samples(phases))
        expected=fill(-.1/(2pi*scale),length(nodes))
        @test planar_equation_curves(data).group_delay_s≈expected rtol=3e-14
        # Quadratic phase tests all endpoint and interior nonuniform stencils.
        data=PlanarNetworkData(frequencies,samples(0.1 .* nodes.^2))
        expected=-0.2 .* nodes./scale./(2pi)
        @test planar_equation_curves(data).group_delay_s≈expected rtol=3e-14
    end
    data=PlanarNetworkData([1.,2.,4.],samples([.1,.2,.4]))
    data.s[2][2,1]=0
    @test all(isnan,planar_equation_curves(data).group_delay_s)
    x=[1.,2.,4.];y=[.1,.2,.4]
    DiffMoM._curve_derivative(x,y,2)
    measured=@allocated DiffMoM._curve_derivative(x,y,2)
    @test measured<=32
end

@testset "Curves retain representable values after angular-frequency conversion" begin
    # S=0 implies Zin=conj(z0). Choose known inductive and capacitive loads.
    samples=[zeros(ComplexF64,2,2) for i=1:3]
    data=PlanarNetworkData([0.,1e9,1e308],samples;z0=[50-1e300im,50+1e300im])
    curves=planar_equation_curves(data)
    @test isnan(curves.l_eff_h[1,1]) && isnan(curves.c_eff_f[1,2])
    for k=2:3
        angular=2big(pi)*BigFloat(data.frequencies[k])
        @test curves.l_eff_h[k,1]≈Float64(BigFloat(1e300)/angular) rtol=3eps()
        @test curves.c_eff_f[k,2]==Float64(inv(angular*BigFloat(1e300)))
    end
    @test curves.c_eff_f[2,2]>0
    for count in (2,3)
        step=1e-309
        knots=step.*collect(0:count-1)
        matrices=[ComplexF64[0 0;cis(j) 0] for j=0:count-1]
        result=planar_equation_curves(PlanarNetworkData(knots,matrices))
        expected=Float64(-inv(2big(pi)*BigFloat(step)))
        @test all(t->isapprox(t,expected;rtol=4eps()),result.group_delay_s)
    end
end

@testset "Stripline speed avoids angular-frequency overflow" begin
    f=1e308
    theta=.5
    speed=3e8
    len=theta/(2pi)*speed/f
    Y=ComplexF64[-im*cot(theta)/50 im*csc(theta)/50;im*csc(theta)/50 -im*cot(theta)/50]
    result=planar_stripline_benchmark(Y,len,f)
    @test result.velocity_m_per_s≈speed rtol=8eps()
    @test result.passed
end
end
