using DiffMoM,Test,Random

function exact_orientation(a,b,c)
    q(x)=Rational{BigInt}(x)
    value=(q(b[1])-q(a[1]))*(q(c[2])-q(a[2]))-(q(b[2])-q(a[2]))*(q(c[1])-q(a[1]))
    # The denominator is a power of two, so that only the numerator rounds.
    ldexp(Float64(numerator(value)),1-ndigits(denominator(value);base=2))
end

@testset "orientation of points on and next to a line has the exact sign" begin
    rng=MersenneTwister(5);collinear=0
    for _ in 1:300
        a,b=4e-3*rand(rng,2),4e-3*rand(rng,2);middle,quarter=(a+b)/2,a+(b-a)/4
        base=[2e-3,1e-3]+1e-4*rand(rng,2);step=1e-4*rand(rng,2)
        for (p,q,r) in ((a,b,middle),(a,middle,b),(middle,b,a),(a,b,quarter),(quarter,middle,a),
                (a,b,[nextfloat(middle[1]),middle[2]]),(a,b,[middle[1],prevfloat(middle[2],3)]),
                (base,base+step,base+step/2),(base+step,base,base+step/4)),scale in (-300,0,300)
            p,q,r=ldexp.(p,scale),ldexp.(q,scale),ldexp.(r,scale)
            value,expected=DiffMoM._planar_orient2d(p...,q...,r...),exact_orientation(p,q,r)
            @test sign(value)==sign(expected)
            @test value≈expected rtol=.25
            collinear+=iszero(expected)
        end
    end
    @test collinear>500
end
