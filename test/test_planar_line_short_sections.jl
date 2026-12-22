module PlanarLineShortSectionsTests
using DiffMoM, Test, LinearAlgebra

@testset "Line modal extraction retains first-order short-section length" begin
    for magnitude in (1e-300,1e-150,1e-100,1e-10,1e-8),
            direction in (1.,1im,1+.01im),impedance in (1.,50.,1e100,1e-100)
        expected=magnitude*direction
        transfer=planar_line_abcd(impedance,expected)
        # Both modal entries must be present in the stored representation.
        all(isfinite,transfer) && !iszero(transfer[1,2]) && !iszero(transfer[2,1]) || continue
        zc,gl=DiffMoM._line_params_of_abcd(transfer)
        @test zc≈impedance rtol=5e-14
        @test gl≈expected rtol=5e-14
    end
end

@testset "Sinh inversion keeps the principal line branch" begin
    for attenuation in (-.1,0.,.1),phase in (-pi,-2.8,-1.7,-.2,.2,1.7,2.8,pi)
        expected=complex(attenuation,phase)
        transfer=planar_line_abcd(50+3im,expected)
        zc,gl=DiffMoM._line_params_of_abcd(transfer)
        @test zc≈50+3im rtol=2e-13
        @test gl≈expected rtol=2e-13
        @test planar_line_abcd(zc,gl)≈transfer rtol=2e-13
    end
    @test_throws ArgumentError DiffMoM._line_params_of_abcd(ComplexF64[1 0;0 1])
    @test_throws ArgumentError DiffMoM._line_params_of_abcd(ComplexF64[2 1;1 2])
end

@testset "Line phase keeps the digits of the data at a quarter wave" begin
    function section(gl,zc=50)
        c,s=cosh(Complex{BigFloat}(gl)),sinh(Complex{BigFloat}(gl))
        ComplexF64[c zc*s;s/zc c],ComplexF64[c/s -1/s;-1/s c/s]/zc
    end
    for turn in (pi/2,-pi/2),offset in (0.,1e-12,-1e-9,1e-6,-1e-3),loss in (0.,1e-9,1e-4,.3,-.2)
        expected=complex(loss,turn+offset)
        _,gl=DiffMoM._line_params_of_abcd(section(expected)[1])
        @test abs(gl-expected)<2e-15
    end
    # Relative errors of 1e-6, different in every entry, as an iterative
    # solver leaves them, may move the phase only by the same amount.
    for k in 1:40
        expected=complex(1e-4,pi/2+1e-3*sin(7k))
        Y=section(expected)[2].*(1 .+1e-6*[cis(k) cis(2k);cis(3k) cis(5k)])
        line=planar_line_params(Y)
        @test abs(line.gl-expected)<4e-6
        @test line.zc≈50 rtol=4e-6
    end
end
end
