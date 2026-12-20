module PlanarRenormalizationRangeTests
using DiffMoM, Test, LinearAlgebra

# Solve the physical peak-phasor source equations in high precision;
# no production reference conversion or intermediate wave transforms.
function load_reflection(z,reference)
    z=Complex{BigFloat}(z);reference=Complex{BigFloat}(reference)
    return ComplexF64((z-conj(reference))/(z+reference))
end

@testset "Wave renormalization preserves finite extreme reference scales" begin
    for scale in (1e-300,1e-200,1.,1e200,1e300)
        old=complex(scale,.2scale);new=complex(2scale,-.3scale)
        load=complex(1.5scale,.4scale)
        before=fill(load_reflection(load,old),1,1)
        converted=planar_renormalize_s(before,old,new)
        @test only(converted)≈load_reflection(load,new) atol=5e-16
        @test planar_renormalize_s(converted,new,old)≈before atol=5e-16
    end
    for (old,new) in ((1e308+1e308im,1.1e308-1e308im),
            (1e-10+1e308im,1e300+1e308im),
            (nextfloat(0.)+0im,2nextfloat(0.)+0im))
        before=fill(0.2+0im,1,1)
        # Recover the physical load from the old reflection in BigFloat.
        oldbig=Complex{BigFloat}(old)
        load=(conj(oldbig)+oldbig*big"0.2")/(1-big"0.2")
        @test only(planar_renormalize_s(before,old,new))≈load_reflection(load,new) atol=6e-16
    end
    for scale in (1e-200,1e200)
        thru=ComplexF64[0 1;1 0]
        converted=planar_renormalize_s(thru,[scale,scale],[2scale,2scale])
        @test converted≈thru atol=5e-16
        @test converted'*converted≈Matrix{ComplexF64}(I,2,2) atol=1e-15
    end
    @test_throws ArgumentError planar_renormalize_s(fill(big"1e1000",1,1),50.,50.)
    @test_throws ArgumentError planar_renormalize_s(fill(big"1e1000",1,1),50.,75.)
end
@testset "Coupled power-wave poles and cancellation" begin
    # A two-port with zero diagonals has independent even/odd loads.
    # The even channel is singular, although both diagonal reflections vanish.
    thru=ComplexF64[0 1;1 0]
    @test_throws ArgumentError planar_renormalize_s((1+2im)*thru,50+100im,50+50im)
    @test planar_renormalize_s(thru,1e300,1e-300)==thru
    s=1+1e-6im; old=1+2000003im; new=1+3im
    expected=setprecision(BigFloat,256) do
        function channel(b)
            V=conj(Complex{BigFloat}(old))+Complex{BigFloat}(old)*b
            return (V-conj(new)*(1-b))/(V+new*(1-b))
        end
        plus,minus=channel(Complex{BigFloat}(s)),channel(-Complex{BigFloat}(s))
        ComplexF64.([plus+minus plus-minus;plus-minus plus+minus]/2)
    end
    @test planar_renormalize_s(s*thru,old,new)==expected
    @test planar_renormalize_s(s*thru,[old,4+7999993im],[new,4-7im])==expected

    # Zero diagonal pivots in the exact voltage equations require row swaps.
    S=(1+2im)*I+2.0^-30*thru
    @test planar_renormalize_s(S,1+2im,1+im)==(1-2im)*I+2.0^32*thru

    # A cyclic multiport shares the same even channel. Check its pole and
    # the adjacent finite input against an independent scalar voltage solve.
    cyclic=circshift(Matrix{ComplexF64}(I,6,6),(1,0))
    @test_throws ArgumentError planar_renormalize_s((1+2im)*cyclic,50+100im,50+50im)
    next=nextfloat(1.)+2im
    Y=planar_renormalize_s(next*cyclic,50+100im,50+50im)
    even=vec(sum(Y;dims=2))
    @test real.(even)≈fill(1+4/eps(),6) rtol=4eps()
    @test imag.(even)≈fill(-2.,6) rtol=4eps()
end

@testset "Validate difficult conversions before opening exported files" begin
    thru=ComplexF64[0 1;1 0]
    pole=PlanarNetworkData([1.],[(1+2im)*thru];z0=50+50im)
    finite=PlanarNetworkData([1.],[(1+1e-6im)*thru];z0=1+2e6im)
    mktempdir() do dir
        for (writer,reader,name) in ((planar_write_touchstone,planar_read_touchstone,"n.s2p"),
                (planar_write_databank_csv,planar_read_sparam_csv,"n.csv"))
            file=joinpath(dir,name)
            write(file,"sentinel")
            @test_throws ArgumentError writer(file,pole)
            @test_throws ArgumentError writer(file,finite;max_bytes=1024)
            @test read(file,String)=="sentinel"
            writer(file,finite.frequencies,finite.s;z0=finite.z0)
            @test only(reader(file).s)==planar_network_response(finite,1.;z0=1.)
        end
    end
end
end
