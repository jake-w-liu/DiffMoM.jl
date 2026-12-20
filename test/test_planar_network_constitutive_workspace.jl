module PlanarNetworkConstitutiveWorkspaceTests
using DiffMoM, Test, LinearAlgebra, Random

@testset "Constitutive network conversion preserves physical source equations" begin
    rng=MersenneTwister(122)
    for n in (1,2,8,32)
        E=Matrix{ComplexF64}(I,n,n)
        F=-((randn(rng,n,n)+im*randn(rng,n,n))+(30+10im)*I)
        refs=20 .+80rand(rng,n)
        original_E,original_F,original_refs=copy(E),copy(F),copy(refs)
        # Solve terminal currents and voltages with independent Thevenin
        # wave sources rather than forming production wave coefficients.
        system=[E F;Matrix{ComplexF64}(I,n,n) Diagonal(refs)]
        vi=system\[zeros(ComplexF64,n,n);Diagonal(2sqrt.(refs))]
        expected=Diagonal(inv.(2sqrt.(refs)))*(vi[1:n,:]-Diagonal(refs)*vi[n+1:2n,:])
        actual=DiffMoM._network_constitutive_s(E,F,refs)
        @test actual≈expected atol=2e-14 rtol=2e-13
        @test actual isa Matrix{ComplexF64}
        @test E==original_E && F==original_F && refs==original_refs
    end
    E=ComplexF64[1 -1;0 0];F=ComplexF64[0 0;1 1]
    @test DiffMoM._network_constitutive_s(E,F,[50.,50.])≈ComplexF64[0 1;1 0] atol=2e-15
    @test_throws SingularException DiffMoM._network_constitutive_s(ones(ComplexF64,1,1),
        fill(50.0+0im,1,1),[50.])
end
end

module PlanarRangeAndInterchangeTests
using DiffMoM, Test, LinearAlgebra

@testset "Physical waves retain representable products and cancellations" begin
    for (v,i,z) in ((1.,2.,1e308),(0.,1e-100,1e-300),(0.,2.,complex(1e308,1e308)),
            (complex(1e20,-1e20),1+1im,complex(1.,1e20)))
        expected=setprecision(BigFloat,256) do
            V,I,Z=Complex{BigFloat}.((v,i,z))
            scale=2sqrt(real(Z))
            ComplexF64((V+Z*I)/scale),ComplexF64((V-conj(Z)*I)/scale)
        end
        actual=planar_power_waves([v],[i];z0=z)
        @test only(actual.a)≈expected[1] rtol=4eps()
        @test only(actual.b)≈expected[2] rtol=4eps()
        @test actual.accepted_power==.5real(conj(v)*i)
        @test_throws ArgumentError planar_power_waves([v],[i];z0=z,max_bytes=6sizeof(ComplexF64))
    end
    for (s,a,z) in ((1e100,1e250,1e-300),(1e-300,1e-50,1e300))
        M=ComplexF64[0 0;s 0]
        expected=Float64(sqrt(BigFloat(z))*BigFloat(s)*BigFloat(a))
        @test planar_wave_voltages(M,[a,0.];z0=z)[2]≈expected rtol=4eps()
        @test_throws ArgumentError planar_wave_voltages(M,[a,0.];z0=z,max_bytes=12sizeof(ComplexF64))
    end
    for (s,a,z) in ((1.,1e308,1e-300),(.5,1e100,complex(1e300,1e300)))
        expected=setprecision(BigFloat,256) do
            Z,A=Complex{BigFloat}.((z,a))
            ComplexF64((conj(Z)+Z*s)*A/sqrt(real(Z)))
        end
        @test only(planar_wave_voltages(fill(s,1,1),[a];z0=z))≈expected rtol=4eps()
    end
    for s in (1+0im,3+0im,1+1im)
        z=complex(1e308,1e308)
        Z=Complex{BigFloat}(z)
        expected=ComplexF64((1-s)/(conj(Z)+Z*s))
        @test abs(only(planar_s_to_y(fill(s,1,1),z))-expected)<=2nextfloat(0.)
    end
end

@testset "Unequal real references preserve normalized two-port admittances" begin
    for T in (BigFloat,Complex{BigFloat}), z in (50.,50. + 1im)
        expected=(1-2*conj(z))/(1+2z)
        @test only(planar_y_to_s(fill(T(2),1,1),[z]))≈expected rtol=4eps()
    end
    @test planar_y_to_s(zeros(2,2),[1e308,1e-320])==I
    for (offdiag,refs) in ((1.,[1e307,1e-316]),(1e-20,[1e300,1e-310]))
        h=BigFloat(offdiag)*sqrt(BigFloat(refs[1])*BigFloat(refs[2]))
        # The symmetric and antisymmetric voltage modes see ±h.
        plus,minus=(1-h)/(1+h),(1+h)/(1-h)
        diagonal=Float64((plus+minus)/2)
        cross=Float64((plus-minus)/2)
        S=planar_y_to_s([0. offdiag;offdiag 0.],refs)
        @test all(value->isapprox(value,diagonal;rtol=4eps()),diag(S))
        @test S[1,2]≈cross rtol=4eps()
        @test S[2,1]≈cross rtol=4eps()
    end
end

@testset "Touchstone 2 SI source equations distinguish a pole from its neighbors" begin
    mktempdir() do dir
        p=joinpath(dir,"source.s1p")
        for (kind,ref,parameter,expected) in (("Z",1e-300,1e308,1.),("Y",1e300,1e300,-1.),
                ("Z",75.,-75.,nothing),("Z",75.,nextfloat(-75.),nothing),
                ("Z",75.,prevfloat(-75.),nothing))
            write(p,"[Version] 2.1\n# Hz $kind RI R $ref\n[Number of Ports] 1\n"*
                "[Number of Frequencies] 1\n[Network Data]\n1 $parameter 0\n[End]\n")
            if parameter==-ref
                @test_throws ArgumentError planar_read_touchstone(p)
            elseif isnothing(expected)
                oracle=Float64((BigFloat(parameter)-ref)/(BigFloat(parameter)+ref))
                @test only(only(planar_read_touchstone(p).s))==oracle
                @test_throws ArgumentError planar_read_touchstone(p;max_bytes=500)
            else
                @test only(only(planar_read_touchstone(p).s))==expected
            end
        end
        # With inputs I1,V2 (H) or V1,I2 (G), the diagonal coefficients
        # are one terminal impedance and one terminal admittance.
        for (kind,refs,expected) in (("H","1e-300 1e300",[1.,-1.]),("G","1e300 1e-300",[-1.,1.]))
            path=joinpath(dir,"hybrid.s2p")
            write(path,"[Version] 2.1\n# Hz $kind RI R 50\n[Number of Ports] 2\n"*
                "[Two-Port Data Order] 21_12\n[Reference] $refs\n[Number of Frequencies] 1\n"*
                "[Network Data]\n1 1e308 0 0 0 0 0 1e308 0\n[End]\n")
            @test only(planar_read_touchstone(path).s)==Diagonal(expected)
        end
        write(p,"# Hz S MA\n1 1 1e20\n")
        @test only(only(planar_read_touchstone(p).s))≈cispi(-80/180) atol=4eps()
        write(p,"# Hz S DB\n1 6166 45\n")
        component=Float64(big(10)^(big"6166"/20)/sqrt(big"2"))
        v=only(only(planar_read_touchstone(p).s))
        @test real(v)≈component rtol=1e-13
        @test imag(v)≈component rtol=1e-13
        for (kind,magnitude) in (("MA",-1.),("DB",-1e4))
            write(p,"# Hz S $kind\n1 $magnitude 0\n")
            @test_throws ArgumentError planar_read_touchstone(p)
        end
    end
end

@testset "Open-circuit voltages retain the real reference" begin
    for x in (1e20,1e300)
        @test only(planar_wave_voltages(ones(1,1),[1+1im];z0=complex(1.,x)))==2+2im
    end
end

@testset "Reflected-wave rounding preserves the terminal voltage" begin
    # The passive two-port is a projector onto equal waves. Its two
    # outgoing waves both round to one, but the currents are ±2^-54 A.
    S=fill(complex(.5),2,2);a=ComplexF64[1,prevfloat(1.)]
    saved=copy(S),copy(a)
    retained=12sizeof(ComplexF64)
    for x in (1e20,-1e20,1e100)
        z=complex(1.,x)
        correction=x*2.0^-54
        wanted=ComplexF64[2-im*correction,prevfloat(2.)+im*correction]
        @test planar_wave_voltages(S,a;z0=z)==wanted
        @test_throws ArgumentError planar_wave_voltages(S,a;z0=z,max_bytes=retained)
        # An isolated open requires no wide workspace.
        @test planar_wave_voltages(Matrix{ComplexF64}(I,2,2),a;z0=z,max_bytes=retained)==2a
    end
    @test (S,a)==saved
    # Thirty-two coherent ports give zero current exactly. Rounding
    # during the dot product must not create a reactive voltage.
    projector=fill(complex(1/32),32,32)
    same=fill(1.01+0im,32)
    @test planar_wave_voltages(projector,same;z0=1+120im)==2same
    # The two limiting cases admit a direct evaluation using S ± 1.
    for (s,z) in ((prevfloat(1.),1+1e20im),(nextfloat(-1.),50.))
        expected=1.51*complex(sqrt(real(z))*(1+s),imag(z)*(s-1)/sqrt(real(z)))
        @test only(planar_wave_voltages([s;;],[1.51];z0=z))≈expected rtol=4eps()
    end
    # An undriven port can carry a small net response even though its
    # rounded matrix-vector product vanishes.
    terms=zeros(ComplexF64,4,4)
    terms[1,:]=[0,.5,1e-20,-.5]
    @test planar_wave_voltages(terms,[0,1,1,1];z0=1+1e20im)[1]==complex(1e-20,1.)
    # Binary64 0.1 is slightly larger than 1/10. Keep the residual of
    # a real-reference product when it cancels the supplied voltage.
    expected=Float64((10BigFloat(.1)-1)/(2sqrt(BigFloat(.1))))
    @test only(planar_power_waves([-1.],[10.];z0=.1).a)≈expected rtol=2eps()
    # A fused residual can be smaller than the least subnormal before
    # division by the reference root, yet leave a normal incident wave.
    z=1.25floatmin(Float64);i=nextfloat(1.);v=-(z*i)
    expected=Float64((BigFloat(v)+BigFloat(z)*i)/(2sqrt(BigFloat(z))))
    @test only(planar_power_waves([v],[i];z0=z).a)≈expected rtol=2eps()
end
end
