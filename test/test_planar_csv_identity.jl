module PlanarCSVIdentityTests
using DiffMoM, Test

@testset "A network CSV keeps port identity and the associated real reference" begin
    mktempdir() do dir
        csv=joinpath(dir,"network.csv")
        S=ComplexF64[.11 + .01im .12; .21 .22 - .03im]
        for ports in (["2","1"], ["11","21"], ["2","02"], ["2","feed"], ["AC","01"], ["Γ,1","pin \"2\""])
            data=PlanarNetworkData([0.,2e9],[S,-S];z0=[45.,73.],port_names=ports)
            planar_write_databank_csv(csv,data)
            out=planar_read_sparam_csv(csv)
            @test out.port_names==ports
            @test out.z0==[45.,73.]
            @test out.s==[S,-S]
            lines=readlines(csv)
            firstrow=findfirst(startswith("frequency_hz,"),lines)+1
            reverse!(lines,firstrow)
            write(csv,join(lines,"\n"))
            shuffled=planar_read_sparam_csv(csv)
            @test shuffled.port_names==ports && shuffled.z0==out.z0 && shuffled.s==out.s
        end
        # An ordinary numeric CSV indexes both matrix dimensions explicitly.
        header="frequency_hz,output_port,input_port,s_real,s_imag"
        lines=["1,2,2,.22,-.03","1,2,1,.21,0","1,1,2,.12,0","1,1,1,11D-2,1d-2"]
        write(csv,join(["# z0_ohm=45;73",header,lines...],"\n"))
        out=planar_read_sparam_csv(csv)
        @test out.port_names==["p1","p2"]
        @test out.z0==[45.,73.]
        @test only(out.s)==S
        write(csv,header*"\n1,3,3,1,0")
        @test_throws ArgumentError planar_read_sparam_csv(csv)
        write(csv,header*"\n1,\"p,\"\"q\"\"\",\"p,\"\"q\"\"\",1,0")
        @test planar_read_sparam_csv(csv).port_names==["p,\"q\""]
        for row in ("1,\"p\"x,p,1,0","1,\"p,p,1,0","1,p,p,1","1,p,p,NaN,0")
            write(csv,header*"\n"*row)
            @test_throws ArgumentError planar_read_sparam_csv(csv)
        end
    end
end

@testset "The DC knot is independent of its zero sign" begin
    S=reshape(ComplexF64[.2-.1im],1,1)
    for f in (0.,-0.)
        data=PlanarNetworkData([f,1.],[S,2S];reference_series=[[45.],[73.]])
        @test planar_network_response(data,-f)==S
        @test planar_network_response(data,-f)!==data.s[1]
    end
end

@testset "Complex RMS stays in range when squaring the raw error would not" begin
    baseline=PlanarNetworkData([1.,2.],[zeros(ComplexF64,2,2),zeros(ComplexF64,2,2)])
    for scale in (1e-200,1.0,1e200)
        first=zeros(ComplexF64,2,2);second=copy(first)
        first[2,1]=scale*(3+4im)
        second[1,2]=scale*12im
        result=planar_compare_sweeps(PlanarNetworkData([1.,2.],[first,second]),baseline)
        @test result.rms_error≈scale*(13/sqrt(8.0)) rtol=4eps(Float64)
        @test result.max_absolute_error==12scale
        @test result.worst==(frequency_hz=2.0,output_port=1,input_port=2)
    end
end

@testset "Unrepresentable peak can have representable RMS" begin
    S=zeros(ComplexF64,2,2);R=copy(S)
    compare()=planar_compare_sweeps(PlanarNetworkData([1.],[S]),PlanarNetworkData([1.],[R]))
    S[1,1]=1e308; R[1,1]=-1e308
    result=compare()
    @test !result.passed && result.max_absolute_error==Inf
    @test result.per_frequency_error==[Inf]
    @test result.rms_error==1e308
    @test result.worst==(frequency_hz=1.0,output_port=1,input_port=1)
    # The next error has magnitude sqrt(4.5)*1e308, larger than 2e308.
    S[2,1]=complex(1.5e308,1.5e308)
    result=compare()
    @test result.rms_error≈sqrt(8.5/4)*1e308 rtol=4eps(Float64)
    @test result.max_absolute_error==Inf && result.worst==(frequency_hz=1.0,output_port=2,input_port=1)
    S[2,2]=S[2,1]
    @test compare().rms_error==Inf
    @test compare().worst==result.worst
end

@testset "Power-wave dB and input impedance retain complex component range" begin
    tiny=nextfloat(0.)
    large=1.5e308
    S=ComplexF64[0,1,-1,1+2im,complex(large,large),complex(tiny,tiny)]
    data=PlanarNetworkData(collect(1.:length(S)),[fill(s,1,1) for s in S])
    curves=planar_equation_curves(data)
    @test vec(curves.zin_ohm)[1:4]==ComplexF64[50,Inf,0,-50+50im]
    @test curves.reflection_db[1]==-Inf
    @test curves.reflection_db[4]≈10log10(5.) rtol=4eps(Float64)
    for (i,value) in ((5,large),(6,tiny))
        @test curves.reflection_db[i]≈20log10(value)+10log10(2.) rtol=4eps(Float64)
    end
    @test real(curves.zin_ohm[5])==-50.
    @test imag(curves.zin_ohm[5])≈50/large rtol=4eps(Float64)
    @test isnan(curves.swr[5])
    @test DiffMoM._network_impedance_reflection(S[5],50+25im,50.)≈1-4im
    # Direct evaluation of Z loses the reactance just off an open circuit.
    @test imag(DiffMoM._network_input_impedance(complex(nextfloat(1.)),50+25im)) == -25.
    # Overflow of the sum in the denominator can give a finite spurious zero.
    @test DiffMoM._network_impedance_reflection(0im,complex(large,large),1e308) ≈
          (7-6im)/17 rtol=4eps()
    @test_throws ArgumentError DiffMoM._network_impedance_reflection(3+0im,1e-307,2e-307)
end

@testset "Impedance, Smith reflection and SWR keep their distinct pole limits" begin
    curves(s,z)=planar_equation_curves(PlanarNetworkData([1.],[fill(s,1,1)];z0=z))
    # The active load is exactly -Re(z). Its Smith reflection has a pole.
    for x in (50.,0.1)
        z=complex(x,x)
        result=curves(1+2im,z)
        @test only(result.zin_ohm)==-x
        @test isnan(only(result.swr))
        @test_throws ArgumentError DiffMoM._network_impedance_reflection(1+2im,z,x)
    end
    # This passive load has a finite SWR although |Γ| rounds to one.
    @test only(curves(0im,1+1e9im).swr)≈1e18 rtol=4eps()
    @test isnan(only(curves(-1+1e-10im,50.).swr))
    s,z=1+1e-6im,1+2e6im
    load,gamma=setprecision(BigFloat,256) do
        a,b=Complex{BigFloat}(s),Complex{BigFloat}(z)
        value=(conj(b)+b*a)/(1-a)
        ComplexF64(value),ComplexF64((value-1)/(value+1))
    end
    @test only(curves(s,z).zin_ohm)==load
    @test DiffMoM._network_impedance_reflection(s,z,1.)==gamma
end

@testset "Ambiguous CSV references and matrix columns reject" begin
    mktempdir() do dir
        p=joinpath(dir,"conflict.csv")
        header="frequency_hz,output_port,input_port,s_real,s_imag"
        write(p,"# z0_ohm=50\n# z0_ohm=75\n$header\n1,a,a,0,0\n")
        @test_throws ArgumentError planar_read_sparam_csv(p)
        for field in split(header,",")
            write(p,"$header,$field\n1,a,a,0,0,1\n")
            @test_throws ArgumentError planar_read_sparam_csv(p)
        end
        write(p,"# z0_ohm="*repeat("50;",2000)*"50\n$header\n1,a,a,0,0\n")
        @test_throws ArgumentError planar_read_sparam_csv(p;max_bytes=512)
    end
end

@testset "Interpolation preserves constant subnormal samples and references" begin
    tiny=nextfloat(0.)
    data=PlanarNetworkData(0:1,[fill(complex(tiny,-tiny),1,1) for k in 1:2];
        reference_series=[[tiny],[tiny]],port_names=("feed",))
    @test data.port_names==["feed"]
    @test only(planar_network_response(data,.5))==complex(tiny,-tiny)
    @test only(DiffMoM._network_reference_at(data,.5))==tiny
end

@testset "Reports and network exports reject inconsistent sampled references" begin
    mktempdir() do dir
        for change in (:negative,:missing,:extra,:unmatched)
            data=PlanarNetworkData([0.,1.],[ones(1,1),ones(1,1)];reference_series=[[50.],[75.]])
            change===:negative && (data.reference_series[2][1]=-1)
            change===:missing && pop!(data.reference_series)
            change===:extra && push!(data.reference_series,[20.])
            change===:unmatched && (data.z0[1]=25.)
            for writer in (planar_write_report,planar_write_equation_curves,
                    planar_write_touchstone,planar_write_databank_csv)
                path=joinpath(dir,"existing")
                write(path,"existing data")
                @test_throws ArgumentError writer(path,data)
                @test read(path,String)=="existing data"
            end
        end
    end
end
end
