using Test, LinearAlgebra, DiffMoM

include(joinpath(@__DIR__, "helpers", "workflow_spice_y.jl"))

@testset "planar vector fit: real stable N-port and SPICE synthesis" begin
    fs = collect(range(1e8,1e10;length=51))
    D = [0.02 -0.005;-0.005 0.03]
    R = [1e8 -2e7;-2e7 8e7]
    E = [1e-12 -2e-13;-2e-13 2e-12]
    Ys = [D+2pi*1im*f*E+R/(2pi*1im*f+2e9) for f in fs]
    model = planar_fit_rational(Ys,fs;order=1)
    @test model.relative_rms_error < 1e-10
    @test model.poles[1] ≈ -2e9 rtol=1e-8
    @test model.d ≈ D rtol=1e-9
    @test model.e ≈ E rtol=1e-9
    @test model.sampled_passive
    @test model.globally_passive
    @test planar_rational_certificate(model).certified
    @test planar_rational_eval(model,-2e9) ≈ conj.(planar_rational_eval(model,2e9))
    mktempdir() do dir
        path = planar_write_spice(model,joinpath(dir,"model.cir"))
        for f in (0.0,1e8,2e9,1e10,3e10)
            @test _workflow_spice_y(path,f,2) ≈ planar_rational_eval(model,f) rtol=1e-9
            @test _workflow_spice_y(path,f,2;common_mode=1+.7im) ≈ planar_rational_eval(model,f) rtol=1e-9
            @test maximum(abs,_workflow_spice_y(path,f,2;common_mode=1+.7im,drive_voltage=0.))<1e-12
        end
    end
    # Complex conjugate poles/residues must realize a real time response.
    p = -1e9+3e9im
    residue = ComplexF64[1e7+2e6im -2e6+1e6im;-2e6+1e6im 8e6+1e6im]
    mixed = [D+residue/(2pi*1im*f-p)+conj.(residue)/(2pi*1im*f-conj(p)) for f in fs]
    pair = planar_fit_rational(mixed,fs;order=2)
    @test pair.relative_rms_error < 1e-8
    @test all(real.(pair.poles) .< 0)
    @test pair.poles[2] ≈ conj(pair.poles[1])
    mktempdir() do dir
        path = planar_write_spice(pair,joinpath(dir,"pair.cir"))
        for f in (0.0,1e8,2e9,1e10)
            @test _workflow_spice_y(path,f,2) ≈ planar_rational_eval(pair,f) rtol=1e-9
            @test _workflow_spice_y(path,f,2;common_mode=1+.7im) ≈ planar_rational_eval(pair,f) rtol=1e-9
            @test maximum(abs,_workflow_spice_y(path,f,2;common_mode=1+.7im,drive_voltage=0.))<1e-12
        end
    end
    # Unequal-reference S fitting shares the established power-wave basis.
    Ss = [planar_y_to_s(Y,[50,75]) for Y in Ys]
    smodel = planar_fit_rational(Ss,fs;order=1,format=:s,z0=[50,75])
    @test smodel.relative_rms_error < 1e-9
    @test planar_rational_eval(smodel,2e9) ≈ planar_rational_eval(model,2e9) rtol=1e-8
    # Repair records its conductance cost and recomputes the fit error.
    active = [fill(-0.01,1,1) for _ in fs]
    repaired = planar_fit_rational(active,fs;order=1)
    @test repaired.sampled_passive
    @test repaired.globally_passive
    @test repaired.passivity_shift > 0.009
    @test repaired.relative_rms_error > 0.9
    raw = planar_fit_rational(active,fs;order=1,enforce_passivity=false)
    @test !raw.sampled_passive
    @test raw.relative_rms_error < 1e-10
    @test_throws ArgumentError planar_fit_rational(Ys,fs;max_bytes=1)
    @test_throws ArgumentError planar_fit_rational(Ys,fill(1e9,length(fs)))
    @test_throws ArgumentError planar_write_spice(model,"unused.cir";subckt_name="bad name")
    mktempdir() do directory
        path=joinpath(directory,"sentinel.cir");write(path,"retain original file")
        @test_throws ArgumentError planar_write_spice(model,path;port_names=["input","INPUT"])
        @test read(path,String)=="retain original file"
        @test_throws ArgumentError planar_write_spice(model,path;port_names=["port","PoRt"])
        @test read(path,String)=="retain original file"
        @test_throws ArgumentError planar_write_spice(model,path;port_names=["gNd","port"])
        @test read(path,String)=="retain original file"
        @test_throws ArgumentError planar_write_spice(model,path;port_names=["DM_State","port"])
        @test read(path,String)=="retain original file"
        planar_write_spice(model,path;port_names=["Input","Output"])
        @test occursin(".subckt diffmom_nport Input Output dm_ref",read(path,String))
    end
end

@testset "planar vector fit: passivity repair keeps the accuracy of the fit" begin
    fs = collect(range(1e8,2e10;length=100));w(f) = 2im*pi*f
    # Lowest eigenvalue of the real part, relative to the response, in an own
    # evaluation far below and above the band and at every resonance.
    function lowest_energy(model)
        resonances = [abs(imag(p))/2pi for p in model.poles]
        minimum(vcat(0.0,10 .^ range(6,12;length=400),resonances)) do f
            Y = model.d+w(f)*model.e+sum(R/(w(f)-p) for (p,R) in zip(model.poles,model.residues))
            minimum(eigvals(Hermitian(Y+Y')))/maximum(abs,Y)
        end
    end
    line(f,length,loss) = (g=(loss+w(f)/3e8)*length;[coth(g) -csch(g);-csch(g) coth(g)]/50)
    cases = [
        # Exact fits of rank-one residues: inductor pi and series resonator.
        ([[1 -1;-1 1]/(2+w(f)*1e-9)+w(f)*[1e-14 0;0 2e-14] for f in fs],2,1e-8),
        ([[1 -1;-1 1]/(w(f)*1e-9+1/(w(f)*1e-13)) for f in fs],2,1e-8),
        # Lossless and lossy lines, also with more poles than resonances.
        ([line(f,2.5e-3,0.0) for f in fs],4,1e-4),([line(f,1e-2,0.0) for f in fs],8,1e-5),
        ([line(f,1e-2,0.0) for f in fs],12,1e-3),([line(f,2e-2,2.0) for f in fs],14,1e-3)]
    # Coupled resonators of one to four ports and any quality factor.
    for ports in (1,2,4),Q in (30.0,1e3,1e6,Inf)
        shapes = ([cospi(0.3p*k+0.1k) for p in 1:ports] for k in 1:2)
        push!(cases,([sum(v*v'*w(f)*2e7/(w(f)^2+w(f)*2pi*f0/Q+(2pi*f0)^2) for (v,f0) in zip(shapes,(4.3e9,1.37e10)))+
            w(f)*1e-13*I for f in fs],4,1e-5))
    end
    # Relative changes of the samples as another processor makes them.
    disturbed(Y,level,k) = [y.*(1 .+ level.*[cospi(7.3a+11.9b+0.617r*k)+im*sinpi(3.1a-5.7b+0.381r*k)
        for a in axes(y,1),b in axes(y,2)]) for (r,y) in enumerate(Y)]
    # Fits with more poles than resonances, whose spare poles rounding places.
    spare = [([line(f,2.5e-3,0.0) for f in fs],4,1e-6),([line(f,2.5e-3,0.0) for f in fs],8,1e-8),
        ([line(f,1e-2,0.0) for f in fs],6,1e-4),([line(f,1e-2,0.0) for f in fs],8,1e-7),
        ([line(f,1e-2,0.0) for f in fs],12,1e-7),([line(f,2e-2,2.0) for f in fs],18,1e-6),
        ([line(f,1e-2,20.0) for f in fs],14,1e-7)]
    for (Y,order,accuracy) in [cases;spare]
        versions = [[disturbed(Y,level,k) for level in (1e-16,1e-15,1e-14) for k in 1:2];[reverse.(Y)]]
        errors = map([[Y];versions]) do samples
            model = @test_logs min_level=Base.CoreLogging.Warn planar_fit_rational(samples,fs;order)
            @test model.globally_passive && length(model.poles) <= order
            model.relative_rms_error
        end
        @test maximum(errors) < accuracy
        @test maximum(errors) < 3minimum(errors)+1e-8
    end
    for (Y,order,accuracy) in cases
        model = @test_logs min_level=Base.CoreLogging.Warn planar_fit_rational(Y,fs;order)
        @test model.globally_passive && model.sampled_passive
        @test planar_rational_certificate(model).certified
        @test lowest_energy(model) > -1e-12
        @test model.relative_rms_error < accuracy
        error = sqrt(sum(norm(planar_rational_eval(model,f)-y)^2 for (y,f) in zip(Y,fs))/sum(norm(y)^2 for y in Y))
        @test model.relative_rms_error ≈ error rtol=1e-6 atol=1e-13
    end
    # The best positive real terms for given poles against all active sets of
    # the two scalar problems (even and odd mode) that a symmetric line has.
    # Two poles near zero frequency can cancel each other in the free fit.
    s = w.(fs)/(2pi*last(fs))
    for poles in ([-1.3e-5,-2.6e-7],[-4e-3,-1e-6],[-0.2,-0.1]),loss in (0.0,5.0)
        decay,resonance = 1e-3,3.0
        Y = [line(f,2.5e-3,loss) for f in fs]
        pair = complex(-decay,resonance)
        residues,d,e = DiffMoM._vf_positive_fit(s,Y,ComplexF64[poles;pair;conj(pair)])
        found = [residues[1]/(x-poles[1])+residues[2]/(x-poles[2])+residues[3]/(x-pair)+
            residues[4]/(x-conj(pair))+d+x*e for x in s]
        resonator = (s.+decay).^2 .+resonance^2
        columns = [inv.(s.-poles[1]) inv.(s.-poles[2]) s./resonator (s.+2decay)./resonator one.(s) s]
        A = [real(columns);imag(columns)]
        optimum = map((1,-1)) do sign
            y = [(M[1,1]+sign*M[1,2]) for M in Y];b = [real(y);imag(y)]
            minimum(0:2^6-1) do set
                used = [k for k in 1:6 if isodd(set>>(k-1))]
                x = A[:,used]\b
                all(>=(0),x) ? norm(A[:,used]*x-b) : Inf
            end
        end
        error = sqrt(sum(norm(a-b)^2 for (a,b) in zip(found,Y)))
        total = sqrt(sum(norm(y)^2 for y in Y))
        @test hypot(optimum...)-1e-9total <= error <= 1.05hypot(optimum...)+1e-7total
    end
    # Real gain cannot be fitted by a passive model; this is reported.
    amplifier = [ComplexF64[1e-3 0;0.1/(1+w(f)*2e-11) 2e-3] for f in fs]
    model = @test_logs (:warn,r"passive model deviates") planar_fit_rational(amplifier,fs;order=1)
    @test model.globally_passive && lowest_energy(model) > -1e-12
    # A resonance without measurable loss leaves the certificate open.
    p = complex(-1e-15,1.0)*2pi*16e9
    lossless = PlanarRationalModel([p,conj(p)],[fill(5e8*complex(1,1e-12),1,1),fill(5e8*complex(1,-1e-12),1,1)],
        fill(1e-14,1,1),fill(1e-14,1,1),fs,NaN,NaN,false,false,:none,NaN,0.0,0.0)
    @test planar_rational_certificate(lossless).certified isa Bool
end

@testset "planar vector fit: global positive-real certification" begin
    function planted(poles,residues,d,e)
        return PlanarRationalModel(poles,residues,d,e,[0.1,10.0],
            NaN,NaN,false,false,:none,NaN,0.0,0.0)
    end
    # A narrow active band falls between all three sampling frequencies.
    poles = ComplexF64[-0.001+10im,-0.001-10im]
    residues = [fill(-0.01+0im,1,1),fill(-0.01+0im,1,1)]
    narrow = planted(poles,residues,fill(1.0,1,1),zeros(1,1))
    @test planar_rational_passivity(narrow,[0.0,1.0,2.0]).passive
    certificate = planar_rational_certificate(narrow)
    @test !certificate.certified
    @test certificate.method == :hamiltonian
    @test length(certificate.crossings_hz) >= 2
    @test !planar_rational_passivity(narrow,[10/(2pi)]).passive
    # Stable pole locations alone do not make a negative capacitor passive.
    negative_c = planted(ComplexF64[-1], [fill(0.0+0im,1,1)],
        fill(1.0,1,1),fill(-1.0,1,1))
    @test planar_rational_passivity(negative_c,[0.0,1.0,2.0]).passive
    @test !planar_rational_certificate(negative_c).certified
    # Tiny negative energy and affine skew cannot be hidden by a relative
    # eigenvalue/symmetry tolerance against a large positive eigenvalue.
    tiny_negative = planted(ComplexF64[-1],[zeros(ComplexF64,2,2)],zeros(2,2),
        [-1e-12 0.0;0.0 1e-3])
    @test !planar_rational_certificate(tiny_negative).certified
    skew_cap = planted(ComplexF64[-1],[zeros(ComplexF64,2,2)],Matrix{Float64}(I,2,2),
        [1e-3 1e-15;-1e-15 1e-3])
    @test !planar_rational_certificate(skew_cap).certified
    # Semidefinite feedthrough has a direct residue certificate.
    passive = planted(ComplexF64[-2],[ComplexF64[1 -1;-1 1]],zeros(2,2),
        [1.0 -1.0;-1.0 1.0])
    positive = planar_rational_certificate(passive)
    @test positive.certified
    @test positive.method == :positive_residues
end
