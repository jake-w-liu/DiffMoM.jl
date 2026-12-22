using Test, DiffMoM, SHA, LinearAlgebra, Tar, JSON

_sparam_file_hashes(plan)=Dict(k=>v.sha256 for (k,v) in plan.sources)
_sparam_file_bytes(plan)=Dict(k=>v.bytes for (k,v) in plan.sources)

@testset "Native SPARAM physical adapter" begin
    fixture=joinpath(@__DIR__,"fixtures","native_sparam_model_files")
    manifest=JSON.parsefile(joinpath(fixture,"manifest.json"))
    for entry in manifest["files"]
        @test bytes2hex(sha256(read(joinpath(fixture,entry["path"]))))==entry["sha256"]
    end
    @test occursin("does not allow data file components",read(joinpath(fixture,"native","sparameter_engine_stderr.log"),String))
    mktempdir() do proof
        original=joinpath(fixture,"native")
        corpus=joinpath(fixture,"installed")
coupon=joinpath(proof,"coupon.son")
cp(joinpath(original,"sparameter.son"),coupon;force=true)
modelpath=joinpath(proof,"device_model.s2p")
frequencies=[200e6,300e6,400e6]
conductance=ComplexF64[.015 -.005;-.005 .025]
capacitance=ComplexF64[.4 -.1;-.1 .6]*1e-12
refs=[ComplexF64[50+20im,75-10im],ComplexF64[55+25im,70-5im],ComplexF64[60+30im,65]]
Y=[conductance+2pi*im*f*capacitance for f in frequencies]
data=PlanarNetworkData(frequencies,[planar_y_to_s(y,z) for (y,z) in zip(Y,refs)];reference_series=refs)
# Retain dynamic complex references as literal Sonnet FTERM extension.
open(modelpath,"w") do io
    println(io,"# HZ S RI R 50")
    println(io,"! FTERM 50 20 0 0 75 -10 0 0")
    # This source below deliberately uses fixed complex FTERM references.
    for (f,y) in zip(frequencies,Y)
        s=planar_y_to_s(y,refs[1]);print(io,f)
        for x in (s[1,1],s[2,1],s[1,2],s[2,2]);print(io," ",real(x)," ",imag(x));end
        println(io)
    end
end
project=read_sonnet_project(coupon)

function _sparam_handwired(p,f,source;swapped=false)
    geometry=SonnetProject(p.source,p.units,p.length_scale,p.frequency_scale,p.box,p.layers,p.metals,
        p.top,p.bottom,p.polygons,p.ports,p.variables,Vector{SonnetRecord}[],p.sweeps,p.records)
    base=sonnet_planar_problem(geometry;freq=f,_materials=true,_details=true)
    terminal=[PlanarPort(1,:terminal_x,7,15:16,50.;metal_side=:negative),
        PlanarPort(1,:terminal_x,9,15:16,50.;metal_side=:positive)]
    physical=planar_terminal_returns(base.problem,terminal)
    raw=solve_planar(physical.problem,f;mx=64,my=80,surface_zs=base.sheet_zs)
    y=transpose(physical.contraction)*raw.y*physical.contraction
    c=PlanarCircuit(4,[1,2];z0=base.z0)
    z=DiffMoM._network_reference_at(source,f)
    circuit_add_network!(c,swapped ? [4,3] : [3,4],planar_network_response(source,f);z0=z)
    circuit_add_network!(c,[1,2,3,4],y;format=:y)
    result=solve_planar_circuit(c,f)
    (;result,raw,physical,c)
end

worst=Ref(0.)
@testset "Observed automatic SPARAM table, snapshots, references and interpolation" begin
    source=planar_read_touchstone(modelpath)
    for f in (200e6,250e6,300e6,350e6,400e6)
        plan=sonnet_component_files(project,f)
        @test length(plan.bindings)==1 && length(_sparam_file_hashes(plan))==2
        binding=only(plan.bindings)
        @test binding.geometry_labels==[3,4] && binding.pin_indices==[1,2]
        @test binding.z0==ComplexF64[50+20im,75-10im]
        @test _sparam_file_hashes(plan)[realpath(modelpath)]==bytes2hex(sha256(_sparam_file_bytes(plan)[realpath(modelpath)]))
        expected=planar_network_response(source,f)
        @test binding.response==expected
        refplan=sonnet_component_files(project,f;requested_reference=[43+12im,92-21im])
        @test planar_s_to_y(binding.response,binding.z0)≈planar_s_to_y(only(refplan.bindings).response,only(refplan.bindings).z0) rtol=1e-12
        automatic=solve_sonnet_project(plan;raw=true,mx=64,my=80)
        manual=_sparam_handwired(project,f,source)
        error=maximum(abs,automatic.s-manual.result.s);worst[]=max(worst[],error)
        @test error<1e-10
        @test opnorm(automatic.s)<=1+1e-10
        @test automatic.s≈transpose(automatic.s) rtol=1e-10
        waves=ComplexF64[.2+.1im,-.4im]
        actual=sonnet_component_current_maps(automatic;incident_waves=waves)
        expectedmaps=planar_current_maps(manual.raw;voltages=manual.physical.contraction*(manual.result.voltages*waves))
        @test actual[1].jx≈expectedmaps[1].jx rtol=1e-10
        @test actual[1].jy≈expectedmaps[1].jy rtol=1e-10
        # AUTO retains the measured global-reference shunt conductance.
        @test norm(planar_s_to_y(binding.response,binding.z0)*ones(ComplexF64,2))>0.02
    end
    plan=sonnet_component_files(project,250e6)
    left,right=filter(r->first(r.tokens)=="SMDP",project.components[1])
    permuted=deepcopy(project)
    pins=filter(r->first(r.tokens)=="SMDP",permuted.components[1])
    pins[1].tokens[6:7]=["44","2"];pins[2].tokens[6:7]=["23","1"]
    permutedplan=sonnet_component_files(permuted,250e6)
    @test only(permutedplan.bindings).geometry_labels==[23,44]
    actual=solve_sonnet_project(permutedplan;raw=true,mx=64,my=80)
    manual=_sparam_handwired(permuted,250e6,source;swapped=true)
    @test maximum(abs,actual.s-manual.result.s)<1e-10
    @test maximum(abs,actual.s-solve_sonnet_project(plan;raw=true,mx=64,my=80).s)>1e-3
    maps=sonnet_component_current_maps(actual;incident_waves=[.4im,.7])
    independent=planar_current_maps(manual.raw;voltages=manual.physical.contraction*(manual.result.voltages*ComplexF64[.4im,.7]))
    @test maps[1].jx≈independent[1].jx rtol=1e-10
    @test norm([maps[1].jx;maps[1].jy]-[independent[1].jx;independent[1].jy])/
        norm([independent[1].jx;independent[1].jy])<1e-10
end

@testset "Preflight, immutable source snapshots and transactional physical attachment" begin
    plan=sonnet_component_files(project,300e6)
    c=PlanarCircuit(4,[1,2]);circuit_add_rlc!(c,1,2;r=100.)
    old=copy(c.elements)
    @test_throws ArgumentError circuit_add_sonnet_files!(c,plan,[1,2,3,4];max_bytes=1)
    @test c.elements==old && c.nnodes==4
    @test_throws ArgumentError circuit_add_sonnet_files!(c,plan,[1,2,3,3])
    @test c.elements==old
    circuit_add_sonnet_files!(c,plan,[1,2,3,4])
    @test length(c.elements)==2 && c.elements[2].terminals==[(3,0),(4,0)]
    # A geometry label of zero grounds that model port: the attached
    # network is the response with that port terminated in a short.
    binding=only(plan.bindings)
    grounded=DiffMoM.SonnetComponentBinding(binding.id,binding.file_index,
        [binding.geometry_labels[1],0],binding.pin_indices,binding.source,
        binding.response,binding.z0,binding.inherited_sweep)
    gplan=DiffMoM.SonnetComponentFiles(plan.project,plan.frequency,plan.root,
        plan.sources,plan.networks,[grounded],plan.payload,plan.linked,
        plan.variables,plan.grid,plan.configuration_sha256,plan.scalar_files)
    gc=PlanarCircuit(4,[1,2])
    circuit_add_sonnet_files!(gc,gplan,[1,2,3,4])
    @test only(gc.elements).response==
        DiffMoM._sonnet_ground_network(binding.response,:s,[false,true],binding.z0)
    @test only(gc.elements).terminals==[(3,0)]
    fully=DiffMoM.SonnetComponentBinding(binding.id,binding.file_index,
        [0,0],binding.pin_indices,binding.source,binding.response,
        binding.z0,binding.inherited_sweep)
    fplan=DiffMoM.SonnetComponentFiles(plan.project,plan.frequency,plan.root,
        plan.sources,plan.networks,[fully],plan.payload,plan.linked,
        plan.variables,plan.grid,plan.configuration_sha256,plan.scalar_files)
    fc=PlanarCircuit(4,[1,2])
    circuit_add_sonnet_files!(fc,fplan,[1,2,3,4])
    @test isempty(fc.elements)
    calls=Ref(0);provider=f->(calls[]+=1;50+3im)
    for f in (-1.,0.,NaN,Inf,BigFloat("1e1000"),BigFloat("1e-1000"))
        @test_throws ArgumentError sonnet_component_files(project,f;requested_reference=provider)
        @test calls[]==0
    end
    for options in ((max_bytes=1,),(max_bytes=20000,),(max_dependencies=1,))
        @test_throws ArgumentError sonnet_component_files(project,300e6;requested_reference=provider,options...)
        @test calls[]==0
    end
    for f in (prevfloat(200e6),nextfloat(400e6))
        @test_throws ArgumentError sonnet_component_files(project,f;requested_reference=provider)
        @test calls[]==0
    end
    sonnet_component_files(project,300e6;requested_reference=provider)
    @test calls[]>0
    # Archive bundle is portable, and fresh staging detects changed dependencies.
    archive=joinpath(proof,"portable_archive");mkpath(archive)
    cp(coupon,joinpath(archive,"coupon.son");force=true);cp(modelpath,joinpath(archive,"device_model.s2p");force=true)
    saved=read_sonnet_project(joinpath(archive,"coupon.son"));firstplan=sonnet_component_files(saved,300e6)
    @test only(firstplan.bindings).response==only(plan.bindings).response
    altered=read(joinpath(archive,"device_model.s2p"),String)*"! dependency edit\n"
    write(joinpath(archive,"device_model.s2p"),altered)
    secondplan=sonnet_component_files(saved,300e6)
    @test _sparam_file_hashes(firstplan)!=_sparam_file_hashes(secondplan)
    @test _sparam_file_bytes(firstplan)!=_sparam_file_bytes(secondplan)
    @test only(firstplan.bindings).response==only(secondplan.bindings).response
    # The original plan's bytes continue to describe exactly what it evaluated.
    @test _sparam_file_hashes(firstplan)[realpath(joinpath(archive,"device_model.s2p"))]==
        bytes2hex(sha256(_sparam_file_bytes(firstplan)[realpath(joinpath(archive,"device_model.s2p"))]))
    planar_write_touchstone(joinpath(archive,"device_model.s2p"),
        PlanarNetworkData(frequencies,[planar_y_to_s(10y,[50.,50.]) for y in Y]);version="1.0")
    thirdplan=sonnet_component_files(saved,300e6)
    @test norm(only(thirdplan.bindings).response-only(firstplan.bindings).response)>.1
    @test only(firstplan.bindings).response==only(plan.bindings).response
    for (recordkind,tokens,message) in (("TERMW",["TERMW","ODD","40"],"width adapter"),
            ("TERMW",["TERMW","CUST"],"width adapter"),
            ("GNDREF",["GNDREF","POLYGON","AUTO"],"unrepresented SMD ground reference"),
            ("TYPE",["TYPE","SPARAM","999"],"unknown SMDFILES"))
        bad=deepcopy(project);record=first(filter(r->first(r.tokens)==recordkind,bad.components[1]))
        empty!(record.tokens);append!(record.tokens,tokens)
        count=Ref(0);ref=f->(count[]+=1;50.)
        e=try sonnet_component_files(bad,300e6;requested_reference=ref);nothing catch error;error end
        @test e isa ArgumentError && occursin(message,sprint(showerror,e))
        @test count[]==0
    end
    # A component-level FLOAT on a file-backed component stages; its pins
    # attach on the shared floating common instead of cover vias.
    floatstaged=deepcopy(project)
    record=first(filter(r->first(r.tokens)=="GNDREF",floatstaged.components[1]))
    empty!(record.tokens);append!(record.tokens,["GNDREF","FLOAT"])
    @test sonnet_component_files(floatstaged,300e6)!==nothing
    # A signed label on a FLOAT file-model pin declares the differential
    # return pad of its project port (native grammar accepts it — the
    # mutated amp probe halts only at Lite's data-file license). Its file
    # port still lands between the pin's own bridge node and the floating
    # common: identical physics to the unsigned two-pin float, verified
    # bit-for-bit below, with only the external label bookkeeping apart.
    signed=deepcopy(floatstaged)
    signedpins=[r for r in signed.components[1] if first(r.tokens)=="SMDP"]
    signedpins[2].tokens[6]="-3"
    signedplan=sonnet_component_files(signed,300e6)
    @test only(signedplan.bindings).geometry_labels==[3,-3] &&
        only(signedplan.bindings).pin_indices==[1,2]
    floatplan=sonnet_component_files(floatstaged,300e6)
    smodel=sonnet_floating_model(signed,300e6;_model_files=signedplan)
    fmodel=sonnet_floating_model(floatstaged,300e6;_model_files=floatplan)
    snetworks=filter(el->el isa DiffMoM._CircuitNetwork,smodel.circuit.elements)
    fnetworks=filter(el->el isa DiffMoM._CircuitNetwork,fmodel.circuit.elements)
    @test length(snetworks)==1 && only(snetworks).terminals==only(fnetworks).terminals
    @test solve_sonnet_project(signed,300e6;raw=true,_model_files=signedplan).s==
        solve_sonnet_project(floatstaged,300e6;raw=true,_model_files=floatplan).s
    # Signed labels stay illegal on via-mode file components — the pin's
    # return is the cover, so a differential label cannot resolve there.
    badsigned=deepcopy(project)
    badpins=[r for r in badsigned.components[1] if first(r.tokens)=="SMDP"]
    badpins[2].tokens[6]="-4"
    @test_throws ArgumentError sonnet_component_files(badsigned,300e6)
    # A signed label without its same-magnitude positive partner cannot
    # form a differential port: intake stages the grammar but the
    # floating model fails loudly instead of guessing a return.
    unpaired=deepcopy(floatstaged)
    unpins=[r for r in unpaired.components[1] if first(r.tokens)=="SMDP"]
    unpins[2].tokens[6]="-4"
    unplan=sonnet_component_files(unpaired,300e6)
    @test_throws ArgumentError sonnet_floating_model(unpaired,300e6;_model_files=unplan)
    # Label zero remains the FLOAT floating-common adapter gap: staging is
    # legal grammar, but the model attach keeps its loud rejection.
    grounded=deepcopy(floatstaged)
    groundpins=[r for r in grounded.components[1] if first(r.tokens)=="SMDP"]
    groundpins[2].tokens[6]="0"
    groundplan=sonnet_component_files(grounded,300e6)
    @test_throws ArgumentError sonnet_floating_model(grounded,300e6;_model_files=groundplan)
    for tag in ("DRP1","DRP2","UNKNOWN")
        bad=deepcopy(project);push!(bad.components[1],SonnetRecord(500,[tag,"LEFT","FIX","50"]))
        @test_throws ArgumentError sonnet_component_files(bad,300e6)
    end
    # A pin-level FLOAT is invalid grammar on a via-mode component (every
    # file-backed model) but inert on components that resolve to the
    # floating local ground, matching native per-pin semantics.
    bad=deepcopy(project)
    exsmdp=findfirst(r->r.tokens==["EXSMDP"],bad.components[1])
    pinref=bad.components[1][exsmdp+1]
    @test pinref.tokens==["GNDREF","AUTO"]
    empty!(pinref.tokens);append!(pinref.tokens,["GNDREF","FLOAT"])
    e=try sonnet_component_files(bad,300e6);nothing catch error;error end
    @test e isa ArgumentError && occursin("pin ground reference cannot select FLOAT",sprint(showerror,e))
    floatingcomp=deepcopy(project.components[1])
    typerec=only(filter(r->r.tokens[1]=="TYPE",floatingcomp))
    empty!(typerec.tokens);append!(typerec.tokens,["TYPE","IDEAL","RES","50"])
    @test DiffMoM._sonnet_files_contract(project,floatingcomp)===nothing
    bad=deepcopy(project);pin=first(filter(r->first(r.tokens)=="SMDP",bad.components[1]));pin.tokens[7]="2"
    @test_throws ArgumentError sonnet_component_files(bad,300e6)
    bad=deepcopy(project)
    foreach(cover->splice!(cover,3:length(cover),["FREESPACE","376.7303136","0","0","0"]),(bad.top,bad.bottom))
    e=try sonnet_component_files(bad,300e6);nothing catch error;error end
    @test e isa ArgumentError && occursin("at least one conductive cover",sprint(showerror,e))
    bad=deepcopy(project);slot=findfirst(r->r.tokens==["END","SMDFILES"],bad.records)
    insert!(bad.records,slot,SonnetRecord(700,["1","device_model.s2p"]))
    @test_throws ArgumentError sonnet_component_files(bad,300e6)
    bad=deepcopy(project);entry=only(DiffMoM._sonnet_section(bad.records,"SMDFILES",bad.source));entry.tokens[2]="missing.s2p"
    @test_throws ArgumentError sonnet_component_files(bad,300e6)
    @test_throws ArgumentError sonnet_component_files(project,300e6;root=archive)
    # Caller-extracted archive workflow retains the exact relative dependency
    # graph. No native compressed-model-file grammar is inferred.
    tarpath=joinpath(proof,"portable_bundle.tar")
    isfile(tarpath) && rm(tarpath)
    Tar.create(archive,tarpath)
    extraction=joinpath(proof,"extracted_archive");mkpath(extraction)
    Tar.extract(tarpath,extraction)
    extracted=sonnet_component_files(read_sonnet_project(joinpath(extraction,"coupon.son")),300e6;root=extraction)
    @test only(extracted.bindings).response==only(thirdplan.bindings).response
    @test sort!(collect(values(_sparam_file_hashes(extracted))))==sort!(collect(values(_sparam_file_hashes(thirdplan))))
    escaped=deepcopy(project)
    only(DiffMoM._sonnet_section(escaped.records,"SMDFILES",escaped.source)).tokens[2]=
        relpath(joinpath(original,"device_model.s2p"),proof)
    @test_throws ArgumentError sonnet_component_files(escaped,300e6)
    absolute=deepcopy(project)
    only(DiffMoM._sonnet_section(absolute.records,"SMDFILES",absolute.source)).tokens[2]=modelpath
    @test only(sonnet_component_files(absolute,300e6).bindings).response==only(plan.bindings).response
    invalid=joinpath(proof,"invalid_device.s2p");write(invalid,"# HZ S RI R50\n300000000 NaN 0 0 0 0 0 0 0\n")
    broken=deepcopy(project);only(DiffMoM._sonnet_section(broken.records,"SMDFILES",broken.source)).tokens[2]=basename(invalid)
    badcalls=Ref(0)
    @test_throws Exception sonnet_component_files(broken,300e6;requested_reference=f->(badcalls[]+=1;50.))
    @test badcalls[]==0
end

@testset "Dynamic file references and explicit post-interpolation output basis" begin
    dynamic=joinpath(proof,"dynamic_device.s2p")
    references=[PlanarPortImpedance(r=50,x=20,l=3e-9,c=.5e-12,topology=:parallel),
        PlanarPortImpedance(r=75,x=-10,l=2e-9,c=.3e-12,topology=:parallel)]
    evaluated=[[z(f) for z in references] for f in frequencies]
    scattering=[planar_y_to_s(y,z) for (y,z) in zip(Y,evaluated)]
    open(dynamic,"w") do io
        println(io,"# HZ S RI R 50\n! FTERM 50 20 3e-9 5e-13 75 -10 2e-9 3e-13")
        for (f,s) in zip(frequencies,scattering)
            print(io,f)
            for x in (s[1,1],s[2,1],s[1,2],s[2,2]);print(io," ",real(x)," ",imag(x));end
            println(io)
        end
    end
    p=deepcopy(project);entry=only(DiffMoM._sonnet_section(p.records,"SMDFILES",p.source));entry.tokens[2]="dynamic_device.s2p"
    for (f,k,t) in ((200e6,1,0.),(250e6,1,.5),(300e6,2,0.),(350e6,2,.5))
        plan=sonnet_component_files(p,f);binding=only(plan.bindings)
        expected_refs=(1-t)*evaluated[k]+t*evaluated[k+1]
        expected_s=(1-t)*planar_renormalize_s(scattering[k],evaluated[k],expected_refs)+
            t*planar_renormalize_s(scattering[k+1],evaluated[k+1],expected_refs)
        @test binding.z0≈expected_refs rtol=1e-14
        @test binding.response≈expected_s rtol=1e-13
        output=sonnet_component_files(p,f;requested_reference=[50.,50.])
        @test planar_s_to_y(only(output.bindings).response,[50.,50.])≈planar_s_to_y(binding.response,binding.z0) rtol=1e-12
    end
    # S/Y/Z file classes map through the same observed SMDFILES declaration.
    for parameter in (:y,:z)
        path=joinpath(proof,"literal_$(parameter).ts")
        open(path,"w") do io
            println(io,"[Version] 2.0\n# HZ $(uppercase(string(parameter))) RI R 50\n[Number of Ports] 2\n[Number of Frequencies] 3\n[Reference] 50 50\n[Two-Port Data Order] 21_12\n[Network Data]")
            for (f,y) in zip(frequencies,Y)
                matrix=parameter===:y ? y : inv(y);print(io,f)
                for x in (matrix[1,1],matrix[2,1],matrix[1,2],matrix[2,2]);print(io," ",real(x)," ",imag(x));end
                println(io)
            end
            println(io,"[End]")
        end
        p=deepcopy(project);only(DiffMoM._sonnet_section(p.records,"SMDFILES",p.source)).tokens[2]=basename(path)
        response=only(sonnet_component_files(p,300e6).bindings)
        @test planar_s_to_y(response.response,response.z0)≈Y[2] rtol=1e-12
    end
end

@testset "Both installed SPARAM schemas are independently classified" begin
    amp=read_sonnet_project(joinpath(corpus,"amp","amp.son"))
    plan=sonnet_component_files(amp,16e9)
    @test length(plan.bindings)==1 && only(plan.bindings).geometry_labels==[3,4]
    @test length(only(plan.bindings).pin_indices)==2
    @test only(plan.bindings).source==realpath(joinpath(corpus,"amp","amp_dev.s2p"))
    @test all(isfinite,only(plan.bindings).response)
    # Reading/model ordering succeeds independently of EM/native rendering acceptance.
    precise=read_sonnet_project(joinpath(corpus,"7GHz_amp","7GHz_amp.son"))
    count=Ref(0);provider=f->(count[]+=1;50.)
    # The fixture's fine raster needs ~10.7 GiB of staging estimate; give an
    # explicit budget so the edge-alignment rejection is reached on hosts
    # whose free-memory default budget is tighter.
    e=try sonnet_component_files(precise,7e9;requested_reference=provider,
        max_bytes=16*1024^3);nothing catch error;error end
    @test e isa ArgumentError
    @test occursin("SMD edge is not aligned",sprint(showerror,e))
    @test count[]==0
end

@testset "Owned configuration, callable circuit references and all-model preflight" begin
    files=sonnet_component_files(project,300e6)
    frompath=sonnet_component_files(coupon,300e6)
    @test only(frompath.bindings).response==only(files.bindings).response
    @test frompath.project !== project && files.project !== project
    @test frompath.configuration_sha256==files.configuration_sha256
    # macOS /var aliases, Unix symlinks and Windows filename casing must
    # identify the same effective configuration and retained dependency.
    alias=if Sys.iswindows()
        joinpath(dirname(coupon),uppercase(basename(coupon)))
    else
        path=joinpath(proof,"coupon_alias.son")
        symlink(coupon,path)
        path
    end
    aliased=sonnet_component_files(alias,300e6)
    @test aliased.project.source==realpath(coupon)==files.project.source
    @test aliased.configuration_sha256==files.configuration_sha256
    @test _sparam_file_hashes(aliased)==_sparam_file_hashes(files)
    before=copy(files.project.box)
    edited=deepcopy(project);staged=sonnet_component_files(edited,300e6)
    edited.box[2]="800"
    @test staged.project.box==before
    edited_config=deepcopy(project)
    config_pins=filter(r->first(r.tokens)=="SMDP",edited_config.components[1])
    config_pins[1].tokens[6:7]=["44","2"];config_pins[2].tokens[6:7]=["23","1"]
    edited_files=sonnet_component_files(edited_config,300e6)
    @test edited_files.configuration_sha256!=files.configuration_sha256
    @test edited_files.sources[realpath(coupon)].sha256==files.sources[realpath(coupon)].sha256
    @test files.sources[realpath(coupon)].bytes==read(coupon)
    @test_throws ArgumentError solve_sonnet_project(files,301e6;raw=true)
    @test_throws ArgumentError solve_sonnet_project(files;raw=true,grid=(16,20))
    @test_throws ArgumentError sonnet_component_files(project,300e6;max_bytes=true)
    @test_throws ArgumentError sonnet_component_files(project,300e6;max_dependencies=true)
    @test_throws ArgumentError sonnet_component_files(project,300e6;grid=(typemax(Int),typemax(Int)))
    @test_throws ArgumentError sonnet_component_files(project,300e6;variables=Dict("X"=>BigFloat("1e-1000")))
    @test_throws ArgumentError sonnet_component_files(project,300e6;variables=Dict("X"=>BigFloat("1e1000")))
    provider_calls=Ref(0);provider=f->(provider_calls[]+=1;50+2im)
    c=PlanarCircuit(4,[1,2];z0=provider)
    circuit_add_rlc!(c,1,2;r=100.)
    original=copy(c.elements)
    @test_throws ArgumentError circuit_add_sonnet_files!(c,files,[1,2,3,3])
    @test c.elements==original && c.z0===provider && provider_calls[]==0
    @test_throws ArgumentError circuit_add_sonnet_files!(c,files,[1,2,3,4];max_bytes=1)
    @test c.elements==original && c.z0===provider && provider_calls[]==0
    circuit_add_sonnet_files!(c,files,[1,2,3,4])
    @test length(c.elements)==2 && c.z0===provider && provider_calls[]==0
    result=solve_planar_circuit(c,300e6)
    @test all(isfinite,result.s) && provider_calls[]>0

    callback_calls=Ref(0);callback=f->(callback_calls[]+=1;50.)
    for mutation in (:misaligned,:missing_width,:missing_first_width)
        bad=deepcopy(project)
        if mutation===:misaligned
            first(filter(r->first(r.tokens)=="SMDP",bad.components[1])).tokens[3]="88"
        else
            widths=findall(r->first(r.tokens)=="TERMW",bad.components[1])
            deleteat!(bad.components[1],mutation===:missing_width ? last(widths) : first(widths))
        end
        @test_throws ArgumentError sonnet_component_files(bad,300e6;requested_reference=callback)
        @test callback_calls[]==0
    end
    # A later component's coverage error must precede every reference callback.
    two=deepcopy(project);second=deepcopy(only(two.components))
    only(filter(r->first(r.tokens)=="ID",second)).tokens[2]="101"
    only(filter(r->first(r.tokens)=="TYPE",second)).tokens[3]="2"
    push!(two.components,second)
    endpoint=joinpath(proof,"late_only.s2p")
    planar_write_touchstone(endpoint,PlanarNetworkData([400e6,500e6],
        [planar_y_to_s(Y[1],[50.,50.]),planar_y_to_s(Y[2],[50.,50.])]);version="1.0")
    position=findfirst(r->r.tokens==["END","SMDFILES"],two.records)
    insert!(two.records,position,SonnetRecord(900,["2",basename(endpoint)]))
    @test_throws ArgumentError sonnet_component_files(two,300e6;requested_reference=callback)
    @test callback_calls[]==0
    only(filter(r->first(r.tokens)=="TYPE",second)).tokens[3]="1"
    shared=sonnet_component_files(two,300e6)
    @test length(shared.bindings)==2 && length(shared.networks)==1 && length(shared.sources)==2
    rejected=deepcopy(two)
    type=only(filter(r->first(r.tokens)=="TYPE",rejected.components[2]))
    empty!(type.tokens);append!(type.tokens,["TYPE","SPROJ","child.son"])
    @test_throws ArgumentError sonnet_component_files(rejected,300e6;requested_reference=callback)
    @test callback_calls[]==0
    caller=deepcopy(project)
    changed=sonnet_component_files(caller,300e6;requested_reference=f->begin
        caller.box[2]="800";50.
    end)
    @test changed.project.box[2]=="400" && caller.box[2]=="800"

    owned=deepcopy(project);owned.box[2]="WBOX";owned.variables["WBOX"]="400"
    varied=sonnet_component_files(owned,300e6;variables=Dict("WBOX"=>400.),grid=(32,40))
    @test varied.variables==Dict("WBOX"=>400.) && varied.grid==(32,40)
    @test_throws ArgumentError solve_sonnet_project(varied;raw=true,variables=Dict("WBOX"=>800.))
    actual=solve_sonnet_project(files;raw=true,mx=64,my=80)
    automatic=solve_sonnet_project(project,300e6;raw=true,mx=64,my=80)
    @test actual.model_files===files && automatic.model_files isa SonnetComponentFiles
    @test actual.s≈automatic.s rtol=1e-13
    @test solve_sonnet_project(varied;raw=true,mx=64,my=80).s≈actual.s rtol=1e-13
    old=SonnetComponentResult(actual.project,actual.raw,actual.port_numbers,actual.y,actual.s,
        actual.contraction,actual.circuit,actual.terminal_nodes,actual.incident_transfer,actual.gap_transfer)
    @test old.model_files===nothing && old.s==actual.s && old.z0==actual.z0
    count=Ref(0)
    response=(p,c,f)->(count[]+=1;(response=only(files.bindings).response,format=:s,z0=only(files.bindings).z0))
    supplied=solve_sonnet_project(project,300e6;raw=true,mx=64,my=80,component_response=response)
    @test supplied.model_files===nothing && count[]==1
    @test supplied.s≈actual.s rtol=1e-13
    archive=joinpath(proof,"portable_archive")
    archived=sonnet_component_files(read_sonnet_project(joinpath(archive,"coupon.son")),300e6)
    oldresponse=solve_sonnet_project(archived;raw=true,mx=64,my=80).s
    write(joinpath(archive,"device_model.s2p"),"invalid replacement\n")
    @test solve_sonnet_project(archived;raw=true,mx=64,my=80).s==oldresponse
    @test_throws ArgumentError sonnet_component_files(read_sonnet_project(joinpath(archive,"coupon.son")),300e6)
end

@testset "Linked static technology remains an exact separate dependency" begin
    technology=joinpath(proof,"mini.stf")
    xml="""<technology_file version="1700"><units/><public><materials>
      <dielectric name="Air"><params/></dielectric>
      <dielectric name="Alumina"><params erel="9.8"/></dielectric>
      </materials><metal_model_defs><metal_model name="Normal" model_type="Normal"/></metal_model_defs>
      <stackup><TOP material="Lossless" model="Normal"/>
      <diel name="Upper" dielectric="Air" thickness="6350"/>
      <diel name="Lower" dielectric="Alumina" thickness="635"/>
      <BOTTOM material="Lossless" model="Normal"/></stackup></public></technology_file>"""
    write(technology,xml)
    linkedpath=joinpath(proof,"linked.son")
    write(linkedpath,replace(read(coupon,String),"TMET \"Lossless\""=>"STF mini.stf\nTMET \"Lossless\""))
    linked=read_sonnet_linked_project(linkedpath)
    @test linked.source==realpath(linkedpath)
    @test linked.technology.source==realpath(technology)
    files=sonnet_component_files(linked,300e6)
    @test files.linked!==linked && length(files.sources)==3
    @test files.sources[linked.technology.source].sha256==linked.technology.sha256
    @test files.sources[linked.source].sha256==linked.sha256
    @test files.sources[linked.technology.source].bytes==Vector{UInt8}(codeunits(xml))
    @test files.project.polygons[1].id==project.polygons[1].id
    @test files.project.components[1][1].tokens==project.components[1][1].tokens
    savedname=files.linked.technology.root.name
    linked.technology.root.attributes["caller_edit"]="mutated"
    @test !haskey(files.linked.technology.root.attributes,"caller_edit")
    @test files.linked.technology.root.name==savedname
    @test_throws ArgumentError sonnet_component_files(linked,300e6;max_bytes=1)
    actual=solve_sonnet_project(files;raw=true,mx=64,my=80)
    independent=solve_sonnet_project(project,300e6;raw=true,mx=64,my=80)
    @test maximum(abs,actual.s-independent.s)<1e-10
    write(technology,xml*"\n<!-- dependency edit -->\n")
    @test solve_sonnet_project(files;raw=true,mx=64,my=80).s==actual.s
    fresh=sonnet_component_files(read_sonnet_linked_project(linkedpath),300e6)
    @test fresh.sources[linked.technology.source].sha256!=files.sources[linked.technology.source].sha256
    @test only(fresh.bindings).response==only(files.bindings).response
end

@testset "Staged file snapshots survive floating-resolution routing" begin
    # A project mixing a file-backed component with an AUTO-resolved floating
    # component solves through the floating adapter; the ordinary subproject
    # must consume the caller's frozen dependency snapshots, never re-stage
    # from disk.
    text=read(coupon,String)
    text=replace(text,"""0 5 -1 N 106 1 1 100 100 0 0 0 Y
112.5 175
400 175
400 200
112.5 200
112.5 175
END"""=>"""0 5 -1 N 106 1 1 100 100 0 0 0 Y
112.5 175
137.5 175
137.5 200
112.5 200
112.5 175
END
0 5 -1 N 107 1 1 100 100 0 0 0 Y
162.5 175
400 175
400 200
162.5 200
162.5 175
END""";count=1)
    text=replace(text,"NUM 2"=>"NUM 3";count=1)
    text=replace(text,"POLY 106 1"=>"POLY 107 1";count=1)
    text=replace(text,"END\nNUM 3"=>"END\n"*"""SMD 0 "FloatingResistor"
ID 200
GNDREF AUTO
SBOX 137.5 162.5 175 200
PBSHW N
LPOS 150 187.5
TYPE IDEAL RES 50
SMDP 0 137.5 187.5 L 5 1
EXSMDP
GNDREF AUTO
TERMW FEED
END EXSMDP
SMDP 0 162.5 187.5 R 6 2
EXSMDP
GNDREF AUTO
TERMW FEED
END EXSMDP
END
"""*"NUM 3";count=1)
    mktempdir() do directory
        parent=joinpath(directory,"parent.son");child=joinpath(directory,"child.son")
        write(parent,replace(text,"TYPE SPARAM 1"=>"TYPE SPROJ child.son\nINHSWP N";count=1))
        write(child,"""FTYP SONNETPRJ 19
VER "18.53"
DIM
FREQ MHZ
CAP PF
IND NH
LNG MIL
RES OH
END DIM
CKT
RES 1 2 R=16.77
DEF2P 1 2 Device R 50
END CKT
VARSWP
ENABLED Y
FREQ Y AN SWEEP 200 400 200
END
END VARSWP
""")
        p=read_sonnet_project(parent)
        @test count(c->DiffMoM._sonnet_component_floating(p,c),p.components)==1
        plan=sonnet_component_files(p,300e6;grid=(32,40))
        @test length(plan.bindings)==1
        write(child,"CORRUPT")
        result=solve_sonnet_project(plan;raw=true,mx=32,my=40)
        @test isfinite(result.s[2,1])
        @test result isa DiffMoM.SonnetFloatingResult
        @test result.model_files!==nothing &&
            length(result.model_files.bindings)==1
    end
end

@testset "Staged FLOAT file models attach on the shared local ground" begin
    # File-backed FLOAT components stage like via-mode ones; each declared
    # model pin attaches as an independent port on the component's floating
    # common. Native cannot verify this under Lite (data-file components are
    # license-blocked); the port structure is the one verified for IDEAL/NONE
    # floats, and the staged/callback paths must agree exactly.
    floatfile=read_sonnet_project(coupon)
    compref=only(floatfile.components)[findfirst(r->r.tokens==["GNDREF","AUTO"],
        only(floatfile.components))]
    empty!(compref.tokens);append!(compref.tokens,["GNDREF","FLOAT"])
    @test DiffMoM._sonnet_component_floating(floatfile,only(floatfile.components))
    plan=sonnet_component_files(floatfile,300e6;grid=(32,40))
    @test length(plan.bindings)==1
    result=solve_sonnet_project(plan;raw=true,mx=32,my=40)
    @test result isa DiffMoM.SonnetFloatingResult
    @test isfinite(result.s[2,1]) && isfinite(result.s[1,1])
    @test result.model_files!==nothing &&
        length(result.model_files.bindings)==1
    # The coarse (1x) UFFT mode grid wraps the asymmetric geometry into a
    # small non-reciprocity; the default 2x modes restore sub-1e-14
    # symmetry. The gate below documents the coarse-spectral artifact.
    @test abs(result.s[1,2]-result.s[2,1])<2e-3
    @test opnorm(result.s)<=1+2e-3
    full=solve_sonnet_project(plan;raw=true)
    @test abs(full.s[1,2]-full.s[2,1])<1e-12
    @test opnorm(full.s)<=1+1e-10
    # The auto-staged solve consumes an identical frozen snapshot.
    direct=solve_sonnet_project(floatfile,300e6;raw=true,mx=32,my=40)
    @test direct.s≈result.s rtol=1e-12
    # The callback path with the same network must agree with the staged
    # binding (the common is identical, only the provider differs).
    binding=only(plan.bindings)
    callback=solve_sonnet_project(floatfile,300e6;raw=true,mx=32,my=40,
        component_response=(p,c,f)->(response=binding.response,format=:s,z0=binding.z0))
    @test callback.s≈result.s rtol=1e-12
    # Staged guards mirror the ordinary path.
    @test_throws ArgumentError solve_sonnet_project(plan,400e6;raw=true,mx=32,my=40)
    @test_throws ArgumentError sonnet_floating_model(floatfile,300e6;grid=(16,16),
        _model_files=plan)
    @test_throws ArgumentError sonnet_floating_model(floatfile,300e6;grid=(32,40),
        _model_files=plan,component_response=(a,b,c)->1)
    # A negative-labeled pin stages on a FLOAT file model but cannot
    # attach without its same-magnitude positive partner; pin-level
    # FLOAT stays inert on the floating component.
    neg=deepcopy(floatfile)
    pin=only(filter(r->first(r.tokens)=="SMDP" && last(r.tokens)=="2",
        only(neg.components)))
    pin.tokens[6]="-4"
    negplan=sonnet_component_files(neg,300e6;grid=(32,40))
    @test_throws ArgumentError sonnet_floating_model(neg,300e6;grid=(32,40),
        _model_files=negplan)
    pinfloat=deepcopy(floatfile)
    exsmdp=findfirst(r->r.tokens==["EXSMDP"],only(pinfloat.components))
    empty!(only(pinfloat.components)[exsmdp+1].tokens)
    append!(only(pinfloat.components)[exsmdp+1].tokens,["GNDREF","FLOAT"])
    @test sonnet_component_files(pinfloat,300e6;grid=(32,40))!==nothing
    # A mixed project (via-mode SPROJ + FLOAT SPARAM) stages both bindings
    # once; each component consumes its own frozen snapshot on its own
    # route — the via path in the ordinary subproject, the floating
    # adapter on the shared local ground.
    text=read(coupon,String)
    text=replace(text,"""0 5 -1 N 106 1 1 100 100 0 0 0 Y
112.5 175
400 175
400 200
112.5 200
112.5 175
END"""=>"""0 5 -1 N 106 1 1 100 100 0 0 0 Y
112.5 175
137.5 175
137.5 200
112.5 200
112.5 175
END
0 5 -1 N 107 1 1 100 100 0 0 0 Y
162.5 175
400 175
400 200
162.5 200
162.5 175
END""";count=1)
    text=replace(text,"NUM 2"=>"NUM 3";count=1)
    text=replace(text,"POLY 106 1"=>"POLY 107 1";count=1)
    text=replace(text,"END\nNUM 3"=>"END\n"*"""SMD 0 "FloatingDevice"
ID 200
GNDREF FLOAT
SBOX 137.5 162.5 175 200
PBSHW N
LPOS 150 187.5
TYPE SPARAM 1
SMDP 0 137.5 187.5 L 5 1
EXSMDP
GNDREF AUTO
TERMW FEED
END EXSMDP
SMDP 0 162.5 187.5 R 6 2
EXSMDP
GNDREF AUTO
TERMW FEED
END EXSMDP
END
"""*"NUM 3";count=1)
    mktempdir() do directory
        parent=joinpath(directory,"parent.son");child=joinpath(directory,"child.son")
        write(parent,replace(text,"TYPE SPARAM 1"=>"TYPE SPROJ child.son\nINHSWP N";count=1))
        write(child,"""FTYP SONNETPRJ 19
VER "18.53"
DIM
FREQ MHZ
CAP PF
IND NH
LNG MIL
RES OH
END DIM
CKT
RES 1 2 R=16.77
DEF2P 1 2 Device R 50
END CKT
VARSWP
ENABLED Y
FREQ Y AN SWEEP 200 400 200
END
END VARSWP
""")
        cp(joinpath(dirname(coupon),"device_model.s2p"),
            joinpath(directory,"device_model.s2p"))
        p=read_sonnet_project(parent)
        @test count(c->DiffMoM._sonnet_component_floating(p,c),p.components)==1
        plan=sonnet_component_files(p,300e6;grid=(32,40))
        @test length(plan.bindings)==2
        result=solve_sonnet_project(plan;raw=true,mx=32,my=40)
        @test result isa DiffMoM.SonnetFloatingResult
        @test isfinite(result.s[2,1]) && isfinite(result.s[1,1])
        # The model circuit carries exactly the two attached file networks;
        # the EM network joins at solve time.
        model=sonnet_floating_model(p,300e6;grid=(32,40),_model_files=plan)
        @test count(e->e isa DiffMoM._CircuitNetwork,model.circuit.elements)==2
        # The flipped split attaches the same way: a floating SPROJ child
        # keeps its INHSWP record through floating validation.
        flipped=read_sonnet_project(parent)
        flipcomp=only(filter(c->any(r->r.tokens[1]=="SMD" &&
            occursin("Floating",join(r.tokens," ")),c),flipped.components))
        type=only(filter(r->r.tokens[1]=="TYPE",flipcomp))
        empty!(type.tokens);append!(type.tokens,["TYPE","SPROJ","child.son"])
        insert!(flipcomp,findfirst(r->r.tokens[1]=="TYPE",flipcomp)+1,
            SonnetRecord(type.line,["INHSWP","N"]))
        flipplan=sonnet_component_files(flipped,300e6;grid=(32,40))
        @test length(flipplan.bindings)==2
        flipmodel=sonnet_floating_model(flipped,300e6;grid=(32,40),_model_files=flipplan)
        @test count(e->e isa DiffMoM._CircuitNetwork,flipmodel.circuit.elements)==2
        # A model-bearing component with three or more unpaired positive
        # pins cannot use pairwise bridges; each pin has its own return
        # vias and the common node of the model floats.
        # Native Lite rejects multi-pin ordinary components outright, so
        # this star is scoped to model-bearing components and verified
        # bit-identically between the staged and callback routes.
        text3=replace(text,"""SMDP 0 162.5 187.5 R 6 2
EXSMDP
GNDREF AUTO
TERMW FEED
END EXSMDP
END"""=>"""SMDP 0 112.5 187.5 R 6 2
EXSMDP
GNDREF AUTO
TERMW FEED
END EXSMDP
SMDP 0 162.5 187.5 R 7 3
EXSMDP
GNDREF AUTO
TERMW FEED
END EXSMDP
END""";count=1)
        star=joinpath(directory,"star.son")
        write(star,replace(replace(text3,"""TYPE SPARAM 1
SMDP 0 137.5"""=>"""TYPE SPARAM 2
SMDP 0 137.5""";count=1),
            "1 \"device_model.s2p\""=>"1 \"device_model.s2p\"\n2 \"device3.s3p\"";count=1))
        R=150.
        Y3=(1/R)*(Matrix{Float64}(I,3,3).-ones(3,3)/3)
        s3=planar_y_to_s(Y3,fill(50.,3))
        open(joinpath(directory,"device3.s3p"),"w") do io
            println(io,"# HZ S RI R 50")
            for f in (200e6,300e6,400e6)
                print(io,f)
                for i in 1:3 for j in 1:3
                    print(io," ",real(s3[j,i])," ",imag(s3[j,i]))
                end end
                println(io)
            end
        end
        p3=read_sonnet_project(star)
        @test count(c->DiffMoM._sonnet_component_floating(p3,c),p3.components)==1
        plan3=sonnet_component_files(p3,300e6;grid=(32,40))
        @test length(plan3.bindings)==2 &&
            any(b->b.geometry_labels==[5,6,7],plan3.bindings)
        staged3=solve_sonnet_project(plan3;raw=true,mx=32,my=40)
        @test staged3 isa DiffMoM.SonnetFloatingResult
        @test all(isfinite,staged3.s)
        s2=only(filter(b->length(b.geometry_labels)==2,plan3.bindings)).response
        z2=only(filter(b->length(b.geometry_labels)==2,plan3.bindings)).z0
        callback3=solve_sonnet_project(p3,300e6;grid=(32,40),raw=true,mx=32,my=40,
            component_response=(pp,c,f)->count(r->first(r.tokens)=="SMDP",c)==3 ?
                (response=s3,format=:s,z0=50.) : (response=s2,format=:s,z0=z2))
        @test callback3.s≈staged3.s rtol=1e-12
        model3=sonnet_floating_model(p3,300e6;grid=(32,40),_model_files=plan3)
        @test count(e->e isa DiffMoM._CircuitNetwork,model3.circuit.elements)==2
        # A signed label without its positive pair stages on file-model
        # floats (native grammar) but fails at the floating attach;
        # ordinary components retain the native multi-pin rejection.
        signed3=read_sonnet_project(star)
        smdp=only(filter(r->r.tokens[1]=="SMDP" && r.tokens[7]=="3",
            only(filter(c->any(r->r.tokens[1]=="SMD" &&
                occursin("Floating",join(r.tokens," ")),c),signed3.components))))
        smdp.tokens[6]="-7"
        signedplan=sonnet_component_files(signed3,300e6;grid=(32,40))
        @test_throws ArgumentError sonnet_floating_model(signed3,300e6;grid=(32,40),
            _model_files=signedplan)
        ideal3=read_sonnet_project(star)
        type3=only(filter(r->r.tokens[1]=="TYPE",
            only(filter(c->any(r->r.tokens[1]=="SMD" &&
                occursin("Floating",join(r.tokens," ")),c),ideal3.components))))
        empty!(type3.tokens);append!(type3.tokens,["TYPE","IDEAL","RES","10"])
        @test_throws ArgumentError solve_sonnet_project(ideal3,300e6;grid=(32,40))
    end

@testset "Native signed FLOAT model-pin fixture" begin
    fixture=joinpath(@__DIR__,"fixtures","native_signed_model_pins")
    manifest=JSON.parsefile(joinpath(fixture,"manifest.json"))
    for entry in manifest["files"]
        @test bytes2hex(sha256(read(joinpath(fixture,entry["path"]))))==entry["sha256"]
    end
    # Lite ingests the signed FLOAT file-model grammar and stops only at
    # its data-file license — the same wall the unsigned amp project hits.
    log=read(joinpath(fixture,"native_em_stderr.log"),String)
    @test occursin("does not allow data file components",log)
    @test !occursin("Port Number",log) && !occursin("invalid",lowercase(log))
    # The pinned fixture stages through the signed-label contract: its
    # second pin (label -3) is the return side of differential port 3.
    amp=read_sonnet_project(joinpath(fixture,"amp_float_signed.son"))
    plan=sonnet_component_files(amp,2e9)
    @test length(plan.bindings)==1 && only(plan.bindings).geometry_labels==[3,-3]
end
end

    end
end
