export SonnetFloatingResult,sonnet_floating_model

_sonnet_float_records(records)=any(r->uppercase(r.tokens[1])=="GNDREF" &&
    r.tokens[end] in ("FLOAT","F"),records)
_sonnet_has_floating(p::SonnetProject)=any(port->_sonnet_float_records(port.records),p.ports) ||
    any(component->_sonnet_component_floating(p,component),p.components)

"""Native floating-port network with explicit finite source bridges and
its loaded MNA response. `em` retains the physical source solve;
`source_incidence` maps its source pairs to actual circuit nodes.
`bridges` records all added geometry and calibration cuts. Raw bridge
delay, loss and coupling remain; this result does not claim the native
GLG calibration or its unavailable Lite-license comparison.
`scalar_files,scalar_overrides` retain owned native CSV dependencies and
the numeric overrides used for the physical bridges and loads. `model_files`
retains automatic SPARAM/SPROJ dependencies of both cover-referenced and
floating components in the solved project."""
struct SonnetFloatingResult{R}
    project::SonnetProject
    em::R
    circuit::PlanarCircuitResult
    port_numbers::Vector{Int}
    z0::Vector{ComplexF64}
    y::Union{Nothing,Matrix{ComplexF64}}
    s::Matrix{ComplexF64}
    source_incidence::Matrix{Float64}
    bridges::Vector{Any}
    incident_transfer::Matrix{ComplexF64}
    scalar_files::Union{Nothing,SonnetScalarFiles}
    scalar_overrides::Dict{String,Float64}
    model_files::Union{Nothing,SonnetComponentFiles}
end
SonnetFloatingResult(p,em,c,n,z,y,s,d,b,t,files,overrides)=
    SonnetFloatingResult(p,em,c,n,z,y,s,d,b,t,files,overrides,nothing)
SonnetFloatingResult(p,em,c,n,z,y,s,d,b,t)=
    SonnetFloatingResult(p,em,c,n,z,y,s,d,b,t,nothing,Dict{String,Float64}())

struct _SonnetBalancedSourceResult{R}
    raw::R
    problem::PlanarProblem
    freq::ComplexF64
    omega::ComplexF64
    z0::Vector{ComplexF64}
    currents::Matrix{ComplexF64}
    y::Matrix{ComplexF64}
    s::Matrix{ComplexF64}
    voltage_transfer::Matrix{ComplexF64}
end
_planar_coefficient_columns(result::_SonnetBalancedSourceResult)=result.currents
_subdivision_retained_payload(result::_SonnetBalancedSourceResult,seen=Base.IdSet{Any}())=
    _subdivision_retained_fields(result,seen)

function planar_current_maps(result::_SonnetBalancedSourceResult;port::Integer=1,
        voltages=nothing,incident_waves=nothing,z_fraction::Real=.5,
        max_bytes::Integer=_default_max_dense_payload_bytes())
    n=length(result.z0)
    voltages===nothing || incident_waves===nothing || throw(ArgumentError("provide voltages or incident_waves"))
    reserve=_checked_payload_sum("balanced native current excitation",
        _checked_array_payload_bytes(ComplexF64,size(result.currents,1)),
        _checked_array_payload_bytes(ComplexF64,3,n))
    _enforce_payload_limit(reserve,max_bytes,"balanced native current excitation","max_bytes")
    supplied=voltages===nothing ? incident_waves : voltages
    v=if supplied===nothing
        1<=port<=n || throw(ArgumentError("native source port is invalid"))
        vector=zeros(ComplexF64,n);vector[port]=1;vector
    else
        supplied isa AbstractVector && length(supplied)==n && all(isfinite,supplied) ||
            throw(ArgumentError("native source excitation must be finite and match ports"))
        _planar_stored_phasor.(supplied)
    end
    incident_waves===nothing || (v=_planar_wave_voltage(result.s,v,result.z0))
    return _planar_current_maps_from_coefficients(result.problem,result.currents*v;
        z_fraction,max_bytes=max_bytes-reserve)
end

function _sonnet_float_validate(p,records)
    portrecord=!isempty(records) && uppercase(first(records).tokens[1])=="POR1"
    inside=false
    for record in records
        t=record.tokens;key=uppercase(first(t))
        if key=="EXSMDP"
            inside=true
        elseif key=="END"
            inside=false
        elseif key=="GNDREF"
            # A floating source keeps its FLOAT or AUTO component-level
            # reference; per-pin records are inert under a shared local
            # ground and only need valid syntax.
            _sonnet_gndref_value(p.source,record)
            inside || t[2:end]==["FLOAT"] || t[2:end]==["F"] ||
                t[2:end]==["AUTO"] || _sonnet_error(p.source,record.line,
                "a floating group must use a FLOAT or AUTO reference")
        elseif key=="TERMW"
            (length(t)==2 && t[2] in ("FEED","CELL")) ||
                (length(t)==3 && t[2]=="CUST") || _sonnet_error(p.source,record.line,
                "native floating source supports FEED/CELL/CUST terminal widths")
        elseif key in ("DRP1","DRP2","TWVALUE","TWTYPE","REFPLANE")
            _sonnet_error(p.source,record.line,"native floating $key requires its physical calibration/terminal adapter")
        elseif !(key in ("POR1","POLY","SMD","ID","SBOX","PBSHW","LPOS","PBOX","PKG",
                "TYPE","SMDP","EXSMDP","END","INHSWP") || (portrecord && key=="CUPGRP") ||
                tryparse(Float64,key)!==nothing)
            _sonnet_error(p.source,record.line,"unrepresented native floating field $key")
        end
    end
end

function _sonnet_float_cup_pin(p,port,problem,variables,freq)
    _sonnet_float_validate(p,port.records)
    port.kind===:cup || throw(ArgumentError("FLOAT source requires a native CUP or component contract"))
    length(port.values) in (7,8,9) || throw(ArgumentError("floating CUP has unsupported termination/reference fields"))
    reference=_sonnet_port_reference(p,port,freq,variables)
    # A FLOAT CUP electrical row may carry the standard independent
    # reference-plane tail `<type> <len>`; the pin's pad-edge feed is
    # characterized per-frequency in _sonnet_float_pin_chains.
    refplane=_sonnet_port_refplane(p,port.values,variables,freq,p.source,
        isempty(port.records) ? 0 : first(port.records).line)
    poly=only(poly for poly in p.polygons if poly.id==port.polygon)
    poly.kind===:sheet || throw(ArgumentError("floating CUP must attach to sheet metal"))
    v=poly.vertices;n=size(v,2);k=port.edge+1
    1<=k<=n || throw(ArgumentError("floating CUP polygon edge is invalid"))
    q=k==n ? 1 : k+1;dx,dy=v[1,q]-v[1,k],v[2,q]-v[2,k]
    (dx!=0 || dy!=0) && min(abs(dx)/problem.grid.dx,abs(dy)/problem.grid.dy)<=_SONNET_EDGE_TOLERANCE ||
        throw(ArgumentError("floating CUP requires an axial straight edge"))
    area=sum(v[1,j]*v[2,j==n ? 1 : j+1]-v[1,j==n ? 1 : j+1]*v[2,j] for j in 1:n)
    !iszero(area) || throw(ArgumentError("floating CUP polygon has zero area"))
    orient=abs(dx)<abs(dy) ? (-sign(area)*sign(dy)>0 ? "R" : "L") :
        (sign(area)*sign(dx)>0 ? "B" : "T")
    record=SonnetRecord(first(port.records).line,["SMDP",string(poly.level),
        port.values[6],port.values[7],orient,string(port.number),"1"])
    widths=[join(r.tokens[2:end]," ") for r in port.records if uppercase(r.tokens[1])=="TERMW"]
    termw=isempty(widths) ? "FEED" : only(widths)
    pin=_sonnet_component_pin(p,record,problem,variables,freq;termw)
    return merge(pin,(signed_number=port.number,z0=reference,group=first(port.records).tokens[end],
        refplane=refplane===nothing ? nothing :
            (mode=refplane.mode,length=refplane.length,record=refplane.record)))
end

function _sonnet_float_endpoint(pin)
    p=pin.terminal
    return PlanarPort(p.level,p.wall,p.cells,p.z0;edge=p.edge,polarity=1,refplane=p.refplane)
end

function _sonnet_floating_retained_payload(model)
    seen=Base.IdSet{Any}()
    return _checked_payload_sum("native floating retained model",
        _sonnet_component_base_payload(model,seen),
        _subdivision_retained_payload(model.source_incidence,seen),
        _subdivision_retained_payload(model.source_terminals,seen),
        _spice_circuit_payload(model.circuit),_circuit_owned_model_payload(model.circuit),
        _checked_array_payload_bytes(UInt8,256,length(model.bridges)+length(model.reference_paths)+length(model.pin_refplanes)),
        (_subdivision_retained_payload(bridge.cells,seen) for bridge in model.bridges)...,
        (_subdivision_retained_payload(path.cells,seen) for path in model.reference_paths)...,
        model.scalar_files===nothing ? 0 : _sonnet_scalar_files_payload(model.scalar_files),
        model.model_files===nothing ? 0 : model.model_files.payload,
        _sonnet_component_variable_payload(model.variables))
end

"""Lower native FLOAT CUP and component ports with explicit signed
positive/negative pad pairs to finite impressed-field bridges. Every pair
has one physical differential voltage and equal/opposite source current;
its reference is never clamped to a cover. Facing pads must share sheet,
axis and their declared FEED/CELL/CUST width. Duplicate/unmatched signed
labels and unknown terminal-width modes reject.

NONE components expose their paired ports; ideal R/L/C, staged
SPARAM/SPROJ snapshots (each declared model pin attaches as an
independent port on the shared local ground) and explicit
`component_response(project,records,freq)` blocks load those pairs
through MNA. A model with three or more unpaired pins cannot use such
pairs. Its pins return through vias to a conductive cover, chosen by
`ground_direction`, and only its common node floats.
Ordinary cover-referenced ports/components can coexist,
preserving their actual source modes and material losses. `bridge_zs` explicitly sets
the added fixture's sheet impedance (default PEC). All bridge geometry
and coupling remain in the raw solve. Native GLG effects require supplied
joint launch calibration. Verified against installed Sonnet Lite 18.53:
explicit FLOAT and AUTO-resolved floating components reproduce the native
loaded response (signed pairs attach the model to the component's shared
floating common; two unpaired positive pins form the single differential
port, and a signed load sees no conductive return)."""
function sonnet_floating_model(p::SonnetProject,freq::Real;grid=nothing,
        variables=Dict{String,Float64}(),component_response=nothing,
        ground_direction::Symbol=:auto,bridge_zs::Number=0.,
        max_bytes::Integer=_default_max_dense_payload_bytes(),scalar_files=nothing,
        scalar_root=dirname(p.source),scalar_outside::Symbol=:reject,
        scalar_max_files::Integer=64,scalar_max_bytes::Integer=8*1024^2,
        scalar_max_nodes::Integer=100000,scalar_max_line_bytes::Integer=16384,
        _model_files::Union{Nothing,SonnetComponentFiles}=nothing)
    max_bytes=_spice_limit("max_bytes",max_bytes)
    freq=_circuit_stored_real(freq,"native floating frequency")
    freq>0 || throw(ArgumentError("native floating frequency must be representable and positive"))
    scalar_files===nothing && _model_files!==nothing && (scalar_files=_model_files.scalar_files)
    variables=_sonnet_scalar_variables(p,variables;scalar_files,max_bytes,root=scalar_root,
        outside=scalar_outside,max_files=scalar_max_files,max_bytes_source=scalar_max_bytes,
        max_nodes=scalar_max_nodes,max_line_bytes=scalar_max_line_bytes)
    scalar_files=_sonnet_scalar_files(variables)
    p=_sonnet_scalar_project(p,variables)
    owned_project=p
    _sonnet_component_ideal_preflight(p,variables,freq)
    # The wrapper can retain one normalized override dictionary while this
    # entry owns another; reserve both before geometry or callbacks.
    variable_payload=_checked_payload_sum("native floating owned variables",
        2BigInt(_sonnet_component_variable_payload(variables)))
    _enforce_payload_limit(variable_payload,max_bytes,"native floating owned variables","max_bytes")
    _sonnet_has_floating(p) || throw(ArgumentError("project has no native FLOAT sources"))
    # The staged-snapshot guards mirror the ordinary component path:
    # the staged object must belong to this frequency/configuration and
    # cannot mix with a supplied component_response.
    if _model_files!==nothing
        _model_files.frequency==freq ||
            throw(ArgumentError("staged native component files belong to another frequency"))
        component_response===nothing ||
            throw(ArgumentError("provide staged files or component_response"))
        variables==_model_files.variables && grid==_model_files.grid ||
            throw(ArgumentError("staged native files retain their grid and variable configuration"))
    end
    # Auto-stage file dependencies on the scalar-resolved project before
    # thick geometry, matching the ordinary component path; floating
    # components consume their bindings on the shared local ground.
    if _model_files===nothing && component_response===nothing &&
            any(c->_sonnet_files_kind(p,c).tokens[2] in ("SPARAM","SPROJ"),p.components)
        _model_files=sonnet_component_files(p,freq;grid,variables,max_bytes,
            _preserve_scalar_geometry=true)
    end
    isfinite(bridge_zs) && real(bridge_zs)>=0 || throw(ArgumentError("floating bridge impedance must be finite and passive"))
    stored_bridge=ComplexF64(bridge_zs)
    isfinite(stored_bridge) || throw(ArgumentError("floating bridge impedance must fit finite ComplexF64"))
    p=_sonnet_resolved_geometry(p,freq,variables;max_bytes=max_bytes-variable_payload)
    p=_sonnet_thick_geometry(p,freq,variables;max_bytes=max_bytes-variable_payload)
    physical=_sonnet_stack_geometry(p,freq,grid,variables;expand_thick=false,
        max_bytes=max_bytes-variable_payload)
    cellcount=BigInt(physical.grid.nx)*physical.grid.ny
    sheets=length(unique(poly.level for poly in p.polygons if poly.kind===:sheet))
    vias=count(poly->poly.kind===:via,p.polygons)*BigInt(length(p.layers))
    sourcecount=length(p.ports)+sum(count(r->uppercase(r.tokens[1])=="SMDP",c) for c in p.components;init=0)
    _enforce_payload_limit(_checked_payload_sum("native floating geometry preflight",variable_payload,
        _checked_array_payload_bytes(UInt8,228,cellcount,sheets+vias),
        _checked_array_payload_bytes(ComplexF64,2,cellcount,sheets),
        _checked_array_payload_bytes(Float64,2BigInt(length(p.layers))*sourcecount,sourcecount)),
        max_bytes,"native floating geometry preflight","max_bytes")
    floating_ports=[port for port in p.ports if _sonnet_float_records(port.records)]
    ordinary_ports=[port for port in p.ports if !_sonnet_float_records(port.records)]
    floating_components=[c for c in p.components if _sonnet_component_floating(p,c)]
    ordinary_components=[c for c in p.components if !_sonnet_component_floating(p,c)]
    geometry=SonnetProject(p.source,p.units,p.length_scale,p.frequency_scale,p.box,p.layers,
        p.metals,p.top,p.bottom,p.polygons,ordinary_ports,p.variables,ordinary_components,p.sweeps,p.records)
    if isempty(ordinary_components)
        base=sonnet_planar_problem(geometry;freq,grid,variables,_materials=true,_details=true,
            _allow_portless=true,max_bytes=max_bytes-variable_payload)
        problem=base.problem;C=copy(base.contraction);refs=copy(base.z0);labels=copy(base.labels)
        common=hasproperty(base,:floating_common) ? copy(base.floating_common) : zeros(length(problem.ports),0)
        nodes=length(labels);pairs=[(i,0) for i in 1:nodes]
        # MNA construction occurs after floating sources provide nodes and
        # any exposed ports when the ordinary geometry has no source.
        circuit=nothing;external_pairs=copy(pairs);external_labels=copy(labels);external_z0=copy(refs)
        sheet_zs=[copy(zs) for zs in base.sheet_zs];via_sigma=copy(base.via_sigma);paths=Any[]
    else
        # Staged file dependencies keep their frozen snapshots on this route;
        # the staged object is rescoped to the ordinary-component subproject
        # so its bindings cannot re-enter the floating adapter recursively.
        sub_files=_model_files===nothing ? nothing :
            SonnetComponentFiles(geometry,_model_files.frequency,_model_files.root,
                _model_files.sources,_model_files.networks,_model_files.bindings,
                _model_files.payload,_model_files.linked,_model_files.variables,
                _model_files.grid,
                _sonnet_files_configuration_hash(geometry,_model_files.frequency,
                    _model_files.grid,_model_files.variables;
                    scalar_files=_model_files.scalar_files),
                _model_files.scalar_files,_model_files.circuits)
        base=sonnet_component_model(geometry,freq;grid,variables,component_response,ground_direction,
            max_bytes=max_bytes-variable_payload,scalar_files,scalar_root,scalar_outside,
            scalar_max_files,scalar_max_bytes,scalar_max_nodes,scalar_max_line_bytes,
            _preserve_scalar_geometry=true,_model_files=sub_files)
        problem=base.problem;C=copy(base.contraction);refs=copy(base.z0);labels=copy(base.labels)
        common=hasproperty(base,:floating_common) ? copy(base.floating_common) : zeros(length(problem.ports),0)
        circuit=base.circuit;nodes=circuit.nnodes;pairs=[(i,0) for i in 1:nodes]
        external_pairs=copy(circuit.ports);external_labels=copy(base.external_labels);external_z0=copy(circuit.z0)
        sheet_zs=[copy(zs) for zs in base.sheet_zs];via_sigma=copy(base.via_sigma);paths=copy(base.reference_paths)
    end
    # The caller's staged snapshot carries bindings for floating components
    # too (each model pin attaches as a port on the shared local ground);
    # `base.model_files` is the rescoped object consumed by ordinary ones.
    model_files=_model_files===nothing ?
        (hasproperty(base,:model_files) ? base.model_files : nothing) : _model_files
    file_payload=model_files===nothing ? 0 : model_files.payload
    groups=Any[]
    if !isempty(floating_ports)
        pins=[_sonnet_float_cup_pin(p,port,problem,variables,freq) for port in floating_ports]
        for label in sort(unique(pin.number for pin in pins))
            selected=[pin for pin in pins if pin.number==label]
            length(selected)==2 && sort([pin.signed_number for pin in selected])==[-label,label] ||
                throw(ArgumentError("native floating CUP requires exactly one positive and one negative pad per label"))
            selected[1].group==selected[2].group && selected[1].z0==selected[2].z0 ||
                throw(ArgumentError("paired FLOAT CUPs must share calibration group and reference impedance"))
            push!(groups,(pins=selected,component=nothing,external=true))
        end
    end
    for component in floating_components
        _sonnet_float_validate(p,component)
        pins=Any[];termw=_sonnet_component_termw(p,component)
        for record in component
            uppercase(record.tokens[1])=="SMDP" || continue
            pin=_sonnet_component_pin(p,record,problem,variables,freq;
                termw=get(termw.widths,something(tryparse(Int,get(record.tokens,7,"")),0),
                    termw.default))
            push!(pins,merge(pin,(signed_number=_file_integer(record.tokens[6]),z0=50.)))
        end
        sort!(pins;by=pin->pin.pin)
        [pin.pin for pin in pins]==collect(1:length(pins)) && !isempty(pins) ||
            throw(ArgumentError("native FLOAT component pins must be unique and contiguous"))
        # A grounded pin on a FLOAT component ties to the shared local
        # common, not to box ground — a different adapter than the
        # box-referenced port-zero path, so it stays an explicit rejection.
        all(pin->pin.number!=0,pins) || throw(ArgumentError(
            "grounded terminals on FLOAT components require their floating-common adapter"))
        kind=only(r for r in component if uppercase(first(r.tokens))=="TYPE")
        none=length(kind.tokens)==2 && kind.tokens[2]=="NONE"
        push!(groups,(pins=pins,component=component,external=none))
    end
    bridges=Any[];loads=Any[];pin_refplanes=Dict{Int,NamedTuple}()
    for group in groups
        local_pairs=Tuple{Int,Int}[]
        pairpins=Tuple{Any,Any,Int}[]
        unpaired=Any[]
        terminals=Dict{Int,Int}()
        for label in sort(unique(pin.number for pin in group.pins))
            selected=[pin for pin in group.pins if pin.number==label]
            pos=filter(pin->pin.signed_number>0,selected)
            neg=filter(pin->pin.signed_number<0,selected)
            if length(selected)==2 && length(pos)==1 && length(neg)==1
                push!(pairpins,(only(pos),only(neg),label))
            else
                append!(unpaired,selected)
            end
        end
        modelcomp=group.component!==nothing && !group.external
        kindt=modelcomp ? only(r for r in group.component if uppercase(first(r.tokens))=="TYPE").tokens :
            nothing
        needscommon=modelcomp && !(length(kindt)==2 && kindt[2]=="NONE") &&
            !(length(kindt)==4 && kindt[2]=="IDEAL")
        group_gnode=0
        # Terminals whose labels carry no explicit negative partner share
        # the component's one floating common node; their independent
        # voltages are the star differences against the first positive
        # terminal. Verified for the native two-pin AUTO/FLOAT case,
        # where both positive pins form the single differential port.
        # Model-bearing components with three or more positive pins cannot
        # use pairwise bridges. Each of their pins gets its own return vias
        # to a conductive cover, as in via mode, because a port at an open
        # pad edge without a return path carries no conduction current. Only
        # the common node of the model floats, so its pin currents add up
        # to zero. Native Lite rejects multi-pin ordinary components
        # outright, so this branch is scoped to model-bearing components.
        if needscommon && length(unpaired)>=3
            sort!(unpaired;by=pin->pin.pin)
            all(pin->pin.signed_number>0,unpaired) || throw(ArgumentError(
                "native FLOAT model pins require positive labels"))
            group_gnode=(nodes+=1;nodes)
            for pin in unpaired
                pin.number in labels && throw(ArgumentError(
                    "native FLOAT label collides with an ordinary or previously defined source mode"))
                push!(labels,pin.number);push!(refs,pin.z0)
                nodes+=1;push!(pairs,(nodes,0))
                terminals[pin.pin]=nodes
            end
            endpoints=PlanarPort[_sonnet_float_endpoint(pin) for pin in unpaired]
            nold=length(problem.ports)
            nports=nold+length(problem.stack.layers)*sum(BigInt(length(e.cells)) for e in endpoints)
            payload=_sonnet_component_base_payload((;problem,contraction=C,
                floating_common=common,z0=refs,labels,sheet_zs,via_sigma))
            reserve=_checked_payload_sum("native floating source model",payload,
                variable_payload,file_payload,
                _checked_array_payload_bytes(Float64,nports,length(labels)),
                _checked_array_payload_bytes(Float64,nports,size(common,2)))
            _enforce_payload_limit(reserve,max_bytes,"native floating source model","max_bytes")
            returned=planar_terminal_returns(problem,endpoints;ground_direction,
                max_bytes=max_bytes-reserve)
            old=view(returned.contraction,:,1:nold)
            C=hcat(old*C,view(returned.contraction,:,nold+1:size(returned.contraction,2)))
            common=old*common;problem=returned.problem
            append!(via_sigma,fill(Inf,length(problem.vias)-length(via_sigma)))
            append!(paths,returned.paths)
        elseif length(unpaired)>=2
            sort!(unpaired;by=pin->pin.pin)
            k=findfirst(pin->pin.signed_number>0,unpaired)
            k===nothing && throw(ArgumentError(
                "native FLOAT component has unpaired reference terminals"))
            anchor=unpaired[k]
            for other in unpaired
                other===anchor && continue
                other.signed_number<0 && throw(ArgumentError(
                    "native FLOAT terminal has a negative label without its positive pair"))
                push!(pairpins,(anchor,other,anchor.number))
            end
            length(unpaired)>2 && throw(ArgumentError(
                "native FLOAT component has more than two unpaired positive terminals; multi-pin floating commons need their adapter"))
        elseif !isempty(unpaired)
            throw(ArgumentError(
                "native FLOAT terminal has no paired return in its floating common"))
        end
        # A negative-labeled terminal marks its pin as the reference side
        # of its differential port; a model terminal landing on it ties
        # to the component's one floating common node (native-verified:
        # such a load sees no conductive return). `gnode` owns that node,
        # created only when a model-bearing component actually references
        # it so the circuit never carries a dangling isolated node.
        for (positive,negative,label) in pairpins
            label in labels && throw(ArgumentError("native FLOAT label collides with an ordinary or previously defined source mode"))
            payload=_sonnet_component_base_payload((;problem,contraction=C,
                floating_common=common,z0=refs,labels,sheet_zs,via_sigma))
            reserve=_checked_payload_sum("native floating source model",payload,variable_payload,file_payload,
                _checked_array_payload_bytes(Float64,length(problem.ports)+1,length(labels)+1),
                _checked_array_payload_bytes(Float64,length(problem.ports)+1,size(common,2)),
                _checked_array_payload_bytes(ComplexF64,length(problem.sheets),problem.grid.nx,problem.grid.ny))
            _enforce_payload_limit(reserve,max_bytes,"native floating source model","max_bytes")
            built=planar_floating_bridge(problem,_sonnet_float_endpoint(positive),_sonnet_float_endpoint(negative);
                z0=positive.z0,max_bytes=max_bytes-reserve)
            all(!iszero,built.old_port_map) || throw(ArgumentError("native floating endpoint overlaps an existing mathematical source"))
            next=zeros(Float64,length(built.problem.ports),length(labels)+1)
            next[built.old_port_map,1:length(labels)].=C;next[built.port_index,end]=1
            nextcommon=zeros(Float64,length(built.problem.ports),size(common,2))
            nextcommon[built.old_port_map,:].=common
            C=next;common=nextcommon;problem=built.problem
            for (i,j) in built.bridge.cells;sheet_zs[built.bridge.sheet][i,j]=stored_bridge;end
            nodes+=2;pair=(nodes-1,nodes);push!(pairs,pair);push!(local_pairs,pair)
            if modelcomp
                terminals[positive.pin]=pair[1]
                # A signed label on a file-model pin names the return pad
                # of its own file port: that port lands between the pin's
                # bridge node and the common. Ordinary and callback-supplied
                # loads keep the verified common-return convention instead.
                filecomp=model_files!==nothing && kindt[2] in ("SPARAM","SPROJ")
                terminals[negative.pin]=negative.signed_number<0 ?
                    (filecomp ? pair[2] : -1) : pair[2]
            end
            push!(labels,label);push!(refs,positive.z0)
            push!(bridges,merge(built.bridge,(;port=length(labels),label=label,kind=:floating_bridge)))
            pspec=get(positive,:refplane,nothing);nspec=get(negative,:refplane,nothing)
            if pspec!==nothing || nspec!==nothing
                # A reference plane on either rail of the pair shifts that
                # rail's pad edge; both rails declaring must agree so the
                # single per-label chain is unambiguous.
                (pspec===nothing || nspec===nothing ||
                    (pspec.mode==nspec.mode && pspec.length==nspec.length)) ||
                    throw(ArgumentError("native FLOAT paired reference planes must carry matching plane specs"))
                spec=pspec===nothing ? nspec : pspec
                pin_refplanes[label]=(mode=spec.mode,length=spec.length,
                    terminal=(pspec===nothing ? negative : positive).terminal,
                    z0=(pspec===nothing ? negative : positive).z0,
                    record=spec.record)
            end
            if group.external
                push!(external_pairs,pair);push!(external_labels,label);push!(external_z0,positive.z0)
            end
        end
        if modelcomp
            gnode=group_gnode>0 ? group_gnode :
                (any(==(-1),values(terminals)) || needscommon) ? (nodes+=1;nodes) : 0
            for (pin,node) in terminals
                node==-1 && (terminals[pin]=gnode)
            end
            push!(loads,(component=group.component,terminals=terminals,common=gnode,
                pinlabels=[pin.signed_number for pin in group.pins],
                ports=Tuple{Int,Int}[(terminals[pin.pin],gnode)
                    for pin in group.pins
                    if pin.signed_number>0 ||
                        (model_files!==nothing && kindt[2] in ("SPARAM","SPROJ"))]))
        else
            group.component===nothing ||
                push!(loads,(component=group.component,terminals=terminals,
                    common=0,pinlabels=[pin.number for pin in group.pins],
                    ports=Tuple{Int,Int}[]))
        end
    end
    !isempty(external_labels) || throw(ArgumentError("native floating project has no exposed ports; use NONE or explicit CUP source labels"))
    order=sortperm(external_labels)
    if circuit===nothing
        circuit=PlanarCircuit(nodes,external_pairs[order];z0=external_z0[order])
    else
        circuit.nnodes=nodes;circuit.ports=external_pairs[order];circuit.z0=external_z0[order]
    end
    for load in loads
        component=load.component;record=only(r for r in component if uppercase(first(r.tokens))=="TYPE");t=record.tokens
        length(t)==2 && t[2]=="NONE" && continue
        if length(t)==4 && t[2]=="IDEAL"
            length(load.terminals)==2 || throw(ArgumentError("ideal FLOAT R/L/C requires two component terminals"))
            a,b=load.terminals[1],load.terminals[2]
            value=_sonnet_component_scalar(p,t[4],_sonnet_component_scale(p,t[3]),variables,freq)
            t[3]=="RES" ? circuit_add_rlc!(circuit,a,b;r=value) :
                t[3]=="CAP" ? circuit_add_rlc!(circuit,a,b;c=value) :
                t[3]=="IND" ? circuit_add_rlc!(circuit,a,b;l=value) :
                _sonnet_error(p.source,record.line,"unsupported FLOAT ideal component")
        elseif t[2] in ("SPARAM","SPROJ") && model_files!==nothing
            # A staged file model on a floating component attaches each
            # declared model pin as an independent port on the shared local
            # ground — the same per-pin port structure verified for
            # IDEAL/NONE floats. Signed labels attach to the pin's own
            # bridge node: each file port still references the common.
            load.common>0 || throw(ArgumentError("native FLOAT model needs a floating common reference"))
            id=_sonnet_files_id(p,component)
            matches=filter(b->b.id==id,model_files.bindings)
            length(matches)==1 || _sonnet_error(p.source,record.line,"missing unique staged component binding")
            binding=only(matches)
            binding.geometry_labels==load.pinlabels ||
                _sonnet_error(p.source,record.line,"staged model-pin order disagrees with physical geometry labels")
            size(binding.response,1)==length(load.ports) ||
                _sonnet_error(p.source,record.line,
                    "staged model port count disagrees with the component's floating terminals")
            circuit_add_network!(circuit,load.ports,binding.response;format=:s,z0=binding.z0)
        else
            component_response===nothing && throw(ArgumentError("native FLOAT vendor/subcircuit needs component_response"))
            load.common>0 || throw(ArgumentError("native FLOAT model needs a floating common reference"))
            supplied=component_response(p,component,freq)
            supplied isa NamedTuple && all(k->haskey(supplied,k),(:response,:format,:z0)) ||
                throw(ArgumentError("component_response must return response,format,z0"))
            circuit_add_network!(circuit,load.ports,supplied.response;
                format=supplied.format,z0=supplied.z0)
        end
    end
    D=planar_port_incidence(nodes,pairs;max_bytes)
    scalar_files===nothing || _sonnet_check_scalar_files(scalar_files)
    model=(;project=owned_project,problem,contraction=C,floating_common=common,z0=refs,labels,circuit,sheet_zs,via_sigma,
        source_incidence=D,source_terminals=pairs,bridges,reference_paths=paths,external_labels=external_labels[order],
        pin_refplanes,scalar_files,model_files,variables=variables isa SonnetScalarVariables ? variables.overrides : variables)
    payload=_sonnet_floating_retained_payload(model)
    _enforce_payload_limit(payload,max_bytes,"native floating retained model","max_bytes")
    return merge(model,(;payload))
end

"""Contiguous metal extent on a terminal port's edge column containing its
excited span — the cross-section a pin reference plane slides through."""
function _sonnet_pin_edge_extent(problem,port)
    mask=problem.sheets[port.level].mask
    xaxis=_is_planar_x_terminal(port.wall)
    rng=xaxis ? (@view mask[port.edge,:]) : (@view mask[:,port.edge])
    lo,hi=first(port.cells),last(port.cells)
    while lo>1 && rng[lo-1];lo-=1;end
    while hi<length(rng) && rng[hi+1];hi+=1;end
    return lo:hi
end

"""Per-external-label ABCD chains for FLOAT pin reference planes. A `FIX`
plane unrolls the pad-edge strip of the declared length — the launch
junction itself remains the joint co-calibration's (pin_calibration) job.
`NONE` planes and unlabeled columns are identity."""
function _sonnet_float_pin_chains(model,freq;solve_kw...)
    n=length(model.external_labels)
    chains=[Matrix{ComplexF64}(I,2,2) for _ in 1:n]
    cache=Dict{Any,PlanarDoubleDelayCalibration}()
    for (label,spec) in model.pin_refplanes
        k=findfirst(==(label),model.external_labels)
        k===nothing && throw(ArgumentError(
            "native FLOAT model-pin reference plane requires its model-level adapter"))
        spec.mode===:none && continue
        spec.mode===:fix && spec.length>0 || throw(ArgumentError(
            "unrecognized native FLOAT pin reference plane $(spec.mode)"))
        port=spec.terminal
        padedge=_sonnet_pin_edge_extent(model.problem,port)
        feed=PlanarPort(port.level,_is_planar_x_terminal(port.wall) ? :west : :south,
            padedge,spec.z0)
        key=(port.level,_is_planar_x_terminal(port.wall) ? :x : :y,
            first(padedge),last(padedge),spec.z0,port.edge)
        cal=get!(()->_sonnet_feed_params(model.problem,feed,freq;
                sheet_zs=get(model,:sheet_zs,nothing),profile_edge=port.edge,
                solve_kw...),cache,key)
        chains[k]=_sonnet_feed_line(model.problem,cal,spec.length,freq)
    end
    return chains
end

function _solve_sonnet_floating(p::SonnetProject,freq::Real;grid=nothing,
        variables=Dict{String,Float64}(),calibration=nothing,component_response=nothing,
        ground_direction::Symbol=:auto,bridge_zs::Number=0.,pin_calibration=nothing,
        max_bytes::Integer=_default_max_dense_payload_bytes(),scalar_files=nothing,
        scalar_root=dirname(p.source),scalar_outside::Symbol=:reject,
        scalar_max_files::Integer=64,scalar_max_bytes::Integer=8*1024^2,
        scalar_max_nodes::Integer=100000,scalar_max_line_bytes::Integer=16384,
        _model_files::Union{Nothing,SonnetComponentFiles}=nothing,kw...)
    model=sonnet_floating_model(p,freq;grid,variables,component_response,ground_direction,bridge_zs,max_bytes,
        scalar_files,scalar_root,scalar_outside,scalar_max_files,scalar_max_bytes,scalar_max_nodes,scalar_max_line_bytes,_model_files)
    :surface_zs in keys(kw) && throw(ArgumentError("native FLOAT retains project material losses"))
    :via_sigma in keys(kw) && throw(ArgumentError("native FLOAT retains axial resistance"))
    payload=model.payload
    n=length(model.labels);nc=size(model.floating_common,2)
    workspace=_checked_payload_sum("native floating solve workspace",
        _checked_array_payload_bytes(ComplexF64,36,n+nc+model.circuit.nnodes,n+nc+model.circuit.nnodes),
        _checked_array_payload_bytes(ComplexF64,planar_basis_count(model.problem.basis),n),
        _checked_array_payload_bytes(Float64,length(model.problem.ports),n+nc))
    _enforce_payload_limit(payload+workspace,max_bytes,"native floating solve","max_bytes")
    modes=nc==0 ? model.contraction : hcat(model.contraction,model.floating_common)
    augmented=solve_planar_contracted(model.problem,freq,modes;z0=vcat(model.z0,fill(50.,nc)),
        surface_zs=model.sheet_zs,via_sigma=model.via_sigma,max_bytes=max_bytes-payload-workspace,kw...)
    em=if nc==0
        augmented
    else
        d=Matrix{Float64}(I,n+nc,n+nc)[:,1:n]
        f=Matrix{Float64}(I,n+nc,n+nc)[:,n+1:end]
        balanced=_sonnet_balanced_y(augmented.y,d,f)
        _SonnetBalancedSourceResult(augmented,model.problem,ComplexF64(freq),augmented.omega,model.z0,
            augmented.currents*balanced.voltage_transfer,balanced.y,planar_y_to_s(balanced.y,model.z0),balanced.voltage_transfer)
    end
    if pin_calibration!==nothing
        supplied=pin_calibration isa AbstractMatrix ? pin_calibration : pin_calibration(freq)
        group=[bridge.port for bridge in model.bridges]
        em=planar_cocalibrate(em,[group],[supplied];max_bytes=workspace)
    end
    circuit_add_em!(model.circuit,model.source_terminals,em)
    circuit=solve_planar_circuit(model.circuit,freq;floating_gauge=:auto,
        max_bytes=max_bytes-payload-workspace-_subdivision_retained_payload(em))
    # Pin reference planes sit board-side of the port plane; an external
    # calibration sits instrument-side — the removed cascade is cal then
    # pin, so the per-port chain product is cal*pin (Möbius composition).
    y=circuit.y;s=circuit.s
    transfer=Matrix{ComplexF64}(I,size(s,1),size(s,1))
    combined=isempty(model.pin_refplanes) ? nothing :
        _sonnet_float_pin_chains(model,freq;
            max_bytes=_sonnet_child_solve_budget((em,circuit),payload+workspace,max_bytes),kw...)
    if calibration!==nothing
        length(calibration)==length(model.external_labels) ||
            throw(DimensionMismatch("native external calibration needs one chain per external label"))
        combined=combined===nothing ? Matrix{ComplexF64}.(calibration) :
            [Matrix{ComplexF64}(c)*p for (p,c) in zip(combined,calibration)]
    end
    if combined!==nothing && any(c->!isone(c),combined)
        circuit.y===nothing && throw(ArgumentError("native de-embedding requires finite admittance"))
        y=deembed_ports(circuit.y,combined)
        s=planar_y_to_s(y,circuit.z0)
        A,B,C,D=_calibration_chain_blocks(combined,size(s,1))
        transfer=_planar_calibration_incident_transfer(A,B,C,D,y,s,circuit.z0)
    end
    return SonnetFloatingResult(model.project,em,circuit,model.external_labels,circuit.z0,y,s,
        model.source_incidence,model.bridges,transfer,model.scalar_files,model.variables,model.model_files)
end

"""Reconstruct the actual physical floating/native loaded current maps
for external incident power waves, including coupled calibration transfer
and explicit signal/reference circuit voltages."""
function planar_current_maps(result::SonnetFloatingResult;port::Integer=1,incident_waves=nothing,
        max_bytes::Integer=_default_max_dense_payload_bytes(),kw...)
    n=length(result.z0)
    reserve=_checked_array_payload_bytes(ComplexF64,n+size(result.source_incidence,1)+size(result.source_incidence,2))
    _enforce_payload_limit(reserve,max_bytes,"native floating current excitation","max_bytes")
    a=if incident_waves===nothing
        1<=port<=n || throw(ArgumentError("native floating external port is invalid"))
        vector=zeros(ComplexF64,n);vector[port]=1;vector
    else
        incident_waves isa AbstractVector && length(incident_waves)==n && all(isfinite,incident_waves) ||
            throw(ArgumentError("native floating incident waves must be finite and match ports"))
        _planar_stored_phasor.(incident_waves)
    end
    v=transpose(result.source_incidence)*(result.circuit.voltages*(result.incident_transfer*a))
    return planar_current_maps(result.em;voltages=v,max_bytes=max_bytes-reserve,kw...)
end
sonnet_component_current_maps(result::SonnetFloatingResult;kw...)=planar_current_maps(result;kw...)
