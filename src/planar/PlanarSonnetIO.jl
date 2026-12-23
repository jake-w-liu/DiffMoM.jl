# Native Sonnet geometry-project import. Parsing preserves all records;
# lowering rejects physics/workflow features the current backend cannot express.

export SonnetRecord, SonnetPolygon, SonnetPortSpec, SonnetProject, SonnetNetlistProject
export read_sonnet_project, sonnet_planar_problem, sonnet_variable_value, sonnet_planar_circuit
export SonnetPlanarResult, solve_sonnet_project, sonnet_metal_zs, sonnet_calibration_groups

function _sonnet_port_reference(p,ps,freq::Real,variables=Dict{String,Float64}())
    length(ps.values)>=5 || throw(ArgumentError("incomplete native port R/X/L/C reference"))
    r,x,l,c=[sonnet_variable_value(p,token;variables,freq) for token in ps.values[2:5]]
    # Native port_equiv.png specifies the capacitor in parallel with the
    # series R+jX+jωL branch. Its zero value omits that shunt capacitor.
    # Port fields have fixed units Ω, Ω, nH, pF, independently of DIM.
    # Installed PortNormalizingImpedances.html states this contract; actual
    # DIM RES OH/KOH/MOH controls retain identical 50Ω/RPV5Ω responses.
    inductance=l*1e-9;capacitor=c*1e-12
    (iszero(l) || !iszero(inductance)) && (iszero(c) || !iszero(capacitor)) ||
        throw(ArgumentError("native port L/C must preserve nonzero values after SI conversion"))
    return PlanarPortImpedance(r=r,x=x,l=inductance,c=capacitor,topology=:parallel)(freq)
end

"""One native record with its source line and quoted tokens decoded."""
struct SonnetRecord
    line::Int
    tokens::Vector{String}
end

"""A native polygon. Levels/material indices remain zero-based as in Sonnet.
Coordinates are SI; closed endpoint and vertex order are preserved for ports.
`kind` is :sheet, :via, or :brick. Via target is GND, TOP, or a level number.
`technology` retains a TLAYNAM technology-layer reference and
`technology_mode` its native inheritance mode (INH or NOH)."""
struct SonnetPolygon
    kind::Symbol
    level::Int
    material::Int
    id::Int
    vertices::Matrix{Float64}
    target::String
    technology::String
    technology_mode::String
    flags::Vector{String}
end

# Polygons without a TLAYNAM reference predate the recorded inheritance
# mode; the eight-argument form maps them to an empty (ordinary) mode.
SonnetPolygon(kind,level,material,id,vertices,target,technology,flags)=
    SonnetPolygon(kind,level,material,id,vertices,target,technology,"",flags)

"""Native gap/box/co-calibrated/via port including its complete metadata.
`edge` is a zero-based native polygon-edge index; `values` retain R/X/L/C,
position, and optional reference-plane settings without losing expressions.
Port R/X/L/C fields use fixed Ω/Ω/nH/pF units, independently of DIM. The
reference capacitor is parallel to the series R+jX+jωL branch."""
struct SonnetPortSpec
    kind::Symbol
    polygon::Int
    edge::Int
    number::Int
    values::Vector{String}
    records::Vector{SonnetRecord}
end

"""Parsed native geometry project. Every input record is retained. Materials,
variables, sweeps, components, and technology declarations remain accessible
even where backend lowering rejects their unsupported semantics."""
struct SonnetProject
    source::String
    units::Dict{String,String}
    length_scale::Float64
    frequency_scale::Float64
    box::Vector{String}
    layers::Vector{Vector{String}}
    metals::Vector{Vector{String}}
    top::Vector{String}
    bottom::Vector{String}
    polygons::Vector{SonnetPolygon}
    ports::Vector{SonnetPortSpec}
    variables::Dict{String,String}
    components::Vector{Vector{SonnetRecord}}
    sweeps::Vector{SonnetRecord}
    records::Vector{SonnetRecord}
end

"""Native circuit project with complete CKT statements and unit declarations.
Subnetwork definitions remain ordered as in the native file."""
struct SonnetNetlistProject
    source::String
    units::Dict{String,String}
    frequency_scale::Float64
    circuit::Vector{SonnetRecord}
    records::Vector{SonnetRecord}
end

# Editors write rounded coordinates: edges drawn on the grid are off it by up
# to 1e-4 cell in the installed native examples.
const _SONNET_EDGE_TOLERANCE=1e-3

# Native port-edge checks allow half an actual cell plus 0.0001 cell at a
# wall. Compare in cell coordinates: SI subtraction can flip boundary ties.
function _sonnet_polygon_edge_count(vertices)
    n=size(vertices,2)
    return n>1 && vertices[1,1]==vertices[1,n] && vertices[2,1]==vertices[2,n] ? n-1 : n
end

function _sonnet_port_edge_indices(vertices,edge)
    n=_sonnet_polygon_edge_count(vertices)
    0<=edge<n || throw(ArgumentError("native port edge is invalid"))
    return edge+1,mod1(edge+2,n)
end

# Edges within `tol` of each other coincide.
function _sonnet_shared_port_segment(p,poly,first,second,tol=0.)
    v=poly.vertices;a=(v[1,first],v[2,first]);b=(v[1,second],v[2,second])
    a!=b || throw(ArgumentError("native port has a degenerate edge"))
    axis=abs(b[1]-a[1])>=abs(b[2]-a[2]) ? 1 : 2
    lower,upper=minmax(a[axis],b[axis]);shared=nothing
    for other in p.polygons
        other.kind===:sheet && other.level==poly.level && other.id!=poly.id || continue
        w=other.vertices;n=_sonnet_polygon_edge_count(w)
        for i in 1:n
            j=mod1(i+1,n);c=(w[1,i],w[2,i]);d=(w[1,j],w[2,j])
            lo=max(lower,min(c[axis],d[axis]));hi=min(upper,max(c[axis],d[axis]))
            hi-lo>tol || continue
            collinear=if abs(a[1]-b[1])<=tol
                max(abs(c[1]-a[1]),abs(d[1]-a[1]))<=tol
            elseif abs(a[2]-b[2])<=tol
                max(abs(c[2]-a[2]),abs(d[2]-a[2]))<=tol
            else
                iszero(_planar_orient2d(a...,b...,c...)) && iszero(_planar_orient2d(a...,b...,d...))
            end
            collinear || continue
            shared===nothing || throw(ArgumentError("more than two polygon edges coincide with native port edge"))
            low=a[axis]==lo ? a : b[axis]==lo ? b : c[axis]==lo ? c : d
            high=a[axis]==hi ? a : b[axis]==hi ? b : c[axis]==hi ? c : d
            shared=a[axis]<b[axis] ? (low,high) : (high,low)
        end
    end
    shared===nothing && throw(ArgumentError("native internal port has no adjacent return polygon edge"))
    return shared
end

function _sonnet_box_port_edge_inside(vertices,edge,a,b,nx,ny)
    first,second=_sonnet_port_edge_indices(vertices,edge)
    return -.5001<(vertices[1,first]/a)*nx<nx+.5001 &&
        -.5001<(vertices[1,second]/a)*nx<nx+.5001 &&
        -.5001<(vertices[2,first]/b)*ny<ny+.5001 &&
        -.5001<(vertices[2,second]/b)*ny<ny+.5001
end

# Native wall ownership uses the source BOX grid, even with a caller grid.
# The conformal importer shares this boundary normalization.
# Copy only sheets containing vertices that actually need wall projection.
function _sonnet_raster_wall_project(p,a,b,nx,ny)
    polygons=p.polygons
    for (index,poly) in enumerate(p.polygons)
        poly.kind===:sheet || continue
        vertices=poly.vertices
        for j in axes(vertices,2),axis in 1:2
            extent=axis==1 ? a : b;count=axis==1 ? nx : ny
            value=poly.vertices[axis,j];cell=(value/extent)*count
            projected=-.5001<cell<.5001 ? 0. : count-.5001<cell<count+.5001 ? extent : value
            projected==value && continue
            vertices===poly.vertices && (vertices=copy(vertices))
            vertices[axis,j]=projected
        end
        vertices===poly.vertices && continue
        polygons===p.polygons && (polygons=copy(polygons))
        polygons[index]=SonnetPolygon(poly.kind,poly.level,poly.material,poly.id,
            vertices,poly.target,poly.technology,poly.technology_mode,poly.flags)
    end
    polygons===p.polygons && return p
    return SonnetProject(p.source,p.units,p.length_scale,p.frequency_scale,p.box,p.layers,p.metals,
        p.top,p.bottom,polygons,p.ports,p.variables,p.components,p.sweeps,p.records)
end

function _sonnet_tokens(line::AbstractString)
    out=String[]; buf=IOBuffer(); quoted=false; active=false
    chars=collect(line);i=1
    while i<=length(chars)
        c=chars[i]
        if quoted && c=='\\' && i<length(chars) && chars[i+1]=='"'
            print(buf,'"');active=true;i+=2;continue
        end
        if c=='"'
            quoted=!quoted; active=true
        elseif c=='!' && !quoted
            break
        elseif isspace(c) && !quoted
            if active
                push!(out,String(take!(buf))); active=false
            end
        else
            print(buf,c); active=true
        end
        i+=1
    end
    quoted && throw(ArgumentError("unterminated quoted Sonnet field"))
    active && push!(out,String(take!(buf)))
    return out
end

_sonnet_error(source,line,message)=throw(ArgumentError("$source:$line: $message"))
function _sonnet_section(records,name,source)
    # Section markers are case-insensitive like every other record keyword.
    first=findfirst(r->length(r.tokens)==1 && _sonnet_ieq(r.tokens[1],name),records)
    first===nothing && _sonnet_error(source,0,"missing $name section")
    last=findnext(r->length(r.tokens)==2 && _sonnet_ieq(r.tokens[1],"END") &&
        _sonnet_ieq(r.tokens[2],name),records,first+1)
    last===nothing && _sonnet_error(source,records[first].line,"unterminated $name section")
    return records[first+1:last-1]
end

"""Read Sonnet v18 geometry/circuit records and validate polygon/port references.
An external STF stack is rejected explicitly. Expressions
are retained and evaluated by a restricted arithmetic interpreter at lowering.
Parsing a project does not certify that every feature can be simulated."""
function read_sonnet_project(path::AbstractString)
    # Dependency snapshots use resolved paths as keys, including aliases of
    # macOS temporary directories and Windows short filenames.
    source=realpath(path)
    records=SonnetRecord[]
    open(source,"r") do io
        for (line,text) in enumerate(eachline(io))
            tokens=_sonnet_tokens(_file_text(text))
            isempty(tokens) || push!(records,SonnetRecord(line,tokens))
        end
    end
    return _sonnet_read_records(source,records)
end

# Shared by the bounded STF adapter after explicit static materialization.
# No filesystem rewrite or unsupported-feature bypass is exposed publicly.
function _sonnet_read_records(source::String,records::Vector{SonnetRecord})
    isempty(records) && _sonnet_error(source,0,"empty project")
    length(records[1].tokens)>=2 && uppercase(records[1].tokens[1])=="FTYP" &&
        records[1].tokens[2] in ("SONPROJ","SONNETPRJ") ||
        _sonnet_error(source,records[1].line,"unsupported native project type")
    dims=_sonnet_section(records,"DIM",source)
    units=Dict{String,String}()
    for r in dims
        length(r.tokens)==2 || _sonnet_error(source,r.line,"invalid DIM record")
        units[uppercase(r.tokens[1])]=uppercase(r.tokens[2])
    end
    ls=get(Dict("M"=>1.,"CM"=>1e-2,"MM"=>1e-3,"UM"=>1e-6,
        "NM"=>1e-9,"MIL"=>25.4e-6,"MILS"=>25.4e-6,"IN"=>.0254),get(units,"LNG",""),NaN)
    fs=get(Dict("HZ"=>1.,"KHZ"=>1e3,"MHZ"=>1e6,"GHZ"=>1e9,
        "THZ"=>1e12),get(units,"FREQ",""),NaN)
    isfinite(ls) && isfinite(fs) || _sonnet_error(source,0,"unsupported length/frequency units")
    # Lite routes by content, not the FTYP token: SONNETPRJ on a GEO file
    # runs the EM solve and SONPROJ on a CKT file runs the netlist solve
    # (verified 18.53 — both type tokens accept both project kinds).
    if !any(r->length(r.tokens)==1 && uppercase(r.tokens[1])=="GEO",records)
        any(r->length(r.tokens)==1 && uppercase(r.tokens[1])=="CKT",records) ||
            _sonnet_error(source,0,"missing GEO or CKT section")
        circuit=_sonnet_section(records,"CKT",source)
        definitions=filter(r->occursin(r"^DEF\d+P$",r.tokens[1]),circuit)
        isempty(definitions) && _sonnet_error(source,0,"netlist requires a DEF<n>P definition")
        for r in definitions
            np=_file_integer(match(r"^DEF(\d+)P$",r.tokens[1])[1])
            length(r.tokens)==np+4 && r.tokens[np+3]=="R" ||
                _sonnet_error(source,r.line,"invalid network definition")
            _file_integer.(r.tokens[2:np+1])
            parse(Float64,r.tokens[end])>0 || _sonnet_error(source,r.line,"invalid network reference impedance")
        end
        return SonnetNetlistProject(source,units,fs,circuit,records)
    end
    geo=_sonnet_section(records,"GEO",source)
    any(r->uppercase(r.tokens[1])=="STF",geo) && _sonnet_error(source,0,
        "external STF stack requires its technology-file importer")
    bi=findfirst(r->uppercase(r.tokens[1])=="BOX",geo)
    bi===nothing && _sonnet_error(source,0,"missing BOX")
    box=geo[bi].tokens[2:end]
    length(box)>=5 || _sonnet_error(source,geo[bi].line,"invalid BOX")
    nl=_file_integer(box[1])+1
    nl>0 && bi+nl<=length(geo) || _sonnet_error(source,geo[bi].line,"invalid layer count")
    layers=[copy(geo[bi+i].tokens) for i in 1:nl]
    # Six tokens also close the record natively: either six numeric fields
    # (no name) or five numerics plus the layer name.
    all(x->length(x)>=6,layers) || _sonnet_error(source,geo[bi].line,"incomplete dielectric layer record")
    top_records=filter(r->uppercase(r.tokens[1])=="TMET",geo)
    bot_records=filter(r->uppercase(r.tokens[1])=="BMET",geo)
    length(top_records)==length(bot_records)==1 || _sonnet_error(source,0,"TMET/BMET must occur once")
    top=top_records[1].tokens[2:end]; bottom=bot_records[1].tokens[2:end]
    metals=[r.tokens[2:end] for r in geo if uppercase(r.tokens[1])=="MET"]
    vars=Dict{String,String}()
    for r in geo
        uppercase(r.tokens[1])=="VALVAR" || continue
        length(r.tokens)>=4 || _sonnet_error(source,r.line,"invalid VALVAR")
        haskey(vars,r.tokens[2]) && _sonnet_error(source,r.line,"duplicate VALVAR")
        vars[r.tokens[2]]=r.tokens[4]
    end
    ni=findfirst(r->uppercase(r.tokens[1])=="NUM",geo)
    ni===nothing && _sonnet_error(source,0,"missing polygon NUM")
    np=_file_integer(geo[ni].tokens[2]); np>=0 || _sonnet_error(source,geo[ni].line,"negative NUM")
    polygons=SonnetPolygon[]; i=ni+1
    for _ in 1:np
        i<=length(geo) || _sonnet_error(source,0,"NUM exceeds polygon records")
        kind=:sheet
        if length(geo[i].tokens)==2 && uppercase(geo[i].tokens[1])=="VIA" &&
                uppercase(geo[i].tokens[2])=="POLYGON"
            kind=:via; i+=1
        elseif length(geo[i].tokens)==2 && uppercase(geo[i].tokens[1])=="BRI" &&
                uppercase(geo[i].tokens[2])=="POLY"
            kind=:brick; i+=1
        end
        i<=length(geo) || _sonnet_error(source,0,"polygon marker lacks its header")
        header=geo[i]; t=header.tokens; i+=1
        length(t)>=5 || _sonnet_error(source,header.line,"incomplete polygon header")
        level,nv,mat=_file_integer.(t[1:3]); id=_file_integer(t[5])
        nv>=3 || _sonnet_error(source,header.line,"polygon requires >=3 vertices")
        endpoint=findnext(r->length(r.tokens)==1 && uppercase(r.tokens[1])=="END",geo,i)
        endpoint!==nothing || _sonnet_error(source,header.line,"unterminated polygon")
        # A serialized count must agree with the captured coordinate records
        # before it controls storage. A tiny malformed source can otherwise
        # allocate gigabytes solely from its untrusted nv header.
        coordinates=count(i:endpoint-1) do index
            q=geo[index].tokens
            length(q)==2 && !(uppercase(q[1]) in ("TOLEVEL","TLAYNAM"))
        end
        coordinates==nv || _sonnet_error(source,header.line,
            "vertex count $coordinates differs from declared $nv")
        vertices=Matrix{Float64}(undef,2,nv); k=0; target=""; technology=""; technology_mode=""
        flags=copy(t[4:end])
        while i<endpoint
            row=geo[i]; q=row.tokens
            if uppercase(q[1])=="TOLEVEL"
                target=q[2]
                append!(flags,q[3:end])
            elseif uppercase(q[1])=="TLAYNAM"
                length(q)==3 || _sonnet_error(source,row.line,"TLAYNAM requires a layer name and inheritance mode")
                q[3] in ("INH","NOH") || _sonnet_error(source,row.line,"unsupported TLAYNAM inheritance mode $(q[3])")
                technology=q[2]; technology_mode=q[3]
            elseif length(q)==2 && all(v->tryparse(Float64,v)!==nothing,q)
                k+=1; k<=nv || _sonnet_error(source,row.line,"too many polygon vertices")
                vertices[1,k]=parse(Float64,q[1])*ls
                vertices[2,k]=parse(Float64,q[2])*ls
            else
                _sonnet_error(source,row.line,"unsupported polygon record $(q[1])")
            end
            i+=1
        end
        k==nv || _sonnet_error(source,header.line,"vertex count $k differs from declared $nv")
        all(isfinite,vertices) || _sonnet_error(source,header.line,"non-finite polygon vertex")
        kind==:via && isempty(target) && _sonnet_error(source,header.line,"via lacks TOLEVEL")
        push!(polygons,SonnetPolygon(kind,level,mat,id,vertices,target,technology,technology_mode,flags))
        i+=1
    end
    i>length(geo) || _sonnet_error(source,geo[i].line,"unparsed geometry after NUM polygons")
    length(unique(p.id for p in polygons))==length(polygons) || _sonnet_error(source,0,"duplicate polygon IDs")
    ids=Dict(p.id=>p for p in polygons)
    # DRP1 reference-plane records are validated at intake (Lite rejects
    # malformed records before solving); their POLY vertex continuations are
    # consumed so a port-block scan can never capture them.
    _sonnet_refplanes(geo,ni,source)
    ports=SonnetPortSpec[]; components=Vector{SonnetRecord}[]
    i=1
    while i<ni
        r=geo[i]
        if uppercase(r.tokens[1])=="POR1"
            j=i+1
            while j<ni && !(uppercase(geo[j].tokens[1]) in ("POR1","CUPGRP","SMD","GEOVAR") ||
                    uppercase(geo[j].tokens[1]) in _SONNET_DRP_KEYS)
                j+=1
            end
            if j<ni && uppercase(geo[j].tokens[1])=="CUPGRP"
                k=j+1
                while k<ni && !(length(geo[k].tokens)==1 && uppercase(geo[k].tokens[1])=="END") &&
                        !(uppercase(geo[k].tokens[1]) in ("POR1","CUPGRP","SMD","NUM") ||
                        uppercase(geo[k].tokens[1]) in _SONNET_DRP_KEYS);k+=1;end
                k<ni && length(geo[k].tokens)==1 && uppercase(geo[k].tokens[1])=="END" ||
                    _sonnet_error(source,geo[j].line,
                    "unterminated CUP calibration group")
                j=k+1
            end
            pr=geo[i:j-1]
            pi=findfirst(x->uppercase(x.tokens[1])=="POLY",pr)
            pi===nothing && _sonnet_error(source,r.line,"port lacks POLY")
            pi+2<=length(pr) || _sonnet_error(source,r.line,"port lacks edge/electrical data")
            polygon=_file_integer(pr[pi].tokens[2]); edge=_file_integer(pr[pi+1].tokens[1])
            values=pr[pi+2].tokens
            length(values)>=7 || _sonnet_error(source,r.line,"incomplete port values")
            number=_file_integer(values[1])
            haskey(ids,polygon) || _sonnet_error(source,r.line,"unknown port polygon $polygon")
            0<=edge<_sonnet_polygon_edge_count(ids[polygon].vertices) || _sonnet_error(source,r.line,"invalid port edge")
            length(r.tokens)>=2 || _sonnet_error(source,r.line,"POR1 requires a port type token")
            kind=Symbol(lowercase(r.tokens[2]))
            _sonnet_cup_group_check(source,r,pr,kind)
            push!(ports,SonnetPortSpec(kind,polygon,edge,number,copy(values),pr))
            i=j
        elseif uppercase(r.tokens[1]) in ("PS1","PS2")
            # The point sets of a dimension name polygons and components, too.
            i+=1
            while i<ni && uppercase(geo[i].tokens[1])!="END";i+=1;end
        elseif uppercase(r.tokens[1])=="CUPGRP"
            _sonnet_error(source,r.line,"CUPGRP calibration group requires its co-calibrated port adapter")
        elseif uppercase(r.tokens[1])=="SMD"
            j=i+1
            while j<ni && !(length(geo[j].tokens)==1 && uppercase(geo[j].tokens[1])=="END")
                j+=1
            end
            j<ni || _sonnet_error(source,r.line,"unterminated SMD component")
            cr=geo[i:j]
            for tag in ("ID","TYPE")
                count(x->uppercase(x.tokens[1])==tag,cr)==1 ||
                    _sonnet_error(source,r.line,"component requires exactly one $tag")
            end
            push!(components,cr); i=j+1
        else
            i+=1
        end
    end
    sweeps=[r for r in records if r.tokens[1]=="FREQ" && length(r.tokens)>2]
    return SonnetProject(source,units,ls,fs,box,layers,metals,top,bottom,
        polygons,ports,vars,components,sweeps,records)
end

# Native `DRP1 <edge> <type>` records declare automatic de-embedding reference
# planes for the box-wall ports on one wall (`LEFT/RIGHT/TOP/BOTTOM` map to
# west/east/south/north: the y axis of a native file points down from the top
# wall, and the engine calls the wall at y=0 "top"). Lite 18.53 intake
# semantics, verified by probe
# matrix: keywords are case-insensitive; `FIX <len>` and `NONE <callen>` take
# one finite numeric field (`NONE` also accepts the bare 3-token form); `LINK`
# takes no inline field and must continue with a `POLY <id> 1` record followed
# by one vertex-index record; the first record per edge wins. `FIX`/`NONE`
# values <=0 are verified inert; positive values move the reference plane
# (FIX) or set the port-discontinuity calibration length (NONE), both of which
# require the port feed-line de-embedding adapter and therefore fail loudly at
# problem build. `DRP2`/`REFPLANE`/`TWTYPE`/`TWVALUE` never occur in the GEO
# section of any observed native file and reject at intake.
const _SONNET_DRP_KEYS=("DRP1","DRP2","REFPLANE","TWTYPE","TWVALUE")

function _sonnet_drp_record(geo,i,source,ni)
    r=geo[i]; t=r.tokens
    length(t)>=3 || _sonnet_error(source,r.line,"invalid DRP1 reference plane record")
    edge_key=uppercase(t[2])
    edge=edge_key=="LEFT" ? :west : edge_key=="RIGHT" ? :east :
        edge_key=="TOP" ? :south : edge_key=="BOTTOM" ? :north : nothing
    edge===nothing && _sonnet_error(source,r.line,"invalid DRP1 box wall $(t[2])")
    mode=uppercase(t[3])
    if mode=="FIX" || mode=="NONE"
        want=mode=="FIX" ? 4 : (3,4)
        length(t) in want || _sonnet_error(source,r.line,
            "DRP1 $mode requires $(mode=="FIX" ? "a length" : "at most one calibration length")")
        arg=length(t)==4 ? tryparse(Float64,t[4]) : 0.
        arg===nothing && _sonnet_error(source,r.line,"DRP1 $mode length is not numeric")
        isfinite(arg) || _sonnet_error(source,r.line,"DRP1 $mode length must be finite")
        return (edge=edge,mode=Symbol(lowercase(mode)),arg=arg,record=r),1
    end
    mode=="LINK" || _sonnet_error(source,r.line,"invalid DRP1 reference plane type $(t[3])")
    length(t)==3 || _sonnet_error(source,r.line,"DRP1 LINK takes no inline field")
    (i+2<=length(geo) && i+2<ni) || _sonnet_error(source,r.line,
        "DRP1 LINK lacks its POLY vertex continuation")
    lt=geo[i+1].tokens; vt=geo[i+2].tokens
    (length(lt)==3 && uppercase(lt[1])=="POLY" && tryparse(Int,lt[2])!==nothing &&
        lt[3]=="1") || _sonnet_error(source,geo[i+1].line,
        "DRP1 LINK requires a POLY <id> 1 continuation")
    (length(vt)==1 && tryparse(Int,vt[1])!==nothing) ||
        _sonnet_error(source,geo[i+2].line,"DRP1 LINK requires a vertex index record")
    return (edge=edge,mode=:link,arg=NaN,link=(polygon=_file_integer(lt[2]),
        vertex=_file_integer(vt[1])),record=r),3
end

"""All `DRP1` reference-plane declarations in the pre-NUM geometry records;
validates grammar (intake-fail on malformed, matching Lite) and returns one
named tuple per record in file order. The first record per wall is the active
one (verified Lite 18.53)."""
function _sonnet_refplanes(geo,ni,source)
    refplanes=NamedTuple[]
    i=1
    while i<ni
        r=geo[i]
        if _sonnet_ieq(r.tokens[1],"DRP1")
            drp,consumed=_sonnet_drp_record(geo,i,source,ni)
            push!(refplanes,drp);i+=consumed
        elseif any(k->_sonnet_ieq(r.tokens[1],k),_SONNET_DRP_KEYS)
            _sonnet_error(source,r.line,"unrepresented native geometry record $(r.tokens[1])")
        else
            i+=1
        end
    end
    return refplanes
end

"""The active `DRP1` record for a resolved wall, or `nothing`."""
_sonnet_drp_wall(refplanes,wall)=begin
    index=findfirst(rp->rp.edge===wall,refplanes)
    index===nothing ? nothing : refplanes[index]
end

"""Resolve a `DRP1 <wall> LINK / POLY <id> 1 / <vertex>` reference plane to a
physical feed length [m]. Lite 18.53 probe matrix: the continuation names any
project polygon and a zero-based vertex index on it; the reference plane runs
through that vertex perpendicular to the port's feed direction, so the feed
length is the wall-to-vertex distance along the wall normal (west `v.x`,
east `a-v.x`, south `v.y`, north `b-v.y`). The vertex may belong to a polygon
other than the port's own — it only supplies the plane coordinate."""
function _sonnet_drp_link_length(rp,polydict,wall,a,b,source)
    poly=get(polydict,rp.link.polygon,nothing)
    poly===nothing && _sonnet_error(source,rp.record.line,
        "DRP1 LINK references undefined polygon $(rp.link.polygon)")
    # Native vertex indices are zero-based on the stored vertex list (the
    # closing repeat counts like any other row).
    k=rp.link.vertex+1
    1<=k<=size(poly.vertices,2) || _sonnet_error(source,rp.record.line,
        "DRP1 LINK vertex $(rp.link.vertex) outside polygon $(rp.link.polygon)")
    L=wall===:west ? poly.vertices[1,k] :
        wall===:east ? a-poly.vertices[1,k] :
        wall===:south ? poly.vertices[2,k] : b-poly.vertices[2,k]
    isfinite(L) || _sonnet_error(source,rp.record.line,
        "DRP1 LINK vertex coordinate is non-finite")
    return max(L,0.0)
end

# Native port electrical rows carry an optional independent reference plane
# in fields 8/9: `<num> <z0> <r> <x> <l> <c> <xp> <yp> [<type> <len>]`.
# Lite 18.53 probe (data/refplane_probe): `FIX <len>` and `NONE <len>` on a
# box-wall port both trip "has independent reference plane" license gates,
# `NONE` alone or `NONE 0` is inert, and stray numeric or unrecognized
# trailing tokens are ignored by intake. The semantics mirror the DRP wall
# records (Sonnet user guide: the type drop-list is None/Fixed/Linked and
# None+length selects a fixed calibration length), applied to this port
# alone rather than shared per wall.
"""Independent reference-plane spec parsed from a port electrical row, or
`nothing` when the row is inert (`NONE`/absent/zero length). `mode` is
`:fix` or `:none`; `length` [m] is the declared plane (FIX) or calibration
(NONE) length."""
function _sonnet_port_refplane(p,values,variables,freq,source,line)
    length(values)>9 && _sonnet_error(source,line,
        "native port carries unrepresented trailing fields")
    length(values)<8 && return nothing
    rtype=uppercase(values[8])
    rtype=="NONE" && length(values)==8 && return nothing
    length(values)==9 || _sonnet_error(source,line,
        "native port reference plane $rtype requires a length field")
    rlen=sonnet_variable_value(p,values[9];variables,freq)*p.length_scale
    (isfinite(rlen) && rlen>=0) || _sonnet_error(source,line,
        "native port reference plane length must be finite and nonnegative")
    rtype=="NONE" && return rlen>0 ? (mode=:none,length=rlen,record=nothing) : nothing
    rtype=="FIX" || _sonnet_error(source,line,
        "unrecognized native port reference plane type $(values[8])")
    rlen>0 || return nothing
    return (mode=:fix,length=rlen,record=nothing)
end

# Native `POR1 CUP <group>` blocks carry a CUPGRP record (quoted name plus an
# optional LOCAL auto-group marker) and close with ID/END; the port's group
# designator is duplicated on the POR1 line and must agree. CUPGRP anywhere
# outside a CUP port block is malformed.
function _sonnet_cup_group_check(source,r,pr,kind)
    cups=findall(x->uppercase(x.tokens[1])=="CUPGRP",pr)
    if kind===:cup
        length(cups)==1 || _sonnet_error(source,r.line,
            "CUP port requires exactly one CUPGRP calibration group")
        ct=pr[only(cups)].tokens
        (length(ct)==2 || (length(ct)==3 && ct[3]=="LOCAL")) ||
            _sonnet_error(source,pr[only(cups)].line,"unrepresented CUPGRP fields")
        isempty(ct[2]) && _sonnet_error(source,pr[only(cups)].line,"empty CUPGRP group name")
        for record in pr[only(cups)+1:end]
            uppercase(record.tokens[1])=="ID" || continue
            length(record.tokens)==2 && tryparse(Int,record.tokens[2])!==nothing ||
                _sonnet_error(source,record.line,"malformed CUP group ID")
        end
        length(r.tokens)==3 ||
            _sonnet_error(source,r.line,"CUP port requires its calibration group name")
        r.tokens[3]==ct[2] || _sonnet_error(source,pr[only(cups)].line,
            "CUP port and CUPGRP name mismatch")
    elseif !isempty(cups)
        # Lite ignores a CUPGRP block on a non-CUP port: the group record
        # is inert and geometry still types the port (verified 18.53 — a
        # wall STD+CUPGRP runs bit-identically to the same port without
        # the group, and an interior STD+CUPGRP fails as an ungrounded
        # standard port, not as a co-calibrated one). Validate the
        # block's structure so malformed groups still reject.
        length(cups)==1 || _sonnet_error(source,r.line,
            "port carries more than one CUPGRP calibration group")
        ct=pr[only(cups)].tokens
        (length(ct)==2 || (length(ct)==3 && ct[3]=="LOCAL")) ||
            _sonnet_error(source,pr[only(cups)].line,"unrepresented CUPGRP fields")
        isempty(ct[2]) && _sonnet_error(source,pr[only(cups)].line,"empty CUPGRP group name")
        for record in pr[only(cups)+1:end]
            uppercase(record.tokens[1])=="ID" || continue
            length(record.tokens)==2 && tryparse(Int,record.tokens[2])!==nothing ||
                _sonnet_error(source,record.line,"malformed CUP group ID")
        end
    end
    return nothing
end

"""Decoded CUPGRP calibration group name for a parsed CUP port, validated at
parse time to mirror the POR1 record's group designator."""
_sonnet_cup_group(port)=only(r.tokens[2] for r in port.records if uppercase(r.tokens[1])=="CUPGRP")

"""Whether a parsed port's sheet-polygon edge lies on a box wall — the
placement Lite's port typing uses: a CUP token on a wall degrades to the
standard wall port (Lite-verified `g2_cup`/`xg2_cup` both solve as
"Standard port") and only non-wall edges co-calibrate. `polygons` maps
polygon id to `SonnetPolygon`; via-polygon and missing targets are not
wall edges."""
function _sonnet_cup_port_on_wall(p::SonnetProject,ps,polygons;
        variables=Dict{String,Float64}(),freq::Real=1e9,scalar_kw...)
    poly=get(polygons,ps.polygon,nothing)
    poly===nothing && return false
    poly.kind===:sheet || return false
    a,b=sonnet_variable_value(p,p.box[2];variables,freq,scalar_kw...)*p.length_scale,
        sonnet_variable_value(p,p.box[3];variables,freq,scalar_kw...)*p.length_scale
    index,next=_sonnet_port_edge_indices(poly.vertices,ps.edge)
    v=poly.vertices
    # The solve path classifies wall placement after snapping vertices
    # within half a native box cell onto the boundary
    # (_sonnet_raster_wall_project); reproduce the same snap here so the
    # de-embed gate and the port loop agree.
    nx,ny=_file_integer(p.box[4])÷2,_file_integer(p.box[5])÷2
    snap(value,extent,count)=begin
        cell=(value/extent)*count
        -.5001<cell<.5001 ? 0. : count-.5001<cell<count+.5001 ? extent : value
    end
    x1,x2=snap(v[1,index],a,nx),snap(v[1,next],a,nx)
    y1,y2=snap(v[2,index],b,ny),snap(v[2,next],b,ny)
    return (x1==x2==0. || x1==x2==a || y1==y2==0. || y1==y2==b)
end

"""Ground-reference key (`:float`, `:box_auto`, ...) declared by a native
CUP port's GNDREF record. Co-calibrated ports can only share a calibration
group when their ground references agree."""
function _sonnet_cup_groundref(source,port)
    refs=filter(r->uppercase(r.tokens[1])=="GNDREF",port.records)
    length(refs)==1 || _sonnet_error(source,first(port.records).line,
        "CUP port requires exactly one GNDREF record")
    t=only(refs).tokens
    length(t)>=2 || _sonnet_error(source,only(refs).line,"malformed GNDREF")
    return Symbol(join(lowercase.(t[2:end]),"_"))
end

"""Calibration groups declared by native CUPGRP records. Returns one named
tuple `(;name,ports,numbers,groundref)` per group; `ports` indexes
`project.ports` in file order and `numbers` carries each member's signed
native port label. Solved networks order ports by sorted unsigned label,
so map `numbers` through a result's `port_numbers`/`labels` to obtain
network indices for `planar_cocalibrate`/`deembed_cocal_group`. Members
sharing a group name are split by declared ground reference; the solve
path re-keys on the resolved cover — Lite rejects a named group whose
members resolve to different covers, and `Auto` members sub-group per
resolved cover. Native proximity sub-grouping is not representable in
the file and remains Lite license-blocked to verify. Simplified
co-calibrated ports (`SIMPLE Y`) are omitted: their de-embedding does
not share a coupled launch."""
function sonnet_calibration_groups(p::SonnetProject)
    groups=Dict{Tuple{String,Symbol},Vector{Int}}()
    for (index,port) in enumerate(p.ports)
        port.kind===:cup || continue
        any(r->length(r.tokens)==2 && uppercase(r.tokens[1])=="SIMPLE" && r.tokens[2]=="Y",port.records) && continue
        key=(_sonnet_cup_group(port),_sonnet_cup_groundref(p.source,port))
        push!(get!(Vector{Int},groups,key),index)
    end
    return [(name=key[1],ports=ports,numbers=[p.ports[i].number for i in ports],
        groundref=key[2]) for (key,ports) in sort!(collect(groups),by=first)]
end

"""Co-calibrated (CUP) port staging for the raster solve path. A native
CUP port is an open-edge interior terminal whose return reaches a box
cover through a generated via; the calibration group's feed admittance
is later removed by a feed-standard solve rather than attached as a gap
source. Only BOX ground references and open polygon edges resolve here —
wall ports, shared edges, floating and polygon-plane references keep
their explicit adapter rejections."""
function _sonnet_cup_terminal(p::SonnetProject,ps,poly,mask,padmask,level,gr,variables,freq,z0)
    ps.number==0 && throw(ArgumentError("native CUP port cannot be a grounded port-zero terminal"))
    refs=filter(r->uppercase(r.tokens[1])=="GNDREF",ps.records)
    length(refs)==1 || throw(ArgumentError("native CUP port requires exactly one GNDREF record"))
    gt=uppercase.(only(refs).tokens)
    length(gt)==3 && gt[2]=="BOX" || throw(ArgumentError(
        "native CUP port ground reference $(join(gt[2:end]," ")) requires its floating or polygon-plane adapter"))
    direction=gt[3]=="AUTO" ? :auto : gt[3]=="ABOVE" ? :above : gt[3]=="BELOW" ? :below :
        throw(ArgumentError("native CUP ground direction $(gt[3]) is unsupported"))
    index,next=_sonnet_port_edge_indices(poly.vertices,ps.edge)
    v=poly.vertices
    dx,dy=v[1,next]-v[1,index],v[2,next]-v[2,index]
    (dx!=0 || dy!=0) || throw(ArgumentError("native CUP port has a degenerate edge"))
    min(abs(dx)/gr.dx,abs(dy)/gr.dy)<=_SONNET_EDGE_TOLERANCE ||
        throw(ArgumentError("diagonal native CUP port is rejected natively"))
    xaxis=abs(dx)<abs(dy)
    coordinate=(xaxis ? v[1,index] : v[2,index])/(xaxis ? gr.dx : gr.dy)
    edge=round(Int,coordinate)
    abs(coordinate-edge)<=_SONNET_EDGE_TOLERANCE ||
        throw(ArgumentError("native CUP port edge is not aligned to the raster grid"))
    lo,hi=xaxis ? minmax(v[2,index],v[2,next]) : minmax(v[1,index],v[1,next])
    termwr=filter(r->uppercase(r.tokens[1])=="TERMW",ps.records)
    length(termwr)<=1 || throw(ArgumentError("native CUP port carries more than one TERMW record"))
    termw=isempty(termwr) ? "FEED" : join(only(termwr).tokens[2:end]," ")
    # Fields 6 and 7 of the row are the x and y of the port, as for every
    # native port; reference-plane fields may follow.
    length(ps.values)>=7 || throw(ArgumentError("incomplete native CUP port row"))
    transverse=parse(Float64,ps.values[xaxis ? 7 : 6])*p.length_scale
    isfinite(transverse) || throw(ArgumentError("native CUP port position is invalid"))
    # One side of the edge is metal. Which one is checked below.
    beside(cell)=any(side->get(mask,xaxis ? (side,cell) : (cell,side),false),edge:edge+1)
    first_cell,last_cell=_sonnet_termw_cells(p,first(ps.records),termw,lo,hi,
        clamp(transverse,lo,hi),xaxis ? gr.dy : gr.dx,beside,variables,freq)
    first_cell<=last_cell || throw(ArgumentError("native CUP port vanished at raster resolution"))
    span=first_cell:last_cell
    axis_count=xaxis ? gr.nx : gr.ny
    metal(shift)=1<=edge+shift<=axis_count &&
        all(t->(xaxis ? mask[edge+shift,t] : mask[t,edge+shift]),span)
    open_side(shift)=!(1<=edge+shift<=axis_count) ||
        all(t->!(xaxis ? mask[edge+shift,t] : mask[t,edge+shift]),span)
    positive=metal(1) && open_side(0)
    negative=metal(0) && open_side(1)
    positive ⊻ negative || throw(ArgumentError(
        "native CUP port edge is not an open polygon edge"))
    terminal=PlanarPort(level,xaxis ? :terminal_x : :terminal_y,edge,span,z0;
        metal_side=positive ? :positive : :negative,polarity=ps.number<0 ? -1 : 1)
    simple=any(r->uppercase(r.tokens[1])=="SIMPLE" && length(r.tokens)>=2 &&
        uppercase(r.tokens[2])=="Y",ps.records)
    hostcells=Tuple{Int,Int}[(c[1],c[2]) for c in findall(padmask)]
    isempty(hostcells) && throw(ArgumentError(
        "native CUP port polygon has no rasterized cells"))
    # Full metal extent on the terminal's edge column — the cross-section a
    # reference plane slides through when it shifts into the pad.
    padedge=let cells=xaxis ? findall(padmask[edge,:]) : findall(padmask[:,edge])
        isempty(cells) ? span : first(cells):last(cells)
    end
    return (;terminal,number=abs(ps.number),z0=ComplexF64(z0),direction,hostcells,
        padedge,group=_sonnet_cup_group(ps),
        groundref=_sonnet_cup_groundref(p.source,ps),simple)
end

"""Calibration-group partitioning for staged CUP terminals. Simplified
(`SIMPLE Y`) ports de-embed independently — each is its own singleton
standard. Normal co-calibrated ports share one coupled standard per
`CUPGRP` name and resolved ground reference — Lite keys grouping on the
resolved cover, not the declared token, and rejects a manually named
group whose members resolve to different covers ("mixed ground
references"). `Auto`-named members are split by resolved cover (Lite
sub-groups automatically); Lite's additional proximity sub-grouping is
not representable in the file and stays folded into the shared
standard. `directions` carries each terminal's resolved return
direction."""
function _sonnet_cup_solve_groups(cup_terminals,directions)
    resolved=Dict{String,Symbol}()
    for (i,t) in enumerate(cup_terminals)
        t.simple && continue
        uppercase(t.group)=="AUTO" && continue
        d=directions[i]
        prev=get(resolved,t.group,nothing)
        prev===nothing && (resolved[t.group]=d;continue)
        prev==d || throw(ArgumentError(
            "native CUP calibration group $(t.group) mixes resolved ground references"))
    end
    groups=Vector{Int}[];index=Dict{Tuple{String,Symbol},Int}()
    for (i,t) in enumerate(cup_terminals)
        if t.simple
            push!(groups,[i]);continue
        end
        key=(t.group,directions[i])
        j=get(index,key,0)
        if j==0
            push!(groups,Int[]);index[key]=j=length(groups)
        end
        push!(groups[j],i)
    end
    return groups
end

"""Port-cell coordinates of a co-calibrated terminal in global raster
order — the metal strip the port's launch junction occupies on its
host pad."""
function _sonnet_cup_terminal_cells(t)
    xaxis=_is_planar_x_terminal(t.wall)
    cell=t.edge+(_is_planar_positive_terminal(t.wall) ? 1 : 0)
    return [xaxis ? (cell,c) : (c,cell) for c in t.cells]
end

"""Coarse feed-column standard: the group's terminal cells as isolated
pads plus the same generated cover-return columns and per-cell via-port
contract. The measured admittance is dominated by the columns' own
surface parasitic — roughly four times Lite's junction-only removal in
native fixture probes — so this form is only used where a pad leaves no
non-junction cell for an in-situ measurement contact."""
function _sonnet_cup_column_standard(st,gr,sheets,terminals,paths,surface_zs;
        max_bytes,bricks::Vector{BrickLevel}=BrickLevel[])
    lvls=sort!(unique(t.level for t in terminals))
    std_sheets=map(lvls) do lv
        pad=sheet_level(sheets[lv].interface,gr.nx,gr.ny)
        for t in terminals
            t.level==lv || continue
            for (i,j) in _sonnet_cup_terminal_cells(t)
                pad.mask[i,j]=true
            end
        end
        pad
    end
    remap=Dict(lv=>i for (i,lv) in enumerate(lvls))
    std_terms=[PlanarPort(remap[t.level],t.wall,t.cells,t.z0;edge=t.edge) for t in terminals]
    basis=build_planar_basis(gr,std_sheets,PlanarPort[];vias=ViaLevel[],bricks=bricks)
    planar_basis_count(basis)>0 || throw(ArgumentError("native CUP standard has no basis functions"))
    bare=PlanarProblem(st,gr,std_sheets,PlanarPort[],ViaLevel[],basis,VolLevel[],bricks)
    std=planar_terminal_returns(bare,std_terms;
        ground_direction=[p.direction for p in paths],max_bytes=max_bytes)
    return (;kind=:column,problem=std.problem,contraction=std.contraction,
        sheet_zs=[surface_zs[lv] for lv in lvls],
        via_sigma=fill(Inf,length(std.problem.vias)))
end

"""Junction-standard problems for one CUP calibration group. Sonnet
documents the port discontinuity as a lumped shunt capacitance at the
launch junction — the port cells' local self-capacitance in their host
pad's environment. Each member's removal is therefore measured in situ:
the full host-pad admittance through a separate cover-contact column
minus the same pad stripped of that member's port cells. The contact
column's own parasitic cancels exactly in the difference, and mutual
junction terms fall out of the same contact set: the column of the
junction matrix for member `m` is `y_full − y_minus_m` contracted
through the shared contacts. Members whose pads leave no cell outside
every port span (and no unobstructed contact cell) fall back to the
feed-column standard."""
function _sonnet_cup_standard(st,gr,sheets,members,paths,surface_zs;
        max_bytes,bricks::Vector{BrickLevel}=BrickLevel[])
    K=length(members)
    lvls=sort!(unique(m.terminal.level for m in members))
    # Members on one pad can share launch cells where their edges meet —
    # corner cells belong to exactly one marginal so their junction
    # contribution is removed once.
    portsets=Set{Tuple{Int,Int}}[];claimed=Set{Tuple{Int,Int,Int}}()
    for m in members
        level=m.terminal.level
        cells=Set(c for c in _sonnet_cup_terminal_cells(m.terminal)
            if !((level,c...) in claimed))
        union!(claimed,((level,c...) for c in cells));push!(portsets,cells)
    end
    allport=reduce(union,portsets;init=Set{Tuple{Int,Int}}())
    portadj=Set{Tuple{Int,Int}}()
    for (i,j) in allport, di in -1:1, dj in -1:1
        push!(portadj,(i+di,j+dj))
    end
    setdiff!(portadj,allport)
    # Each member's contact column sits on its own pad outside every
    # port span, with a clear path through its return layers — pads on
    # intervening interfaces would short the column to another sheet. A
    # contact touching a launch cell measures that cell's lateral
    # coupling to the column rather than its junction capacitance, so
    # cells adjacent to any launch are excluded as well.
    used=Set{Tuple{Int,Int}}()
    contacts=Vector{Union{Nothing,Tuple{Int,Int}}}(nothing,K)
    for (k,m) in enumerate(members)
        interface=sheets[m.terminal.level].interface
        path=paths[k]
        for c in m.hostcells
            (c in allport || c in portadj || c in used) && continue
            blocked=any(mm->sheets[mm.terminal.level].interface!=interface &&
                sheets[mm.terminal.level].interface in path.layers &&
                c in mm.hostcells,members)
            blocked && continue
            contacts[k]=c;push!(used,c);break
        end
    end
    any(isnothing,contacts) && return _sonnet_cup_column_standard(st,gr,
        sheets,[m.terminal for m in members],paths,surface_zs;
        max_bytes=max_bytes,bricks=bricks)
    contacts=Tuple{Int,Int}[contacts...]
    function build(minus)
        pads=map(lvls) do lv
            pad=sheet_level(sheets[lv].interface,gr.nx,gr.ny)
            for (k,m) in enumerate(members)
                m.terminal.level==lv || continue
                for c in m.hostcells
                    minus!=0 && m.terminal.level==members[minus].terminal.level &&
                        c in portsets[minus] && continue
                    pad.mask[c[1],c[2]]=true
                end
            end
            pad
        end
        vias=ViaLevel[];ports=PlanarPort[];contraction=zeros(0,K)
        for (k,path) in enumerate(paths)
            i,j=contacts[k];linear=i+gr.nx*(j-1)
            polarity=path.direction===:below ? 1 : -1
            for layer in path.layers
                via=via_level(layer,gr.nx,gr.ny)
                via.uni[i,j]=true;via.tap[i,j]=true
                push!(vias,via)
                push!(ports,PlanarPort(length(vias),:via,linear:linear,
                    members[k].terminal.z0;polarity))
                contraction=[contraction;zeros(1,K)]
                contraction[end,k]=1.0
            end
        end
        basis=build_planar_basis(gr,pads,ports;vias=vias,bricks=bricks)
        planar_basis_count(basis)>0 || throw(ArgumentError(
            "native CUP standard has no basis functions"))
        return PlanarProblem(st,gr,pads,ports,vias,basis,VolLevel[],bricks),contraction
    end
    problem,contraction=build(0)
    problems=Vector{typeof(problem)}(undef,K+1);problems[1]=problem
    for k in 1:K
        problems[k+1]=first(build(k))
    end
    return (;kind=:marginal,problems,contraction,
        sheet_zs=[surface_zs[lv] for lv in lvls],
        via_sigma=fill(Inf,length(problems[1].vias)))
end

# Retained workspace for one group's standard problems, its contraction
# and the additional solve workspace the de-embed consumes per call.
function _sonnet_cup_standard_payload(std,ports)
    probs=std.kind===:marginal ? std.problems : (std.problem,)
    first_prob=first(probs);nr=length(first_prob.ports);k=size(std.contraction,2)
    solves=_checked_payload_sum("native CUP standard problems",
        [_checked_payload_sum("native CUP standard problem",
            _checked_array_payload_bytes(UInt8,prob.grid.nx,prob.grid.ny,
                2*length(prob.sheets)+2*length(prob.vias)),
            _checked_array_payload_bytes(Int,12,planar_basis_count(prob.basis)),
            _checked_array_payload_bytes(Float64,9,planar_basis_count(prob.basis)),
            _checked_array_payload_bytes(ComplexF64,16,length(prob.ports),
                length(prob.ports)+1)) for prob in probs]...)
    return _checked_payload_sum("native CUP standard retention",solves,
        _checked_array_payload_bytes(Float64,nr+ports,k),
        _checked_array_payload_bytes(ComplexF64,first_prob.grid.nx,first_prob.grid.ny,
            length(std.sheet_zs)),
        _checked_array_payload_bytes(ComplexF64,8,k+ports,k+1))
end

function _sonnet_math_real(value,quantity)
    value isa Complex && !iszero(imag(value)) &&
        throw(ArgumentError("native $quantity requires real arguments"))
    return _circuit_stored_real(real(value),"native $quantity")
end

function _sonnet_math_signed_magnitude(value,quantity)
    # The installed engine compares/remainders complex operands through
    # their magnitudes with a negative sign exactly when real(value)<0.
    # Pure imaginary operands (including a -0 real part) remain positive.
    return _circuit_stored_real(real(value)<0 ? -abs(value) : abs(value),
        "native $quantity magnitude")
end

function _sonnet_math_projection(value,quantity)
    isfinite(value) || throw(ArgumentError("native $quantity requires a finite argument"))
    return _circuit_stored_real(real(value),"native $quantity")
end

function _sonnet_math_axis(value,op)
    # Native real-axis branches ignore the input's imaginary signed zero.
    # Actual +/-0 controls select upper sqrt/acosh on the negative axis and
    # the lower (positive-x) asin/acos/atanh branch outside [-1,1].
    if iszero(imag(value))
        x=real(value)
        z=(op in (:asin,:acos,:atanh) && abs(x)>1 && x>0) ? -0. : 0.
        return ComplexF64(x,z)
    end
    return value
end

# `known` keeps the value of every variable met in one evaluation, NaN while it
# is being evaluated: a chain of variables that each use the one before twice
# would otherwise double the work at every step.
function _sonnet_expr(ex,project,overrides,freq,known,depth::Int=0)
    depth<=128 || throw(ArgumentError("native scalar evaluation depth budget exceeded"))
    ex isa Number && return _circuit_stored_real(ex,"native scalar literal")
    if ex isa Symbol
        name=String(ex)
        lowercase(name)=="pi" && return pi
        uppercase(name)=="FREQ" && return freq
        if haskey(overrides,name)
            overrides[name] isa Real || throw(ArgumentError("native scalar overrides must be real"))
            return _circuit_stored_real(overrides[name],"native scalar override $name")
        end
        haskey(project.variables,name) || throw(ArgumentError("unknown Sonnet variable $name"))
        if haskey(known,name)
            isnan(known[name]) && throw(ArgumentError("cyclic Sonnet variable $name"))
            return known[name]
        end
        known[name]=NaN
        val=_sonnet_expr(_sonnet_parse_scalar(project.variables[name]),project,overrides,freq,known,depth+1)
        # Native quantity variables store the real projection of their
        # finite defining expression. Actual SRES controls retain Inner=3
        # from cmplx(3,4), so abs(Inner)=3 while abs(cmplx(3,4))=5.
        # This also resets imaginary signed zero at a named variable boundary.
        isfinite(val) || throw(ArgumentError("non-finite Sonnet variable $name"))
        return known[name]=_circuit_stored_real(real(val),"native variable $name")
    end
    ex isa Expr && ex.head==:call || throw(ArgumentError("unsupported Sonnet expression"))
    if ex.args[1] in (:table1,:table2)
        kind=ex.args[1]
        length(ex.args)==(kind==:table1 ? 3 : 4) || throw(ArgumentError("native $kind has invalid argument count"))
        ex.args[2] isa String || throw(ArgumentError("native table filename must be a literal quoted string"))
        keys=[_sonnet_expr(x,project,overrides,freq,known,depth+1) for x in ex.args[3:end]]
        native_keys=kind===:table1 ? [_sonnet_math_projection(keys[1],"table1 key")] :
            [_sonnet_math_signed_magnitude(keys[1],"table2 row key"),
                _sonnet_math_projection(keys[2],"table2 column key")]
        return _sonnet_scalar_table_value(overrides,kind,ex.args[2],native_keys)
    end
    # Dispatch directly instead of rebuilding a dictionary of boxed functions
    # and project-capturing closures at every node in every material/provider
    # evaluation. Fold the n-ary ASTs produced for native sums and products
    # without constructing argument vectors or dynamic splat buffers.
    op=ex.args[1];n=length(ex.args)-1
    if op in (:+,:*)
        n==0 && return op===:+ ? 0. : 1.
        value=_sonnet_expr(ex.args[2],project,overrides,freq,known,depth+1)
        for i in 3:length(ex.args)
            argument=_sonnet_expr(ex.args[i],project,overrides,freq,known,depth+1)
            value=op===:+ ? value+argument : value*argument
        end
        return value
    elseif op===:-
        n in (1,2) || throw(ArgumentError("native subtraction requires one or two scalar arguments"))
        a=_sonnet_expr(ex.args[2],project,overrides,freq,known,depth+1)
        # Native complex phase retains the imaginary signed zero introduced
        # by a unary negative real operand: deg(-1)=-180, but
        # deg(cmplx(-1,0))=180.
        n==1 && return a isa Real ? -ComplexF64(a,0.) : -a
        return a-_sonnet_expr(ex.args[3],project,overrides,freq,known,depth+1)
    elseif op in (:/,:^)
        n==2 || throw(ArgumentError("native $op requires exactly two scalar arguments"))
        a=_sonnet_expr(ex.args[2],project,overrides,freq,known,depth+1)
        b=_sonnet_expr(ex.args[3],project,overrides,freq,known,depth+1)
        return op===:/ ? a/b : (a isa Real && a<0 ? ComplexF64(a,0.)^b : a^b)
    elseif op in (:atan2,:hypot,:fmod,:max,:min,:cmplx)
        n==2 || throw(ArgumentError("native $op requires exactly two scalar arguments"))
        a=_sonnet_expr(ex.args[2],project,overrides,freq,known,depth+1)
        b=_sonnet_expr(ex.args[3],project,overrides,freq,known,depth+1)
        isfinite(a) && isfinite(b) || throw(ArgumentError("native $op requires finite arguments"))
        # The native atan2 control maps both signs of zero y to +pi at x<0.
        if op===:atan2
            if iszero(b)
                iszero(a) && throw(ArgumentError("native atan2 is undefined for two zero operands"))
                # Actual real/complex controls establish this native special
                # branch, including its retained real(y) imaginary part.
                return complex(pi/2,real(a))
            end
            if iszero(imag(a)) && iszero(imag(b))
                return atan(iszero(real(a)) ? 0. : real(a),real(b))
            end
            value=atan(_sonnet_math_axis(a/b,:atan))
            isfinite(value) || throw(ArgumentError("native atan2 has a non-finite complex result"))
            return real(b)<0 ? value+(real(a)<0 ? -pi : pi) : value
        end
        op===:hypot && return hypot(abs(a),abs(b))
        op===:cmplx && return a+im*b
        ar=_sonnet_math_signed_magnitude(a,op);br=_sonnet_math_signed_magnitude(b,op)
        if op===:fmod
            remainder=rem(ar,br)
            return iszero(remainder) ? 0. : remainder
        end
        # Preserve the selected complex operand; native ties choose the
        # second operand for both min and max.
        return op===:max ? (ar>br ? a : b) : (ar<br ? a : b)
    elseif op in (:sqrt,:sin,:cos,:tan,:asin,:acos,:atan,:sinh,:cosh,:tanh,
            :asinh,:acosh,:atanh,:exp,:ln,:log10,:db10,:db20,:abs,:mag,
            :real,:imag,:conj,:deg,:rad,:int,:h2p,:p2h,:m2p,:p2m)
        n==1 || throw(ArgumentError("native $op requires exactly one scalar argument"))
        a=_sonnet_expr(ex.args[2],project,overrides,freq,known,depth+1)
        op===:sqrt && return sqrt(_sonnet_math_axis(a,op))
        op===:sin && return sin(_sonnet_math_axis(a,op))
        op===:cos && return cos(_sonnet_math_axis(a,op))
        op===:tan && return tan(_sonnet_math_axis(a,op))
        op===:asin && return asin(_sonnet_math_axis(a,op))
        op===:acos && return acos(_sonnet_math_axis(a,op))
        op===:atan && return atan(_sonnet_math_axis(a,op))
        op===:sinh && return sinh(a)
        op===:cosh && return cosh(a)
        op===:tanh && return tanh(a)
        op===:asinh && return asinh(_sonnet_math_axis(a,op))
        op===:acosh && return acosh(_sonnet_math_axis(a,op))
        op===:atanh && return atanh(_sonnet_math_axis(a,op))
        op===:exp && return exp(a)
        op===:ln && return log(abs(a))
        op===:log10 && return log10(abs(a))
        op===:db10 && return 10log10(abs(a))
        op===:db20 && return 20log10(abs(a))
        op in (:abs,:mag) && return abs(a)
        op===:real && return real(a)
        op===:imag && return imag(a)
        op===:conj && return conj(a)
        op===:deg && return rad2deg(angle(a))
        op===:rad && return angle(a)
        if op===:int
            isfinite(a) || throw(ArgumentError("native int requires a finite argument"))
            integer=trunc(real(a))
            return iszero(integer) ? 0. : integer
        end
        a=_sonnet_math_projection(a,op)
        op===:h2p && return a/project.frequency_scale
        op===:p2h && return a*project.frequency_scale
        op===:m2p && return a/project.length_scale
        return a*project.length_scale
    end
    throw(ArgumentError("unsupported Sonnet expression function $op"))
end

"""Evaluate a native scalar/variable expression without arbitrary code execution.
Overrides use the quantity's native units. `FREQ` uses Hz independently of
`DIM FREQ`. `h2p`/`p2h` convert Hz/project frequency units and `m2p`/`p2m`
convert metres/project length units. Native powers associate left; documented
material math permits complex intermediate values and stores the real projection
of a finite final quantity. Unsupported functions and conditionals reject."""
function sonnet_variable_value(project::SonnetProject,text::AbstractString;
        variables=Dict{String,Float64}(),freq::Real=1e9,scalar_files=nothing,
        scalar_root=dirname(project.source),scalar_outside::Symbol=:reject,
        scalar_max_files::Integer=64,scalar_max_bytes::Integer=8*1024^2,
        scalar_max_nodes::Integer=100000,scalar_max_line_bytes::Integer=16384,
        scalar_max_storage::Integer=64*1024^2)
    isfinite(freq) && freq>=0 || throw(ArgumentError("native scalar frequency must be finite and nonnegative"))
    freq=_circuit_stored_real(freq,"native scalar frequency")
    if scalar_files!==nothing || (!(variables isa SonnetScalarVariables) &&
            (_sonnet_has_scalar_tables(project) || occursin(r"\btable[12]\s*\(",text)))
        variables=_sonnet_scalar_variables(project,variables;scalar_files,
            max_bytes=scalar_max_storage,root=scalar_root,outside=scalar_outside,
            max_files=scalar_max_files,max_bytes_source=scalar_max_bytes,
            max_nodes=scalar_max_nodes,max_line_bytes=scalar_max_line_bytes,expressions=[String(text)])
        project=_sonnet_scalar_project(project,variables)
    end
    val=_sonnet_expr(_sonnet_parse_scalar(text),project,variables,freq,Dict{String,Float64}())
    isfinite(val) || throw(ArgumentError("non-finite Sonnet scalar: $text"))
    # Native numeric material fields accept inline complex expressions and
    # store their real part, just like named quantity variables. Actual NOR
    # controls (quoted/bare cmplx, sqrt and quotient) establish this boundary.
    return _circuit_stored_real(real(val),"native scalar $text")
end

function _sonnet_touchstone_response(path::AbstractString,np::Int)
    isfile(path) || throw(ArgumentError("missing native network data file $path"))
    data=planar_read_touchstone(path;nports=np)
    # Express each evaluated response on a fixed real basis for its circuit
    # block. This retains TERM/FTERM references and their physical network,
    # including frequency-dependent reference samples, through one importer.
    response=f->planar_network_response(data,f;z0=50.)
    return response,50.
end

function _sonnet_circuit_literal(p,row,text,scale=1.)
    ncodeunits(text)<=16384 || _sonnet_error(p.source,row.line,"native circuit literal byte budget exceeded")
    # One conversion after source parsing and SI scaling preserves subnormals
    # and distinguishes explicit zeros from nonzero values lost in storage.
    occursin(r"^[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?$",text) ||
        _sonnet_error(p.source,row.line,"native circuit requires a decimal literal")
    mantissa=first(split(lowercase(text),'e';limit=2))
    nonzero=any(c->'1'<=c<='9',mantissa)
    # Scoped precision/rounding is task-local on the supported Julia versions.
    # Retain enough precision for long decimals close to a Float64 midpoint.
    return setprecision(BigFloat,4ncodeunits(text)+2048) do
        setrounding(BigFloat,RoundNearest) do
            value=tryparse(BigFloat,text)
            value!==nothing && isfinite(value) && value>=0 && (!nonzero || !iszero(value)) ||
                _sonnet_error(p.source,row.line,"native circuit requires a finite nonnegative literal value")
            scaled=value*BigFloat(scale);stored=Float64(scaled)
            isfinite(stored) && (!nonzero || !iszero(stored)) ||
                _sonnet_error(p.source,row.line,"native circuit value must remain finite and preserve nonzero units in Float64")
            return stored
        end
    end
end

"""Lower native CKT R/L/C, Touchstone blocks, and nested DEF<n>P subnetworks
to modified nodal analysis. `project_response(path,f_hz)` supplies a referenced
PRJ's calibrated S matrix; requiring it explicitly prevents accidental use of
raw gap-port data in a circuit expecting native calibrated data. Native units
are applied to primitive resistors, capacitors and inductors. Resistance units
OH/OHMS, KOH and MOH scale primitive R by 1, 1e3 and 1e6; omitted RES defaults
to ohms. DEF network references remain in ohms. Touchstone data, including native complex
TERM/FTERM references, use the general importer and a real 50 Ω circuit block.
Native node labels are compacted within each DEF network, with literal node 0
retained as ground; unused numeric labels do not create floating MNA nodes.
The parsed project retains its original labels. Nonzero literals must remain
representable after SI conversion. All unknown circuit statements fail."""
function sonnet_planar_circuit(p::SonnetNetlistProject;project_response=nothing,
        _network_response=nothing,_definition_response=nothing)
    resscale=get(Dict("OH"=>1.,"OHMS"=>1.,"KOH"=>1e3,"MOH"=>1e6),
        get(p.units,"RES","OH"),NaN)
    capscale=get(Dict("F"=>1.,"PF"=>1e-12,"FF"=>1e-15,"NF"=>1e-9,
        "UF"=>1e-6),get(p.units,"CAP",""),NaN)
    indscale=get(Dict("H"=>1.,"NH"=>1e-9,"PH"=>1e-12,"UH"=>1e-6,
        "MH"=>1e-3),get(p.units,"IND",""),NaN)
    all(isfinite,(resscale,capscale,indscale)) || throw(ArgumentError("unsupported circuit RLC units"))
    definitions=Dict{String,PlanarCircuit}(); pending=SonnetRecord[]; final=nothing
    for record in p.circuit
        t=record.tokens
        m=match(r"^DEF(\d+)P$",t[1])
        if m===nothing
            push!(pending,record); continue
        end
        np=_file_integer(m[1]); external=_file_integer.(t[2:np+1]); name=t[np+2]
        haskey(definitions,name) && throw(ArgumentError("duplicate native network definition $name"))
        # All element node numbers precede the first noninteger token.
        nodes=copy(external)
        for row in pending
            for token in row.tokens[2:end]
                value=tryparse(Int,token)
                value===nothing && break
                push!(nodes,value)
            end
        end
        all(>=(0),nodes) || _sonnet_error(p.source,record.line,"negative native circuit node label")
        labels=sort!(unique!(filter!(!=(0),nodes)))
        nodemap=Dict(label=>index for (index,label) in enumerate(labels))
        nodemap[0]=0
        circuit=PlanarCircuit(length(labels),[nodemap[label] for label in external];z0=parse(Float64,t[end]))
        for row in pending
            q=row.tokens; kind=q[1]
            if kind in ("RES","CAP","IND")
                length(q)==4 || _sonnet_error(p.source,row.line,"invalid native lumped branch")
                a,b=(nodemap[_file_integer(token)] for token in q[2:3])
                parameter=split(q[4],'=';limit=2)
                expected=kind=="RES" ? "R" : kind=="CAP" ? "C" : "L"
                length(parameter)==2 && parameter[1]==expected ||
                    _sonnet_error(p.source,row.line,"invalid native lumped value")
                # Convert the source literal and its units before rounding to
                # storage. A nonzero native C/L must never become an exact
                # open/short solely because its SI value underflows Float64.
                scale=kind=="RES" ? resscale : kind=="CAP" ? capscale : indscale
                stored=_sonnet_circuit_literal(p,row,parameter[2],scale)
                kind=="RES" ? circuit_add_rlc!(circuit,a,b;r=stored) :
                    kind=="CAP" ? circuit_add_rlc!(circuit,a,b;c=stored) :
                    circuit_add_rlc!(circuit,a,b;l=stored)
            elseif occursin(r"^S\d+P$",kind)
                localports=_file_integer(match(r"^S(\d+)P$",kind)[1])
                length(q)==localports+2 || _sonnet_error(p.source,row.line,"invalid native data block")
                terminals=[nodemap[_file_integer(token)] for token in q[2:localports+1]]
                path=abspath(joinpath(dirname(p.source),q[end]))
                response,z0=_network_response===nothing ? _sonnet_touchstone_response(path,localports) :
                    _network_response(path,localports)
                circuit_add_network!(circuit,terminals,response;z0=z0)
            elseif kind=="PRJ"
                project_response===nothing && throw(ArgumentError("native PRJ requires an explicit calibrated project_response callback"))
                fileindex=findfirst(token->endswith(lowercase(token),".son"),q)
                fileindex===nothing && _sonnet_error(p.source,row.line,"PRJ lacks a .son file")
                fileindex+2<=length(q) || _sonnet_error(p.source,row.line,"PRJ lacks port count/reference data")
                count=_file_integer(q[fileindex+1])
                count>0 && fileindex-2 in (count,count+1) ||
                    _sonnet_error(p.source,row.line,"PRJ requires its declared pins and an optional common-return node")
                reference=fileindex-2==count+1 ? nodemap[_file_integer(q[fileindex-1])] : 0
                terminals=[(nodemap[_file_integer(token)],reference) for token in q[2:count+1]]
                path=abspath(joinpath(dirname(p.source),q[fileindex]))
                callback=let path=path,provider=project_response
                    f->provider(path,f)
                end
                circuit_add_network!(circuit,terminals,callback;z0=50.)
            elseif haskey(definitions,kind)
                child=definitions[kind]
                length(q)==length(child.ports)+1 || _sonnet_error(p.source,row.line,"subnetwork terminal count mismatch")
                terminals=[nodemap[_file_integer(token)] for token in q[2:end]]
                callback=let child=child,provider=_definition_response
                    f->provider===nothing ? solve_planar_circuit(child,f).s : provider(child,f)
                end
                circuit_add_network!(circuit,terminals,callback;z0=child.z0)
            else
                _sonnet_error(p.source,row.line,"unsupported circuit statement $kind")
            end
        end
        definitions[name]=circuit; final=circuit; empty!(pending)
    end
    isempty(pending) || throw(ArgumentError("native circuit statements follow final network definition"))
    final===nothing && throw(ArgumentError("native circuit has no network definition"))
    return final
end

# A native free-space cover is a sheet of 376.73 ohms per square for every box
# mode, not an open half-space.
function _sonnet_termination(p,metal,freq,vars)
    length(metal)>=3 || throw(ArgumentError("incomplete box-cover material"))
    zs=sonnet_metal_zs(p,metal,freq;variables=vars,cover=true)
    iszero(zs) && return TERM_GND
    # Without surface current the tangential magnetic field vanishes.
    isfinite(zs) || return PlanarTerminator(TERM_PMC)
    return PlanarTerminator{ComplexF64}(TERM_SURFACE,zs,1+0im,1+0im)
end

function _sonnet_loss_transition(rdc,rs,what="SUP")
    rf=complex(rs,rs)
    if iszero(rdc)
            !iszero(rs) || throw(ArgumentError("$what RF impedance underflows"))
            rf
        else
            ratio=rs/rdc
            if ratio<.25
                # x*coth(x), x=(1+i)*ratio, has a finite DC limit even
                # when the ratio rounds to zero. Scale its leading imaginary
                # term separately so a finite tiny reactance is retained.
                rm,re=frexp(rs);dm,de=frexp(rdc)
                leading=ldexp((2/3)*rm*rm/dm,2re-de)
                fourth=ratio^4
                # Separating the even/odd coth series retains the small
                # imaginary component without cancellation in complex tanh.
                real_factor=evalpoly(fourth,(1.,4/45,-16/4725,88448/638512875,
                    -925952/162820783125,357603328/1531329465290625,
                    -1936294633472/201919571963756521875))
                imaginary_factor=evalpoly(fourth,(1.,-8/315,32/31185,-256/6081075,
                    22459904/12993098493375,-318189568/4482618980214375))
                complex(rdc*real_factor,leading*imaginary_factor)
            elseif ratio>20
                # The relative coth correction is below 2exp(-40), already
                # below Float64 precision. This also avoids tanh(Inf+iInf).
                rf
            else
                rf/tanh(complex(ratio,ratio))
            end
        end
end

function _sonnet_nat_entry(metal,index)
    # Lite reads NAT loss entries as literal numerics only: an absent field or
    # an unparseable token (variables included) warns and behaves as zero.
    index>length(metal) && return 0.
    entry=metal[index]
    _sonnet_ieq(entry,"INF") && return Inf
    value=tryparse(Float64,entry)
    return value===nothing || isnan(value) ? 0. : value
end

"""Native RES/SUP/SEN/NAT sheet impedance and NOR finite-thickness loss
interpolation. NOR's current ratio is I_top/I_bottom. Its zero-frequency
limit is 1/(sigma*t), and its RF limit is Zskin*(1+r^2)/(1+r)^2. Covers
carry one-sided current.
NOR supports absent/CDVY conductivity in S/m, RSVY resistivity in ohm
centimetres, and SRVY DC sheet resistance in ohms/square. These selectors
do not use primitive DIM RES units. Thickness uses project length units.
NAT is the Rdc/Rrf model: two literal numeric entries (variables do not
evaluate) giving the DC sheet resistance and the skin coefficient, joined
by the conductor-slab transition; trailing tokens are inert.
Other metal models reject rather than losing roughness/thickness/plating."""
function sonnet_metal_zs(p::SonnetProject,metal::AbstractVector{<:AbstractString},
        freq::Real;variables=Dict{String,Float64}(),cover::Bool=false)
    isfinite(freq) && freq>0 || throw(ArgumentError("metal impedance requires finite positive frequency"))
    freq=_circuit_stored_real(freq,"native metal frequency")
    length(metal)>=3 || throw(ArgumentError("incomplete native metal definition"))
    model=metal[3]; val(t)=sonnet_variable_value(p,t;variables=variables,freq=freq)
    if model=="RES"
        # Lite appends an inert thickness slot to generated RES rows;
        # verified inert under em -N on 18.53.
        length(metal)>=4 || throw(ArgumentError("RES requires one parameter"))
        r=val(metal[4]); r>=0 || throw(ArgumentError("negative sheet resistance"))
        return complex(r)
    elseif model=="SEN"
        length(metal)==4 || throw(ArgumentError("SEN requires DC reactance in ohms per square"))
        return im*val(metal[4])
    elseif model=="SFC"
        # SFC serializes the surface-loss record `SFC rdc xdc rrf` — the
        # same Rdc/Rrf planar transition plus a fixed surface reactance the
        # Surface via model uses for its tube wall (Lite 18.53 docs). em -N
        # accepts the record on sheet polygons and ignores trailing tokens.
        length(metal)>=6 || throw(ArgumentError("SFC requires rdc/xdc/rrf parameters"))
        rdc,xdc,rrf=val.(metal[4:6])
        rdc>=0 && rrf>=0 || throw(ArgumentError("negative SFC sheet resistance"))
        iszero(rrf) && return complex(rdc,xdc)
        zr=_sonnet_loss_transition(rdc,rrf*sqrt(freq),"SFC")
        return complex(real(zr),imag(zr)+xdc)
    elseif model=="SUP" || (model=="FREESPACE" && cover)
        # Generated SUP rows append an inert thickness slot as well.
        length(metal)>=7 || throw(ArgumentError("SUP requires four parameters"))
        rdc,rrf,xdc,ls=val.(metal[4:7])
        rdc>=0 && rrf>=0 || throw(ArgumentError("negative sheet resistance"))
        # Sonnet's general-loss Rdc/Rrf crossover is the conductor slab
        # reaction, with the DC and RF limits set independently.
        rs=rrf*sqrt(freq);rf=complex(rs,rs)
        zr=iszero(rrf) ? complex(rdc) : _sonnet_loss_transition(rdc,rs)
        # Evaluate kinetic pH reactance without an overflowing omega or an
        # underflowing SI inductance intermediate when the final result fits.
        lm,le=_circuit_omega_parts(freq,ls)
        lm,shift=frexp(lm*1e-12);le+=shift
        parts=(frexp(imag(zr)),frexp(xdc),(lm,le))
        exponent=maximum(m==0 ? typemin(Int) : e for (m,e) in parts)
        reactance=exponent==typemin(Int) ? 0. :
            ldexp(sum(ldexp(m,e-exponent) for (m,e) in parts if m!=0),exponent)
        zs=complex(real(zr),reactance)
        isfinite(zs) || throw(ArgumentError("SUP sheet impedance is not representable"))
        return zs
    elseif model=="NAT"
        # Lite's Rdc/Rrf model reads two literal numerics; an unparseable or
        # absent entry warns and behaves as zero, and trailing tokens are
        # inert. The signed-coth is rrf-sign symmetric and native probes track
        # the magnitude of a negative rdc within the parity gate, so the
        # entries are normalized to magnitudes like Lite's own response.
        rdc=abs(_sonnet_nat_entry(metal,4));rrf=abs(_sonnet_nat_entry(metal,5))
        (isfinite(rdc) && isfinite(rrf)) || return complex(Inf)
        iszero(rrf) && return complex(rdc)
        return _sonnet_loss_transition(rdc,rrf*sqrt(freq),"NAT")
    elseif model=="NOR"
        length(metal) in (6,7) || throw(ArgumentError("NOR loss/current-ratio/thickness with optional selector required"))
        # Lite matches selectors case-insensitively and treats an
        # unrecognized selector token as direct conductivity, consistent
        # with the verified VOL/ARR/dielectric behavior; a native record
        # with an unknown selector token is accepted, not a parse error.
        selector=length(metal)==7 ? (_sonnet_ieq(metal[7],"RSVY") ? "RSVY" :
            _sonnet_ieq(metal[7],"SRVY") ? "SRVY" : "CDVY") : "CDVY"
        loss=selector=="CDVY" && _sonnet_ieq(metal[4],"INF") ? Inf : val(metal[4])
        ratio,thickness=val.(metal[5:6]); thickness*=p.length_scale
        selector=="CDVY" && loss==Inf && ratio>=0 && thickness>=0 && return 0.0im
        loss>=0 && ratio>=0 && thickness>0 && isfinite(thickness) || throw(ArgumentError("invalid NOR material parameters"))
        # Exact native selector controls establish fixed S/m, ohm-cm and
        # ohms/square respectively, distinct from primitive DIM RES units.
        rho=selector=="RSVY" ? loss*.01 : selector=="SRVY" ? loss*thickness : 0.
        if selector!="CDVY"
            isfinite(rho) && rho>=0 || throw(ArgumentError("unrepresentable NOR resistivity"))
            iszero(loss) && return 0.0im
            rho>0 || throw(ArgumentError("NOR resistivity underflows"))
        end
        sigma=selector=="CDVY" ? loss : inv(rho)
        sigma>0 && isfinite(sigma) || throw(ArgumentError("unrepresentable NOR conductivity"))
        skin=planar_surface_zs(freq,sigma)
        gamma=sigma*skin
        # r and 1/r have identical face-current weights. Reciprocal scaling
        # preserves the finite one-face limit without r^2 overflow.
        weight_ratio=ratio>1 ? inv(ratio) : ratio
        k=cover ? 1. : (1+weight_ratio^2)/(1+weight_ratio)^2
        # Rautio--Demir equation 11 scales Rrf by the face-current weights,
        # retaining the full-thickness DC resistance in the slab crossover.
        x=k*gamma*thickness
        (isfinite(x) && !iszero(x)) ||
            return _planar_scaled_open_real_slab(freq,sigma,thickness,k*k)
        zs=if abs(x)<1e-4
            k*skin*(inv(x)+x/3-x^3/45)
        else
            q=exp(-x)
            k*skin*(1+q*q)/(1-q*q)
        end
        if !isfinite(zs)
            # k*Zskin*coth(k*gamma*t) is the open slab with permeability
            # k^2*mu0. Recover its finite DC limit when x or its reciprocal
            # leaves Float64 range, using the balanced slab evaluator.
            return _planar_scaled_open_real_slab(freq,sigma,thickness,k*k)
        end
        return zs
    end
    # VOL/ARR records are via metals: a sheet polygon referencing one is a
    # native parse rejection ("Material ID refers to the wrong material
    # type"), verified on Lite 18.53 for both ARR and VOL. A cover row keeps
    # the adapter message — Lite reads its fields into the cover model
    # instead of rejecting the record.
    !cover && model in ("VOL","ARR") &&
        throw(ArgumentError("native $model via metal on a sheet polygon is rejected by the native parser as the wrong material type"))
    throw(ArgumentError("native $model metal requires its dedicated material adapter"))
end

# Cells at the outline vertices of a cell region — the raster analogue
# of the native Vertices mesh fill applied to a merged bar-via outline.
# A grid vertex is a polygon corner unless its four incident cells form
# a straight (two adjacent), solid or empty pattern; a concave vertex
# marks the cell diagonally opposite the void.
function _planar_region_corner_cells(mask::BitMatrix)
    nx,ny=size(mask);result=falses(nx,ny)
    for j in 0:ny, i in 0:nx
        sw=i>=1 && j>=1 && mask[i,j]
        se=i<nx && j>=1 && mask[i+1,j]
        nw=i>=1 && j<ny && mask[i,j+1]
        ne=i<nx && j<ny && mask[i+1,j+1]
        cnt=sw+se+nw+ne
        if cnt==1 || (cnt==2 && ((sw&&ne)||(se&&nw)))
            sw && (result[i,j]=true);se && (result[i+1,j]=true)
            nw && (result[i,j+1]=true);ne && (result[i+1,j+1]=true)
        elseif cnt==3
            !sw && (result[i+1,j+1]=true);!se && (result[i,j+1]=true)
            !nw && (result[i+1,j]=true);!ne && (result[i,j]=true)
        end
    end
    return result
end

# Four-connected components of a cell mask, returned as new masks.
function _planar_region_components(mask::BitMatrix)
    seen=falses(size(mask));comps=BitMatrix[]
    for index in findall(mask)
        seen[index] && continue
        comp=falses(size(mask));todo=[index];seen[index]=true
        while !isempty(todo)
            cell=pop!(todo);comp[cell]=true
            for offset in ((1,0),(-1,0),(0,1),(0,-1))
                n=cell+CartesianIndex(offset)
                checkbounds(Bool,mask,n) || continue
                (mask[n] && !seen[n]) || continue
                seen[n]=true;push!(todo,n)
            end
        end
        push!(comps,comp)
    end
    return comps
end

# Ordered lattice outline of a simply-connected cell region with
# collinear runs collapsed, or nothing when the topology is pinched or
# holed.  Boundary edges are oriented with the interior on the right,
# so a simply-connected region yields exactly one closed walk.
function _planar_region_outline(mask::BitMatrix)
    nx,ny=size(mask)
    edges=Dict{Tuple{Int,Int},Tuple{Int,Int}}();ambiguous=false
    function put(a,b)
        haskey(edges,a) ? (ambiguous=true) : (edges[a]=b)
    end
    for j in 1:ny, i in 1:nx
        mask[i,j] || continue
        (j==ny || !mask[i,j+1]) && put((i-1,j),(i,j))
        (i==nx || !mask[i+1,j]) && put((i,j),(i,j-1))
        (j==1 || !mask[i,j-1]) && put((i,j-1),(i-1,j-1))
        (i==1 || !mask[i-1,j]) && put((i-1,j-1),(i-1,j))
    end
    (ambiguous || isempty(edges)) && return nothing
    start=first(edges).first;v=start;path=[v]
    while true
        v=get(edges,v,nothing)
        v===nothing && return nothing
        v==start && break
        push!(path,v)
        length(path)>length(edges) && return nothing
    end
    length(path)==length(edges) || return nothing
    N=length(path);out=Tuple{Int,Int}[]
    for k in 1:N
        a=path[mod1(k-1,N)];b=path[k];c=path[mod1(k+1,N)]
        (b[1]-a[1],b[2]-a[2])==(c[1]-b[1],c[2]-b[2]) || push!(out,b)
    end
    return out
end

# Native merges adjacent bar vias into one wider via which is then
# modeled with the Vertices mesh fill ("Simplifying Bar Vias in the
# Analysis Engine").  BAR polygons sharing their endpoint span group by
# raster connectivity; each connected component meshes as the outline
# corners of its union.  Uniform-material components evaluate one loss
# model on the merged outline — constant-RPV metals instead sum per-via
# conductances since the merged column must preserve the parallel DC
# resistance.  Mixed-material components and unmergeable unions keep
# their per-polygon fills.  Returns poly.id => (mask, sigma); open
# members are recorded through masks/open_via_polygons like other vias.
function _sonnet_bar_resolve(p,grid,stack,freq,variables,bar_pending,masks,open_via_polygons)
    nx,ny=grid.nx,grid.ny
    resolved=Dict{Int,Tuple{BitMatrix,Any}}()
    byspan=Dict{Tuple{Int,Int},Vector{Int}}()
    # A hollow nonrectangular VOL evaluation reserves wide workspace per
    # vertex in _sonnet_volume_polygon_workspace; a merged outline longer
    # than any input polygon would exceed that reservation, so such
    # unions stay as separate per-polygon groups.
    peak_vertices=0
    for q in p.polygons
        (q.kind===:via && 0<=q.material<length(p.metals)) || continue
        m=p.metals[q.material+1]
        if length(m)>=5 && m[3]=="VOL" && !_sonnet_via_rpv(m) &&
                m[5]!="SOLID" && !_sonnet_volume_rectangle(q.vertices)
            peak_vertices=max(peak_vertices,size(q.vertices,2))
        end
    end
    members=[(;poly,lo,hi,footprint,
        corners0=_planar_region_corner_cells(footprint)) for (poly,lo,hi,footprint) in bar_pending]
    singles=Dict{Int,Tuple{BitMatrix,Any}}()
    for (m,member) in enumerate(members)
        sigma0=_sonnet_via_sigma(p,member.poly,grid,stack,member.corners0,freq,variables)
        singles[member.poly.id]=(member.corners0,sigma0)
        if iszero(sigma0)
            push!(open_via_polygons,member.poly.id)
            masks[member.poly.id]=member.corners0
        else
            push!(get!(()->Int[],byspan,(member.lo,member.hi)),m)
        end
    end
    for member_ids in values(byspan)
        union=falses(nx,ny)
        for m in member_ids
            union .|= members[m].footprint
        end
        for comp in _planar_region_components(union)
            ids=[m for m in member_ids if any(members[m].footprint .& comp)]
            mats=unique(members[m].poly.material for m in ids)
            merged=false;corners=falses(nx,ny);sigma=nothing
            # A lone bar has no merge partner — it keeps its own polygon's
            # Vertices fill and vertex-exact loss like any other via.
            if length(ids)>1 && length(mats)==1
                corners=_planar_region_corner_cells(comp)
                material=mats[1]
                if material==-1
                    sigma=Inf;merged=true
                elseif _sonnet_via_rpv(p.metals[material+1])
                    sigma=sum(_sonnet_via_sigma(p,members[m].poly,grid,stack,corners,
                        freq,variables) for m in ids)
                    merged=true
                else
                    outline=_planar_region_outline(comp)
                    if outline!==nothing
                        merged_vertices=mapreduce(v->[v[1]*grid.dx;v[2]*grid.dy;;],hcat,outline)
                        hollow_vol=length(p.metals[material+1])>=5 &&
                            p.metals[material+1][3]=="VOL" &&
                            p.metals[material+1][5]!="SOLID" &&
                            !_sonnet_volume_rectangle(merged_vertices)
                        if !hollow_vol || size(merged_vertices,2)<=peak_vertices
                            rep=members[ids[1]].poly
                            merged_poly=SonnetPolygon(:via,rep.level,material,rep.id,
                                merged_vertices,rep.target,rep.technology,
                                rep.technology_mode,rep.flags)
                            sigma=_sonnet_via_sigma(p,merged_poly,grid,stack,corners,freq,variables)
                            merged=true
                        end
                    end
                end
            end
            if merged && !iszero(sigma)
                for m in ids
                    resolved[members[m].poly.id]=(corners,sigma)
                end
            else
                for m in ids
                    id=members[m].poly.id
                    resolved[id]=singles[id]
                    iszero(resolved[id][2]) && push!(open_via_polygons,id)
                end
            end
        end
    end
    return resolved
end

function _planar_via_mesh_mask(mask::BitMatrix,vertices,grid,mode::Symbol)
    mode==:full && return copy(mask)
    result=falses(size(mask))
    nx,ny=size(mask)
    if mode==:ring
        for j in 1:ny,i in 1:nx
            result[i,j]=mask[i,j] && (i==1 || j==1 || i==nx || j==ny ||
                !mask[i-1,j] || !mask[i+1,j] || !mask[i,j-1] || !mask[i,j+1])
        end
    elseif mode==:center
        center=(minimum(vertices;dims=2)+maximum(vertices;dims=2))/2
        i=clamp(floor(Int,center[1]/grid.dx)+1,1,nx)
        j=clamp(floor(Int,center[2]/grid.dy)+1,1,ny)
        mask[i,j] || throw(ArgumentError("via bounding-box center lies outside its raster footprint"))
        result[i,j]=true
    elseif mode==:vertices
        for v in eachcol(vertices)
            ci=floor(Int,v[1]/grid.dx);cj=floor(Int,v[2]/grid.dy)
            candidates=[CartesianIndex(i,j) for j in max(1,cj):min(ny,cj+1),
                i in max(1,ci):min(nx,ci+1) if mask[i,j]]
            isempty(candidates) && throw(ArgumentError("via vertex vanished on the selected grid"))
            distances=[((q[1]-.5)*grid.dx-v[1])^2+((q[2]-.5)*grid.dy-v[2])^2 for q in candidates]
            result[candidates[argmin(distances)]]=true
        end
    else
        throw(ArgumentError("via $mode meshing requires its dedicated current/geometry adapter"))
    end
    return result
end

# VOL SOLID uses the complete polygon area and an equivalent wall
# in its bounding rectangle. Separate native aspect/frequency/conductivity
# controls qualify this constitutive response. Rectangular hollow walls
# use exact cross-section loss; other wall shapes and horizontal via-pad
# loss require their own geometry/material adapters.
function _sonnet_volume_product(numerators,denominators;exponent::Int=0)
    any(iszero,numerators) && return 0.0
    mantissa=1.0
    for value in numerators
        m,e=frexp(value);mantissa*=m;exponent+=e
    end
    for value in denominators
        m,e=frexp(value);mantissa/=m;exponent-=e
    end
    return ldexp(mantissa,exponent)
end

# Translate to a local origin before the shoelace sum. Absolute products
# lose physical area when small vias lie far from the box origin.
function _sonnet_volume_polygon_area(vertices)
    x0,y0=vertices[1,1],vertices[2,1]
    return abs(sum((vertices[1,k]-x0)*(vertices[2,mod1(k+1,size(vertices,2))]-y0)-
        (vertices[1,mod1(k+1,size(vertices,2))]-x0)*(vertices[2,k]-y0)
        for k in axes(vertices,2)))/2
end

function _sonnet_volume_wall_depth(area,fill,width,height,rectangle::Bool=false)
    # A verified rectangular polygon fills its bounding box exactly;
    # preserve that identity before the square-root depth formula.
    fraction=rectangle ? fill : _sonnet_volume_product((area,fill),(width,height))
    fraction=min(fraction,1.0)
    shorter,longer=minmax(width,height);aspect=shorter/longer
    return shorter*(fraction/(1+aspect+sqrt((1-aspect)^2+4aspect*(1-fraction))))
end

function _sonnet_volume_sigma_wide(sigma,freq,area,percent,width,breadth,mesh_area;
        resistivity::Bool=false,sheet_resistance::Bool=false,declared_wall=nothing,rectangle::Bool=false,what="VOL")
    return setprecision(BigFloat,max(4096,precision(BigFloat))) do
        s,f,a,pct,w,b,am=BigFloat.((sigma,freq,area,percent,width,breadth,mesh_area))
        rectangle && (a=w*b)
        resistivity && (s=100/s)
        phi=pct/100
        shorter,longer=minmax(w,b);aspect=shorter/longer
        fraction=rectangle ? phi : min(a*phi/(w*b),one(BigFloat))
        depth=shorter*(fraction/(1+aspect+sqrt((1-aspect)^2+4aspect*(1-fraction))))
        sheet_resistance && (s=inv(s*(declared_wall===nothing ? depth : BigFloat(declared_wall))))
        rdc=one(BigFloat)
        rs=depth*sqrt(BigFloat(pi)*BigFloat(_MU0)*f*s)
        impedance=_sonnet_loss_transition(rdc,rs,what)
        exact=(s*phi*a/am)/impedance;stored=ComplexF64(exact)
        isfinite(stored) && real(stored)>=0 && !iszero(stored) &&
            (iszero(real(exact)) || !iszero(real(stored))) &&
            (iszero(imag(exact)) || !iszero(imag(stored))) ||
            throw(ArgumentError("native $what effective conductivity is unrepresentable"))
        return stored
    end
end

# Exact axis-aligned rectangular boundaries are handled without the general
# polygon tube-formula path.
function _sonnet_volume_rectangle(vertices)
    xmin,xmax=extrema(@view vertices[1,:]);ymin,ymax=extrema(@view vertices[2,:])
    for k in axes(vertices,2)
        x,y=vertices[1,k],vertices[2,k]
        (x==xmin || x==xmax || y==ymin || y==ymax) || return false
        next=mod1(k+1,size(vertices,2))
        (x==vertices[1,next] || y==vertices[2,next]) || return false
    end
    return true
end

function _sonnet_volume_hollow_percent(wall,unit,width,breadth)
    thickness=wall*unit
    isfinite(thickness) && thickness>=floatmin(Float64) || return nothing
    thickness>=min(width,breadth)/2 && return 100.0
    u=thickness/width;v=thickness/breadth
    percent=100*(2u+2v-4u*v)
    isfinite(percent) && percent>0 || return nothing
    return percent
end

function _sonnet_volume_hollow_wide(loss,freq,area,wall,unit,width,breadth,mesh_area;
        resistivity=false,sheet_resistance=false,rectangle::Bool=false)
    setprecision(BigFloat,max(4096,precision(BigFloat))) do
        w,b,t=BigFloat(width),BigFloat(breadth),BigFloat(wall)*BigFloat(unit)
        declared=t
        t=min(t,min(w,b)/2)
        percent=100*(2t*(w+b-2t)/(w*b))
        _sonnet_volume_sigma_wide(loss,freq,area,percent,width,breadth,mesh_area;
            resistivity,sheet_resistance,declared_wall=declared,rectangle)
    end
end

# Simple-boundary check shared by the hollow wall paths; the wall's own
# topology is resolved algebraically without constructing the inset.
function _sonnet_volume_simple_wall(vertices,nvertices)
    for i in 1:nvertices, j in i+1:nvertices
        (j==i+1 || (i==1 && j==nvertices)) && continue
        next_i=mod1(i+1,nvertices);next_j=mod1(j+1,nvertices)
        ax,ay=vertices[1,i],vertices[2,i]
        bx,by=vertices[1,next_i],vertices[2,next_i]
        cx,cy=vertices[1,j],vertices[2,j]
        dx,dy=vertices[1,next_j],vertices[2,next_j]
        max(min(ax,bx),min(cx,dx))<=min(max(ax,bx),max(cx,dx)) &&
            max(min(ay,by),min(cy,dy))<=min(max(ay,by),max(cy,dy)) || continue
        a=(bx-ax)*(cy-ay)-(by-ay)*(cx-ax)
        b=(bx-ax)*(dy-ay)-(by-ay)*(dx-ax)
        ((a<=0 && b>=0)||(a>=0 && b<=0)) || continue
        c=(dx-cx)*(ay-cy)-(dy-cy)*(ax-cx)
        d=(dx-cx)*(by-cy)-(dy-cy)*(bx-cx)
        ((c<=0 && d>=0)||(c>=0 && d<=0)) && return false
    end
    return true
end

# Return nothing when rounded geometry cannot certify the thin-wall domain.
# The wide path then evaluates the original vertices, wall, units and loss.
function _sonnet_volume_simple_wall_fast(vertices,nvertices,tolerance)
    for i in 1:nvertices, j in i+1:nvertices
        (j==i+1 || (i==1 && j==nvertices)) && continue
        next_i=mod1(i+1,nvertices);next_j=mod1(j+1,nvertices)
        ax,ay=vertices[1,i],vertices[2,i];bx,by=vertices[1,next_i],vertices[2,next_i]
        cx,cy=vertices[1,j],vertices[2,j];dx,dy=vertices[1,next_j],vertices[2,next_j]
        (max(min(ax,bx),min(cx,dx))-min(max(ax,bx),max(cx,dx))>2tolerance ||
            max(min(ay,by),min(cy,dy))-min(max(ay,by),max(cy,dy))>2tolerance) && continue
        a=(bx-ax)*(cy-ay)-(by-ay)*(cx-ax)
        b=(bx-ax)*(dy-ay)-(by-ay)*(dx-ax)
        all(abs(x)>64tolerance for x in (a,b)) || return nothing
        signbit(a)==signbit(b) && continue
        c=(dx-cx)*(ay-cy)-(dy-cy)*(ax-cx)
        d=(dx-cx)*(by-cy)-(dy-cy)*(bx-cx)
        all(abs(x)>64tolerance for x in (c,d)) || return nothing
        signbit(c)==signbit(d) && continue
        return nothing
    end
    return true
end

function _sonnet_volume_polygon_sigma_fast(p,poly,grid,mask,freq,loss,wall,selector)
    source=poly.vertices;nvertices=size(source,2)
    source[1,1]==source[1,end] && source[2,1]==source[2,end] && (nvertices-=1)
    3<=nvertices<=64 || return nothing
    xmin,xmax=extrema(@view source[1,:]);ymin,ymax=extrema(@view source[2,:])
    scale=max(xmax-xmin,ymax-ymin)
    isfinite(scale) && scale>=floatmin(Float64) || return nothing
    thickness=wall*p.length_scale
    isfinite(thickness) && thickness>=floatmin(Float64) || return nothing
    t=thickness/scale;tolerance=512eps(Float64)*nvertices
    isfinite(t) && t>tolerance || return nothing
    conductivity=selector=="RSVY" ? _sonnet_volume_product((100.,),(loss,)) :
        selector=="SRVY" ? _sonnet_volume_product((1.,),(loss,wall,p.length_scale)) : loss
    isfinite(conductivity) && conductivity>=floatmin(Float64) || return nothing
    vertices=Matrix{Float64}(undef,2,nvertices)
    for k in 1:nvertices
        vertices[1,k]=(source[1,k]-source[1,1])/scale
        vertices[2,k]=(source[2,k]-source[2,1])/scale
    end
    _sonnet_volume_simple_wall_fast(vertices,nvertices,tolerance)===true || return nothing
    signed=0.0;magnitude=0.0
    for k in 1:nvertices
        next=mod1(k+1,nvertices)
        a=vertices[1,k]*vertices[2,next];b=vertices[1,next]*vertices[2,k]
        signed+=a-b;magnitude+=abs(a)+abs(b)
    end
    abs(signed)>64tolerance*max(magnitude,1.0) || return nothing
    orientation=sign(signed);area=abs(signed)/2
    lengths=Vector{Float64}(undef,nvertices);corners=Vector{Float64}(undef,nvertices)
    for k in 1:nvertices
        previous=mod1(k-1,nvertices);following=mod1(k+1,nvertices)
        ax=vertices[1,k]-vertices[1,previous];ay=vertices[2,k]-vertices[2,previous]
        bx=vertices[1,following]-vertices[1,k];by=vertices[2,following]-vertices[2,k]
        la=hypot(ax,ay);lb=hypot(bx,by)
        la>sqrt(eps(Float64)) && lb>sqrt(eps(Float64)) || return nothing
        ax/=la;ay/=la;bx/=lb;by/=lb
        cosine=ax*bx+ay*by;sine=orientation*(ax*by-ay*bx)
        denominator=1+cosine
        denominator>=.125 || return nothing
        lengths[k]=lb;corners[k]=sine/denominator
    end
    # Lite evaluates the tube formula algebraically while any offset edge
    # survives: neck closure and other nonlocal topology changes still use
    # t·(P−t·Σcot(θ/2)). When every edge is consumed the remnant is empty and
    # the via is fully plated — the cross-section saturates at the footprint
    # area (verified 18.53; fixtures/native_volume_sheet_topology).
    # Reflex vertices join the offset edges with an arc instead of trimming
    # them, so only convex corner terms shorten a surviving segment.
    alive=false;dead=true
    for k in 1:nvertices
        remaining=lengths[k]-t*(max(corners[k],0.)+max(corners[mod1(k+1,nvertices)],0.))
        remaining>64tolerance && (alive=true)
        remaining<-64tolerance || (dead=false)
    end
    alive || dead || return nothing
    metal_area=dead ? area : min(t*(sum(lengths)-t*sum(corners)),area)
    metal_area>64tolerance || return nothing
    q=_sonnet_volume_product((thickness,sqrt(pi*_MU0),sqrt(freq),sqrt(conductivity)),())
    isfinite(q) && q>=floatmin(Float64) || return nothing
    transition=_sonnet_loss_transition(1.0,q,"VOL")
    isfinite(transition) && !_planar_metal_subnormal(transition) &&
        !iszero(real(transition)) && !iszero(imag(transition)) || return nothing
    rm,re=frexp(real(transition));im,ie=frexp(imag(transition));exponent=max(re,ie)
    denominator=ldexp(rm,re-exponent)^2+ldexp(im,ie-exponent)^2
    mesh_count=count(mask)
    real_sigma=_sonnet_volume_product((conductivity,metal_area,scale,scale,rm),
        (Float64(mesh_count),grid.dx,grid.dy,denominator);exponent=re-2exponent)
    imag_sigma=-_sonnet_volume_product((conductivity,metal_area,scale,scale,im),
        (Float64(mesh_count),grid.dx,grid.dy,denominator);exponent=ie-2exponent)
    stored=complex(real_sigma,imag_sigma)
    isfinite(stored) && real(stored)>0 && !iszero(imag(stored)) &&
        !_planar_metal_subnormal(stored) || return nothing
    return stored
end

function _sonnet_volume_polygon_sigma(p,poly,grid,stack,mask,freq,loss,wall,selector)
    fast=_sonnet_volume_polygon_sigma_fast(p,poly,grid,mask,freq,loss,wall,selector)
    fast===nothing || return fast
    return _sonnet_volume_polygon_sigma_wide(p,poly,grid,stack,mask,freq,loss,wall,selector)
end

function _sonnet_volume_polygon_sigma_wide(p,poly,grid,stack,mask,freq,loss,wall,selector)
    return setprecision(BigFloat,max(4096,precision(BigFloat))) do
        vertices=BigFloat.(poly.vertices)
        nvertices=size(vertices,2)
        vertices[:,1]==vertices[:,end] && (nvertices-=1)
        nvertices>=3 || throw(ArgumentError("native hollow VOL polygon needs three distinct vertices"))
        _sonnet_volume_simple_wall(vertices,nvertices) ||
            throw(ArgumentError("native hollow VOL polygon has a crossing or touching boundary"))
        signed=sum(vertices[1,k]*vertices[2,mod1(k+1,nvertices)]-vertices[1,mod1(k+1,nvertices)]*vertices[2,k] for k in 1:nvertices)
        orientation=sign(signed);area=abs(signed)/2
        area>0 || throw(ArgumentError("native hollow VOL polygon has zero area"))
        lengths=Vector{BigFloat}(undef,nvertices);corners=Vector{BigFloat}(undef,nvertices)
        thickness=BigFloat(wall)*BigFloat(p.length_scale)
        for k in 1:nvertices
            previous=mod1(k-1,nvertices);following=mod1(k+1,nvertices)
            ax=vertices[1,k]-vertices[1,previous];ay=vertices[2,k]-vertices[2,previous]
            bx=vertices[1,following]-vertices[1,k];by=vertices[2,following]-vertices[2,k]
            la=hypot(ax,ay);lb=hypot(bx,by)
            la>0 && lb>0 || throw(ArgumentError("native hollow VOL contains a repeated vertex"))
            cosine=(ax*bx+ay*by)/(la*lb);sine=orientation*(ax*by-ay*bx)/(la*lb)
            denominator=1+cosine
            denominator>0 || throw(ArgumentError("native hollow VOL has a reversing boundary"))
            lengths[k]=lb;corners[k]=sine/denominator
        end
        # Lite evaluates the tube formula algebraically while any offset edge
        # survives; once every edge is consumed the remnant is empty and the
        # via is fully plated, saturating the cross-section at the footprint
        # area (verified 18.53; fixtures/native_volume_sheet_topology).
        alive=any(k->lengths[k]-thickness*(max(corners[k],zero(BigFloat))+
            max(corners[mod1(k+1,nvertices)],zero(BigFloat)))>0,1:nvertices)
        tube=thickness*(sum(lengths)-thickness*sum(corners))
        metal_area=alive && tube>0 ? min(tube,area) : area
        conductivity=selector=="RSVY" ? BigFloat(100)/BigFloat(loss) :
            selector=="SRVY" ? inv(BigFloat(loss)*thickness) : BigFloat(loss)
        mesh=BigFloat(count(mask))*BigFloat(grid.dx)*BigFloat(grid.dy)
        q=thickness*sqrt(BigFloat(pi)*BigFloat(_MU0)*BigFloat(freq)*conductivity)
        transition=_sonnet_loss_transition(one(BigFloat),q,"VOL")
        exact=conductivity*metal_area/(mesh*transition);stored=ComplexF64(exact)
        isfinite(stored) && real(stored)>0 && !iszero(stored) &&
            (iszero(real(exact)) || !iszero(real(stored))) &&
            (iszero(imag(exact)) || !iszero(imag(stored))) ||
            throw(ArgumentError("native hollow VOL effective conductivity is unrepresentable"))
        return stored
    end
end

# Evaluate cold wide recovery only when required; no captured hot-path closure.
function _sonnet_volume_sigma_fallback(sigma,loss,freq,area,percent,width,breadth,mesh_area,wall,unit,selector,solid,rectangle::Bool=false)::ComplexF64
    if selector=="SRVY"
        return solid ? _sonnet_volume_sigma_wide(loss,freq,area,percent,width,breadth,mesh_area;sheet_resistance=true,rectangle) :
            _sonnet_volume_hollow_wide(loss,freq,area,wall,unit,width,breadth,mesh_area;sheet_resistance=true,rectangle)
    end
    return _sonnet_volume_sigma_wide(sigma,freq,area,percent,width,breadth,mesh_area;rectangle)
end

# The array model is the volume model with the conducting cross-section
# declared directly as a fill-factor percentage of the polygon area instead
# of a hollow wall thickness. The record's sixth field is polymorphic:
# RPV selects the resistance-per-via path, a loss selector names the loss
# field's units, and anything else is translator spacing/density data that
# the engine warns on, defaults, and ignores (verified on 18.53-Lite).
# SRVY is anomalous here: Lite converts the record to a fixed 3.72e7 S/m
# conductivity regardless of the entered loss, fill, or via geometry.
# Endpoint pads are generated films of the same converted conductivity at
# the via height: a zero-conductivity record is completely inert, an
# infinite-conductivity one leaves perfect-conductor pads.
function _sonnet_array_sigma(p,poly,grid,stack,mask,freq,vars)
    metal=p.metals[poly.material+1]
    length(metal)>=5 || throw(ArgumentError("ARR requires loss and fill-factor fields"))
    selector=length(metal)>=6 ? (_sonnet_ieq(metal[6],"RSVY") ? "RSVY" :
        _sonnet_ieq(metal[6],"SRVY") ? "SRVY" : "CDVY") : "CDVY"
    val(t)=sonnet_variable_value(p,t;variables=vars,freq=freq)
    loss=_sonnet_ieq(metal[4],"INF") ? Inf : val(metal[4])
    percent=val(metal[5])
    (isfinite(percent) && 0<percent<=100) ||
        throw(ArgumentError("ARR requires a fill factor in (0,100] percent"))
    # Lite converts an ARR sheet-resistance record to a fixed conductivity
    # independent of the entered loss: every finite value, zero and
    # negatives included, maps to 3.72e7 S/m, while INF still selects a
    # perfect conductor (verified on 18.53-Lite; fixtures/native_arr_srvy).
    # Under the other selectors the loss value itself must be nonnegative.
    selector=="SRVY" || loss>=0 ||
        throw(ArgumentError("ARR requires nonnegative loss"))
    sigma=selector=="SRVY" ? (isinf(loss) ? Inf : 3.72e7) :
        selector=="RSVY" ? _sonnet_volume_product((100.,),(loss,)) : loss
    isinf(sigma) && return Inf
    # Zero conductivity is a perfect insulator: Lite runs the polygon as a
    # fully inert record — bit-equivalent to the via being absent, with no
    # axial element and no generated endpoint pads (verified on Lite 18.53
    # in test/fixtures/native_arr_open_via). Callers skip the polygon
    # entirely on a zero return.
    iszero(sigma) && return 0.
    rectangle=_sonnet_volume_rectangle(poly.vertices)
    vertices=poly.vertices
    area=_sonnet_volume_polygon_area(vertices)
    xmin,xmax=extrema(@view vertices[1,:]);ymin,ymax=extrema(@view vertices[2,:])
    width=xmax-xmin;breadth=ymax-ymin
    layers=length(stack.layers)
    target=poly.target=="GND" ? layers-1 : poly.target=="TOP" ? -1 : _file_integer(poly.target)
    lo,hi=minmax(poly.level,target)
    height=sum(real(stack.layers[layers-lev].thickness) for lev in lo+1:hi)
    mesh_area=count(mask)*grid.dx*grid.dy
    all(x->isfinite(x) && x>0,(area,width,breadth,height,mesh_area)) ||
        throw(ArgumentError("native ARR needs representable positive physical height and cross-sectional areas"))
    if !(isfinite(sigma) && sigma>0)
        selector=="RSVY" && loss>0 ||
            throw(ArgumentError("native ARR conductivity is unrepresentable"))
        return _sonnet_volume_sigma_wide(loss,freq,area,percent,width,breadth,mesh_area;
            resistivity=true,rectangle,what="ARR")
    end
    # The wide-precision fallbacks take the raw loss field and a resistivity
    # flag; under SRVY the converted fixed conductivity is what they must
    # see, since the entered value carries no meaning once selected.
    wide_loss=selector=="SRVY" ? sigma : loss
    wide_resist=selector=="RSVY"
    fill=percent/100
    depth=_sonnet_volume_wall_depth(area,fill,width,breadth,rectangle)
    rdc=1.0
    rs=_sonnet_volume_product((depth,sqrt(pi*_MU0),sqrt(freq),sqrt(sigma)),())
    all(isfinite,(rdc,rs,depth)) && depth>0 ||
        return _sonnet_volume_sigma_wide(wide_loss,freq,area,percent,width,breadth,mesh_area;
            resistivity=wide_resist,rectangle,what="ARR")
    impedance=_sonnet_loss_transition(rdc,rs,"ARR")
    isfinite(impedance) && !iszero(real(impedance)) && !iszero(imag(impedance)) &&
        !_planar_metal_subnormal(impedance) ||
        return _sonnet_volume_sigma_wide(wide_loss,freq,area,percent,width,breadth,mesh_area;
            resistivity=wide_resist,rectangle,what="ARR")
    rm,re=frexp(real(impedance));xm,xe=frexp(imag(impedance));e=max(re,xe)
    denominator=ldexp(rm,re-e)^2+ldexp(xm,xe-e)^2
    real_sigma=_sonnet_volume_product((sigma,fill,area,rm),(mesh_area,denominator);exponent=re-2e)
    imag_sigma=-_sonnet_volume_product((sigma,fill,area,xm),(mesh_area,denominator);exponent=xe-2e)
    stored=complex(real_sigma,imag_sigma)
    isfinite(stored) && real(stored)>0 && !iszero(imag(stored)) ||
        return _sonnet_volume_sigma_wide(wide_loss,freq,area,percent,width,breadth,mesh_area;
            resistivity=wide_resist,rectangle,what="ARR")
    return stored
end

function _sonnet_volume_sigma(p,poly,grid,stack,mask,freq,vars)
    metal=p.metals[poly.material+1]
    solid=length(metal)>=5 && metal[5]=="SOLID"
    length(metal) in (solid ? (6,7) : (5,6)) || throw(ArgumentError("unsupported native VOL conductivity fields"))
    # Lite matches loss selectors case-insensitively and treats any
    # unrecognized token in the selector slot as direct conductivity
    # (verified on 18.53: VOL ... X is bit-identical to VOL ... CDVY).
    selector=length(metal)==(solid ? 7 : 6) ? (_sonnet_ieq(metal[end],"RSVY") ? "RSVY" :
        _sonnet_ieq(metal[end],"SRVY") ? "SRVY" : "CDVY") : "CDVY"
    val(t)=sonnet_variable_value(p,t;variables=vars,freq=freq)
    loss=selector=="CDVY" && _sonnet_ieq(metal[4],"INF") ? Inf : val(metal[4])
    # A SOLID record retains an inactive wall-thickness field. Validate
    # its domain while the complete polygon determines the physical area.
    wall=val(metal[solid ? 6 : 5]);percent=100.0
    isfinite(wall) && (solid ? wall>=0 : wall>0) && loss>=0 ||
        throw(ArgumentError("VOL requires nonnegative loss and a positive hollow wall thickness"))

    (selector=="CDVY" && loss==Inf) || (selector in ("RSVY","SRVY") && iszero(loss)) ? (return Inf) : nothing
    rectangle=_sonnet_volume_rectangle(poly.vertices)
    !solid && !rectangle &&
        return _sonnet_volume_polygon_sigma(p,poly,grid,stack,mask,freq,loss,wall,selector)
    sheet_resistance=selector=="SRVY"
    sigma=selector=="CDVY" ? loss : sheet_resistance ? 0.0 : _sonnet_volume_product((100.,),(loss,))
    (isfinite(sigma) && sigma>0) || (selector=="RSVY" && loss>0) || sheet_resistance ||
        throw(ArgumentError("native VOL conductivity is unrepresentable"))
    vertices=poly.vertices
    area=_sonnet_volume_polygon_area(vertices)
    xmin,xmax=extrema(@view vertices[1,:]);ymin,ymax=extrema(@view vertices[2,:])
    width=xmax-xmin;breadth=ymax-ymin
    layers=length(stack.layers)
    target=poly.target=="GND" ? layers-1 : poly.target=="TOP" ? -1 : _file_integer(poly.target)
    lo,hi=minmax(poly.level,target)
    height=sum(real(stack.layers[layers-lev].thickness) for lev in lo+1:hi)
    mesh_area=count(mask)*grid.dx*grid.dy
    all(x->isfinite(x) && x>0,(area,width,breadth,height,mesh_area)) ||
        throw(ArgumentError("native VOL needs representable positive physical height and cross-sectional areas"))
    if !solid
        percent=_sonnet_volume_hollow_percent(wall,p.length_scale,width,breadth)
        percent===nothing && return _sonnet_volume_hollow_wide(loss,freq,area,wall,p.length_scale,width,breadth,mesh_area;
            resistivity=selector=="RSVY",sheet_resistance,rectangle)
    end
    fill=percent/100
    if sheet_resistance
        depth=solid ? _sonnet_volume_wall_depth(area,fill,width,breadth,rectangle) : wall*p.length_scale
        sigma=solid ? _sonnet_volume_product((1.,),(loss,depth)) :
            _sonnet_volume_product((1.,),(loss,wall,p.length_scale))
    end
    # Preserve the original sheet/volume resistivity before reciprocal or SI products.
    if !(isfinite(sigma) && sigma>0)
        return sheet_resistance ? _sonnet_volume_sigma_fallback(sigma,loss,freq,area,percent,width,breadth,mesh_area,wall,p.length_scale,selector,solid,rectangle) :
            _sonnet_volume_sigma_wide(loss,freq,area,percent,width,breadth,mesh_area;resistivity=true,rectangle)
    end
    # Cancel physical height before forming the normalized slab transition.
    # This also avoids unnecessary large/small total-resistance intermediates.
    depth=_sonnet_volume_wall_depth(area,fill,width,breadth,rectangle)
    rdc=1.0
    rs=_sonnet_volume_product((depth,sqrt(pi*_MU0),sqrt(freq),sqrt(sigma)),())
    all(isfinite,(rdc,rs,depth)) && depth>0 || return _sonnet_volume_sigma_fallback(sigma,loss,freq,area,percent,width,breadth,mesh_area,wall,p.length_scale,selector,solid,rectangle)
    impedance=_sonnet_loss_transition(rdc,rs,"VOL")
    isfinite(impedance) && !iszero(real(impedance)) && !iszero(imag(impedance)) &&
        !_planar_metal_subnormal(impedance) || return _sonnet_volume_sigma_fallback(sigma,loss,freq,area,percent,width,breadth,mesh_area,wall,p.length_scale,selector,solid,rectangle)
    rm,re=frexp(real(impedance));im,ie=frexp(imag(impedance));e=max(re,ie)
    denominator=ldexp(rm,re-e)^2+ldexp(im,ie-e)^2
    real_sigma=_sonnet_volume_product((sigma,fill,area,rm),(mesh_area,denominator);exponent=re-2e)
    imag_sigma=-_sonnet_volume_product((sigma,fill,area,im),(mesh_area,denominator);exponent=ie-2e)
    stored=complex(real_sigma,imag_sigma)
    isfinite(stored) && real(stored)>0 && !iszero(imag(stored)) || return _sonnet_volume_sigma_fallback(sigma,loss,freq,area,percent,width,breadth,mesh_area,wall,p.length_scale,selector,solid,rectangle)
    return stored
end

# RPV selects constant-resistance loss. For ARR it is meaningful only in
# the polymorphic sixth field; later matches are failed density entries.
# Scanning loss fields rather than the whole record also skips a metal
# whose quoted name happens to read RPV.
function _sonnet_via_rpv(metal)
    length(metal)>=4 || return false
    metal[3]=="ARR" && return length(metal)>=6 && metal[6]=="RPV"
    return any(==("RPV"),Iterators.drop(metal,3))
end

function _sonnet_volume_polygon_workspace(p)
    peak_vertices=0;needs_wide=false
    for poly in p.polygons
        poly.kind===:via && 0<=poly.material<length(p.metals) || continue
        metal=p.metals[poly.material+1]
        length(metal)>=5 && metal[3] in ("VOL","ARR") || continue
        needs_wide=true
        if metal[3]=="VOL" && !_sonnet_via_rpv(metal) && metal[5]!="SOLID" &&
                !_sonnet_volume_rectangle(poly.vertices)
            peak_vertices=max(peak_vertices,size(poly.vertices,2))
        end
    end
    needs_wide || return 0
    # One material is evaluated at a time. Every non-RPV VOL path can need
    # wide scalar recovery; SOLID/rectangle need scratch without vertex copies.
    # General hollow paths also reserve six scalars per vertex and fast arrays.
    # BigFloat storage includes the MPFR limbs at the owned/caller precision;
    # the header allowance covers the supported Julia1.12/1.13 representations.
    limbs=8cld(BigInt(max(4096,precision(BigFloat))),64)
    return _checked_payload_sum("native volume material workspace",
        _checked_array_payload_bytes(Float64,6,peak_vertices),
        (6BigInt(peak_vertices)+224)*(96+limbs),256)
end

function _sonnet_has_volume_skin(p)
    return any(p.polygons) do poly
        poly.kind===:via && 0<=poly.material<length(p.metals) || return false
        metal=p.metals[poly.material+1]
        length(metal)>=3 && metal[3] in ("VOL","ARR") || return false
        return !_sonnet_via_rpv(metal)
    end
end

# Native SFC (Surface via model, Lite 18.53 serialization `SFC rdc xdc rrf`)
# is an infinitely thin hollow tube whose wall carries the sheet impedance
# Zs = Rdc/Rrf-transition + jXdc. The axial tube resistance is Zs*h/P for
# cross-section perimeter P; spreading that conductance over the retained
# mask cells gives sigma = P/(Zs*A_mesh), complex when the wall is reactive.
# A zero sheet impedance is a perfect tube (infinite conductivity). The
# record has no wall/fill geometry, no endpoint pad films, and its three
# fields must all be present and finite.
function _sonnet_surface_via_sigma(p,poly,grid,metal,val,freq,mask)
    length(metal)>=6 || throw(ArgumentError("native SFC via requires rdc/xdc/rrf parameters"))
    rdc=val(metal[4]);xdc=val(metal[5]);rrf=val(metal[6])
    isfinite(rdc) && isfinite(xdc) && isfinite(rrf) ||
        throw(ArgumentError("native SFC sheet impedance must be finite"))
    rdc>=0 && rrf>=0 || throw(ArgumentError("negative SFC sheet resistance"))
    rs=rrf*sqrt(freq)
    zr=iszero(rrf) ? complex(rdc) : _sonnet_loss_transition(rdc,rs,"SFC")
    zs=complex(real(zr),imag(zr)+xdc)
    iszero(zs) && return Inf
    v=poly.vertices;n=size(v,2)
    n>=3 || throw(ArgumentError("SFC via polygon needs at least three vertices"))
    # poly.vertices are stored in SI metres already; no length_scale here.
    perimeter=sum(hypot(v[1,mod1(i+1,n)]-v[1,i],v[2,mod1(i+1,n)]-v[2,i]) for i in 1:n)
    perimeter>0 || throw(ArgumentError("SFC via polygon has zero physical perimeter"))
    mesh_area=count(mask)*grid.dx*grid.dy
    mesh_area>0 || throw(ArgumentError("SFC via mask has zero area"))
    sigma=perimeter/(zs*mesh_area)
    isfinite(sigma) && real(sigma)>=0 ||
        throw(ArgumentError("native SFC via conductivity is unrepresentable"))
    return sigma
end

# RPV specifies a frequency-independent resistance for the complete axial
# polygon, independent of the subsection mesh. Convert it to the Ohmic Gram
# conductivity of the retained U/T cells, preserving the total resistance.
# Native VOL endpoints carry tangential current as well as axial current.
# COVERS fills the polygon; NOCOVERS retains the subsection Ring footprint.
function _sonnet_via_endpoints(p,poly)
    poly.kind===:via || return false
    poly.material==-1 && return true
    0<=poly.material<length(p.metals) || return false
    metal=p.metals[poly.material+1]
    return length(metal)>=3 && metal[3] in ("VOL","ARR")
end

function _sonnet_via_parallel_zs(a,b)
    (iszero(a) || iszero(b)) && return 0.0im
    # Scale by the smaller impedance to avoid reciprocal overflow. Both
    # native passive films share one tangential electric field.
    scale(z)=max(abs(real(z)),abs(imag(z)))
    small,large=scale(a)<=scale(b) ? (a,b) : (b,a)
    combined=small/(1+small/large)
    isfinite(combined) && real(combined)>0 || throw(ArgumentError(
        "native parallel endpoint impedance is unrepresentable"))
    return combined
end

function _sonnet_via_endpoint_height(p,poly,stack)
    layers=length(stack.layers)
    target=poly.target=="GND" ? layers-1 : poly.target=="TOP" ? -1 : _file_integer(poly.target)
    lo,hi=minmax(poly.level,target)
    height=sum(real(stack.layers[layers-level].thickness) for level in lo+1:hi)
    isfinite(height) && height>0 || throw(ArgumentError("native via endpoint needs a positive representable physical height"))
    return height
end

function _sonnet_via_endpoint_sigma(p,poly,metal,loss,selector)
    selector=="CDVY" && return loss
    selector=="RSVY" && return _sonnet_volume_product((100.,),(loss,))
    vertices=poly.vertices
    xmin,xmax=extrema(@view vertices[1,:]);ymin,ymax=extrema(@view vertices[2,:])
    area=_sonnet_volume_polygon_area(vertices)
    depth=metal[5]=="SOLID" ? _sonnet_volume_wall_depth(area,1.0,xmax-xmin,ymax-ymin,_sonnet_volume_rectangle(vertices)) :
        sonnet_variable_value(p,metal[5])*p.length_scale
    return _sonnet_volume_product((1.,),(loss,depth))
end

function _sonnet_via_endpoint_wide(p,poly,stack,freq,loss,selector,wall)
    setprecision(BigFloat,max(4096,precision(BigFloat))) do
        height=BigFloat(_sonnet_via_endpoint_height(p,poly,stack))
        value=BigFloat(loss)
        sigma=if selector=="RPV"
            2/(value*height)
        elseif selector=="RSVY"
            100/value
        elseif selector=="SRVY"
            metal=p.metals[poly.material+1]
            depth=if metal[5]=="SOLID"
                vertices=poly.vertices
                xmin,xmax=extrema(@view vertices[1,:]);ymin,ymax=extrema(@view vertices[2,:])
                xmin,xmax,ymin,ymax=BigFloat.((xmin,xmax,ymin,ymax))
                area=zero(BigFloat)
                x0,y0=BigFloat(vertices[1,1]),BigFloat(vertices[2,1])
                for k in axes(vertices,2)
                    next=mod1(k+1,size(vertices,2))
                    ax,ay=BigFloat(vertices[1,k])-x0,BigFloat(vertices[2,k])-y0
                    bx,by=BigFloat(vertices[1,next])-x0,BigFloat(vertices[2,next])-y0
                    area+=ax*by-ay*bx
                end
                area=abs(area)/2
                width,breadth=xmax-xmin,ymax-ymin
                shorter,longer=minmax(width,breadth);aspect=shorter/longer
                fraction=min(area/(width*breadth),one(BigFloat))
                shorter*fraction/(1+aspect+sqrt((1-aspect)^2+4aspect*(1-fraction)))
            else
                BigFloat(wall)*BigFloat(p.length_scale)
            end
            inv(value*depth)
        else
            value
        end
        sigma>0 && isfinite(sigma) || throw(ArgumentError("native via endpoint conductivity is invalid"))
        exact=planar_two_sheet_zs(BigFloat(freq),sigma,height)[1,1]
        stored=ComplexF64(exact)
        isfinite(stored) && (iszero(real(exact)) || !iszero(real(stored))) &&
            (iszero(imag(exact)) || !iszero(imag(stored))) ||
            throw(ArgumentError("native via endpoint film impedance is unrepresentable"))
        return stored
    end
end

function _sonnet_via_endpoint_zs(p,poly,stack,freq,variables)
    poly.material==-1 && return 0.0im
    metal=p.metals[poly.material+1]
    if metal[3]=="ARR"
        # Resistance-per-via records carry no conductivity field; their
        # pads stay perfect conductors.
        _sonnet_via_rpv(metal) && return 0.0im
        # Native array pads carry the metal's converted conductivity as a
        # film of the via height (Lite 18.53: RSVY ρ≡CDVY σ=100/ρ, and the
        # σ→0 limit is the open column — see fixtures/native_arr_open_via).
        # The SRVY selector converts to a fixed 3.72e7 S/m independent of
        # the entered loss, exactly as the axial element does.
        selector=length(metal)>=6 ? (_sonnet_ieq(metal[6],"RSVY") ? "RSVY" :
            _sonnet_ieq(metal[6],"SRVY") ? "SRVY" : "CDVY") : "CDVY"
        value=_sonnet_ieq(metal[4],"INF") ? Inf :
            sonnet_variable_value(p,metal[4];variables,freq)
        sigma=selector=="SRVY" ? (isinf(value) ? Inf : 3.72e7) :
            selector=="RSVY" ? _sonnet_volume_product((100.,),(value,)) : value
        isinf(sigma) && return 0.0im
        iszero(sigma) && return Inf
        sigma>0 && isfinite(sigma) ||
            throw(ArgumentError("native ARR pad conductivity must be positive and finite"))
        height=_sonnet_via_endpoint_height(p,poly,stack)
        zs=ComplexF64(planar_two_sheet_zs(freq,sigma,height)[1,1])
        isfinite(zs) || return _sonnet_via_endpoint_wide(p,poly,stack,freq,sigma,"CDVY",0.0)
        return zs
    end
    metal[3]=="VOL" || throw(ArgumentError("native via endpoint material needs its own adapter"))
    solid=length(metal)>=5 && metal[5]=="SOLID"
    rpv=_sonnet_via_rpv(metal)
    (!solid && !rpv && !("COVERS" in poly.flags)) && return 0.0im
    selector=rpv ? "RPV" :
        length(metal)==(solid ? 7 : 6) ? (_sonnet_ieq(metal[end],"RSVY") ? "RSVY" :
            _sonnet_ieq(metal[end],"SRVY") ? "SRVY" : "CDVY") : "CDVY"
    value=selector=="CDVY" && _sonnet_ieq(metal[4],"INF") ? Inf :
        sonnet_variable_value(p,metal[4];variables,freq)
    (selector=="CDVY" && value==Inf) || (selector!="CDVY" && iszero(value)) ? (return 0.0im) : nothing
    value>0 && isfinite(value) || throw(ArgumentError("native via endpoint loss must be positive and finite"))
    height=_sonnet_via_endpoint_height(p,poly,stack)
    wall=solid ? 0.0 : sonnet_variable_value(p,metal[5];variables,freq)
    sigma=if rpv
        _sonnet_volume_product((2.,),(value,height))
    elseif selector=="SRVY" && !solid
        _sonnet_volume_product((1.,),(value,wall,p.length_scale))
    else
        _sonnet_via_endpoint_sigma(p,poly,metal,value,selector)
    end
    isfinite(sigma) && sigma>0 || return _sonnet_via_endpoint_wide(p,poly,stack,freq,value,selector,wall)
    return ComplexF64(planar_two_sheet_zs(freq,sigma,height)[1,1])
end

function _sonnet_via_sigma(p,poly,grid,stack,mask,freq,vars)
    poly.material==-1 && return Inf
    metal=p.metals[poly.material+1]
    val(t)=sonnet_variable_value(p,t;variables=vars,freq=freq)
    model=metal[3]
    rpv=_sonnet_via_rpv(metal)
    if model=="VOL" && !rpv
        return _sonnet_volume_sigma(p,poly,grid,stack,mask,freq,vars)
    end
    if model=="ARR" && !rpv
        return _sonnet_array_sigma(p,poly,grid,stack,mask,freq,vars)
    end
    if model=="SFC" && !rpv
        return _sonnet_surface_via_sigma(p,poly,grid,metal,val,freq,mask)
    end
    # Every verified non-VOL/ARR/SFC record on a via polygon is a native
    # parse rejection ("Material ID refers to the wrong material type"):
    # NOR, RES, SEN, SUP, NAT, TMM, RUF and TVM all reject identically on
    # Lite 18.53. Keep the native legality failure rather than an adapter
    # gap.
    rpv || throw(ArgumentError("native $model metal on a via polygon is rejected by the native parser as the wrong material type"))
    # Lite parse-rejects via RPV records on non-VOL/ARR metals entirely;
    # allowing a NOCOVERS one to reach the resistance path would silently
    # solve a record the native parser refuses.
    model in ("VOL","ARR") ||
        throw(ArgumentError("native $model RPV via is rejected by the native parser"))
    resistance=val(metal[4])
    resistance>=0 || throw(ArgumentError("negative native resistance per via"))
    if model=="VOL"
        solid=length(metal)>=5 && metal[5]=="SOLID"
        length(metal)==(solid ? 7 : 6) && metal[end]=="RPV" || throw(ArgumentError("unsupported VOL RPV fields"))
        # The VOL RPV wall field is fully inert: Lite accepts every value
        # including negatives with bit-identical output and no warning
        # (verified 18.53; fixtures/native_vol_rpv_wall).
        wall=val(metal[solid ? 6 : 5])
        isfinite(wall) || throw(ArgumentError("VOL RPV inactive wall thickness must be finite"))
    elseif model=="ARR"
        length(metal)==7 && metal[6]=="RPV" || throw(ArgumentError("unsupported ARR RPV fields"))
        density=val(metal[7]);density>0 || throw(ArgumentError("ARR RPV density must be positive vias per square micron"))
        v=poly.vertices
        area=abs(sum(v[1,i]*v[2,mod1(i+1,size(v,2))]-v[1,mod1(i+1,size(v,2))]*v[2,i] for i in axes(v,2)))/2
        area>0 || throw(ArgumentError("ARR RPV polygon has zero physical cross-sectional area"))
        resistance/=density*area*1e12
    else
        throw(ArgumentError("native $model does not define resistance per axial via"))
    end
    iszero(resistance) && return Inf
    L=length(stack.layers)
    target=poly.target=="GND" ? L-1 : poly.target=="TOP" ? -1 : _file_integer(poly.target)
    lo,hi=minmax(poly.level,target)
    height=sum(real(stack.layers[L-lev].thickness) for lev in lo+1:hi)
    area_mesh=count(mask)*grid.dx*grid.dy
    sigma=height/(resistance*area_mesh)
    isfinite(sigma) && sigma>0 || throw(ArgumentError("native via resistance cannot be represented at this floating-point/raster resolution"))
    return sigma
end

# Polygon footprints overlap? Vertex containment is boundary-inclusive and
# the segment test covers interlocking edges without containment.
function _sonnet_poly_overlap(a::Matrix{Float64},b::Matrix{Float64})
    na=size(a,2);nb=size(b,2)
    (na>=3 && nb>=3) || return false
    va=[_P2(a[1,i],a[2,i]) for i in 1:na]
    vb=[_P2(b[1,i],b[2,i]) for i in 1:nb]
    any(point->_p2_point_in_poly(point,vb,0.),va) && return true
    any(point->_p2_point_in_poly(point,va,0.),vb) && return true
    for i in 1:na-1,j in 1:nb-1
        _p2_seg_intersect(va[i],va[i+1],vb[j],vb[j+1],0.) && return true
    end
    return false
end

# A thick sheet's grown face inserts a z-plane between its level plane and
# the adjacent one. A via endpoint on such a level should adopt the grown
# face nearest the span interior — the first conductor surface it meets —
# rather than tunnel the column through the slab, where its cells would
# collide with the generated face-wall connector via. The endpoint keeps
# its original plane when every overlapping sheet at that level does not
# grow a face into the span (mixed footprints keep the plane so the via
# overlap check can reject genuinely ambiguous layouts).
function _sonnet_via_endpoint_plane(p::SonnetProject,q::SonnetPolygon,
        endpoints::Dict{Int,Float64},z_e::Float64,z_other::Float64,level::Int)
    z_e==z_other && return z_e
    zlo,zhi=minmax(z_e,z_other)
    faces=Float64[];blocked=false
    for s in p.polygons
        (s.kind==:sheet && s.level==level) || continue
        _sonnet_poly_overlap(q.vertices,s.vertices) || continue
        face=get(endpoints,s.id,nothing)
        if face!==nothing && zlo<face<zhi
            push!(faces,face)
        else
            blocked=true
        end
    end
    (blocked || isempty(faces)) && return z_e
    z_other>z_e ? maximum(faces) : minimum(faces)
end

include("PlanarSonnetSymmetry.jl")

function _sonnet_thick_geometry(p::SonnetProject,freq,variables;
        max_bytes::Integer=_default_max_dense_payload_bytes())
    p=_sonnet_symmetric_geometry(p,freq,variables)
    any(q->q.kind===:sheet && 0<=q.material<length(p.metals) &&
        p.metals[q.material+1][3]=="TMM",p.polygons) || return p
    stack_workspace=_checked_payload_sum("native TMM stack preflight",
        _checked_array_payload_bytes(PlanarLayer{ComplexF64},2,length(p.layers)),
        _checked_array_payload_bytes(Ptr{Cvoid},4,length(p.layers)))
    _enforce_payload_limit(stack_workspace,max_bytes,"native TMM stack preflight","max_bytes")
    _enforce_payload_limit(_sonnet_raster_source_workspace(p),max_bytes,
        "native TMM source workspace","max_bytes")
    thick=[q for q in p.polygons if q.kind==:sheet && q.material>=0 &&
        q.material<length(p.metals) && p.metals[q.material+1][3]=="TMM"]
    isempty(thick) && return p
    val(t)=sonnet_variable_value(p,t;variables=variables,freq=freq)
    oldL=length(p.layers)
    bottom_rows=reverse(p.layers)
    boundaries=vcat(0.,cumsum([val(row[1])*p.length_scale for row in bottom_rows]))
    all(diff(boundaries).>0) || throw(ArgumentError("TMM stack layers must have positive thickness"))
    zlevel(level)=boundaries[oldL-level]
    endpoints=Dict{Int,Float64}();face_material=Dict{Int,Int}()
    metals=deepcopy(p.metals);newz=copy(boundaries)
    for q in thick
        row=p.metals[q.material+1]
        length(row)>=7 || throw(ArgumentError("incomplete TMM definition"))
        extras=row[8:end]
        # Lite serializes TMM with an explicit loss selector (CDVY, RSVY in
        # ohm-cm or SRVY in ohms/square) plus an optional TDWN grow direction.
        all(t->t in ("CDVY","TDWN","RSVY","SRVY"),extras) ||
            throw(ArgumentError("TMM unknown flags require their material adapter"))
        selectors=filter(t->t in ("CDVY","RSVY","SRVY"),extras)
        length(selectors)<=1 || throw(ArgumentError("conflicting TMM loss selectors"))
        selector=isempty(selectors) ? "CDVY" : only(selectors)
        nsheets=val(row[7])
        # Lite rejects a single-face TMM at circuit-configuration level and
        # accepts 3+ faces syntactically, but thick metal is license-blocked
        # so the multi-face expansion law cannot be decoded here.
        nsheets==2 || throw(ArgumentError("native TMM currently requires exactly two physical faces"))
        value=_sonnet_ieq(row[4],"INF") ? Inf : val(row[4])
        thickness=val(row[6])*p.length_scale
        thickness>0 || throw(ArgumentError("invalid TMM conductivity or physical thickness"))
        sigma=if selector=="CDVY"
            value
        elseif selector=="RSVY"
            value>=0 || throw(ArgumentError("invalid TMM resistivity"))
            iszero(value) ? Inf : _sonnet_volume_product((100.,),(value,))
        else
            value>=0 || throw(ArgumentError("invalid TMM sheet resistance"))
            iszero(value) ? Inf : _sonnet_volume_product((1.,),(value,thickness))
        end
        sigma>0 || throw(ArgumentError("invalid TMM conductivity or physical thickness"))
        base=zlevel(q.level);up=!("TDWN" in extras)
        face=base+(up ? thickness : -thickness)
        tolerance=64eps(maximum(boundaries))
        nearest=argmin(abs.(boundaries.-face))
        abs(boundaries[nearest]-face)<=tolerance && (face=boundaries[nearest])
        host=up ? oldL-q.level : oldL-q.level-1
        1<=host<=oldL || throw(ArgumentError("TMM extends beyond the native box"))
        boundaries[host]<=face<=boundaries[host+1] ||
            throw(ArgumentError("TMM polygon $(q.id) crosses its host dielectric layer"))
        endpoints[q.id]=face;push!(newz,face)
        if !haskey(face_material,q.material)
            zface=sigma==Inf ? 0im : planar_two_sheet_zs(freq,sigma,thickness)[1,1]
            push!(metals,[row[1]*"_physical_face",row[2],"SUP",string(real(zface)),
                "0",string(imag(zface)),"0"])
            face_material[q.material]=length(metals)-1
        end
    end
    sort!(newz);unique!(newz)
    newL=length(newz)-1
    newlevel(z)=newL-findfirst(==(z),newz)
    levelmap=Dict(level=>newlevel(zlevel(level)) for level in -1:oldL-1)
    layers=Vector{String}[]
    for k in newL:-1:1
        center=(newz[k]+newz[k+1])/2
        host=searchsortedlast(boundaries,center)
        row=copy(bottom_rows[host])
        # A sheet resistance is that of the whole layer. Its parts keep the conductivity.
        if length(row)>8 && _sonnet_ieq(row[9],"SRVY")
            row[6]=string(_sonnet_dielectric_sigma(p,row,freq,variables));row[9]="CDVY"
        end
        row[1]=string((newz[k+1]-newz[k])/p.length_scale)
        push!(layers,row)
    end
    nextid=maximum(q->q.id,p.polygons;init=0)+1
    polys=SonnetPolygon[];duplicate=Dict{Int,Int}()
    for q in p.polygons
        target=q.target;level=levelmap[q.level]
        if q.kind==:brick
            # A brick rises to the next level of the file, through all parts of its layer.
            base=zlevel(q.level)
            for z in filter(z->base<=z<zlevel(q.level-1),newz)
                id=z==base ? q.id : (nextid+=1)-1
                push!(polys,SonnetPolygon(:brick,newlevel(z),q.material,id,q.vertices,
                    target,q.technology,q.technology_mode,copy(q.flags)))
            end
            continue
        end
        if q.kind==:via
            z_other=q.target=="GND" ? boundaries[1] :
                q.target=="TOP" ? boundaries[end] : zlevel(_file_integer(q.target))
            q.target in ("GND","TOP") ||
                (target=string(newlevel(_sonnet_via_endpoint_plane(p,q,endpoints,
                    z_other,zlevel(q.level),_file_integer(q.target)))))
            level=newlevel(_sonnet_via_endpoint_plane(p,q,endpoints,
                zlevel(q.level),z_other,q.level))
        end
        material=haskey(endpoints,q.id) ? face_material[q.material] : q.material
        push!(polys,SonnetPolygon(q.kind,level,material,q.id,q.vertices,
            target,q.technology,q.technology_mode,copy(q.flags)))
        if haskey(endpoints,q.id)
            otherlevel=newlevel(endpoints[q.id]);otherid=nextid;nextid+=1
            duplicate[q.id]=otherid
            push!(polys,SonnetPolygon(:sheet,otherlevel,material,otherid,q.vertices,
                "",q.technology,q.technology_mode,copy(q.flags)))
            push!(polys,SonnetPolygon(:via,levelmap[q.level],-1,nextid,q.vertices,
                string(otherlevel),"","",["RING","NOCOVERS"]))
            nextid+=1
        end
    end
    ports=SonnetPortSpec[]
    for port in p.ports
        push!(ports,port)
        if haskey(duplicate,port.polygon)
            # The kind token is descriptive — box/std/via and unrecognized
            # tokens are standard ports on the duplicated faces; CUP and
            # GAP attachments on thick metal keep their adapter gate.
            port.kind in (:cup,:gap) &&
                throw(ArgumentError("thick metal interior ports require face-source calibration"))
            push!(ports,SonnetPortSpec(port.kind,duplicate[port.polygon],port.edge,port.number,
                copy(port.values),copy(port.records)))
        end
    end
    components=Vector{SonnetRecord}[]
    for component in p.components
        records=SonnetRecord[]
        for record in component
            tokens=copy(record.tokens)
            uppercase(tokens[1])=="SMDP" && (tokens[2]=string(levelmap[_file_integer(tokens[2])]))
            push!(records,SonnetRecord(record.line,tokens))
        end
        push!(components,records)
    end
    box=copy(p.box);box[1]=string(newL-1)
    return SonnetProject(p.source,p.units,p.length_scale,p.frequency_scale,box,layers,
        metals,p.top,p.bottom,polys,ports,p.variables,components,p.sweeps,p.records)
end

const _SONNET_DECIMAL_RE=r"^[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?$"

# ASCII case-insensitive token compare without a String allocation; hot in
# per-layer row parsing inside the preflight budget window.
_sonnet_ieq(t::AbstractString,word::AbstractString)=
    isascii(t) && ncodeunits(t)==ncodeunits(word) &&
    all(i->uppercase(t[i])==word[i],1:ncodeunits(t))

function _sonnet_dielectric_sigma(p::SonnetProject,row,freq,variables)
    # Native GUI exports place the optional loss selection after the layer
    # name. Actual engine controls establish the first token there as the
    # loss selector: RSVY reads the field as resistivity in ohm-cm and SRVY
    # as sheet resistance in ohms per square converted through the layer
    # thickness (sigma = 1/(Rs*t)); every other token, including CDVY,
    # selects plain conductivity. Later tokens and the trailing anisotropy
    # fields are parsed but inert in Lite, so only row[9] is interpreted.
    # These units are independent of project DIM LNG/RES and metal flags.
    selector=length(row)>8 ? (_sonnet_ieq(row[9],"RSVY") ? "RSVY" :
        _sonnet_ieq(row[9],"SRVY") ? "SRVY" : "") : ""
    # Field 7 is a parsed-but-inert anisotropy slot, but it must still be a
    # numeric expression: a name or unknown token there is a native parse
    # error once the loss field was consumed. Plain decimal literals pass
    # the check without an expression evaluation.
    length(row)>=7 && !occursin(_SONNET_DECIMAL_RE,row[7]) &&
        (sonnet_variable_value(p,row[7];variables,freq); nothing)
    # The loss slot doubles as the short-form name position: a token that is
    # not a numeric expression there closes a bare five-field record with
    # zero conductive loss, and anything after it is a native parse error.
    # INF is a literal token, not a variable: plain conductivity maps it to
    # a degenerate perfect-conductor layer, while the reciprocal selectors
    # map it to sigma=0 and the layer stays lossless.
    value=_sonnet_ieq(row[6],"INF") ? Inf : try
        sonnet_variable_value(p,row[6];variables,freq)
    catch e
        e isa ArgumentError && occursin("unknown Sonnet variable",e.msg) || rethrow()
        length(row)==6 || throw(ArgumentError("invalid native dielectric layer record"))
        return 0.
    end
    if selector=="RSVY" || selector=="SRVY"
        value>0 || throw(ArgumentError("native dielectric $selector loss must be positive"))
        sigma=selector=="RSVY" ? _sonnet_volume_product((100.,),(value,)) :
            _sonnet_volume_product((1.,),(value,sonnet_variable_value(p,row[1];variables,freq),p.length_scale))
        isfinite(sigma) && sigma>=0 || throw(ArgumentError("native dielectric conductivity is unrepresentable"))
        return sigma
    end
    isfinite(value) && value>=0 || throw(ArgumentError("native dielectric loss must be finite and nonnegative"))
    return value
end

# Form sigma/(omega*epsilon0) without overflowing omega or rounding a tiny
# denominator to zero before division. Only the final loss ratio is scaled;
# a physically absent conductive loss stays exactly zero at every frequency.
function _sonnet_dielectric_conduction(sigma::Real,freq::Real)
    iszero(sigma) && return zero(float(freq))
    sm,se=frexp(sigma);fm,fe=frexp(freq)
    loss=ldexp(sm/(fm*(2pi*_EPS0)),se-fe)
    isfinite(loss) || throw(ArgumentError("native dielectric conductive loss is unrepresentable"))
    return loss
end

# ---------------- dielectric bricks ----------------
#
# Native grammar (verified against 18.53 examples):
#   BRI "name" <num> <epsr> <tand> [<dielcond>]
# declares a brick dielectric material in the GEO material block; `num`
# is a serialized count (1 for project-defined, 0 in shipped libraries)
# and carries no physical meaning.  `TECHLAY BRICK <name> <material> 0 0`
# declares a brick tech layer; its template `BRI POLY` header's first
# field is the assigned metal level.  Real `BRI POLY` polygons bind the
# tech layer through `TLAYNAM <name> INH|NOH`.  A brick on metal level
# `lev` rises from that plane through the dielectric layer above it —
# native row lev+1 in file order, solver layer L-lev (st.layers is bottom-up;
# brickcap level 1 -> layer 2, chipcap level 2 -> layer 2).  The host
# record's Z-partition field (token 7) controls the brick's axial
# subsectioning.  The VIE model supports one z-partition (a brick
# filling its full host layer); zparts > 1 needs the axial refinement
# adapter and rejects loudly.

function _sonnet_brick_tables(p::SonnetProject)
    geo=_sonnet_section(p.records,"GEO",p.source)
    materials=Dict{String,Vector{String}}()
    techlayers=Dict{String,NamedTuple{(:material,:level),Tuple{String,Int}}}()
    for (index,r) in enumerate(geo)
        t=r.tokens
        if uppercase(t[1])=="BRI" && length(t)>=2 && !_sonnet_ieq(t[2],"POLY")
            haskey(materials,t[2]) &&
                _sonnet_error(p.source,r.line,"duplicate BRI material $(t[2])")
            5<=length(t)<=6 || _sonnet_error(p.source,r.line,
                "BRI material $(t[2]) has $(length(t)-2) fields; anisotropic " *
                "brick material records require their adapter")
            materials[t[2]]=t
        elseif uppercase(t[1])=="TECHLAY" && length(t)>=4 &&
                uppercase(t[2])=="BRICK"
            haskey(techlayers,t[3]) &&
                _sonnet_error(p.source,r.line,"duplicate TECHLAY BRICK $(t[3])")
            marker=index+1
            (marker<=length(geo) && length(geo[marker].tokens)==2 &&
                uppercase(geo[marker].tokens[1])=="BRI" &&
                _sonnet_ieq(geo[marker].tokens[2],"POLY") &&
                marker+1<=length(geo)) ||
                _sonnet_error(p.source,r.line,
                    "TECHLAY BRICK $(t[3]) lacks its BRI POLY template")
            header=geo[marker+1].tokens
            level=tryparse(Int,get(header,1,""))
            level===nothing && _sonnet_error(p.source,geo[marker+1].line,
                "TECHLAY BRICK $(t[3]) template lacks its level")
            techlayers[t[3]]=(;material=t[4],level)
        end
    end
    return materials,techlayers
end

# Resolve one brick polygon's complex relative permittivity.  TLAYNAM
# binding is required (a brick polygon without its tech layer is inert
# natively, which must not silently drop); generated names
# Brick_<material>_<level> resolve back to the declared material.
function _sonnet_brick_epsr(p::SonnetProject,materials,techlayers,
        poly::SonnetPolygon,freq,variables,val)
    isempty(poly.technology) && throw(ArgumentError(
        "brick polygon $(poly.id) lacks a brick tech layer (TLAYNAM); " *
        "native would ignore it, so the project must declare one"))
    tl=get(techlayers,poly.technology,nothing)
    tl===nothing && throw(ArgumentError(
        "brick polygon $(poly.id) references unknown brick tech layer " *
        "$(poly.technology)"))
    poly.technology_mode in ("INH","NOH") || throw(ArgumentError(
        "brick polygon $(poly.id) TLAYNAM mode $(poly.technology_mode) " *
        "is unsupported"))
    decl=get(materials,tl.material,nothing)
    if decl===nothing
        m=match(r"^Brick_(.+)_\d+$",tl.material)
        m!==nothing && (decl=get(materials,m.captures[1],nothing))
    end
    decl===nothing && throw(ArgumentError(
        "brick tech layer $(poly.technology) references undeclared " *
        "dielectric material $(tl.material)"))
    serial=val(decl[3])
    isfinite(serial) || throw(ArgumentError(
        "brick material $(decl[2]) count field must evaluate finite"))
    e=val(decl[4]);te=val(decl[5])
    sigma=length(decl)>=6 ? val(decl[6]) : 0.
    isfinite(e) && e>0 || throw(ArgumentError(
        "brick material $(decl[2]) epsr must be finite positive, got $e"))
    isfinite(te) && te>=0 || throw(ArgumentError(
        "brick material $(decl[2]) tand must be finite nonnegative, got $te"))
    sigma isa Real && isfinite(sigma) && sigma>=0 || throw(ArgumentError(
        "brick material $(decl[2]) conductivity must be finite " *
        "nonnegative, got $sigma"))
    return ComplexF64(e*(1-im*te)-
        im*_sonnet_dielectric_conduction(sigma,freq))
end

# The host dielectric record's Z-partition field (token 7).  Bricks only
# activate natively on layers declaring it; >1 partitions needs the
# axial refinement adapter.
function _sonnet_brick_zparts(p::SonnetProject,poly::SonnetPolygon,val)
    row=p.layers[poly.level+1]
    length(row)<7 && throw(ArgumentError(
        "brick polygon $(poly.id) host dielectric layer lacks a " *
        "Z-partition field; native keeps the brick inert"))
    z=val(row[7])
    isfinite(z) && z>=1 && isinteger(z) || throw(ArgumentError(
        "brick polygon $(poly.id) Z-partition must be a positive " *
        "integer, got $z"))
    isone(z) || throw(ArgumentError(
        "brick polygon $(poly.id) Z-partition $(Int(z)) > 1 requires its " *
        "axial refinement adapter"))
    return Int(z)
end

function _sonnet_stack_geometry(p::SonnetProject,freq::Real,grid,variables;
        expand_thick::Bool=true,max_bytes::Integer=_default_max_dense_payload_bytes())
    isfinite(freq) && freq>0 || throw(ArgumentError("frequency must be positive and finite"))
    freq=_circuit_stored_real(freq,"native geometry frequency")
    # Without its edge vias the project would be solved as another circuit.
    edgevia=findfirst(r->_sonnet_ieq(r.tokens[1],"EVIA1"),p.records)
    edgevia===nothing || _sonnet_error(p.source,p.records[edgevia].line,
        "edge vias (EVIA1) are not supported; draw a via polygon along that edge")
    if !(variables isa SonnetScalarVariables) && _sonnet_has_scalar_tables(p)
        variables=_sonnet_scalar_variables(p,variables)
        p=_sonnet_scalar_project(p,variables)
    end
    # Evaluate used thin-metal providers before allocating any geometry masks.
    # Retained unused definitions do not impose a physical material on a shape.
    checked=Set{Int}()
    for poly in p.polygons
        # A brick polygon's material field is a serialized brick flag, not
        # a thin-metal index; its material binds through TLAYNAM.
        poly.kind==:brick && continue
        -1<=poly.material<length(p.metals) ||
            throw(ArgumentError("invalid metal index on polygon $(poly.id)"))
        poly.kind==:sheet && poly.material>=0 || continue
        poly.material in checked && continue
        push!(checked,poly.material)
        metal=p.metals[poly.material+1]
        length(metal)>=3 && metal[3]=="NOR" && sonnet_metal_zs(p,metal,freq;variables)
    end
    for cover in (p.top,p.bottom)
        length(cover)>=3 && cover[3]=="NOR" && sonnet_metal_zs(p,cover,freq;variables,cover=true)
    end
    p=_sonnet_geometry_project(p,freq,variables;max_bytes)
    geometry=expand_thick ? _sonnet_thick_geometry(p,freq,variables;max_bytes) : p
    # Reserve both layer vectors, promotion references and push! growth.
    stack_workspace=_checked_payload_sum("native stack layer workspace",
        _checked_array_payload_bytes(PlanarLayer{ComplexF64},2,length(geometry.layers)),
        _checked_array_payload_bytes(Ptr{Cvoid},4,length(geometry.layers)))
    _enforce_payload_limit(stack_workspace,max_bytes,"native stack layer workspace","max_bytes")
    val(t)=sonnet_variable_value(geometry,t;variables=variables,freq=freq)
    ls=geometry.length_scale
    a,b=val(geometry.box[2])*ls,val(geometry.box[3])*ls
    halfcounts=(_file_integer(geometry.box[4]),_file_integer(geometry.box[5]))
    all(n->n>0 && iseven(n),halfcounts) ||
        throw(ArgumentError("native BOX half-cell counts must be positive even integers"))
    nx,ny=grid===nothing ? (halfcounts[1]÷2,halfcounts[2]÷2) : grid
    gr=CellGrid(a,b,nx,ny)
    layers=PlanarLayer[]
    for row in reverse(geometry.layers)
        d,e,m,te,tm=val.(row[1:5])
        sigma=_sonnet_dielectric_sigma(geometry,row,freq,variables)
        push!(layers,PlanarLayer(e*(1-im*te)-im*_sonnet_dielectric_conduction(sigma,freq),
            m*(1-im*tm),d*ls))
    end
    stack=PlanarStackup(layers,_sonnet_termination(geometry,geometry.bottom,freq,variables),
        _sonnet_termination(geometry,geometry.top,freq,variables),a,b)
    return (;geometry_project=geometry,stack,grid=gr,variables)
end

include("PlanarSonnetRasterResources.jl")

# Wall ports of one number on adjacent cells are one port with one feed line, as if
# a single polygon carried them.
function _sonnet_join_wall_ports(ports,numbers,z0,weights,planes)
    kept=Int[];joined=copy(ports)
    plane(i)=haskey(planes,i) ? planes[i][(:mode,:length,:calibration)] : nothing
    for i in sortperm(ports;by=port->first(port.cells))
        port=ports[i]
        n=port.wall in (:west,:east,:south,:north) ? findfirst(kept) do k
            other=joined[k]
            numbers[k]==numbers[i] && z0[k]==z0[i] && plane(k)==plane(i) &&
                all(name->getfield(port,name)==getfield(other,name),(:level,:wall,:polarity)) &&
                first(port.cells)<=last(other.cells)+1
        end : nothing
        if n===nothing
            push!(kept,i)
        else
            other=joined[kept[n]]
            joined[kept[n]]=PlanarPort(other.level,other.wall,
                first(other.cells):max(last(port.cells),last(other.cells)),other.z0;polarity=other.polarity)
        end
    end
    sort!(kept)
    return joined[kept],numbers[kept],z0[kept],weights[kept],
        Dict{Int,NamedTuple}(n=>planes[k] for (n,k) in enumerate(kept) if haskey(planes,k))
end

"""Lower supported native geometry to the raw-gap planar solver.
`grid=(nx,ny)` explicitly changes raster resolution from the native BOX grid.
Native BOX counts are half-cell counts: `BOX ... 96 64 ...` specifies an
actual 48 by 32 cell grid. Explicit `grid` counts are actual cells.
Wall/gap/axial ports, PEC/impedance/free-space covers, stratified dielectric
loss, and PEC vias are supported. The first token after a layer name is the
dielectric loss selector: `RSVY` selects positive resistivity in ohm
centimetres, `SRVY` selects positive sheet resistance in ohms per square
converted through the layer thickness, and any other token (or none)
selects conductivity in siemens per metre; later tokens and the trailing
anisotropy fields are parsed but inert. The internal material details used by
`solve_sonnet_project` additionally preserve supported sheet models, physical
two-face TMM geometry, and constant VOL/ARR resistance-per-via loss.
Independent anchored/symmetric unscaled X/Y geometry dimensions are supported.
Co-calibration, other geometry-variable modes, dielectric bricks, edge vias,
general via skin loss and unsupported material semantics reject explicitly. Components
require the circuit wrapper. Parsed unsupported data remain in `SonnetProject`.
`max_bytes` bounds owned raster masks, material maps, source and basis workspace
before allocation. It uses the same raw-payload convention as `solve_planar`.
Public PEC lowering omits unused material maps; adapters requesting material
details retain those maps and their overlap checks."""
function sonnet_planar_problem(p::SonnetProject;freq::Real=1e9,grid=nothing,
        variables=Dict{String,Float64}(),_materials::Bool=false,_details::Bool=false,
        _allow_portless::Bool=false,scalar_files=nothing,
        scalar_root=dirname(p.source),scalar_outside::Symbol=:reject,
        scalar_max_files::Integer=64,scalar_max_bytes::Integer=8*1024^2,
        scalar_max_nodes::Integer=100000,scalar_max_line_bytes::Integer=16384,
        scalar_max_storage::Integer=64*1024^2,
        max_bytes::Integer=_default_max_dense_payload_bytes())
    isfinite(freq) && freq>0 || throw(ArgumentError("frequency must be positive and finite"))
    freq=_circuit_stored_real(freq,"native geometry frequency")
    limit=_spice_limit("max_bytes",max_bytes)
    _enforce_payload_limit(1024,limit,"native raster source workspace","max_bytes")
    grid=_sonnet_raster_grid(p,grid)
    source_workspace=_sonnet_raster_source_workspace(p)
    _enforce_payload_limit(source_workspace,limit,"native raster source workspace","max_bytes")
    scalar_workspace=0
    if scalar_files!==nothing || (!(variables isa SonnetScalarVariables) && _sonnet_has_scalar_tables(p))
        variables=_sonnet_scalar_variables(p,variables;scalar_files,
            max_bytes=min(scalar_max_storage,limit-source_workspace),
            root=scalar_root,outside=scalar_outside,max_files=scalar_max_files,
            max_bytes_source=scalar_max_bytes,max_nodes=scalar_max_nodes,max_line_bytes=scalar_max_line_bytes)
        scalar_workspace=_sonnet_scalar_payload(variables)
        p=_sonnet_scalar_project(p,variables)
    end
    source=p
    isempty(p.components) || throw(ArgumentError("native SMD components require the circuit adapter"))
    physical=_sonnet_stack_geometry(p,freq,grid,variables;max_bytes=limit-scalar_workspace)
    p=physical.geometry_project
    variables=physical.variables
    val(t)=sonnet_variable_value(p,t;variables=variables,freq=freq)
    ls=p.length_scale
    gr=physical.grid;st=physical.stack;layers=st.layers
    a,b=gr.a,gr.b;nx,ny=gr.nx,gr.ny
    native_nx=_file_integer(p.box[4])÷2;native_ny=_file_integer(p.box[5])÷2
    p=_sonnet_raster_wall_project(p,a,b,native_nx,native_ny)
    L=length(layers)
    brick_materials=Dict{String,Vector{String}}(); brick_techlayers=Dict{String,NamedTuple{(:material,:level),Tuple{String,Int}}}()
    if any(poly->poly.kind==:brick,p.polygons)
        isempty(p.records) && throw(ArgumentError(
            "dielectric bricks require the parsed GEO tech-layer " *
            "records; programmatic projects lack a brick material table"))
        brick_materials,brick_techlayers=_sonnet_brick_tables(p)
        # Compare the levels of the file. Thick metal has renumbered those of `p`.
        for poly in source.polygons
            poly.kind==:brick && haskey(brick_techlayers,poly.technology) || continue
            level=brick_techlayers[poly.technology].level
            level==poly.level || throw(ArgumentError(
                "brick polygon $(poly.id) level $(poly.level) disagrees with " *
                "brick tech layer $(poly.technology) level $level"))
        end
    end
    store_surfaces=_details || _materials
    geometry_workspace=_checked_payload_sum("native raster geometry workspace",
        source_workspace,scalar_workspace,_sonnet_raster_mask_workspace(p,gr;surfaces=store_surfaces))
    _enforce_payload_limit(geometry_workspace,limit,"native raster geometry workspace","max_bytes")
    sheets=SheetLevel[]; sheetidx=Dict{Int,Int}(); masks=Dict{Int,BitMatrix}()
    vias=ViaLevel[]; via_sigma=Float64[];via_group=Dict{Tuple{Int,Float64},Int}()
    via_polygon_level=Dict{Tuple{Int,Int},Int}();open_via_polygons=Set{Int}()
    bricks=BrickLevel[];brick_group=Dict{Tuple{Int,ComplexF64},Int}()
    bar_pending=Tuple{SonnetPolygon,Int,Int,BitMatrix}[]
    surface_by_level=Dict{Int,Matrix{ComplexF64}}()
    function native_sheet(level)
        if !haskey(sheetidx,level)
            push!(sheets,sheet_level(L-1-level,nx,ny))
            sheetidx[level]=length(sheets)
            store_surfaces && (surface_by_level[level]=zeros(ComplexF64,nx,ny))
        end
        return sheets[sheetidx[level]]
    end
    for poly in p.polygons
        if poly.material!=-1 && poly.kind!=:brick
            0<=poly.material<length(p.metals) || throw(ArgumentError("invalid metal index on polygon $(poly.id)"))
            _materials || throw(ArgumentError("polygon $(poly.id) uses material index $(poly.material); non-PEC metal loss/thickness requires the material adapter"))
            poly.kind==:sheet && sonnet_metal_zs(p,p.metals[poly.material+1],freq;variables=variables)
        end
        if poly.kind==:sheet
            0<=poly.level<L || throw(ArgumentError("sheet level $(poly.level) outside native stack"))
            sh=native_sheet(poly.level)
            tmp=sheet_level(sh.interface,nx,ny)
            rasterize_poly!(tmp,gr,poly.vertices[1,:],poly.vertices[2,:])
            any(tmp.mask) || throw(ArgumentError("polygon $(poly.id) vanished at raster resolution"))
            zs=poly.material==-1 ? 0.0im : sonnet_metal_zs(p,p.metals[poly.material+1],freq;variables=variables)
            if !isfinite(zs)
                # An infinite film impedance carries no current, so the sheet
                # contributes no metal (verified native INF loss entries).
                masks[poly.id]=falses(nx,ny)
                continue
            end
            surface=store_surfaces ? surface_by_level[poly.level] : nothing
            for cell in eachindex(tmp.mask)
                tmp.mask[cell] || continue
                store_surfaces && sh.mask[cell] && surface[cell]!=zs && throw(ArgumentError(
                    "different sheet materials overlap in cell $cell on native level $(poly.level); refine the raster or define a composite conductor"))
                store_surfaces && (surface[cell]=zs)
            end
            masks[poly.id]=copy(tmp.mask)
            sh.mask .|= tmp.mask
            # A sheet touching a box wall is galvanically connected even
            # where no driven port is present on that wall.
            xmin,xmax=extrema(@view poly.vertices[1,:]);ymin,ymax=extrema(@view poly.vertices[2,:])
            xmin<=0<=xmax && (sh.connect_west .|= tmp.mask[1,:])
            xmin<=a<=xmax && (sh.connect_east .|= tmp.mask[end,:])
            ymin<=0<=ymax && (sh.connect_south .|= tmp.mask[:,1])
            ymin<=b<=ymax && (sh.connect_north .|= tmp.mask[:,end])
        elseif poly.kind==:brick
            0<=poly.level<L || throw(ArgumentError(
                "brick level $(poly.level) outside native stack"))
            epsr=_sonnet_brick_epsr(p,brick_materials,brick_techlayers,
                poly,freq,variables,val)
            _sonnet_brick_zparts(p,poly,val)
            tmp=sheet_level(0,nx,ny)
            rasterize_poly!(tmp,gr,poly.vertices[1,:],poly.vertices[2,:])
            any(tmp.mask) || throw(ArgumentError(
                "brick polygon $(poly.id) vanished at raster resolution"))
            # A brick on metal level lev extends upward through the
            # dielectric layer above that plane: native row
            # lev+1 in file order, solver layer L-lev (st.layers is
            # bottom-up; brickcap level 1 -> layer 2, chipcap level 2 ->
            # layer 2).  Bricks sharing (layer,epsr) merge into one
            # BrickLevel; distinct materials on the same layer must not
            # overlap in a cell.
            layer=L-poly.level
            key=(layer,epsr)
            bi=get(brick_group,key,0)
            if iszero(bi)
                push!(bricks,brick_level(layer,nx,ny,epsr))
                bi=length(bricks);brick_group[key]=bi
            end
            for (other,b) in enumerate(bricks)
                (other==bi || b.layer!=layer) && continue
                any(i->b.mask[i] && tmp.mask[i],eachindex(b.mask)) && throw(ArgumentError(
                    "different brick materials overlap in cells on " *
                    "native level $(poly.level); refine the raster or " *
                    "define one brick material per cell"))
            end
            bricks[bi].mask .|= tmp.mask
            masks[poly.id]=copy(tmp.mask)
        else
            target=poly.target=="GND" ? L-1 : poly.target=="TOP" ? -1 : _file_integer(poly.target)
            lo,hi=minmax(poly.level,target)
            -1<=lo<hi<=L-1 || throw(ArgumentError("via $(poly.id) target outside stack"))
            tmp=sheet_level(0,nx,ny)
            rasterize_poly!(tmp,gr,poly.vertices[1,:],poly.vertices[2,:])
            any(tmp.mask) || throw(ArgumentError("via polygon $(poly.id) vanished at raster resolution"))
            mode="SOLID" in poly.flags || "FULL" in poly.flags ? :full :
                "VERTICES" in poly.flags ? :vertices : "CENTER" in poly.flags ? :center :
                "BAR" in poly.flags ? :bar : :ring
            if mode==:bar
                # BAR polygons merge with adjacent bars into one wider via
                # resolved after every footprint is rasterized (native
                # "Simplifying Bar Vias" grouping), so they defer here.
                push!(bar_pending,(poly,lo,hi,copy(tmp.mask)))
                continue
            end
            via_mask=_planar_via_mesh_mask(tmp.mask,poly.vertices,gr,mode)
            masks[poly.id]=via_mask
            sigma=_sonnet_via_sigma(p,poly,gr,st,via_mask,freq,variables)
            # A zero-conductivity ARR column is a perfect insulator — Lite
            # runs it as an open circuit, so the axial element and the
            # generated endpoint pads are skipped.
            if iszero(sigma)
                push!(open_via_polygons,poly.id)
                continue
            end
            if sigma isa Complex && via_sigma isa Vector{Float64}
                via_sigma=ComplexF64.(via_sigma)
                via_group=Dict{Tuple{Int,ComplexF64},Int}((k[1],ComplexF64(k[2]))=>v for (k,v) in via_group)
            end
            for lev in lo+1:hi
                layer=L-lev
                key=(layer,sigma)
                vi=get(via_group,key,0)
                for (other,v) in enumerate(vias)
                    v.layer==layer && any(v.uni .& via_mask) &&
                        (other!=vi || isfinite(sigma)) && throw(ArgumentError(
                            "native via resistance polygons overlap in layer $layer; refine the raster or combine their physical models"))
                end
                if vi==0
                    push!(vias,via_level(layer,nx,ny));push!(via_sigma,sigma)
                    vi=length(vias);via_group[key]=vi
                end
                vias[vi].uni .|= via_mask
                vias[vi].tap .|= via_mask
                via_polygon_level[(poly.id,layer)]=vi
            end
        end
    end
    if !isempty(bar_pending)
        resolved=_sonnet_bar_resolve(p,gr,st,freq,variables,bar_pending,masks,open_via_polygons)
        # Every member of a merged group resolves to the same mask object;
        # emit each merged column once per layer while mapping all member
        # polygons.
        emitted=Set{Tuple{UInt,Int}}()
        for (poly,lo,hi,footprint) in bar_pending
            haskey(resolved,poly.id) || continue
            via_mask,sigma=resolved[poly.id]
            masks[poly.id]=via_mask
            if sigma isa Complex && via_sigma isa Vector{Float64}
                via_sigma=ComplexF64.(via_sigma)
                via_group=Dict{Tuple{Int,ComplexF64},Int}((k[1],ComplexF64(k[2]))=>v for (k,v) in via_group)
            end
            for lev in lo+1:hi
                layer=L-lev
                key=(layer,sigma)
                vi=get(via_group,key,0)
                if !((objectid(via_mask),layer) in emitted)
                    push!(emitted,(objectid(via_mask),layer))
                    for (other,v) in enumerate(vias)
                        v.layer==layer && any(v.uni .& via_mask) &&
                            (other!=vi || isfinite(sigma)) && throw(ArgumentError(
                                "native via resistance polygons overlap in layer $layer; refine the raster or combine their physical models"))
                    end
                    if vi==0
                        push!(vias,via_level(layer,nx,ny));push!(via_sigma,sigma)
                        vi=length(vias);via_group[key]=vi
                    end
                    vias[vi].uni .|= via_mask
                    vias[vi].tap .|= via_mask
                end
                via_polygon_level[(poly.id,layer)]=vi
            end
        end
    end
    # Existing physical sheets retain their material on overlaps. Generated
    # films share one tangential field and their conductances add.
    generated_endpoints=Dict{Int,BitMatrix}()
    for poly in p.polygons
        poly.id in open_via_polygons && continue
        _sonnet_via_endpoints(p,poly) || continue
        target=poly.target=="GND" ? L-1 : poly.target=="TOP" ? -1 : _file_integer(poly.target)
        endpoint=masks[poly.id]
        if "COVERS" in poly.flags
            footprint=sheet_level(0,nx,ny)
            rasterize_poly!(footprint,gr,poly.vertices[1,:],poly.vertices[2,:])
            endpoint=footprint.mask
        end
        # Fully covered endpoints already carry the original physical
        # sheet current; avoid evaluating an unused film or wide fallback.
        uncovered=false
        for level in (poly.level,target)
            level in (-1,L-1) && continue
            index=get(sheetidx,level,0)
            if iszero(index)
                uncovered=any(endpoint)
            else
                mask=sheets[index].mask
                generated=get(generated_endpoints,level,nothing)
                uncovered=any(cell->endpoint[cell] && (!mask[cell] ||
                    (generated!==nothing && generated[cell])),eachindex(endpoint))
            end
            uncovered && break
        end
        uncovered || continue
        zs=_sonnet_via_endpoint_zs(p,poly,st,freq,variables)
        for level in (poly.level,target)
            level in (-1,L-1) && continue
            pad=native_sheet(level)
            generated=get!(generated_endpoints,level) do
                falses(nx,ny)
            end
            for cell in eachindex(endpoint)
                endpoint[cell] || continue
                pad.mask[cell] && !generated[cell] && continue
                if store_surfaces
                    surface_by_level[level][cell]=generated[cell] ?
                        _sonnet_via_parallel_zs(surface_by_level[level][cell],zs) : zs
                end
                pad.mask[cell]=true;generated[cell]=true
            end
        end
    end
    polydict=Dict(q.id=>q for q in p.polygons)
    port_workspace=_sonnet_raster_port_workspace(p,gr,masks,polydict)
    _enforce_payload_limit(_checked_payload_sum("native raster source attachment",
        geometry_workspace,port_workspace),limit,"native raster source attachment","max_bytes")
    ports=PlanarPort[]
    numbers=Int[]; port_z0=ComplexF64[];port_weights=Float64[]
    cup_terminals=NamedTuple[]
    port_drp=Dict{Int,NamedTuple}()
    # Programmatically assembled projects carry no records; parsed projects
    # always keep their GEO section for the reference-plane lookup.
    refplanes=NamedTuple[]
    if !isempty(p.records)
        geo=_sonnet_section(p.records,"GEO",p.source)
        refplanes=_sonnet_refplanes(geo,something(findfirst(
            r->_sonnet_ieq(r.tokens[1],"NUM"),geo),length(geo)+1),p.source)
    end
    for ps in p.ports
        # The POR1 kind token is required but descriptive: Lite types every
        # port by placement and ignores the token value (verified 18.53 —
        # arbitrary tokens on sheet, box-wall and via ports all parse and
        # solve silently as the geometry-determined type). The CUPGRP
        # group block is the structural piece: a grouped port attaches as
        # an open-edge terminal with a generated cover return and its
        # group's feed admittance is removed by a standard solve.
        poly=polydict[ps.polygon]
        q=ps.values
        z0=_sonnet_port_reference(p,ps,freq,variables)
        row=_sonnet_port_refplane(p,ps.values,variables,freq,p.source,
            isempty(ps.records) ? 0 : first(ps.records).line)
        if poly.kind==:via
            ps.kind==:cup && throw(ArgumentError(
                "native CUP via-polygon port requires its co-calibrated via adapter"))
            row===nothing || throw(ArgumentError(
                "native via port $(abs(ps.number)) independent reference plane requires its via-feed adapter"))
            # A grounded (number 0) port on a via polygon shorts its
            # terminals: the column connects its levels exactly like a
            # portless via, which the via basis already provides.
            ps.number==0 && continue
            # Every token solves as a standard port on a via polygon
            # (Lite-verified: VIA/STD/XYZ on a via terminating at an
            # interior level produce identical "Standard port" output), so
            # no cover-termination gate applies.
            target=poly.target=="GND" ? L-1 : poly.target=="TOP" ? -1 : _file_integer(poly.target)
            lo,hi=minmax(poly.level,target)
            path_layers=[L-lev for lev in lo+1:hi]
            height=sum(real(st.layers[layer].thickness) for layer in path_layers)
            height>0 || throw(ArgumentError("via port has nonpositive physical path length"))
            for layer in path_layers
                vi=get(via_polygon_level,(poly.id,layer),0)
                vi==0 && throw(ArgumentError("via port lacks current bases"))
                for cell in findall(vec(masks[poly.id]))
                    push!(ports,PlanarPort(vi,:via,cell:cell,z0;polarity=ps.number<0 ? -1 : 1))
                    push!(numbers,abs(ps.number));push!(port_z0,z0)
                    push!(port_weights,real(st.layers[layer].thickness)/height)
                end
            end
            continue
        end
        poly.kind==:sheet || throw(ArgumentError("sheet port must reference a sheet"))
        index,next=_sonnet_port_edge_indices(poly.vertices,ps.edge)
        v=poly.vertices
        _sonnet_box_port_edge_inside(v,ps.edge,a,b,native_nx,native_ny) ||
            throw(ArgumentError("native box-port edge is partially or entirely outside the box"))
        wall=v[1,index]==v[1,next]==0. ? :west : v[1,index]==v[1,next]==a ? :east :
            v[2,index]==v[2,next]==0. ? :south : v[2,index]==v[2,next]==b ? :north : nothing
        drp_spec=nothing
        if ps.kind==:cup && wall===nothing
            # Co-calibrated ports attach on open interior edges and return
            # through a generated cover via. A CUP token on a box wall
            # degrades to the standard wall port natively (Lite-verified:
            # g2_cup/xg2_cup both solve as "Standard port"), so wall
            # placements skip this path entirely; an interior edge that
            # is not open still rejects inside the terminal staging.
            cup=_sonnet_cup_terminal(p,ps,poly,
                sheets[sheetidx[poly.level]].mask,masks[poly.id],
                sheetidx[poly.level],gr,variables,freq,z0)
            # A CUP terminal's independent reference plane shifts into the pad
            # by the declared length. The launch junction is already removed by
            # the group's co-calibration standard, so the terminal's feed spec
            # only carries the pad-edge strip the plane slides through.
            row===nothing ||
                (cup=(;cup...,refplane=(mode=row.mode,length=row.length,
                    record=isempty(ps.records) ? nothing : first(ps.records),
                    kind=:pin,padedge=cup.padedge,
                    level=cup.terminal.level,edge=cup.terminal.edge,
                    xaxis=_is_planar_x_terminal(cup.terminal.wall))))
            push!(cup_terminals,cup)
            continue
        end
        if wall===nothing && row!==nothing
            throw(ArgumentError(
                "native gap port $(abs(ps.number)) independent reference plane requires its strip-feed adapter"))
        end
        if wall!==nothing
            rp=_sonnet_drp_wall(refplanes,wall)
            rp!==nothing && row!==nothing && throw(ArgumentError(
                "native port $(abs(ps.number)) reference plane conflicts with the DRP1 record on the $wall box wall"))
            if rp!==nothing
                span=rp.arg*ls
                perp=(wall in (:west,:east) ? a/native_nx : b/native_ny)/2
                name=wall==:west ? "left" : wall==:east ? "right" :
                    wall==:south ? "top" : "bottom"
                drp_length=0.0
                if rp.mode===:fix && span>0
                    span<=5*perp+1e-9*perp && throw(ArgumentError(
                        "Reference plane for port $(abs(ps.number)) on $name box wall is too short."))
                    drp_length=span
                elseif rp.mode===:link
                    # The editor writes the polygon id after LINK. A number
                    # that is no id counts the polygons in file order.
                    drp_length=_sonnet_drp_link_length(rp,
                        merge(Dict(i=>q for (i,q) in enumerate(p.polygons)),
                            Dict(q.id=>q for q in p.polygons)),wall,a,b,p.source)
                end
                drp_spec=rp.mode===:fix && span<=0 ? nothing :
                    rp.mode===:none && span<=0 ? nothing :
                    (mode=rp.mode,length=drp_length,
                        calibration=rp.mode===:none ? span : drp_length,
                        record=rp.record,kind=:wall)
            elseif row!==nothing
                span=row.length
                row.mode===:fix || (span=0.0)
                if span>0
                    perp=(wall in (:west,:east) ? a/native_nx : b/native_ny)/2
                    name=wall==:west ? "left" : wall==:east ? "right" :
                        wall==:south ? "top" : "bottom"
                    span<=5*perp+1e-9*perp && throw(ArgumentError(
                        "Reference plane for port $(abs(ps.number)) on $name box wall is too short."))
                end
                drp_spec=(mode=row.mode,length=span,calibration=row.length,
                    record=isempty(ps.records) ? nothing : first(ps.records),
                    kind=:wall)
            end
        end
        if wall===nothing
            # Port zero is a normal port during the solve and is shorted
            # out of the reported network (documented em behavior); the
            # terminal carries no contraction label, so its gap voltage
            # is clamped to zero — an ideal short at that location.
            start,finish=_sonnet_shared_port_segment(p,poly,index,next,
                _SONNET_EDGE_TOLERANCE*min(gr.dx,gr.dy))
            dx,dy=finish[1]-start[1],finish[2]-start[2]
            # Native Lite 18.53 itself rejects diagonal source ports
            # ("Illegal circuit configuration. Port is diagonal."), so the
            # adapter rejection is parity, not a missing capability —
            # archived probes live in test/fixtures/native_diag_port_probes.
            min(abs(dx)/gr.dx,abs(dy)/gr.dy)<=_SONNET_EDGE_TOLERANCE ||
                throw(ArgumentError("diagonal native gap port is rejected natively"))
            direction=abs(dx)<abs(dy) ? :x : :y
            coordinate=direction==:x ? start[1]/gr.dx : start[2]/gr.dy
            edge=clamp(round(Int,coordinate),1,(direction==:x ? nx : ny)-1)
            abs(coordinate-edge)<=_SONNET_EDGE_TOLERANCE ||
                throw(ArgumentError("gap port is not aligned to the selected raster grid"))
            sh=sheets[sheetidx[poly.level]]
            lower,upper=direction==:x ? minmax(start[2],finish[2]) : minmax(start[1],finish[1])
            spacing=direction==:x ? gr.dy : gr.dx
            # The raster decides about a cell whose centre is an end of the edge.
            driven(cell)=direction==:x ? sh.mask[edge,cell] && sh.mask[edge+1,cell] :
                sh.mask[cell,edge] && sh.mask[cell,edge+1]
            slack=_SONNET_EDGE_TOLERANCE*spacing
            candidates=findall(1:(direction==:x ? ny : nx)) do cell
                center=(cell-.5)*spacing
                lower+slack<center<upper-slack ||
                    (lower-slack<=center<=upper+slack && driven(cell))
            end
            isempty(candidates) && throw(ArgumentError("gap port edge vanished at raster resolution"))
            span=first(candidates):last(candidates)
            push!(ports,PlanarPort(sheetidx[poly.level],direction,edge,span,z0;
                polarity=ps.number<0 ? -1 : 1))
            push!(numbers,abs(ps.number)); push!(port_z0,z0)
            push!(port_weights,1.)
            continue
        end
        mask=masks[poly.id]
        occupied=wall==:west ? (@view mask[1,:]) : wall==:east ? (@view mask[end,:]) :
            wall==:south ? (@view mask[:,1]) : (@view mask[:,end])
        any(occupied) || throw(ArgumentError("port $(ps.number) disappeared at raster resolution"))
        # Select only the connected wall segment containing the native port.
        axis=wall in (:west,:east) ? 2 : 1;spacing=axis==2 ? gr.dy : gr.dx
        coordinate=(v[axis,index]/2+v[axis,next]/2)/spacing
        # The middle of the edge is a grid line when the port has an even number
        # of cells or its ends are cell centres. Only one side may be metal then.
        above,below=clamp.(floor.(Int,coordinate.+(_SONNET_EDGE_TOLERANCE,
            -_SONNET_EDGE_TOLERANCE)).+1,1,length(occupied))
        center=occupied[above] ? above : below
        occupied[center] || throw(ArgumentError("port $(ps.number) does not lie on rasterized metal"))
        firstcell=lastcell=center
        while firstcell>1 && occupied[firstcell-1];firstcell-=1;end
        while lastcell<length(occupied) && occupied[lastcell+1];lastcell+=1;end
        sh=sheets[sheetidx[poly.level]]
        flags=wall==:west ? sh.connect_west : wall==:east ? sh.connect_east : wall==:south ? sh.connect_south : sh.connect_north
        flags[firstcell:lastcell].=true
        # The undriven wall half-rooftops impose V=0 — a row reference plane
        # declared on a grounded terminal is meaningless, so it must not be
        # silently eaten. A wall-scoped DRP still serves the other ports.
        ps.number==0 && (row===nothing ||
            throw(ArgumentError("native grounded port 0 cannot carry a reference plane")))
        ps.number==0 && continue
        push!(ports,PlanarPort(sheetidx[poly.level],wall,firstcell:lastcell,z0;
            polarity=ps.number<0 ? -1 : 1))
        push!(numbers,abs(ps.number)); push!(port_z0,z0)
        push!(port_weights,1.)
        drp_spec!==nothing && (port_drp[length(ports)]=drp_spec)
    end
    ports,numbers,port_z0,port_weights,port_drp=
        _sonnet_join_wall_ports(ports,numbers,port_z0,port_weights,port_drp)
    order=sortperm(numbers); ports=ports[order]; numbers=numbers[order]; port_z0=port_z0[order]
    port_weights=port_weights[order]
    feed_drp=[get(port_drp,i,nothing) for i in order]
    _enforce_payload_limit(_checked_payload_sum("native raster basis construction",
        geometry_workspace,port_workspace,_sonnet_raster_basis_workspace(gr,sheets,vias,bricks)),
        limit,"native raster basis construction","max_bytes")
    # Terminal adapters first lower a genuinely source-free geometry clone,
    # then attach their physical source. Do not invent a temporary driven
    # terminal or change the public requirement for a nonempty port list.
    problem=if isempty(ports) && (_allow_portless || !isempty(cup_terminals))
        planar_validate(st)
        basis=build_planar_basis(gr,sheets,ports;vias=vias,bricks=bricks)
        planar_basis_count(basis)>0 || throw(ArgumentError("no basis functions: check masks/connections"))
        PlanarProblem(st,gr,sheets,ports,vias,basis,VolLevel[],bricks)
    else
        build_planar_problem(st,gr,sheets,ports;vias=vias,bricks=bricks)
    end
    cup_paths=NamedTuple[]
    if !isempty(cup_terminals)
        # The CUP label space needs the contraction bookkeeping: a plain
        # problem lowering cannot carry its group's de-embed contract.
        _details || throw(ArgumentError(
            "native CUP co-calibrated port requires its calibration-group adapter"))
        np=length(ports)
        returns=planar_terminal_returns(problem,
            PlanarPort[t.terminal for t in cup_terminals];
            ground_direction=[t.direction for t in cup_terminals],
            max_bytes=limit-geometry_workspace-port_workspace)
        problem=returns.problem;cup_paths=returns.paths
        # Each physical port — original or generated return — maps to
        # exactly one contraction column carrying its label and weight.
        # `map_polarities` holds the label rail sign: a via port's own
        # polarity also encodes its return direction, which is internal
        # to the physical problem and must not look like a negative rail.
        ports=problem.ports
        numbers2=Int[];z02=ComplexF64[];weights2=Float64[];map_polarities=Int[]
        feed_drp2=Vector{Any}(undef,length(ports));fill!(feed_drp2,nothing)
        for i in eachindex(ports)
            col=findfirst(!iszero,view(returns.contraction,i,:))
            col===nothing && throw(ArgumentError("native CUP return port lacks its terminal mapping"))
            w=returns.contraction[i,col]
            if col<=np
                push!(numbers2,numbers[col]);push!(z02,port_z0[col])
                push!(weights2,port_weights[col]*w);push!(map_polarities,ports[i].polarity)
                feed_drp2[i]=feed_drp[col]
            else
                t=cup_terminals[col-np]
                push!(numbers2,t.number);push!(z02,t.z0);push!(weights2,w)
                push!(map_polarities,t.terminal.polarity)
                feed_drp2[i]=get(t,:refplane,nothing)
            end
        end
        numbers,port_z0,port_weights=numbers2,z02,weights2
        feed_drp=feed_drp2
        added=length(problem.vias)-length(vias)
        via_sigma=vcat(via_sigma,fill(Inf,added))
        vias=problem.vias
    end
    if _details
        # Grounded terminals (number 0) get no label: their contraction row
        # stays zero, clamping the port voltage to zero in the balanced
        # solve — the documented port-zero shorting rule.
        labels=sort!(filter!(!iszero,unique(numbers))); contraction=zeros(length(ports),length(labels)); z0=ComplexF64[]
        for (j,label) in enumerate(labels)
            inds=findall(==(label),numbers)
            all(port_z0[i]==port_z0[first(inds)] for i in inds) || throw(ArgumentError("native terminals sharing a port must have equal reference impedance"))
            contraction[inds,j].=port_weights[inds]; push!(z0,port_z0[first(inds)])
        end
        sheet_zs=[surface_by_level[level]
            for level in sort(collect(keys(sheetidx));by=level->sheetidx[level])]
        terminal_maps=_sonnet_terminal_maps(contraction,
            isempty(cup_terminals) ? [port.polarity for port in ports] : map_polarities)
        cup_standards=NamedTuple[]
        if !isempty(cup_terminals)
            surface_zs=Dict(i=>sheet_zs[i] for i in eachindex(sheet_zs))
            for members in _sonnet_cup_solve_groups(cup_terminals,
                    [path.direction for path in cup_paths])
                group_members=[cup_terminals[k] for k in members]
                indices=Int[findfirst(==(cup_terminals[k].number),labels) for k in members]
                all(i->i!==nothing,indices) || throw(ArgumentError(
                    "native CUP terminal label is missing from the solved network"))
                push!(cup_standards,(;indices,
                    signs=[cup_terminals[k].terminal.polarity for k in members],
                    ports=returns.contraction[:,np.+members],
                    standard=_sonnet_cup_standard(st,gr,sheets,group_members,
                        [cup_paths[k] for k in members],surface_zs;
                        max_bytes=limit-geometry_workspace-port_workspace,
                        bricks=bricks)))
            end
        end
        model=(;problem,contraction=terminal_maps.contraction,
            floating_common=terminal_maps.floating_common,z0,sheet_zs,via_sigma,labels,geometry_project=p,
            scalar_files=_sonnet_scalar_files(variables),cup_standards,feed_drp)
        payload=_checked_payload_sum("native retained raster model",
            _sonnet_raster_retained_payload(model,source),scalar_workspace,
            [_sonnet_cup_standard_payload(std.standard,length(ports))
                for std in cup_standards]...)
        _enforce_payload_limit(payload,limit,"native retained raster model","max_bytes")
        return merge(model,(;payload))
    end
    # Grounded terminals (number 0) share no external label, so any number
    # of them is legal here; only driven labels require uniqueness.
    allunique(n for n in numbers if !iszero(n)) ||
        throw(ArgumentError("native shared terminals require solve_sonnet_project for network contraction"))
    return problem
end

# ---------------- wall feed-line de-embedding (DRP1) ----------------
#
# Lite 18.53 probe findings (validation/sonnet_stripline/drp_feed_reference):
# `OPTIONS -d` emits de-embedded S for every wall port even without DRP
# records — the default removes the launch discontinuity only. `DRP1 <wall>
# NONE [callen]` is the same removal with calibration standards of the length
# `callen`, and a declared plane has standards of its own length; short ones
# change S and the reported feed parameters. `DRP1 <wall> FIX <len>` unrolls a
# feed line of the declared length (the native too-short diagnostic below 5
# half-cells is preserved at problem build). `DRP1 <wall> LINK` unrolls a
# feed line whose length is the wall-to-vertex distance projected on the
# feed direction. The removed per-port network is the launch junction
# admittance cascaded with the uniform feed-line section — both extracted
# here from double-delay thru-standards sharing the port's wall-edge strip
# cross-section, the physical characterization solve the de-embed needs.

"""Thru-standard [`PlanarProblem`](@ref) for a wall port's feed cross-section:
the port's wall-edge strip continued uniformly across a box of the same
stackup and transverse extent, fed by the same wall-port type on both
ends. `nfeed` is the feed-direction cell count."""
function _sonnet_feed_standard(prob::PlanarProblem,port::PlanarPort,nfeed::Integer)
    nfeed>=2 || throw(ArgumentError("feed standard needs at least 2 cells"))
    gr=prob.grid; sheet=prob.sheets[port.level]
    mark(n,cells)=begin v=falses(n); v[cells].=true; v end
    if port.wall in (:west,:east)
        grid_s=CellGrid(nfeed*gr.dx,gr.b,nfeed,gr.ny;walls=gr.walls)
        sm=falses(nfeed,gr.ny); sm[:,port.cells].=true
        c=mark(gr.ny,port.cells)
        sh=SheetLevel(sheet.interface,sm,c,c,falses(nfeed),falses(nfeed))
        ports=[PlanarPort(1,:west,port.cells,port.z0),
            PlanarPort(1,:east,port.cells,port.z0)]
    else
        grid_s=CellGrid(gr.a,nfeed*gr.dy,gr.nx,nfeed;walls=gr.walls)
        sm=falses(gr.nx,nfeed); sm[port.cells,:].=true
        c=mark(gr.nx,port.cells)
        sh=SheetLevel(sheet.interface,sm,falses(nfeed),falses(nfeed),c,c)
        ports=[PlanarPort(1,:south,port.cells,port.z0),
            PlanarPort(1,:north,port.cells,port.z0)]
    end
    st=prob.stack
    return build_planar_problem(
        PlanarStackup(st.layers,st.bottom,st.top,grid_s.a,grid_s.b),
        grid_s,[sh],ports)
end

# Sheet impedance along a feed's cross-section, taken at the port's box wall.
# `edge` names another cell column: a pin's own pad edge.
function _sonnet_feed_profile(prob,port,sheet_zs,edge=nothing)
    sheet_zs===nothing && return nothing
    xaxis=port.wall in (:west,:east);src=sheet_zs[port.level]
    cell=edge!==nothing ? edge : port.wall in (:west,:south) ? 1 : size(src,xaxis ? 1 : 2)
    return xaxis ? src[cell,:] : src[:,cell]
end

# Cells of a feed's shorter standard: as long as the declared plane or
# calibration length `len`, as in the native program. Without one, enough
# cells for 0.35 rad of electrical length at the highest stackup epsilon, but
# not more than for three cross-sections of the box: the fields of the two
# ends have decayed there.
function _sonnet_feed_cells(prob,port,freq,len=0.)
    stack=prob.stack;xaxis=port.wall in (:west,:east)
    spacing=xaxis ? prob.grid.dx : prob.grid.dy
    len>0 && return clamp(round(Int,len/spacing),2,512)
    ee=maximum(real(l.epsr*l.mur) for l in stack.layers)
    k0=2π*freq/299792458.0
    section=max(xaxis ? stack.b : stack.a,sum(real(l.thickness) for l in stack.layers))
    return clamp(ceil(Int,min(0.35/(k0*sqrt(ee)),3section)/spacing),8,512)
end

# The calibrated line `cal.line` continued to the length `len`.
function _sonnet_feed_line(prob,cal,len,freq)
    len≈cal.length && return cal.line
    zc,gl=_line_params_of_abcd(cal.line)
    # The logarithm is known up to full turns. The strip is slower than the
    # fastest layer and faster than the slowest one.
    ee=extrema(real(l.epsr*l.mur) for l in prob.stack.layers)
    turn=2π*freq/299792458.0*cal.length*sum(sqrt,ee)/2
    gl+=2π*im*round((turn-imag(gl))/2π)
    return planar_line_abcd(zc,gl*(len/cal.length))
end

"""Feed-line characterization `(yd, zc, gamma)` for a wall port's launch
section, extracted by Rautio double-delay on two thru-standards of length
`nfeed` and `2*nfeed` feed-direction cells (`_sonnet_feed_cells`)."""
function _sonnet_feed_params(prob::PlanarProblem,port::PlanarPort,freq;
        nfeed::Integer=_sonnet_feed_cells(prob,port,freq),sheet_zs=nothing,
        profile_edge=nothing,solve_kw...)
    gr=prob.grid
    len=nfeed*(port.wall in (:west,:east) ? gr.dx : gr.dy)
    # Modal-grid overrides (mx/my) name a density on the *solved* problem's
    # feed axis — re-emit them at the same density on each standard's own
    # length or the longer 2n standard is under-resolved and the pair stops
    # being consistent (the mx=my=2nx default already does this).
    modescale(nf)=let x=port.wall in (:west,:east)
        x ? (;mx=ceil(Int,get(solve_kw,:mx,2*gr.nx)*nf/gr.nx)) :
            (;my=ceil(Int,get(solve_kw,:my,2*gr.ny)*nf/gr.ny))
    end
    # The standard's strip carries the port's launch-edge surface impedance
    # profile, extended uniformly along the feed direction.
    profile=_sonnet_feed_profile(prob,port,sheet_zs,profile_edge)
    function solve(prob2)
        nf=port.wall in (:west,:east) ? prob2.grid.nx : prob2.grid.ny
        skw=merge((;solve_kw...),modescale(nf))
        profile===nothing && return solve_planar(prob2,freq;skw...)
        z=port.wall in (:west,:east) ? repeat(transpose(profile),nf,1) : repeat(profile,1,nf)
        return solve_planar(prob2,freq;surface_zs=[z],skw...)
    end
    yl=solve(_sonnet_feed_standard(prob,port,nfeed)).y
    y2=solve(_sonnet_feed_standard(prob,port,2*nfeed)).y
    # A narrow wall launch carries a series term as well as the shunt
    # junction — the group extractor recovers the full symmetric launch
    # box `E` from `T1 = E L E`, `T2 = E L^2 E`, not just a shunt `yd`.
    return planar_group_double_delay_calibrate(yl,y2;length=len,tol=0.05,
        max_bytes=get(solve_kw,:max_bytes,_default_max_dense_payload_bytes()))
end

# Wall ports whose number names another terminal too.
function _sonnet_joined_wall_ports(model)
    C=model.contraction
    return Int[i for i in axes(C,1) if model.problem.ports[i].wall in (:west,:east,:south,:north) &&
        any(j->!iszero(C[i,j]) && count(!iszero,view(C,:,j))>1,axes(C,2))]
end

"""ABCD de-embedding chains `(;labels,ports)` for a solved native model.
With `deembed` (the `OPTIONS -d` stream) every wall port gets its launch
discontinuity removed (`Md`); ports whose wall carries an active `DRP1
FIX`/`LINK` or independent reference-plane row additionally unroll the
feed line of the declared length. CUP terminals carrying a pin reference
plane only unroll their pad-edge strip — their launch junction is already
removed by the group's co-calibration standard, and the pin plane applies
with or without `-d` (it is part of the co-calibrated port contract).
`labels` has one chain per external port, the identity where no feed is
characterized (via, gap, plain CUP). Wall ports that share a number each
have their own launch and feed: `ports` has their chains, one per physical
port, to be removed before the terminals are joined (`nothing` without them)."""
function _sonnet_wall_feed_chains(model,freq;deembed::Bool=true,solve_kw...)
    unit()=Matrix{ComplexF64}(I,2,2)
    prob=model.problem;sheet_zs=get(model,:sheet_zs,nothing)
    labels=[unit() for _ in model.labels]
    joined=deembed ? _sonnet_joined_wall_ports(model) : Int[]
    ports=isempty(joined) ? nothing : [unit() for _ in prob.ports]
    cache=Dict{Any,PlanarDoubleDelayCalibration}()
    # Feeds of the same strip on the same metal share their standards.
    function calibrate(port;edge=nothing,len=0.)
        profile=_sonnet_feed_profile(prob,port,sheet_zs,edge)
        nfeed=_sonnet_feed_cells(prob,port,freq,len)
        key=(port.level,port.wall in (:west,:east),port.cells,port.z0,nfeed,
            profile===nothing ? nothing : profile[port.cells])
        return get!(()->_sonnet_feed_params(prob,port,freq;
            nfeed,sheet_zs,profile_edge=edge,solve_kw...),cache,key)
    end
    function wallchain(i)
        spec=model.feed_drp[i]
        spec===nothing && return calibrate(prob.ports[i]).launch
        cal=calibrate(prob.ports[i];len=spec.calibration)
        return spec.length>0 ? cal.launch*_sonnet_feed_line(prob,cal,spec.length,freq) : cal.launch
    end
    for i in joined;ports[i]=wallchain(i);end
    for j in eachindex(labels)
        inds=findall(!iszero,view(model.contraction,:,j))
        specs=model.feed_drp[inds]
        k=findfirst(s->s!==nothing && s.kind===:pin && s.mode===:fix && s.length>0,specs)
        if k!==nothing
            spec=specs[k];port=prob.ports[inds[k]]
            # The chain stands for one terminal. Its return may be several ports.
            all(s->s===spec,specs) || throw(ArgumentError(
                "native port $(model.labels[j]) joins several terminals; a pin reference plane needs a number of its own"))
            (_is_planar_terminal(port.wall) || port.wall===:via) ||
                throw(ArgumentError("native pin reference plane requires a CUP terminal port"))
            # Cross-section is the pad's metal extent on the terminal edge,
            # fed like a wall port on the same level; the launch junction is
            # the co-calibration standard's job, so only the line unrolls.
            # SIMPLE terminals realized as via ports keep their pad metadata
            # on the spec rather than the physical port.
            cal=calibrate(PlanarPort(spec.level,spec.xaxis ? :west : :south,
                spec.padedge,port.z0);edge=spec.edge)
            labels[j]=_sonnet_feed_line(prob,cal,spec.length,freq)
        elseif deembed && length(inds)==1 && prob.ports[only(inds)].wall in (:west,:east,:south,:north)
            labels[j]=wallchain(only(inds))
        end
    end
    return (;labels,ports)
end

# Same positive label means a common voltage. A corresponding negative
# label supplies a floating reference with equal/opposite summed current.
# Raw coordinates already include source polarity and via height weights.
function _sonnet_terminal_maps(contraction::AbstractMatrix,polarities::AbstractVector)
    length(polarities)==size(contraction,1) || throw(DimensionMismatch("native terminal polarity count"))
    all(s->s in (-1,1),polarities) || throw(ArgumentError("invalid native terminal polarity"))
    D=Float64.(contraction);commons=Vector{Vector{Float64}}()
    for j in axes(D,2)
        ids=findall(!iszero,view(D,:,j))
        any(i->polarities[i]>0,ids) || throw(ArgumentError("native negative port requires a corresponding positive terminal"))
        if any(i->polarities[i]<0,ids)
            push!(commons,D[:,j].*polarities)
            D[:,j]./=2
        end
    end
    F=isempty(commons) ? zeros(Float64,size(D,1),0) : hcat(commons...)
    return (;contraction=D,floating_common=F)
end

function _sonnet_balanced_y(Y::AbstractMatrix,D::AbstractMatrix,F::AbstractMatrix)
    size(Y,1)==size(Y,2)==size(D,1)==size(F,1) ||
        throw(DimensionMismatch("native balanced terminal matrices"))
    all(isfinite,Y) && all(isfinite,D) && all(isfinite,F) ||
        throw(ArgumentError("native balanced terminal matrices must be finite"))
    V=ComplexF64.(D)
    if size(F,2)>0
        factor=lu(transpose(F)*Y*F;check=false)
        issuccess(factor) || throw(ArgumentError("native floating reference has a singular common-mode admittance"))
        V .-= F*(factor\(transpose(F)*Y*D))
    end
    y=Matrix{ComplexF64}(transpose(D)*Y*V)
    all(isfinite,y) && all(isfinite,V) || throw(ArgumentError("native balanced terminal solve is nonfinite"))
    return (;y,voltage_transfer=V)
end
_sonnet_balanced_y(Y::AbstractMatrix,model)=
    _sonnet_balanced_y(Y,model.contraction,model.floating_common)

"""Native geometry solve retaining both raw basis result and terminal contraction.
`y`/`s` are at raw gap planes. Native co-calibration/ref-plane metadata remain in
`project`; requesting calibrated output without calibration fails explicitly."""
struct SonnetPlanarResult{R,F}
    project::SonnetProject
    raw::R
    port_numbers::Vector{Int}
    y::Matrix{ComplexF64}
    s::Matrix{ComplexF64}
    voltage_transfer::Matrix{ComplexF64}
    z0::Vector{ComplexF64}
    scalar_files::F
end
SonnetPlanarResult(project,raw,numbers,y,s,transfer,z0)=
    SonnetPlanarResult(project,raw,numbers,y,s,transfer,z0,nothing)

"""Solve a parsed native geometry or circuit project at `freq` [Hz]. Geometry
returns [`SonnetPlanarResult`](@ref), retaining raw basis currents and native
terminal-number contraction. Sheet materials and covers are evaluated at the
requested frequency. A project that requests native de-embedding gets it from
solved feed standards for its box-wall ports, reference planes and co-calibrated
groups; one with components or floating ports needs a `calibration` instead.
`raw=true` skips it. `grid=(nx,ny)` selects a new raster;
unrepresented geometry and unsupported material/port/component models fail.
`max_bytes` bounds owned numerical payload, including the retained raw
solution while CUP and wall-feed calibration standards are solved.
Two-sheet TMM conductors are expanded into separated physical faces with
half-thickness impedances, the existing host dielectric, PEC perimeter ties,
and a shared external voltage. Other sheet counts and unspecified material
flags reject. This published approximation does not model lateral side loss.
Native BOX fields store half-cell counts; an explicit `grid` uses actual cells.
Interior via sources spanning multiple layers retain total-voltage excitation
through layer-height weights. Numbered-zero ports are grounded connections:
wall zeros connect their edge to the wall, via-polygon zeros reduce to a
portless via, and interior zeros are solved as normal ports whose gap voltage
is then clamped to zero (excluded from the reported network), matching the
documented em port-zero shorting rule.
Negative labels define floating references with equal/opposite summed currents.
Their common voltage is solved jointly. `voltage_transfer` maps external
terminal voltage to raw source voltage, including supplied calibration.
`z0` retains the complex references evaluated at this frequency. Native port
R/X/L/C fields use Ω/Ω/nH/pF with parallel C; S uses Kurokawa power waves.
Sonnet Lite only permits 50 Ω electromagnetic references; its Graph
postprocessor separately supports these complex references.

`sonnet_planar_problem` lowers a project to its problem and material
fields; callers needing custom sheet or axial loss merge into
`model.sheet_zs`/`model.via_sigma` and call `solve_planar` on
`model.problem` directly — `surface_zs`/`via_sigma` keywords here would
silently shadow declared project physics and therefore reject.

For [`SonnetNetlistProject`](@ref), the R/L/C and data blocks lower through
[`sonnet_planar_circuit`](@ref) and return [`PlanarCircuitResult`](@ref).
Referenced PRJ blocks require `project_response(path,f_hz)` with calibrated
S-parameters. Data blocks reject frequencies outside their source coverage.
The filename overload reads and dispatches the actual native project type."""
function solve_sonnet_project(p::SonnetProject,freq::Real;
        grid=nothing,variables=Dict{String,Float64}(),calibration=nothing,
        component_response=nothing,raw::Bool=false,scalar_files=nothing,
        scalar_root=dirname(p.source),scalar_outside::Symbol=:reject,
        scalar_max_files::Integer=64,scalar_max_bytes::Integer=8*1024^2,
        scalar_max_nodes::Integer=100000,scalar_max_line_bytes::Integer=16384,kw...)
    isfinite(freq) && freq>0 || throw(ArgumentError("frequency must be positive and finite"))
    freq=_circuit_stored_real(freq,"native solve frequency")
    limit=_spice_limit("max_bytes",(haskey(kw,:max_bytes) ? kw[:max_bytes] : _default_max_dense_payload_bytes()))
    _enforce_payload_limit(1024,limit,"native raster source workspace","max_bytes")
    deembed_requested=any(r->_sonnet_ieq(r.tokens[1],"OPTIONS") &&
        any(occursin("d",token) for token in r.tokens[2:end]),p.records)
    # The native de-embedding the project declares is answered internally
    # for co-calibrated (CUP) port groups by their feed-standard solves;
    # projects without CUP ports still require an explicit calibration.
    # Lite types ports by placement, so only a CUP token on a non-wall
    # edge counts — a wall placement degrades to the standard wall port
    # and its `-d` request stays a wall feed-line de-embed. Floating and
    # component dispatch keep their own de-embed semantics, so wall
    # placements still count for projects routing there.
    routed=_sonnet_has_floating(p) || !isempty(p.components)
    polydict=Dict(q.id=>q for q in p.polygons)
    on_wall=[_sonnet_cup_port_on_wall(p,ps,polydict;variables=variables,
        freq=freq,scalar_files=scalar_files,scalar_root=scalar_root,
        scalar_outside=scalar_outside,scalar_max_files=scalar_max_files,
        scalar_max_bytes=scalar_max_bytes,scalar_max_nodes=scalar_max_nodes,
        scalar_max_line_bytes=scalar_max_line_bytes) for ps in p.ports]
    wall_ports=any(on_wall)
    cup_declared=any(i->p.ports[i].kind==:cup &&
        (routed || !on_wall[i]),eachindex(p.ports))
    # Wall feed de-embedding is served on the plain and CUP paths; the
    # floating and components paths have no wall-feed adapter there and
    # keep the calibration-required rejection instead of silently
    # returning raw output.
    feed_served=wall_ports && isempty(p.components) && !_sonnet_has_floating(p)
    !raw && deembed_requested && calibration===nothing && !cup_declared &&
        !feed_served && throw(ArgumentError(
        "native project requests de-embedding; supply calibration or explicitly request raw=true"))
    scalar_options=scalar_files===nothing && !_sonnet_has_scalar_tables(p) ? (;) :
        (;scalar_files,scalar_root,scalar_outside,scalar_max_files,scalar_max_bytes,
            scalar_max_nodes,scalar_max_line_bytes)
    _sonnet_has_floating(p) && return _solve_sonnet_floating(p,freq;
        grid=grid,variables=variables,calibration=calibration,
        component_response=component_response,scalar_options...,kw...)
    isempty(p.components) || return _solve_sonnet_components(p,freq;
        grid=grid,variables=variables,calibration=calibration,
        component_response=component_response,scalar_options...,kw...)
    if scalar_files!==nothing || _sonnet_has_scalar_tables(p) || variables isa SonnetScalarVariables
        variables=_sonnet_scalar_variables(p,variables;scalar_files,max_bytes=limit,
            root=scalar_root,outside=scalar_outside,max_files=scalar_max_files,
            max_bytes_source=scalar_max_bytes,max_nodes=scalar_max_nodes,max_line_bytes=scalar_max_line_bytes)
        p=_sonnet_scalar_project(p,variables)
    end
    scalar_reserve=_sonnet_scalar_files(variables)===nothing ? 0 : _sonnet_scalar_payload(variables)
    _enforce_payload_limit(scalar_reserve,limit,"native scalar solve snapshot","max_bytes")
    :surface_zs in keys(kw) && throw(ArgumentError("native material loss is selected by the project; surface_zs override is unsupported"))
    :via_sigma in keys(kw) && throw(ArgumentError("native axial resistance is selected by the project; via_sigma override is unsupported"))
    model=sonnet_planar_problem(p;freq=freq,grid=grid,variables=variables,
        _materials=true,_details=true,max_bytes=limit-scalar_reserve)
    !raw && deembed_requested && calibration!==nothing && !isempty(_sonnet_joined_wall_ports(model)) &&
        throw(ArgumentError("native wall ports that share a number are de-embedded one by one, " *
            "which a calibration per number cannot precede; use raw=true or separate numbers"))
    reserve=_checked_payload_sum("native raster solve workspace",scalar_reserve,
        model.payload,_sonnet_raster_response_workspace(model))
    _enforce_payload_limit(reserve,limit,"native raster solve workspace","max_bytes")
    remaining=merge((;kw...),(max_bytes=limit-reserve,))
    result=solve_planar(model.problem,freq;surface_zs=model.sheet_zs,via_sigma=model.via_sigma,remaining...)
    feed_active=!raw && haskey(model,:feed_drp) && (deembed_requested ||
        any(s->s!==nothing && get(s,:kind,:wall)===:pin,model.feed_drp))
    if (!raw && !isempty(model.cup_standards)) || feed_active
        remaining=merge(remaining,(max_bytes=_sonnet_child_solve_budget(result,reserve,limit),))
    end
    # `-d` removes every wall launch; CUP pin planes apply unconditionally
    # (intrinsic to the co-calibrated contract).
    feeds=feed_active ? _sonnet_wall_feed_chains(model,freq;
        deembed=deembed_requested,remaining...) : (;labels=nothing,ports=nothing)
    port_y=feeds.ports===nothing ? result.y : deembed_ports(result.y,feeds.ports)
    if !raw && !isempty(model.cup_standards)
        # Co-calibrated groups remove their launch-junction admittance.
        # A marginal standard's junction column m is the contracted
        # difference of the full host-pad solve and the solve stripped
        # of member m's port cells; a column standard removes its
        # contracted feed admittance directly. Voltage transfer is
        # unaffected by a pure shunt removal (V_raw = V_cal).
        for std in model.cup_standards
            s=std.standard
            if s.kind===:marginal
                contract(r)=transpose(s.contraction)*r.y*s.contraction
                a=contract(solve_planar(s.problems[1],freq;
                    surface_zs=s.sheet_zs,via_sigma=s.via_sigma,remaining...))
                junction=zeros(ComplexF64,size(a))
                for k in 1:length(s.problems)-1
                    b=contract(solve_planar(s.problems[k+1],freq;
                        surface_zs=s.sheet_zs,via_sigma=s.via_sigma,remaining...))
                    junction[:,k].=a[:,k].-b[:,k]
                end
                junction.=0.5.*(junction.+transpose(junction))
                block=junction
            else
                std_result=solve_planar(s.problem,freq;
                    surface_zs=s.sheet_zs,via_sigma=s.via_sigma,remaining...)
                block=transpose(s.contraction)*std_result.y*s.contraction
            end
            # The junctions belong to the members, so they come off before
            # members of one number are joined: only a part of the voltage of
            # a ± pair lies across each of its two junctions. The ports along
            # a return share its voltage, those of a negative rail count it
            # with the opposite sign.
            weights=std.ports./sum(abs2,std.ports;dims=1).*transpose(std.signs)
            port_y=port_y-weights*block*transpose(weights)
        end
    end
    terminal=_sonnet_balanced_y(port_y,model)
    y=terminal.y;voltage_transfer=terminal.voltage_transfer
    feeds.ports===nothing || (voltage_transfer=[c[1,1] for c in feeds.ports].*voltage_transfer .+
        [c[1,2] for c in feeds.ports].*(port_y*voltage_transfer))
    if calibration!==nothing
        y=deembed_ports(y,calibration)
        A,B,_,_=_calibration_chain_blocks(calibration,length(model.labels))
        voltage_transfer=voltage_transfer*(A+B*y)
    end
    # The feeds compose after any user-supplied calibration — the calibration
    # sits instrument-side of the port plane, the feed chains board-side.
    chains=feeds.labels
    if chains!==nothing && any(c->!isone(c),chains)
        y=deembed_ports(y,chains)
        A,B,_,_=_calibration_chain_blocks(chains,length(model.labels))
        voltage_transfer=voltage_transfer*(A+B*y)
    end
    s=planar_y_to_s(y,model.z0)
    return SonnetPlanarResult(p,result,model.labels,y,s,voltage_transfer,model.z0,model.scalar_files)
end

"""Reconstruct physical currents from native external terminal excitations,
including floating-reference potentials and supplied calibration."""
function planar_current_maps(result::SonnetPlanarResult;port::Integer=1,
        voltages=nothing,incident_waves=nothing,
        max_bytes::Integer=_default_max_dense_payload_bytes(),kw...)
    n=length(result.port_numbers)
    reserve=_checked_payload_sum("native current excitation",
        _checked_array_payload_bytes(ComplexF64,6,n),
        _checked_array_payload_bytes(ComplexF64,2,size(result.voltage_transfer,1)),
        _checked_array_payload_bytes(Float64,n))
    _enforce_payload_limit(reserve,max_bytes,"native current excitation","max_bytes")
    voltages!==nothing && incident_waves!==nothing && throw(ArgumentError("provide voltages or incident_waves"))
    v=if voltages!==nothing
        length(voltages)==n && all(isfinite,voltages) || throw(ArgumentError("native voltages must be finite and match ports"))
        _planar_stored_phasor.(voltages)
    elseif incident_waves!==nothing
        length(incident_waves)==n && all(isfinite,incident_waves) || throw(ArgumentError("native incident waves must be finite and match ports"))
        _planar_wave_voltage(result.s,incident_waves,result.z0)
    else
        1<=port<=n || throw(ArgumentError("native port index is invalid"))
        excitation=zeros(ComplexF64,n);excitation[port]=1;excitation
    end
    return planar_current_maps(result.raw;voltages=result.voltage_transfer*v,
        max_bytes=max_bytes-reserve,kw...)
end

# External native excitation to raw terminal voltages for field products.
# The default drives one incident power wave at the requested external
# port, matching the PlanarProjectResult far-field convention; supplied
# voltages stay reference-plane voltages.
function _sonnet_field_terminal_voltages(result::SonnetPlanarResult,what,port,voltages,incident_waves,max_bytes)
    n=length(result.port_numbers)
    reserve=_checked_payload_sum(what,
        _checked_array_payload_bytes(ComplexF64,7,n),
        _checked_array_payload_bytes(ComplexF64,2,size(result.voltage_transfer,1)),
        _checked_array_payload_bytes(Float64,n))
    _enforce_payload_limit(reserve,max_bytes,what,"max_bytes")
    voltages!==nothing && incident_waves!==nothing && throw(ArgumentError("provide voltages or incident_waves"))
    v=if voltages!==nothing
        length(voltages)==n && all(isfinite,voltages) || throw(ArgumentError("native voltages must be finite and match ports"))
        _planar_stored_phasor.(voltages)
    else
        waves=if incident_waves!==nothing
            length(incident_waves)==n && all(isfinite,incident_waves) ||
                throw(ArgumentError("native incident waves must be finite and match ports"))
            incident_waves
        else
            1<=port<=n || throw(ArgumentError("native port index is invalid"))
            excitation=zeros(ComplexF64,n);excitation[port]=1;excitation
        end
        _planar_wave_voltage(result.s,waves,result.z0)
    end
    return (voltages=result.voltage_transfer*v,budget=Int(BigInt(max_bytes)-reserve))
end

"""Far field of a solved native project at its external port excitations,
including floating-reference potentials and supplied calibration. The
default drives one incident power wave at the requested external port;
reference-plane conventions match [`planar_farfield`](@ref)."""
function planar_farfield(result::SonnetPlanarResult;port::Integer=1,
        voltages=nothing,incident_waves=nothing,
        max_bytes::Integer=_default_max_dense_payload_bytes(),kw...)
    excitation=_sonnet_field_terminal_voltages(result,"native radiation excitation",
        port,voltages,incident_waves,max_bytes)
    return planar_farfield(result.raw;voltages=excitation.voltages,
        max_bytes=excitation.budget,kw...)
end

"""Radiated power of a solved native project at its external port
excitations. Excitation and reference-plane conventions match
[`planar_farfield`](@ref)."""
function planar_radiated_power(result::SonnetPlanarResult;port::Integer=1,
        voltages=nothing,incident_waves=nothing,
        max_bytes::Integer=_default_max_dense_payload_bytes(),kw...)
    excitation=_sonnet_field_terminal_voltages(result,"native radiation power excitation",
        port,voltages,incident_waves,max_bytes)
    return planar_radiated_power(result.raw;voltages=excitation.voltages,
        max_bytes=excitation.budget,kw...)
end

function solve_sonnet_project(p::SonnetNetlistProject,freq::Real;
        project_response=nothing,kw...)
    return solve_planar_circuit(sonnet_planar_circuit(p;project_response=project_response),freq;kw...)
end

function solve_sonnet_project(path::AbstractString,freq::Real;kw...)
    _spice_limit("max_bytes",(haskey(kw,:max_bytes) ? kw[:max_bytes] : _default_max_dense_payload_bytes()))
    return solve_sonnet_project(read_sonnet_project(path),freq;kw...)
end
