# Offline Sonnet technology snapshots. EzXML handles XML syntax; semantic
# providers deliberately cover only primary-schema defaults and exact nodes.
export SonnetTechnologyNode, SonnetTechnology, SonnetTechnologyTable, SonnetLinkedProject
export read_sonnet_technology, sonnet_technology_value, sonnet_technology_material
export sonnet_technology_table, sonnet_technology_lookup, sonnet_technology_stack
export read_sonnet_linked_project, sonnet_materialize_project

"""Retained XML element, decoded attributes, direct text and ordered children.
Unknown elements and attributes remain accessible; their retention does not
authorize their use by the static material or geometry providers."""
struct SonnetTechnologyNode
    name::String
    attributes::Dict{String,String}
    text::String
    children::Vector{SonnetTechnologyNode}
end

"""Bounded, offline STF snapshot with exact source/hash and optional XSD proof.
Named dictionaries retain public variable, material, model, mesh and bias
identities. `stack` retains native top-to-bottom order. `schema_status` is
`:not_validated` unless an explicit local XSD was successfully validated;
`schema_uri` is metadata and is never fetched."""
struct SonnetTechnology
    source::String
    raw::String
    sha256::String
    schema_uri::String
    schema_sha256::Union{Nothing,String}
    schema_status::Symbol
    root::SonnetTechnologyNode
    units::Dict{String,String}
    variables::Dict{String,SonnetTechnologyNode}
    materials::Dict{Tuple{Symbol,String},SonnetTechnologyNode}
    models::Dict{String,SonnetTechnologyNode}
    meshes::Dict{String,SonnetTechnologyNode}
    biases::Dict{String,SonnetTechnologyNode}
    stack::SonnetTechnologyNode
    limits::NamedTuple
end

"""Exact STF table nodes in native units. Rows/columns and complete attributes
are retained. Calling the provider requires an exact stored Float64 key;
interpolation, extrapolation and geometry bias application are unsupported."""
struct SonnetTechnologyTable
    attributes::Dict{String,String}
    axis_names::Vector{String}
    nodes::Dict{Tuple,Vector{Float64}}
end

"""Native SON records plus one bounded, exact linked STF dependency snapshot.
The declared path, resolved path and both source hashes are retained. Intake
does not certify inherited etch, RPV or meshing semantics; declared root
`private`/`privenc` sections are retained but treated as opaque exactly as
native `soncmd -LoadTechnology` does. Use
`sonnet_materialize_project` for the explicitly supported static subset."""
struct SonnetLinkedProject
    source::String
    raw::String
    sha256::String
    records::Vector{SonnetRecord}
    declared_technology::String
    technology::SonnetTechnology
end

function _stf_limit(value,name)
    value isa Integer && !(value isa Bool) && 0<value<=typemax(Int) ||
        throw(ArgumentError("$name must be a positive machine integer"))
    return Int(value)
end

function _stf_read(path,max_bytes)
    source=abspath(path)
    isfile(source) || throw(ArgumentError("missing technology dependency $source"))
    source=realpath(source)
    bytes=open(source,"r") do io
        size=filesize(io)
        size<=max_bytes || throw(ArgumentError("technology source byte budget exceeded"))
        # Allocate for the actual descriptor size, never the configured
        # ceiling. No ceiling+1 arithmetic is needed even at typemax(Int).
        result=read(io,size)
        length(result)==size && eof(io) || throw(ArgumentError("technology source changed size during snapshot"))
        result
    end
    raw=String(bytes)
    isvalid(raw) || throw(ArgumentError("technology input must be UTF-8 XML"))
    occursin('\0',raw) && throw(ArgumentError("NUL/UTF-16 technology input is unsupported"))
    return source,raw
end

function _stf_xml(raw;kwargs...)
    try
        return _stf_xml_impl(raw;kwargs...)
    catch err
        err isa EzXML.XMLError && throw(ArgumentError("invalid technology XML: $(sprint(showerror,err))"))
        rethrow()
    end
end

function _stf_xml_impl(raw;max_elements,max_depth,max_storage_bytes)
    # Reject declarations before libxml2 sees any resolver opportunity. The
    # public EzXML API has no NONET option; neither parsexml nor StreamReader
    # enables DTDLOAD/NOENT. We additionally reject every DTD/custom entity,
    # XInclude and external processing instruction in this offline contract.
    occursin(r"(?i)<!\s*(DOCTYPE|ENTITY)",raw) &&
        throw(ArgumentError("STF DTD/entity declarations are forbidden"))
    ncodeunits(raw)<=typemax(Cint) || throw(ArgumentError("actual XML source exceeds libxml2 parser range"))
    reader=EzXML.StreamReader(IOBuffer(raw)); elements=0; depth=0; storage=0
    try
        for typ in reader
            # Stable xmlReaderTypes ABI: element1, entity-ref5, entity6,
            # processing-instruction7, document-type10 (libxml/xmlreader.h).
            convert(Int,typ) in (10,5,6,7) &&
                throw(ArgumentError("external/entity/processing XML records are forbidden"))
            depth=max(depth,EzXML.nodedepth(reader)+1)
            depth<=max_depth || throw(ArgumentError("technology XML depth budget exceeded"))
            if convert(Int,typ)==1
                elements+=1
                elements<=max_elements || throw(ArgumentError("technology XML element budget exceeded"))
                storage+=ncodeunits(EzXML.nodename(reader))+256
                for attr in EzXML.eachattribute(reader)
                    storage+=ncodeunits(EzXML.nodename(attr))+ncodeunits(EzXML.nodevalue(attr))+128
                end
            elseif EzXML.hasnodevalue(reader)
                storage+=ncodeunits(EzXML.nodevalue(reader))
            end
            storage<=max_storage_bytes || throw(ArgumentError("technology retained-storage budget exceeded"))
        end
    finally
        close(reader)
    end
    doc=EzXML.parsexml(raw)
    EzXML.hasdtd(doc) && throw(ArgumentError("STF DTD is forbidden"))
    EzXML.hasencoding(doc) && uppercase(EzXML.encoding(doc))!="UTF-8" &&
        throw(ArgumentError("technology XML encoding must be UTF-8"))
    return doc,(;elements,depth,estimated_storage_bytes=storage)
end

function _stf_namespace(node)
    try
        return EzXML.namespace(node)
    catch err
        err isa ArgumentError || rethrow()
        return nothing
    end
end

function _stf_node(node)
    _stf_namespace(node)!==nothing && throw(ArgumentError("namespaced STF elements are unsupported"))
    attributes=Dict{String,String}()
    for attr in EzXML.eachattribute(node)
        # Keep namespace-qualified metadata distinct from same-local-name
        # physical attributes. schemaLocation is never interpreted as a URL.
        ns=_stf_namespace(attr)
        key=ns!==nothing ? "{"*ns*"}"*EzXML.nodename(attr) : EzXML.nodename(attr)
        attributes[key]=EzXML.nodecontent(attr)
    end
    children=SonnetTechnologyNode[_stf_node(x) for x in EzXML.eachelement(node)]
    text=IOBuffer()
    for x in EzXML.eachnode(node)
        (EzXML.istext(x) || EzXML.iscdata(x)) && print(text,EzXML.nodecontent(x))
    end
    return SonnetTechnologyNode(EzXML.nodename(node),attributes,String(take!(text)),children)
end

_stf_children(node,name)=filter(x->x.name==name,node.children)
function _stf_child(node,name;required=false)
    children=_stf_children(node,name)
    length(children)<=1 || throw(ArgumentError("duplicate STF $name section"))
    isempty(children) && required && throw(ArgumentError("missing STF $name section"))
    return isempty(children) ? nothing : only(children)
end
function _stf_attr(node,name,default=nothing)
    value=get(node.attributes,name,default)
    value===nothing && throw(ArgumentError("STF $(node.name) requires $name"))
    return value
end
function _stf_named(section)
    result=Dict{String,SonnetTechnologyNode}()
    section===nothing && return result
    for node in section.children
        name=get(node.attributes,"name",nothing)
        if name===nothing
            node.name in ("var","mesh","metal_model","via_model","bias") &&
                throw(ArgumentError("STF $(node.name) requires name"))
            continue # Unknown unnamed classes remain in the retained tree.
        end
        haskey(result,name) && throw(ArgumentError("duplicate STF identity $name"))
        result[name]=node
    end
    return result
end

# Use libxml2's XSD API against a caller-provided, bounded in-memory schema.
# No schema include/import/redefine is admitted, so validation is offline.
_stf_xsd_error(::Ptr{Cvoid},::Ptr{Cvoid})=nothing
function _stf_validate_xsd(doc,schema)
    GC.@preserve schema doc begin
    ctx=ccall((:xmlSchemaNewMemParserCtxt,XML2_jll.libxml2),Ptr{Cvoid},(Cstring,Cint),schema,ncodeunits(schema))
    ctx==C_NULL && throw(ArgumentError("cannot allocate STF schema parser"))
    compiled=C_NULL; valid=C_NULL
    try
        # Context-local callbacks prevent XSD errors from contaminating
        # EzXML's global parse-error stack or changing its global handler.
        callback=@cfunction(_stf_xsd_error,Cvoid,(Ptr{Cvoid},Ptr{Cvoid}))
        ccall((:xmlSchemaSetParserStructuredErrors,XML2_jll.libxml2),Cvoid,
            (Ptr{Cvoid},Ptr{Cvoid},Ptr{Cvoid}),ctx,callback,C_NULL)
        compiled=ccall((:xmlSchemaParse,XML2_jll.libxml2),Ptr{Cvoid},(Ptr{Cvoid},),ctx)
        compiled==C_NULL && throw(ArgumentError("invalid STF XSD schema"))
        valid=ccall((:xmlSchemaNewValidCtxt,XML2_jll.libxml2),Ptr{Cvoid},(Ptr{Cvoid},),compiled)
        valid==C_NULL && throw(ArgumentError("cannot allocate STF schema validator"))
        ccall((:xmlSchemaSetValidStructuredErrors,XML2_jll.libxml2),Cvoid,
            (Ptr{Cvoid},Ptr{Cvoid},Ptr{Cvoid}),valid,callback,C_NULL)
        result=ccall((:xmlSchemaValidateDoc,XML2_jll.libxml2),Cint,(Ptr{Cvoid},Ptr{Cvoid}),valid,doc.node.ptr)
        result==0 || throw(ArgumentError("STF failed explicit local XSD validation (code $result)"))
    finally
        valid!=C_NULL && ccall((:xmlSchemaFreeValidCtxt,XML2_jll.libxml2),Cvoid,(Ptr{Cvoid},),valid)
        compiled!=C_NULL && ccall((:xmlSchemaFree,XML2_jll.libxml2),Cvoid,(Ptr{Cvoid},),compiled)
        ccall((:xmlSchemaFreeParserCtxt,XML2_jll.libxml2),Cvoid,(Ptr{Cvoid},),ctx)
    end
    end
    return nothing
end

"""Read a UTF-8 Sonnet STF snapshot offline using EzXML.
Source bytes are bounded before parsing. A streaming preflight enforces XML
element/depth/estimated-storage limits before building the retained tree.
DTD/entity declarations, processing instructions and namespaced physical
elements are rejected. Unknown unnamespaced data remain retained, and static
providers reject unknown physical fields. An optional `schema_path` validates
against that exact bounded local XSD; schema imports/includes are rejected and
no `schemaLocation` network request is made. Defaults follow matl-1.3.xsd.
This function does not implement interpolation, etch or RPV application."""
function read_sonnet_technology(path::AbstractString;schema_path=nothing,
        max_bytes=1_000_000,max_elements=10_000,max_depth=64,
        max_storage_bytes=8_000_000,max_table_nodes=4096)
    max_bytes=_stf_limit(max_bytes,"max_bytes")
    max_elements=_stf_limit(max_elements,"max_elements");max_depth=_stf_limit(max_depth,"max_depth")
    max_storage_bytes=_stf_limit(max_storage_bytes,"max_storage_bytes")
    max_table_nodes=_stf_limit(max_table_nodes,"max_table_nodes")
    source,raw=_stf_read(path,max_bytes)
    doc,stats=_stf_xml(raw;max_elements,max_depth,max_storage_bytes)
    schema_sha=nothing;schema_status=:not_validated
    if schema_path!==nothing
        _,schema=_stf_read(schema_path,max_bytes)
        schema_doc,_=_stf_xml(schema;max_elements,max_depth,max_storage_bytes)
        # Unlike STF physical elements, XSD elements necessarily have a namespace.
        for x in findall("//*",schema_doc)
            EzXML.nodename(x) in ("include","import","redefine","override") &&
                throw(ArgumentError("external XSD dependencies are forbidden"))
        end
        _stf_validate_xsd(doc,schema)
        schema_sha=bytes2hex(SHA.sha256(schema));schema_status=:validated
    end
    root=_stf_node(EzXML.root(doc))
    root.name=="technology_file" || throw(ArgumentError("not a Sonnet technology_file"))
    # Schema-defined authoring metadata is retained verbatim; it changes
    # editor permissions, not the physical stack/material definitions.
    get(root.attributes,"writeable","true") in ("true","false","1","0") ||
        throw(ArgumentError("invalid STF writeable boolean"))
    unitnode=_stf_child(root,"units";required=true)
    units=Dict(k=>_stf_attr(unitnode,k,v) for (k,v) in
        (("lunit","UM"),("cunit","SM"),("runit","OHUM"),("srunit","OHSQ"),("tempunit","C")))
    public=_stf_child(root,"public";required=true)
    materials=Dict{Tuple{Symbol,String},SonnetTechnologyNode}()
    for node in _stf_child(public,"materials";required=true).children
        name=get(node.attributes,"name",nothing)
        if name===nothing
            node.name in ("dielectric","conductor") && throw(ArgumentError("STF $(node.name) requires name"))
            continue
        end
        key=(Symbol(node.name),name)
        haskey(materials,key) && throw(ArgumentError("duplicate STF material identity $key"))
        materials[key]=node
    end
    technology=SonnetTechnology(source,raw,bytes2hex(SHA.sha256(raw)),
        get(root.attributes,"{http://www.w3.org/2001/XMLSchema-instance}noNamespaceSchemaLocation",""),
        schema_sha,schema_status,root,units,_stf_named(_stf_child(public,"variables")),materials,
        _stf_named(_stf_child(public,"metal_model_defs")),_stf_named(_stf_child(public,"mesh_defs")),
        _stf_named(_stf_child(public,"bias_defs")),_stf_child(public,"stackup";required=true),
        (;stats...,max_bytes,max_elements,max_depth,max_storage_bytes,max_table_nodes))
    # Validate every recognized table now, rather than waiting for provider use.
    for bias in values(technology.biases),node in bias.children
        node.name in ("lookup_table","lookup_vector") && _stf_table(node,max_table_nodes;strict=false)
    end
    return technology
end

function _stf_literal(text)
    occursin(r"^[-+]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][-+]?[0-9]+)?$",text) ||
        throw(ArgumentError("STF scalar is not a literal number: $text"))
    value=tryparse(Float64,text)
    value!==nothing && isfinite(value) || throw(ArgumentError("nonfinite/unrepresentable STF scalar $text"))
    iszero(value) && occursin(r"[1-9]",first(split(lowercase(text),'e'))) &&
        throw(ArgumentError("STF scalar underflows Float64: $text"))
    return value
end
function _stf_scalar(t,text,variables,active)
    occursin(r"^[A-Za-z][A-Za-z0-9_]*$",text) || return _stf_literal(text)
    length(active)<64 || throw(ArgumentError("STF variable dependency depth exceeded"))
    text in active && throw(ArgumentError("cyclic STF variable $text"))
    if haskey(variables,text)
        value=variables[text]
        value isa Real && isfinite(value) || throw(ArgumentError("invalid STF variable override $text"))
        converted=Float64(value)
        isfinite(converted) && (iszero(value) || !iszero(converted)) || throw(ArgumentError("unrepresentable STF override $text"))
        return converted
    end
    haskey(t.variables,text) || throw(ArgumentError("unknown/private STF variable $text"))
    node=t.variables[text]
    node.name=="var" || throw(ArgumentError("unsupported STF variable class $(node.name)"))
    _stf_known(node,["name","value","units"])
    push!(active,text)
    value=_stf_scalar(t,_stf_attr(node,"value"),variables,active)
    delete!(active,text)
    return value
end
# Fixed native unit definitions are immutable and shared across evaluations.
# Native maintain-physical exports prove OHMM=ohm-m and MOSQ=mohm/square.
const _STF_UNIT_SCALES = (
    length=("lunit", ("UM"=>1e-6,"CM"=>1e-2,"MM"=>1e-3,"M"=>1.,"MIL"=>25.4e-6,"INCH"=>.0254)),
    conductivity=("cunit", ("SM"=>1.,"SCM"=>100.,"MSCM"=>.1,"USCM"=>1e-4)),
    resistivity=("runit", ("OHCM"=>1e-2,"OHMM"=>1.,"OHUM"=>1e-6)),
    sheet_resistance=("srunit", ("OHSQ"=>1.,"MOSQ"=>1e-3,"MOHSQ"=>1e-3)))

function _stf_scale(t,quantity)
    quantity==:dimensionless && return 1.
    _stf_known(_stf_child(t.root,"units";required=true),("lunit","cunit","runit","srunit","tempunit"))
    quantity==:length && return _stf_unit_factor(t,"lunit",_STF_UNIT_SCALES.length[2])
    quantity==:conductivity && return _stf_unit_factor(t,"cunit",_STF_UNIT_SCALES.conductivity[2])
    quantity==:resistivity && return _stf_unit_factor(t,"runit",_STF_UNIT_SCALES.resistivity[2])
    quantity==:sheet_resistance && return _stf_unit_factor(t,"srunit",_STF_UNIT_SCALES.sheet_resistance[2])
    throw(ArgumentError("unverified STF unit quantity $quantity"))
end
function _stf_unit_factor(t,key,unitmap)
    unit=uppercase(t.units[key])
    for (label,scale) in unitmap
        unit==label && return scale
    end
    throw(ArgumentError("unsupported STF $key $unit"))
end

"""Evaluate a literal or declared STF variable and convert the explicitly
selected `quantity` to SI (`:dimensionless`, `:length`, `:conductivity`,
`:resistivity`, `:sheet_resistance`). Overrides use native STF units. General
arithmetic expressions, encrypted values, unknown quantities and nonfinite
or unrepresentable numbers reject. Variable unit labels remain metadata."""
function sonnet_technology_value(t::SonnetTechnology,text::AbstractString;
        quantity::Symbol=:dimensionless,variables=Dict{String,Float64}())
    value=_stf_scalar(t,String(text),variables,Set{String}())
    result=value*_stf_scale(t,quantity)
    isfinite(result) && (iszero(value) || !iszero(result)) || throw(ArgumentError("STF SI value is unrepresentable"))
    return result
end

function _stf_known(node,names;children=String[])
    if any(key->!(key in names),keys(node.attributes))
        unknown=setdiff(collect(keys(node.attributes)),names)
        throw(ArgumentError("unsupported STF $(node.name) attributes $(join(unknown,", "))"))
    end
    all(x->x.name in children,node.children) || throw(ArgumentError("unsupported STF $(node.name) child semantics"))
    isempty(strip(node.text)) || throw(ArgumentError("unsupported STF $(node.name) text semantics"))
end

"""Evaluate one isotropic dielectric or scalar conductor definition with
matl-1.3 defaults. Dielectric er/mur, loss tangents and conductivity are SI;
`condspec=cond/rsvy` conductors return SI conductivity and `shres` returns
ohms per square. `kind` tells which of both is meant, `:dielectric` (default) or
`:conductor`. Other conductor classes remain retained but reject here.
This provider does not apply a technology layer's etch/rho/RPV bias table."""
function sonnet_technology_material(t::SonnetTechnology,name::AbstractString;
        kind::Symbol=:dielectric,variables=Dict{String,Float64}())
    node=get(t.materials,(kind,String(name)),nothing)
    node===nothing && throw(ArgumentError("missing STF $kind material $name"))
    val(text;q=:dimensionless)=sonnet_technology_value(t,text;quantity=q,variables)
    if kind==:dielectric
        _stf_known(node,["name","anisotropic","cond_res"];children=["params"])
        _stf_attr(node,"anisotropic","no")=="no" || throw(ArgumentError("anisotropic STF material mapping is unsupported"))
        length(node.children)==1 || throw(ArgumentError("isotropic STF dielectric requires one params record"))
        params=only(node.children)
        _stf_known(params,["axes","erel","mrel","tane","tanm","cond","rsvy"])
        _stf_attr(params,"axes","xyz")=="xyz" || throw(ArgumentError("STF dielectric axes mapping is unsupported"))
        er,mur,tane,tanm=[val(_stf_attr(params,k,d)) for (k,d) in
            (("erel","1"),("mrel","1"),("tane","0"),("tanm","0"))]
        er>0 && mur>0 && tane>=0 && tanm>=0 || throw(ArgumentError("invalid passive STF dielectric values"))
        spec=_stf_attr(node,"cond_res","cond")
        cond=val(_stf_attr(params,"cond","0");q=:conductivity)
        rho=val(_stf_attr(params,"rsvy","0");q=:resistivity)
        cond>=0 && rho>=0 || throw(ArgumentError("negative STF dielectric conduction"))
        sigma=spec=="cond" ? cond : spec=="rsvy" && rho>0 ? inv(rho) :
            throw(ArgumentError("invalid STF dielectric resistivity selection"))
        isfinite(sigma) || throw(ArgumentError("unrepresentable STF dielectric conductivity"))
        return (;kind,name=String(name),er,mur,tane,tanm,sigma)
    elseif kind==:conductor
        _stf_known(node,["name","condspec","cond","rsvy","shres","rpv","rdc","rrf","xdc","ls"])
        spec=_stf_attr(node,"condspec","cond")
        for key in ("rpv","rdc","rrf","xdc","ls")
            iszero(val(_stf_attr(node,key,"0"))) || throw(ArgumentError("inactive STF $key application is unsupported"))
        end
        if spec=="cond"
            text=_stf_attr(node,"cond","0")
            sigma=text=="INF" ? Inf : val(text;q=:conductivity)
            sigma>0 || throw(ArgumentError("STF conductor conductivity must be positive"))
            return (;kind,name=String(name),spec,sigma)
        elseif spec=="rsvy"
            rho=val(_stf_attr(node,"rsvy","0");q=:resistivity)
            rho>0 && isfinite(inv(rho)) || throw(ArgumentError("invalid STF conductor resistivity"))
            return (;kind,name=String(name),spec,sigma=inv(rho))
        elseif spec=="shres"
            resistance=val(_stf_attr(node,"shres","0");q=:sheet_resistance)
            resistance>=0 || throw(ArgumentError("negative STF sheet resistance"))
            return (;kind,name=String(name),spec,resistance)
        end
        throw(ArgumentError("STF conductor class $spec requires its physical adapter"))
    end
    throw(ArgumentError("unsupported STF material class $kind"))
end

# Native conductor-loss specification liveness. `soncmd -LoadTechnology`
# proves each condspec gates which conductor attributes a model can read:
# attributes outside the selected spec read as 0 even when declared, and
# model+spec pairs outside the pair's accepted set are native parse
# rejections (e.g. Array+shres, Normal+res, Rdc/Rrf+general).
const _STF_COND_FIELDS=Dict("cond"=>("cond",),"rsvy"=>("rsvy",),"shres"=>("shres",),
    "rpv"=>("rpv",),"res"=>("rdc",),"rdcrrf"=>("rdc","rrf"),
    "general"=>("rdc","rrf","xdc","ls"),"sense"=>("xdc",),"surface"=>("rdc","rrf","xdc"))

# rpv is verified runit-invariant on Lite 18.53: identical STF files with
# runit=OHUM/OHMM/OHCM all materialize the same literal ohms-per-via field.
# rdc/rrf/xdc follow srunit like shres; ls serializes pH/square verbatim.
const _STF_COND_QUANTITIES=Dict("cond"=>:conductivity,"rsvy"=>:resistivity,
    "shres"=>:sheet_resistance,"rpv"=>:dimensionless,"rdc"=>:sheet_resistance,
    "rrf"=>:sheet_resistance,"xdc"=>:sheet_resistance,"ls"=>:dimensionless)

# Resolve a conductor node and its condspec; evaluate `field` only when the
# spec's liveness table admits it (otherwise 0), converted to SI. Unknown
# specs reject before any model pairing decision.
function _stf_conductor(t,name,variables)
    node=get(t.materials,(:conductor,String(name)),nothing)
    node===nothing && throw(ArgumentError("missing STF conductor material $name"))
    _stf_known(node,["name","condspec","cond","rsvy","shres","rpv","rdc","rrf","xdc","ls"])
    spec=_stf_attr(node,"condspec","cond")
    fields=get(_STF_COND_FIELDS,spec,nothing)
    fields===nothing && throw(ArgumentError("STF conductor class $spec requires its physical adapter"))
    function field(key;default="0")
        key in fields || return 0.0
        text=_stf_attr(node,key,default)
        key=="cond" && uppercase(text)=="INF" && return Inf
        return sonnet_technology_value(t,text;quantity=_STF_COND_QUANTITIES[key],variables)
    end
    return (;spec,node,field)
end

# A generated MET row must carry the literal numeric spelling Sonnet emits;
# nonfinite or unrepresentable SI values cannot be serialized faithfully.
function _stf_emit(value)
    isfinite(value) || return "INF"
    return string(value)
end

function _stf_table(node,budget;strict=true)
    nodes=Dict{Tuple,Vector{Float64}}();attrs=copy(node.attributes)
    rowname=_stf_attr(node,"row_name");_stf_attr(node,"value_name")
    if strict
        allowed=node.name=="lookup_table" ? ["row_name","col_name","value_name","etch_type"] : ["row_name","value_name","size"]
        children=node.name=="lookup_table" ? ["column_keys","row"] : ["vector"]
        _stf_known(node,allowed;children)
        for child in node.children
            isempty(child.children) && all(k->k=="key",keys(child.attributes)) ||
                throw(ArgumentError("unknown STF table child semantics"))
        end
        haskey(attrs,"etch_type") && !(attrs["etch_type"] in ("DEFAULT","RES","CAP","TOP")) &&
            throw(ArgumentError("unknown STF etch table selector"))
    end
    function put(key,vals)
        length(nodes)<budget || throw(ArgumentError("STF table node budget exceeded"))
        haskey(nodes,key) && throw(ArgumentError("duplicate STF table node $key"))
        nodes[key]=vals
    end
    if node.name=="lookup_table"
        columns=_stf_child(node,"column_keys";required=true)
        column_keys=_stf_literal.(split(columns.text))
        !isempty(column_keys) && length(unique(column_keys))==length(column_keys) || throw(ArgumentError("missing/duplicate STF column keys"))
        rows=_stf_children(node,"row")
        length(column_keys)<=budget && length(rows)<=budget÷length(column_keys) || throw(ArgumentError("STF table node budget exceeded"))
        for row in rows
            values=_stf_literal.(split(row.text));length(values)==length(column_keys) || throw(ArgumentError("STF table row width mismatch"))
            key=_stf_literal(_stf_attr(row,"key"))
            for (col,value) in zip(column_keys,values);put((key,col),[value]);end
        end
        names=[rowname,_stf_attr(node,"col_name")]
    elseif node.name=="lookup_vector"
        size=_file_integer(_stf_attr(node,"size"))
        0<size<=budget || throw(ArgumentError("STF vector size budget exceeded"))
        rows=_stf_children(node,"vector")
        length(rows)<=budget÷size || throw(ArgumentError("STF vector storage budget exceeded"))
        for row in rows
            values=_stf_literal.(split(row.text));length(values)==size || throw(ArgumentError("STF vector width mismatch"))
            put((_stf_literal(_stf_attr(row,"key")),),values)
        end
        names=[rowname]
    else
        throw(ArgumentError("unsupported STF table class $(node.name)"))
    end
    isempty(nodes) && throw(ArgumentError("empty STF table"))
    return SonnetTechnologyTable(attrs,names,nodes)
end

"""Select one retained STF lookup table/vector by bias identity, `value_name`
and optional exact `etch_type`. Missing or ambiguous selections reject.
Only exact tabulated-node evaluation is implemented."""
function sonnet_technology_table(t::SonnetTechnology,bias::AbstractString;
        value_name::AbstractString,etch_type=nothing)
    node=get(t.biases,String(bias),nothing)
    node===nothing && throw(ArgumentError("unknown STF bias identity $bias"))
    selected=filter(x->x.name in ("lookup_table","lookup_vector") &&
        get(x.attributes,"value_name","")==value_name &&
        (etch_type===nothing || get(x.attributes,"etch_type","")==etch_type),node.children)
    length(selected)==1 || throw(ArgumentError("STF table selection is missing or ambiguous"))
    return _stf_table(only(selected),t.limits.max_table_nodes)
end

"""Evaluate one exact native-unit table node. Returns a copied value vector;
unknown/off-node/outside-table coordinates reject without tolerance, fitting,
interpolation or extrapolation. Results retain native units; geometry etch,
rho and RPV application require separately verified physical semantics."""
function sonnet_technology_lookup(table::SonnetTechnologyTable,coordinates::Vararg{Real,N}) where {N}
    length(coordinates)==length(table.axis_names) || throw(ArgumentError("STF table coordinate dimension mismatch"))
    all(isfinite,coordinates) || throw(ArgumentError("nonfinite STF table coordinate"))
    key=Tuple(Float64.(coordinates))
    all(isfinite,key) && all(map((coordinate,stored)->iszero(coordinate) || !iszero(stored),coordinates,key)) ||
        throw(ArgumentError("unrepresentable STF table coordinate"))
    haskey(table.nodes,key) || throw(ArgumentError("STF interpolation/extrapolation is unsupported; require an exact tabulated node"))
    return copy(table.nodes[key])
end

function _stf_static_guard(t)
    declared=_stf_attr(t.root,"has_private","false") in ("true","1")
    _stf_attr(t.root,"has_private","false") in ("false","0","true","1") ||
        throw(ArgumentError("unknown STF has_private semantics"))
    # Root-level `private`/`privenc` sections are opaque: native
    # `soncmd -LoadTechnology` materializes only the public section even
    # when a private materials/stackup tree is present (verified
    # byte-identical output), so the declared sections are ignored here
    # exactly. Nested private elements cannot inject physical parameters:
    # material/model/mesh/bias lookups are kind-and-name keyed against the
    # public dictionaries, stackup children must be TOP/BOTTOM/diel/vias,
    # and `_stf_known` child whitelists reject private payloads inside
    # dielectric and technology-layer records — a private-only reference
    # resolves to nothing and rejects loudly.
    any(x->x.name in ("private","privenc"),t.root.children) && !declared &&
        throw(ArgumentError("undeclared STF private/encrypted sections"))
    all(x->x.name in ("source","units","comments","public","private","privenc"),t.root.children) || throw(ArgumentError("unknown STF root semantics"))
    all(k->k in ("version","has_private","writeable","{http://www.w3.org/2001/XMLSchema-instance}noNamespaceSchemaLocation"),keys(t.root.attributes)) || throw(ArgumentError("unknown STF root attributes"))
    public=_stf_child(t.root,"public";required=true)
    isempty(public.attributes) || throw(ArgumentError("unknown STF public attributes"))
    isempty(t.stack.attributes) && isempty(strip(t.stack.text)) || throw(ArgumentError("unknown STF stack semantics"))
    all(x->x.name in ("variables","materials","mesh_defs","metal_model_defs","bias_defs","stackup"),public.children) || throw(ArgumentError("unknown STF public semantics"))
    return nothing
end

function _stf_static_rows(t,variables)
    _stf_static_guard(t)
    rows=Vector{Vector{String}}();seen=Set{String}()
    for node in t.stack.children
        node.name in ("TOP","BOTTOM","vias") && continue
        node.name=="diel" || throw(ArgumentError("unknown STF stack record $(node.name)"))
        _stf_known(node,["name","dielectric","thickness","zpart","is_conformal","measured_from","associated_cond",
            "sidewall_thickness","topwall_thickness","bottomwall_thickness"];children=["metal_techlayer"])
        name=_stf_attr(node,"name");name in seen && throw(ArgumentError("duplicate STF stack layer $name"));push!(seen,name)
        _stf_attr(node,"is_conformal","false") in ("false","0") || throw(ArgumentError("conformal STF dielectric geometry is unsupported"))
        _stf_attr(node,"measured_from","N/A")=="N/A" && _stf_attr(node,"associated_cond","N/A")=="N/A" || throw(ArgumentError("STF wall/measurement geometry is unsupported"))
        for key in ("sidewall_thickness","topwall_thickness","bottomwall_thickness")
            iszero(sonnet_technology_value(t,_stf_attr(node,key,"0");quantity=:length,variables)) || throw(ArgumentError("STF dielectric wall geometry is unsupported"))
        end
        _file_integer(_stf_attr(node,"zpart","0"))==0 || throw(ArgumentError("STF z-partition mapping is unsupported"))
        d=sonnet_technology_value(t,_stf_attr(node,"thickness");quantity=:length,variables)
        d>0 || throw(ArgumentError("STF dielectric thickness must be positive"))
        mat=sonnet_technology_material(t,_stf_attr(node,"dielectric");variables)
        push!(rows,[string.([d,mat.er,mat.mur,mat.tane,mat.tanm,mat.sigma]);name])
    end
    isempty(rows) && throw(ArgumentError("STF stack has no dielectrics"))
    vias=_stf_child(t.stack,"vias")
    if vias!==nothing
        isempty(keys(vias.attributes)) && isempty(strip(vias.text)) ||
            throw(ArgumentError("unsupported STF vias semantics"))
        all(x->x.name=="via_techlayer",vias.children) ||
            throw(ArgumentError("unsupported STF via technology child semantics"))
    end
    return rows
end
function _stf_cover(t,name)
    node=_stf_child(t.stack,name;required=true)
    _stf_known(node,["material","model"])
    _stf_attr(node,"material")=="Lossless" || throw(ArgumentError("STF cover material requires its physical model adapter"))
    model=get(t.models,_stf_attr(node,"model"),nothing)
    model!==nothing && model.name=="metal_model" && _stf_attr(model,"model_type")=="Normal" || throw(ArgumentError("STF cover model requires its physical adapter"))
    _stf_known(model,["name","model_type","top_roughness","bottom_roughness","current_ratio","cross_section","num_sheets"])
    for key in ("top_roughness","bottom_roughness")
        iszero(_stf_literal(_stf_attr(model,key,"0"))) || throw(ArgumentError("STF cover roughness is unsupported"))
    end
    _stf_attr(model,"cross_section","Thin")=="Thin" || throw(ArgumentError("STF cover cross-section is unsupported"))
    return TERM_GND
end

# A technology layer's <map> leaf is artwork-import translation metadata:
# `dxf_layer`/`gerber_name`/`gds_stream`+`gds_datatype`/`mask` route an
# imported entity onto this techlayer. matl-1.x declares at most one empty
# leaf with optional attributes only; numeric fields are literal XSD
# integers >=0 (variables are not allowed by the schema), and a layer with
# no declared import channel retains `nothing`.
function _stf_map_leaves(node)
    found=nothing
    for child in node.children
        child.name=="map" || throw(ArgumentError("unsupported STF $(node.name) child semantics"))
        found===nothing || throw(ArgumentError("STF $(node.name) declares duplicate map leaves"))
        isempty(child.children) && isempty(strip(child.text)) ||
            throw(ArgumentError("unsupported STF map semantics"))
        _stf_known(child,["dxf_layer","gerber_name","gds_stream","gds_datatype","mask"])
        fields=Dict{String,String}()
        for attr in ("dxf_layer","gerber_name","gds_stream","gds_datatype","mask")
            value=get(child.attributes,attr,nothing)
            value===nothing && continue
            fields[attr]=value
        end
        for attr in ("gds_stream","gds_datatype","mask")
            haskey(fields,attr) || continue
            value=tryparse(Int,fields[attr])
            (value===nothing || value<0) &&
                throw(ArgumentError("STF map $attr requires a nonnegative literal integer"))
        end
        found=isempty(fields) ? (;dxf_layer=nothing,gerber_name=nothing,gds_stream=nothing,
            gds_datatype=nothing,mask=nothing) :
            (;dxf_layer=get(fields,"dxf_layer",nothing),gerber_name=get(fields,"gerber_name",nothing),
            gds_stream=get(fields,"gds_stream",nothing),gds_datatype=get(fields,"gds_datatype",nothing),
            mask=get(fields,"mask",nothing))
    end
    return found
end

# Resolve a techlayer's optional mesh reference to its definition node. The
# reference and its declared metal/via type are grammar and reject eagerly;
# fill-type and subsection controls are physical semantics checked only when
# a polygon actually inherits the layer.
function _stf_techlayer_mesh(t,node,kind)
    name=_stf_attr(node,"mesh")
    name===nothing && return nothing
    mesh=get(t.meshes,String(name),nothing)
    mesh===nothing && throw(ArgumentError("unknown STF mesh $name"))
    _stf_known(mesh,["name","type","fill_type","iso_type","xmin","xmax","ymin","ymax",
        "use_edge_mesh","pads","usemaxlength","maxlen"])
    expected=kind==:metal ? "metal" : "via"
    _stf_attr(mesh,"type")==expected ||
        throw(ArgumentError("STF $kind techlayer $(node.attributes["name"]) references a $(_stf_attr(mesh,"type")) mesh"))
    return mesh
end

# Name resolution and required-attribute grammar for every declared STF
# technology layer. Native em resolves a polygon's TLAYNAM against the layer
# `name` only; an unmatched name silently keeps the polygon's literal data.
# A metal technology layer sits at the dielectric boundary below its
# containing <diel>: the i-th top-down dielectric owns level i-1 (verified
# against native via-polygon levels, e.g. Metal3 in the 15th dielectric
# produces level 14). Semantic capability checks stay lazy so an unused
# layer cannot block materialization.
function _stf_techlayers(t::SonnetTechnology,variables)
    _stf_static_guard(t)
    specs=Dict{String,NamedTuple}()
    diel=0
    for node in t.stack.children
        node.name=="diel" || continue
        diel+=1
        for child in node.children
            child.name=="metal_techlayer" || throw(ArgumentError("unsupported STF diel child semantics"))
            _stf_known(child,["name","layer_name","purpose","material","model","thickness",
                "bias","mesh","direction","color_pattern","color","pattern","ignore"];children=["map"])
            map=_stf_map_leaves(child)
            name=_stf_attr(child,"name")
            name===nothing && throw(ArgumentError("STF metal techlayer requires a name"))
            haskey(specs,name) && throw(ArgumentError("duplicate STF techlayer $name"))
            for attr in ("layer_name","material","thickness")
                _stf_attr(child,attr)!==nothing || throw(ArgumentError("STF metal techlayer $name lacks its $attr"))
            end
            material=_stf_attr(child,"material")
            haskey(t.materials,(:conductor,String(material))) ||
                throw(ArgumentError("unknown STF conductor $material"))
            model=_stf_attr(child,"model")
            if model!==nothing
                node_model=get(t.models,String(model),nothing)
                node_model===nothing && throw(ArgumentError("unknown STF metal model $model"))
                node_model.name=="metal_model" ||
                    throw(ArgumentError("STF metal techlayer $name references a via model"))
            end
            specs[name]=(;kind=:metal,name,level=diel-1,layer_name=_stf_attr(child,"layer_name"),
                material,model,thickness=_stf_attr(child,"thickness"),
                bias=_stf_attr(child,"bias",""),direction=_stf_attr(child,"direction","Up"),
                ignored=_stf_attr(child,"ignore","false") in ("true","1"),
                mesh=_stf_techlayer_mesh(t,child,:metal),map)
        end
    end
    vias=_stf_child(t.stack,"vias")
    if vias!==nothing
        for child in vias.children
            child.name=="via_techlayer" || throw(ArgumentError("unsupported STF vias child semantics"))
            _stf_known(child,["name","material","model","layer_name","purpose","from","to",
                "bias","mesh","color_pattern","color","pattern","ignore"];children=["map"])
            map=_stf_map_leaves(child)
            name=_stf_attr(child,"name")
            name===nothing && throw(ArgumentError("STF via techlayer requires a name"))
            haskey(specs,name) && throw(ArgumentError("duplicate STF techlayer $name"))
            for attr in ("layer_name","material","from","to")
                _stf_attr(child,attr)!==nothing || throw(ArgumentError("STF via techlayer $name lacks its $attr"))
            end
            material=_stf_attr(child,"material")
            haskey(t.materials,(:conductor,String(material))) ||
                throw(ArgumentError("unknown STF conductor $material"))
            model=_stf_attr(child,"model")
            if model!==nothing
                node_model=get(t.models,String(model),nothing)
                node_model===nothing && throw(ArgumentError("unknown STF via model $model"))
                node_model.name=="via_model" ||
                    throw(ArgumentError("STF via techlayer $name references a metal model"))
            end
            specs[name]=(;kind=:via,name,layer_name=_stf_attr(child,"layer_name"),
                material,model,from=_stf_attr(child,"from"),to=_stf_attr(child,"to"),
                bias=_stf_attr(child,"bias",""),
                ignored=_stf_attr(child,"ignore","false") in ("true","1"),
                mesh=_stf_techlayer_mesh(t,child,:via),map)
        end
    end
    return specs
end

# Non-default mesh subsection controls cannot be applied per material by the
# uniform solver grid; they reject only when a polygon inherits the layer.
# Verified live on Lite 18.53 through `em -N` subsection counts: iso_type,
# xmin/xmax/ymin/ymax bounds and the via pad control all change the native
# mesh; edge-mesh and usemaxlength/maxlen showed no count change on the
# tested geometries but carry real semantics, so they still reject rather
# than silently dropping. The pad control is representable: pads="on"
# materializes the polygon's COVERS flag, which the solver already models
# as endpoint pad footprints. Returns (fill_type, pads).
function _stf_mesh_static(node,kind)
    node===nothing && return ("Default",false)
    _stf_attr(node,"iso_type","X and Y")=="X and Y" ||
        throw(ArgumentError("anisotropic STF mesh subsectioning requires its physical adapter"))
    for (key,fallback) in (("xmin","1"),("ymin","1"),("xmax","100"),("ymax","100"))
        _stf_literal(_stf_attr(node,key,fallback))==_stf_literal(fallback) ||
            throw(ArgumentError("STF mesh subsection bounds require their physical adapter"))
    end
    _stf_attr(node,"use_edge_mesh","on") in ("on","true","1") ||
        throw(ArgumentError("STF edge-mesh control requires its physical adapter"))
    pads=_stf_attr(node,"pads","off")
    pads in ("on","off","true","false","1","0") ||
        throw(ArgumentError("invalid STF mesh pads value $pads"))
    _stf_attr(node,"usemaxlength","no") in ("no","false","0") ||
        throw(ArgumentError("STF mesh length control requires its physical adapter"))
    fill=_stf_attr(node,"fill_type")
    fill===nothing && throw(ArgumentError("STF mesh lacks its fill_type"))
    return (fill,pads in ("on","true","1"))
end

# Emit a generated SON MET row (tokens[2:end] form without the id field) for
# an inherited metal technology layer. `soncmd -LoadTechnology` decodes the
# native model/condspec pairing matrix on Lite 18.53: Normal and ThickMetal
# accept cond/rsvy/shres; Resistor reads `rdc` under res (and emits 0 under
# shres, whose spec does not expose rdc); Rdc/Rrf requires rdcrrf; General
# accepts general or rdcrrf (xdc/ls read as 0 under rdcrrf); Sense requires
# sense. Other pairings are native parse rejections and reject identically.
# RSVY serializes resistivity in ohm-centimetres; SRVY keeps ohms/square;
# Resistor and the res-family rows carry an inert trailing thickness slot in
# native output, which the minimal emitted form omits. A Down direction is
# inert outside ThickMetal (verified: native accepts and ignores it).
function _stf_metal_tokens(t,spec,ls,variables)
    mnode=spec.model===nothing ? nothing : get(t.models,String(spec.model),nothing)
    spec.model!==nothing && mnode===nothing && throw(ArgumentError("unknown STF metal model $(spec.model)"))
    kind="Normal";ratio=0.5;nsheets="2"
    if mnode!==nothing
        _stf_known(mnode,["name","model_type","top_roughness","bottom_roughness",
            "current_ratio","cross_section","num_sheets","true_volume_mode"])
        kind=_stf_attr(mnode,"model_type")
        kind in ("Normal","ThickMetal","Resistor","Rdc/Rrf","General","Sense") ||
            throw(ArgumentError("STF metal model $kind requires its physical adapter"))
        for key in ("top_roughness","bottom_roughness")
            iszero(_stf_literal(_stf_attr(mnode,key,"0"))) ||
                throw(ArgumentError("STF metal roughness requires its physical adapter"))
        end
        _stf_attr(mnode,"cross_section","Thin")=="Thin" ||
            throw(ArgumentError("STF metal cross-section mapping is unsupported"))
        _stf_attr(mnode,"true_volume_mode","3LYR")=="3LYR" ||
            throw(ArgumentError("STF true-volume mode mapping is unsupported"))
        ratio=_stf_literal(_stf_attr(mnode,"current_ratio","0.5"))
        isfinite(ratio) && ratio>=0 || throw(ArgumentError("invalid STF metal current ratio"))
        nsheets=_stf_attr(mnode,"num_sheets","2")
    end
    tdwn=if spec.direction in ("Up","up")
        false
    elseif spec.direction in ("Down","down")
        true
    else
        throw(ArgumentError("unsupported STF metal direction $(spec.direction)"))
    end
    thickness=sonnet_technology_value(t,spec.thickness;quantity=:length,variables)
    isfinite(thickness) && thickness>0 || throw(ArgumentError("STF metal thickness must be positive"))
    conductor=_stf_conductor(t,spec.material,variables)
    fill,_=_stf_mesh_static(spec.mesh,:metal)
    fill in ("Default","Staircase","Conformal") ||
        throw(ArgumentError("STF metal mesh fill $fill requires its physical adapter"))
    title="\"$(spec.name)\""
    invalid()=throw(ArgumentError(
        "native $(conductor.spec) loss is invalid for STF $kind metal (native parser rejects the combination)"))
    if kind in ("Normal","ThickMetal")
        conductor.spec in ("cond","rsvy","shres") || invalid()
        loss,selector=if conductor.spec=="rsvy"
            rho=conductor.field("rsvy")
            rho>0 || throw(ArgumentError("STF conductor resistivity must be positive"))
            (rho*100,"RSVY")
        elseif conductor.spec=="shres"
            rs=conductor.field("shres")
            rs>=0 || throw(ArgumentError("negative STF sheet resistance"))
            (rs,"SRVY")
        else
            sigma=conductor.field("cond")
            sigma>0 || throw(ArgumentError("STF conductor conductivity must be positive"))
            (sigma,nothing)
        end
        if kind=="Normal"
            row=[title,"NOR",_stf_emit(loss),string(ratio),string(thickness/ls)]
            selector!==nothing && push!(row,selector)
            return row
        end
        sheets=tryparse(Int,nsheets)
        (sheets===nothing || sheets<1) &&
            throw(ArgumentError("invalid STF ThickMetal num_sheets $nsheets"))
        # Native clamps a single declared sheet to the physical two-face
        # minimum; 3+ sheets materialize but cannot be decoded while Lite's
        # thick-metal EM solve stays license-blocked.
        sheets>2 &&
            throw(ArgumentError("STF ThickMetal num_sheets $nsheets requires its physical adapter"))
        row=[title,"TMM",_stf_emit(loss),string(ratio),string(thickness/ls),"2"]
        push!(row,selector===nothing ? "CDVY" : selector)
        tdwn && push!(row,"TDWN")
        return row
    elseif kind=="Resistor"
        conductor.spec in ("res","shres") || invalid()
        rdc=conductor.field("rdc")
        rdc>=0 || throw(ArgumentError("negative STF resistor sheet resistance"))
        return [title,"RES",_stf_emit(rdc)]
    elseif kind=="Rdc/Rrf"
        conductor.spec=="rdcrrf" || invalid()
        rdc=conductor.field("rdc");rrf=conductor.field("rrf")
        rdc>=0 && rrf>=0 || throw(ArgumentError("negative STF Rdc/Rrf sheet resistance"))
        return [title,"NAT",_stf_emit(rdc),_stf_emit(rrf)]
    elseif kind=="General"
        conductor.spec in ("general","rdcrrf") || invalid()
        rdc=conductor.field("rdc");rrf=conductor.field("rrf")
        xdc=conductor.field("xdc");inductance=conductor.field("ls")
        rdc>=0 && rrf>=0 || throw(ArgumentError("negative STF General sheet resistance"))
        return [title,"SUP",_stf_emit(rdc),_stf_emit(rrf),_stf_emit(xdc),_stf_emit(inductance)]
    else
        conductor.spec=="sense" || invalid()
        return [title,"SEN",_stf_emit(conductor.field("xdc"))]
    end
end

# Emit a generated SON MET row for an inherited via technology layer.
# `soncmd -LoadTechnology` decodes the native model/condspec matrix on Lite
# 18.53: Volume accepts cond/rsvy/shres/rpv (`VOL v wall [RSVY|SRVY|RPV]`,
# Solid emits an inert 0 wall slot); Array accepts cond/rsvy (`ARR v fill`)
# and rpv (`ARR r fill RPV density`, fill forced to 100 and via_density
# landing after RPV); sheet resistance on an Array is a native rejection.
# Surface accepts every condspec and emits `SFC rdc xdc rrf`, reading only
# the fields its spec exposes — cond/rsvy/shres/rpv produce SFC 0 0 0, res
# carries rdc, rdcrrf rdc+rrf, sense xdc, general and surface all three.
# Volume ignores fill_factor/via_density entirely (verified inert).
function _stf_via_tokens(t,spec,ls,variables)
    vnode=spec.model===nothing ? nothing : get(t.models,String(spec.model),nothing)
    spec.model!==nothing && vnode===nothing && throw(ArgumentError("unknown STF via model $(spec.model)"))
    kind="Volume";vtype="Solid";wall="0";fill=100.;density=1.
    if vnode!==nothing
        _stf_known(vnode,["name","model_type","fill_factor","volume_type","wall_thickness","via_density"])
        kind=_stf_attr(vnode,"model_type")
        kind in ("Volume","Array","Surface") ||
            throw(ArgumentError("STF via model $kind requires its physical adapter"))
        fill=_stf_literal(_stf_attr(vnode,"fill_factor","100"))
        density=_stf_literal(_stf_attr(vnode,"via_density","1"))
        vtype=_stf_attr(vnode,"volume_type","Solid")
        vtype in ("Solid","Wall") || throw(ArgumentError("unsupported STF via volume type $vtype"))
        wall=_stf_attr(vnode,"wall_thickness","0")
    end
    conductor=_stf_conductor(t,spec.material,variables)
    title="\"$(spec.name)\""
    invalid()=throw(ArgumentError(
        "native $(conductor.spec) loss is invalid for STF $kind via (native parser rejects the combination)"))
    if kind=="Volume"
        conductor.spec in ("cond","rsvy","shres","rpv") || invalid()
        loss,selector=if conductor.spec=="rsvy"
            rho=conductor.field("rsvy")
            rho>0 || throw(ArgumentError("STF conductor resistivity must be positive"))
            (rho*100,"RSVY")
        elseif conductor.spec=="shres"
            rs=conductor.field("shres")
            rs>=0 || throw(ArgumentError("negative STF sheet resistance"))
            (rs,"SRVY")
        elseif conductor.spec=="rpv"
            rpv=conductor.field("rpv";default="0")
            rpv>=0 || throw(ArgumentError("negative STF resistance per via"))
            (rpv,"RPV")
        else
            sigma=conductor.field("cond")
            sigma>0 || throw(ArgumentError("STF conductor conductivity must be positive"))
            (sigma,nothing)
        end
        if vtype=="Solid"
            row=[title,"VOL",_stf_emit(loss),"SOLID","0"]
        else
            depth=sonnet_technology_value(t,wall;quantity=:length,variables)
            isfinite(depth) && depth>0 ||
                throw(ArgumentError("STF hollow via wall thickness must be positive"))
            row=[title,"VOL",_stf_emit(loss),string(depth/ls)]
        end
        selector!==nothing && push!(row,selector)
        return row
    elseif kind=="Array"
        conductor.spec in ("cond","rsvy","rpv") || invalid()
        if conductor.spec=="rpv"
            rpv=conductor.field("rpv";default="0")
            rpv>=0 || throw(ArgumentError("negative STF resistance per via"))
            density>0 || throw(ArgumentError("STF array via density must be positive"))
            return [title,"ARR",_stf_emit(rpv),"100","RPV",string(density)]
        end
        0<fill<=100 || throw(ArgumentError("STF array via fill factor must be in (0,100]"))
        if conductor.spec=="rsvy"
            rho=conductor.field("rsvy")
            rho>0 || throw(ArgumentError("STF conductor resistivity must be positive"))
            return [title,"ARR",string(rho*100),string(fill),"RSVY"]
        end
        sigma=conductor.field("cond")
        sigma>0 || throw(ArgumentError("STF conductor conductivity must be positive"))
        return [title,"ARR",_stf_emit(sigma),string(fill)]
    end
    # Surface via: field liveness alone decides each SFC entry (see header).
    rdc=conductor.field("rdc");rrf=conductor.field("rrf");xdc=conductor.field("xdc")
    rdc>=0 && rrf>=0 || throw(ArgumentError("negative STF surface via sheet resistance"))
    isfinite(xdc) || throw(ArgumentError("STF surface via reactance must be finite"))
    return [title,"SFC",_stf_emit(rdc),_stf_emit(xdc),_stf_emit(rrf)]
end

# Resolve a via techlayer's from/to endpoint. Metal techlayer names resolve
# to their stack level; TOP/GND/BOT/BOTTOM resolve to cover targets (target
# side only); digits are literal levels. Native files keep the declared
# order: polygon level is the from level and TOLEVEL the to endpoint.
function _stf_via_endpoint(specs,name,nlayers;target::Bool)
    spec=get(specs,name,nothing)
    if spec!==nothing
        spec.kind==:metal ||
            throw(ArgumentError("STF via endpoint $name is not a metal techlayer"))
        spec.ignored && throw(ArgumentError("STF via endpoint $name is an ignored techlayer"))
        return target ? string(spec.level) : spec.level
    end
    name in ("TOP","GND","BOT","BOTTOM") && return target ?
        (name=="TOP" ? "TOP" : "GND") :
        throw(ArgumentError("STF via cannot originate at $name"))
    level=tryparse(Int,name)
    level===nothing && throw(ArgumentError("unknown STF via endpoint $name"))
    0<=level<nlayers || throw(ArgumentError("STF via endpoint level $name is outside the stack"))
    return target ? name : level
end

const _SONNET_VIA_MESH_FLAGS=("SOLID","FULL","VERTICES","CENTER","BAR","RING")
const _SONNET_VIA_COVER_FLAGS=("COVERS","NOCOVERS")

# Under INH the via techlayer's mesh definition is authoritative for every
# mesh flag: `soncmd -LoadTechnology` replaces the polygon's literal fill
# and cover tokens with the techlayer's regardless of what was serialized
# (verified on Lite 18.53 across the full fill×literal-flag matrix, where
# mFull_*→SOLID, mDefault_*→RING, pads="on"→COVERS and everything else
# →NOCOVERS). Unrecognized flags outside the mesh vocabulary pass through.
function _stf_via_mesh_flags(flags,mesh)
    fill,pads=mesh
    token=fill=="Default" ? "RING" : get(Dict("Ring"=>"RING","Bar"=>"BAR",
        "Vertices"=>"VERTICES","Center"=>"CENTER",
        "Full"=>"SOLID","Solid"=>"SOLID"),fill,nothing)
    token===nothing && throw(ArgumentError("STF via mesh fill $fill requires its physical adapter"))
    kept=filter(f->!(f in _SONNET_VIA_MESH_FLAGS) && !(f in _SONNET_VIA_COVER_FLAGS),flags)
    return vcat(kept,token,pads ? "COVERS" : "NOCOVERS")
end

# Insert or reuse a generated MET row. The material field is the row's
# zero-based ordinal position in the metals table; display ids stay unique
# above any serialized ids.
function _stf_metal_index!(metals,generated,row)
    idx=get(generated,row,nothing)
    idx===nothing || return idx
    idx=length(metals)
    used=Set(_file_integer(m[2]) for m in metals if tryparse(Int,m[2])!==nothing)
    id=idx;id in used && (id=maximum(used;init=idx)+1)
    push!(metals,[row[1],string(id),row[2:end]...])
    generated[row]=idx
    return idx
end

# Apply one polygon's TLAYNAM inheritance against its resolved STF layer.
# INH performs native's full inherit (level or via endpoints, conductor and
# model through a generated MET); NOH retains the literal material and only
# inherits stack-level data — a sheet's level or a via's endpoint pair.
# Applied bias tables, kind mismatches and unmapped physical semantics
# reject before solving.
function _stf_apply_techlayer(t,poly,spec,specs,metals,generated,ls,nlayers,variables)
    poly.technology_mode=="NOH" &&
        return _stf_noh(poly,spec,specs,nlayers)
    poly.technology_mode=="INH" ||
        throw(ArgumentError("unsupported TLAYNAM inheritance mode $(poly.technology_mode)"))
    isempty(spec.bias) ||
        throw(ArgumentError("STF techlayer $(spec.name) carries an applied bias table; etch/rho/RPV bias requires its physical adapter"))
    if spec.kind==:metal
        poly.kind==:sheet ||
            throw(ArgumentError("polygon $(poly.id) inherits metal techlayer $(spec.name) on a non-sheet"))
        idx=_stf_metal_index!(metals,generated,_stf_metal_tokens(t,spec,ls,variables))
        return SonnetPolygon(:sheet,spec.level,idx,poly.id,poly.vertices,poly.target,
            poly.technology,poly.technology_mode,poly.flags)
    end
    poly.kind==:via ||
        throw(ArgumentError("polygon $(poly.id) inherits via techlayer $(spec.name) on a non-via"))
    idx=_stf_metal_index!(metals,generated,_stf_via_tokens(t,spec,ls,variables))
    level=_stf_via_endpoint(specs,spec.from,nlayers;target=false)
    target=_stf_via_endpoint(specs,spec.to,nlayers;target=true)
    flags=_stf_via_mesh_flags(poly.flags,_stf_mesh_static(spec.mesh,:via))
    return SonnetPolygon(:via,level,idx,poly.id,poly.vertices,target,
        poly.technology,poly.technology_mode,flags)
end

# NOH retains the serialized material and inherits only stack-level data: a
# metal layer's level for sheets, the techlayer's from/to endpoints for
# vias (verified on Lite 18.53 — a NOH via keeps its literal VOL material
# and RING flag while its endpoints move to the inherited pair). Via mesh
# flags stay fully literal under NOH; the techlayer mesh never applies.
function _stf_noh(poly,spec,specs,nlayers)
    if spec.kind==:metal
        poly.kind==:sheet ||
            throw(ArgumentError("polygon $(poly.id) inherits metal techlayer $(spec.name) on a non-sheet"))
        spec.level==poly.level && return poly
        return SonnetPolygon(:sheet,spec.level,poly.material,poly.id,poly.vertices,poly.target,
            poly.technology,poly.technology_mode,poly.flags)
    end
    poly.kind==:via ||
        throw(ArgumentError("polygon $(poly.id) inherits via techlayer $(spec.name) on a non-via"))
    level=_stf_via_endpoint(specs,spec.from,nlayers;target=false)
    target=_stf_via_endpoint(specs,spec.to,nlayers;target=true)
    (level==poly.level && target==poly.target) && return poly
    return SonnetPolygon(:via,level,poly.material,poly.id,poly.vertices,target,
        poly.technology,poly.technology_mode,poly.flags)
end

"""Build the proven static isotropic STF dielectric stack at `freq` Hz.
`a,b` are SI box dimensions. XML order is reversed to the solver's bottom-to-
top convention; dielectric loss/conductivity are preserved. Only builtin
Lossless covers with Normal models are admitted. Applied technology layers,
wall geometry, private data, partitioning and unknown semantics reject.
This is a physical stack provider, not a certificate of native Lite linked-
STF EM equivalence (Lite rejects linked STF projects)."""
function sonnet_technology_stack(t::SonnetTechnology,freq::Real,a::Real,b::Real;
        variables=Dict{String,Float64}())
    isfinite(freq) && freq>0 || throw(ArgumentError("STF stack requires positive finite frequency"))
    rows=_stf_static_rows(t,variables)
    layers=PlanarLayer[]
    for row in reverse(rows)
        d,e,m,te,tm,sigma=parse.(Float64,row[1:6])
        push!(layers,PlanarLayer(e*(1-im*te)-im*_sonnet_dielectric_conduction(sigma,freq),m*(1-im*tm),d))
    end
    return PlanarStackup(layers,_stf_cover(t,"BOTTOM"),_stf_cover(t,"TOP"),a,b)
end

"""Read one SON geometry file and its explicitly linked STF snapshot.
Both sources are byte-bounded and retained exactly. Dependencies must resolve
inside `dependency_root` (default SON directory); absolute paths, traversal,
missing files and multiple STF records reject. No geometry is silently
materialized, and all component/technology records remain intact."""
function read_sonnet_linked_project(path::AbstractString;dependency_root=dirname(abspath(path)),
        max_project_bytes=1_000_000,kwargs...)
    max_project_bytes=_stf_limit(max_project_bytes,"max_project_bytes")
    source,raw=_stf_read(path,max_project_bytes)
    records=SonnetRecord[]
    for (line,text) in enumerate(split(raw,'\n'))
        tokens=_sonnet_tokens(text);isempty(tokens) || push!(records,SonnetRecord(line,tokens))
    end
    !isempty(records) && length(records[1].tokens)>=2 && uppercase(records[1].tokens[1])=="FTYP" && records[1].tokens[2]=="SONPROJ" || throw(ArgumentError("linked STF intake requires a SONPROJ geometry file"))
    linked=filter(x->uppercase(x.tokens[1])=="STF",_sonnet_section(records,"GEO",source))
    length(linked)==1 && length(only(linked).tokens)==2 || throw(ArgumentError("require exactly one complete STF dependency record"))
    declared=only(linked).tokens[2]
    isabspath(declared) && throw(ArgumentError("absolute STF dependency paths are forbidden"))
    any(x->x=="..",split(replace(declared,'\\'=>'/'),'/')) && throw(ArgumentError("STF dependency traversal is forbidden"))
    dep=abspath(joinpath(dirname(source),declared));root=realpath(dependency_root)
    isfile(dep) || throw(ArgumentError("missing linked STF dependency $declared"))
    resolved=realpath(dep);relative=relpath(resolved,root)
    (isabspath(relative) || any(x->x=="..",split(replace(relative,'\\'=>'/'),'/'))) && throw(ArgumentError("STF dependency is outside dependency_root"))
    technology=read_sonnet_technology(resolved;kwargs...)
    return SonnetLinkedProject(source,raw,bytes2hex(SHA.sha256(raw)),records,declared,technology)
end

"""Materialize the supported static linked-STF subset into an ordinary
SonnetProject. The linked stack and builtin Lossless covers replace
serialized inline stack/cover data according to the primary STF contract.
Polygons carrying `TLAYNAM name INH` inherit their technology layer's stack
level (or via endpoints), conductor and metal/via model through generated
MET rows; `NOH` inherits only a metal layer's level. Native resolves TLAYNAM
by layer `name` alone and silently keeps literal polygon data when a name
does not match; this materialization does the same. Serialized MET rows are
retained for literal/NOH materials. Applied etch/rho/RPV bias, Array or
Surface vias, >2-sheet ThickMetal, TrueVolume, brick layers, encrypted data
and unknown physical semantics reject before solving. Original SON records
remain in the returned project; retain the SonnetLinkedProject alongside it
for exact dependency provenance. STF overrides use STF units; project
variable evaluation still uses native DIM units."""
function sonnet_materialize_project(linked::SonnetLinkedProject;
        technology_variables=Dict{String,Float64}())
    t=linked.technology;rows=_stf_static_rows(t,technology_variables)
    _stf_cover(t,"TOP");_stf_cover(t,"BOTTOM")
    records=SonnetRecord[];geo=_sonnet_section(linked.records,"GEO",linked.source)
    boxindex=findfirst(r->uppercase(r.tokens[1])=="BOX",geo)
    boxindex!==nothing || throw(ArgumentError("linked SON project lacks BOX"))
    oldcount=_file_integer(geo[boxindex].tokens[2])+1
    # Linked BOX0 has no inline layers. If serialized inline layers are
    # present, recognize only numeric seven-field dielectric rows.
    skip=Set{Int}()
    for row in geo[boxindex+1:min(length(geo),boxindex+oldcount)]
        length(row.tokens)>=7 && !(uppercase(row.tokens[1]) in ("TMET","BMET","MET","TECHLAY","VALVAR","GEOVAR","LORGN")) || break
        push!(skip,row.line)
    end
    dims=_sonnet_section(linked.records,"DIM",linked.source)
    lng=only(filter(x->uppercase(x.tokens[1])=="LNG",dims)).tokens[2]
    ls=get(Dict("M"=>1.,"CM"=>1e-2,"MM"=>1e-3,"UM"=>1e-6,"NM"=>1e-9,"MIL"=>25.4e-6,"MILS"=>25.4e-6,"IN"=>.0254),uppercase(lng),NaN)
    isfinite(ls) || throw(ArgumentError("unsupported linked-project length units"))
    for record in linked.records
        tokens=copy(record.tokens)
        record.line in skip && continue
        uppercase(tokens[1])=="STF" && continue
        if uppercase(tokens[1]) in ("TMET","BMET")
            tokens=[uppercase(tokens[1]),"Lossless","0","SUP","0","0","0","0"]
        elseif uppercase(tokens[1])=="BOX"
            tokens[2]=string(length(rows)-1)
            push!(records,SonnetRecord(record.line,tokens))
            for (i,row) in enumerate(rows)
                converted=copy(row[1:6]);converted[1]=string(parse(Float64,row[1])/ls)
                append!(converted,["2",row[7]])
                push!(records,SonnetRecord(record.line,converted))
            end
            continue
        end
        push!(records,SonnetRecord(record.line,tokens))
    end
    project=_sonnet_read_records(linked.source,records)
    specs=_stf_techlayers(t,technology_variables)
    metals=Vector{String}[copy(row) for row in project.metals]
    generated=Dict{Vector{String},Int}()
    polygons=map(project.polygons) do poly
        isempty(poly.technology) && return poly
        spec=get(specs,poly.technology,nothing)
        (spec===nothing || spec.ignored) && return poly
        return _stf_apply_techlayer(t,poly,spec,specs,metals,generated,ls,
            length(rows),technology_variables)
    end
    return SonnetProject(project.source,project.units,project.length_scale,project.frequency_scale,
        project.box,project.layers,metals,project.top,project.bottom,polygons,
        project.ports,project.variables,project.components,project.sweeps,linked.records)
end

# Verify the mutable decoded STF views against their retained XML before
# attributing a CSV-backed effective project to this captured dependency.
function _sonnet_scalar_same_technology_node(a,b)
    pending=[(a,b)]
    while !isempty(pending)
        left,right=pop!(pending)
        left.name==right.name && left.text==right.text && left.attributes==right.attributes &&
            length(left.children)==length(right.children) || return false
        for i in eachindex(left.children);push!(pending,(left.children[i],right.children[i]));end
    end
    return true
end
function _sonnet_scalar_technology_baseline(t,max_bytes)
    bytes2hex(SHA.sha256(t.raw))==t.sha256 || throw(ArgumentError("native scalar retained STF source was mutated"))
    _enforce_payload_limit(_checked_payload_sum("native scalar STF verification",
        BigInt(16)*ncodeunits(t.raw)+2BigInt(t.limits.estimated_storage_bytes)+4096),
        max_bytes,"native scalar STF verification","max_bytes")
    doc,_=_stf_xml(t.raw;max_elements=t.limits.max_elements,max_depth=t.limits.max_depth,
        max_storage_bytes=min(t.limits.max_storage_bytes,max_bytes))
    root=_stf_node(EzXML.root(doc))
    _sonnet_scalar_same_technology_node(t.root,root) ||
        throw(ArgumentError("native scalar decoded STF tree disagrees with its captured XML"))
    unitnode=_stf_child(root,"units";required=true)
    units=Dict(k=>_stf_attr(unitnode,k,v) for (k,v) in
        (("lunit","UM"),("cunit","SM"),("runit","OHUM"),("srunit","OHSQ"),("tempunit","C")))
    t.units==units || throw(ArgumentError("native scalar decoded STF units disagree with captured XML"))
    public=_stf_child(root,"public";required=true)
    materials=Dict((Symbol(n.name),n.attributes["name"])=>n for
        n in _stf_child(public,"materials";required=true).children if haskey(n.attributes,"name"))
    for (current,expected) in ((t.materials,materials),
            (t.variables,_stf_named(_stf_child(public,"variables"))),
            (t.models,_stf_named(_stf_child(public,"metal_model_defs"))),
            (t.meshes,_stf_named(_stf_child(public,"mesh_defs"))),
            (t.biases,_stf_named(_stf_child(public,"bias_defs"))))
        keys(current)==keys(expected) && all(key->_sonnet_scalar_same_technology_node(current[key],expected[key]),keys(expected)) ||
            throw(ArgumentError("native scalar decoded STF identities disagree with captured XML"))
    end
    _sonnet_scalar_same_technology_node(t.stack,_stf_child(public,"stackup";required=true)) ||
        throw(ArgumentError("native scalar decoded STF stack disagrees with captured XML"))
    return nothing
end

# Internal RF staging hook. The caller's effective p may be materialized or
# intentionally detached, but its original SON records must match these bytes.
function _sonnet_scalar_parent(linked::SonnetLinkedProject;
        max_bytes::Integer=64*1024^2)
    limit=_stf_limit(max_bytes,"max_bytes")
    _enforce_payload_limit(_checked_payload_sum("native scalar captured parent",
        BigInt(16)*(ncodeunits(linked.raw)+ncodeunits(linked.technology.raw))+
        2BigInt(linked.technology.limits.estimated_storage_bytes)+4096),
        limit,"native scalar captured parent","max_bytes")
    bytes2hex(SHA.sha256(linked.raw))==linked.sha256 ||
        throw(ArgumentError("native scalar retained SON source was mutated"))
    _sonnet_scalar_technology_baseline(linked.technology,limit)
    source=SonnetScalarSource(linked.source,Vector{UInt8}(codeunits(linked.raw)),linked.sha256)
    _sonnet_scalar_parent_records(source,linked.records)
    technology=linked.technology
    dependency=SonnetScalarSource(technology.source,Vector{UInt8}(codeunits(technology.raw)),technology.sha256)
    return (;_parent_source=source,_conversion="static-stf",_conversion_sources=[dependency])
end

"""Stage CSV scalar dependencies for the supported static linked-STF subset.
The captured SON/STF bytes and decoded identities are checked and owned;
`technology_variables` apply during explicit static materialization. CSV
domain policy and resource limits follow `sonnet_scalar_files`. Unsupported
STF inheritance, interpolation, etch and RPV still reject."""
function sonnet_scalar_files(linked::SonnetLinkedProject;
        technology_variables=Dict{String,Float64}(),max_storage::Integer=64*1024^2,kw...)
    parent=_sonnet_scalar_parent(linked;max_bytes=max_storage)
    p=sonnet_materialize_project(linked;technology_variables)
    return sonnet_scalar_files(p;max_storage,parent...,kw...)
end
