# MeshIO.jl — Multi-format mesh I/O: STL, Gmsh MSH, unified dispatcher, CAD conversion

export read_stl_mesh, write_stl_mesh
export read_msh_mesh
export read_mesh, write_mesh
export convert_cad_to_mesh

# ───────────────────────────────────────────────────────────────
# STL: Binary and ASCII reader/writer
# ───────────────────────────────────────────────────────────────

@inline function _ascii_field_bounds(line::AbstractString, position::Int)
    last = lastindex(line)
    while position <= last && isspace(line[position])
        position = nextind(line, position)
    end
    position > last && return (0, 0, position)

    first = position
    while position <= last && !isspace(line[position])
        position = nextind(line, position)
    end
    return (first, prevind(line, position), position)
end

@inline function _required_ascii_field(line::AbstractString, position::Int,
                                       context::AbstractString)
    first, last, next_position = _ascii_field_bounds(line, position)
    iszero(first) && error("Invalid $context: $line")
    return SubString(line, first, last), next_position
end

@inline function _required_ascii_field(line::AbstractString, position::Int,
                                       context::AbstractString,
                                       path::AbstractString)
    first, last, next_position = _ascii_field_bounds(line, position)
    iszero(first) && error("Invalid $context in $path: $line")
    return SubString(line, first, last), next_position
end

abstract type _STLVertexMerger end

struct _ExactSTLVertexMerger <: _STLVertexMerger
    vertex_map::Dict{NTuple{3,UInt64},Int}
    xyz::Vector{NTuple{3,Float64}}
end

mutable struct _ToleranceSTLVertexMerger <: _STLVertexMerger
    bucket_heads::Dict{NTuple{3,Int64},Int}
    big_bucket_heads::Dict{NTuple{3,BigInt},Int}
    next_in_bucket::Vector{Int}
    xyz::Vector{NTuple{3,Float64}}
    tolerance::Float64
    origin::NTuple{3,Float64}
    has_origin::Bool
    use_big_cells::Bool
end

const _STL_SMALL_CELL_LIMIT = 1_125_899_906_842_624.0 # 2^50
# At this limit, subtraction and division move a cell coordinate by at most a
# quarter of a unit. Two points at most one tolerance apart can therefore differ
# by at most two rounded cell indices on an axis.
const _STL_SMALL_NEIGHBOR_RADIUS = 2

@inline function _validated_stl_merge_tol(merge_tol::Float64)
    isfinite(merge_tol) && merge_tol >= 0 ||
        throw(ArgumentError("merge_tol must be finite and nonnegative, got $merge_tol."))
    return merge_tol
end

@inline function _new_stl_vertex_merger(merge_tol::Float64)
    if iszero(merge_tol)
        return _ExactSTLVertexMerger(
            Dict{NTuple{3,UInt64},Int}(), NTuple{3,Float64}[])
    end
    return _ToleranceSTLVertexMerger(
        Dict{NTuple{3,Int64},Int}(),
        Dict{NTuple{3,BigInt},Int}(),
        Int[],
        NTuple{3,Float64}[],
        merge_tol,
        (0.0, 0.0, 0.0),
        false,
        false,
    )
end

@inline function _validated_stl_coordinate(coord::NTuple{3,Float64})
    isfinite(coord[1]) && isfinite(coord[2]) && isfinite(coord[3]) ||
        throw(ArgumentError("STL vertex coordinates must be finite, got $coord."))
    return coord
end

@inline function _merge_stl_vertex!(merger::_ExactSTLVertexMerger,
                                    coord::NTuple{3,Float64})
    _validated_stl_coordinate(coord)
    canonical_coord = (
        iszero(coord[1]) ? 0.0 : coord[1],
        iszero(coord[2]) ? 0.0 : coord[2],
        iszero(coord[3]) ? 0.0 : coord[3],
    )
    key = (reinterpret(UInt64, canonical_coord[1]),
           reinterpret(UInt64, canonical_coord[2]),
           reinterpret(UInt64, canonical_coord[3]))
    id = get(merger.vertex_map, key, 0)
    if iszero(id)
        push!(merger.xyz, canonical_coord)
        id = length(merger.xyz)
        merger.vertex_map[key] = id
    end
    return id
end

@inline function _stl_small_merge_cell_coordinate(x::Float64,
                                                  origin::Float64,
                                                  tolerance::Float64)
    scaled = (x - origin) / tolerance
    if isfinite(scaled) && abs(scaled) <= _STL_SMALL_CELL_LIMIT
        return true, floor(Int64, scaled)
    end
    return false, Int64(0)
end

@noinline function _stl_exact_merge_cell_coordinate(x::Float64,
                                                    origin::Float64,
                                                    tolerance::Float64)
    quotient = (Rational{BigInt}(x) - Rational{BigInt}(origin)) /
               Rational{BigInt}(tolerance)
    return fld(numerator(quotient), denominator(quotient))
end

@inline function _stl_small_merge_cell(coord::NTuple{3,Float64},
                                       origin::NTuple{3,Float64},
                                       tolerance::Float64)
    fit_x, cell_x = _stl_small_merge_cell_coordinate(
        coord[1], origin[1], tolerance)
    fit_y, cell_y = _stl_small_merge_cell_coordinate(
        coord[2], origin[2], tolerance)
    fit_z, cell_z = _stl_small_merge_cell_coordinate(
        coord[3], origin[3], tolerance)
    return fit_x && fit_y && fit_z, (cell_x, cell_y, cell_z)
end

@noinline function _stl_exact_merge_cell(coord::NTuple{3,Float64},
                                         origin::NTuple{3,Float64},
                                         tolerance::Float64)
    return (
        _stl_exact_merge_cell_coordinate(coord[1], origin[1], tolerance),
        _stl_exact_merge_cell_coordinate(coord[2], origin[2], tolerance),
        _stl_exact_merge_cell_coordinate(coord[3], origin[3], tolerance),
    )
end

@noinline function _promote_stl_merger_cells!(merger::_ToleranceSTLVertexMerger)
    empty!(merger.big_bucket_heads)
    fill!(merger.next_in_bucket, 0)
    @inbounds for id in eachindex(merger.xyz)
        cell = _stl_exact_merge_cell(
            merger.xyz[id], merger.origin, merger.tolerance)
        head = get(merger.big_bucket_heads, cell, 0)
        merger.next_in_bucket[id] = head
        merger.big_bucket_heads[cell] = id
    end
    # `empty!` retains the old hash table capacity. Promotion is permanent, so
    # release the obsolete small-cell index instead of retaining two O(N)
    # bucket tables for the rest of the import.
    merger.bucket_heads = Dict{NTuple{3,Int64},Int}()
    merger.use_big_cells = true
    return nothing
end

@noinline function _stl_vertices_within_tolerance_exact(
        first::NTuple{3,Float64}, second::NTuple{3,Float64},
        tolerance::Float64)
    dx = Rational{BigInt}(first[1]) - Rational{BigInt}(second[1])
    dy = Rational{BigInt}(first[2]) - Rational{BigInt}(second[2])
    dz = Rational{BigInt}(first[3]) - Rational{BigInt}(second[3])
    tolerance_exact = Rational{BigInt}(tolerance)
    return dx * dx + dy * dy + dz * dz <= tolerance_exact * tolerance_exact
end

@inline function _stl_vertices_within_tolerance(
        first::NTuple{3,Float64}, second::NTuple{3,Float64},
        tolerance::Float64, distance::Float64)
    distance == 0.0 && return true
    if isfinite(distance)
        separation = abs(distance - tolerance)
        uncertainty = 32 * eps(Float64) * max(distance, tolerance)
        separation > uncertainty && return distance <= tolerance
    end
    return _stl_vertices_within_tolerance_exact(first, second, tolerance)
end

@inline function _consider_stl_merge_candidate(
        merger::_ToleranceSTLVertexMerger,
        coord::NTuple{3,Float64}, candidate_id::Int,
        best_id::Int, best_distance::Float64)
    candidate = merger.xyz[candidate_id]
    distance = hypot(
        hypot(coord[1] - candidate[1], coord[2] - candidate[2]),
        coord[3] - candidate[3],
    )
    if _stl_vertices_within_tolerance(
            coord, candidate, merger.tolerance, distance) &&
       (iszero(best_id) || distance < best_distance ||
        (distance == best_distance && candidate_id < best_id))
        return candidate_id, distance
    end
    return best_id, best_distance
end

function _merge_stl_vertex!(merger::_ToleranceSTLVertexMerger,
                            coord::NTuple{3,Float64})
    _validated_stl_coordinate(coord)
    if !merger.has_origin
        merger.origin = coord
        merger.has_origin = true
    end
    tolerance = merger.tolerance
    best_id = 0
    best_distance = Inf

    fits_small, small_cell = _stl_small_merge_cell(
        coord, merger.origin, tolerance)
    if !merger.use_big_cells && !fits_small
        _promote_stl_merger_cells!(merger)
    end

    if merger.use_big_cells
        cell = _stl_exact_merge_cell(coord, merger.origin, tolerance)
        @inbounds for dz in -1:1, dy in -1:1, dx in -1:1
            neighbor_cell = (cell[1] + dx, cell[2] + dy, cell[3] + dz)
            candidate_id = get(merger.big_bucket_heads, neighbor_cell, 0)
            while !iszero(candidate_id)
                best_id, best_distance = _consider_stl_merge_candidate(
                    merger, coord, candidate_id, best_id, best_distance)
                candidate_id = merger.next_in_bucket[candidate_id]
            end
        end
        !iszero(best_id) && return best_id

        push!(merger.xyz, coord)
        id = length(merger.xyz)
        head = get(merger.big_bucket_heads, cell, 0)
        push!(merger.next_in_bucket, head)
        merger.big_bucket_heads[cell] = id
        return id
    end

    # Adjacent STL facets commonly repeat a vertex exactly. A distance
    # of zero is globally minimal. Any nonzero displacement still takes
    # the full tolerance and nearest-neighbour path, including ties.
    head = get(merger.bucket_heads, small_cell, 0)
    candidate_id = head
    while !iszero(candidate_id)
        merger.xyz[candidate_id] == coord && return candidate_id
        candidate_id = merger.next_in_bucket[candidate_id]
    end
    radius = _STL_SMALL_NEIGHBOR_RADIUS
    @inbounds for dz in -radius:radius, dy in -radius:radius, dx in -radius:radius
        neighbor_cell = (
            small_cell[1] + dx,
            small_cell[2] + dy,
            small_cell[3] + dz,
        )
        candidate_id = get(merger.bucket_heads, neighbor_cell, 0)
        while !iszero(candidate_id)
            best_id, best_distance = _consider_stl_merge_candidate(
                merger, coord, candidate_id, best_id, best_distance)
            candidate_id = merger.next_in_bucket[candidate_id]
        end
    end
    !iszero(best_id) && return best_id

    push!(merger.xyz, coord)
    id = length(merger.xyz)
    push!(merger.next_in_bucket, head)
    merger.bucket_heads[small_cell] = id
    return id
end

function _stl_mesh_from_merger(merger::_STLVertexMerger, tri::Matrix{Int})
    xyz_list = merger.xyz
    xyz = Matrix{Float64}(undef, 3, length(xyz_list))
    @inbounds for i in eachindex(xyz_list)
        xyz[1, i] = xyz_list[i][1]
        xyz[2, i] = xyz_list[i][2]
        xyz[3, i] = xyz_list[i][3]
    end
    return TriMesh(xyz, tri)
end

@inline function _stl_uint32_le(bytes::AbstractVector{UInt8}, i::Int)
    @inbounds return UInt32(bytes[i]) |
                     (UInt32(bytes[i + 1]) << 8) |
                     (UInt32(bytes[i + 2]) << 16) |
                     (UInt32(bytes[i + 3]) << 24)
end

@inline _stl_float32_le(bytes::AbstractVector{UInt8}, i::Int) =
    reinterpret(Float32, _stl_uint32_le(bytes, i))

function _stl_binary_triangle_count(header::AbstractVector{UInt8},
                                    file_size::Integer)
    length(header) >= 84 || return nothing
    ntri = Int(_stl_uint32_le(header, 81))
    expected = Base.checked_add(84, Base.checked_mul(50, ntri))
    return expected == file_size ? ntri : nothing
end

"""
    read_stl_mesh(path; merge_tol=0.0, resource_limits...)

Read a triangle mesh from an STL file (binary or ASCII, auto-detected).

STL stores three vertices per facet with no shared-vertex topology, so
duplicate vertices are merged. With the default `merge_tol=0.0`, vertices
are merged when their imported Float64 coordinates are bitwise identical
after normalizing signed zero (binary values are first converted from
Float32; ASCII values are parsed directly as Float64). Set `merge_tol` to a
small positive value (e.g.
`1e-10 * bbox_diagonal`) if your exporter introduces tiny floating-point
noise between shared vertices. A positive tolerance merges vertices whose
Euclidean distance is no greater than `merge_tol`.

An ASCII file must end with `endsolid`, so that a file that was cut off between
two facets is not taken for a complete surface.

Returns a `TriMesh`.

The limits `max_vertices`, `max_triangles`, `max_raw_bytes` (output),
`max_input_bytes` (file) and `max_line_bytes` (ASCII line) are
configurable. Binary facet counts are validated before connectivity
allocation; unique-vertex limits are enforced while records are streamed.
"""
function read_stl_mesh(path::AbstractString; merge_tol::Real=0.0,
                       max_vertices::Integer=_DEFAULT_MESH_MAX_VERTICES,
                       max_triangles::Integer=_DEFAULT_MESH_MAX_TRIANGLES,
                       max_raw_bytes::Integer=_DEFAULT_MESH_MAX_RAW_BYTES,
                       max_input_bytes::Integer=_DEFAULT_MESH_MAX_INPUT_BYTES,
                       max_line_bytes::Integer=_DEFAULT_MESH_MAX_LINE_BYTES)
    merge_tol = _float64(merge_tol)
    tolerance = _validated_stl_merge_tol(merge_tol)
    vertex_limit = _validated_mesh_resource_limit("max_vertices", max_vertices)
    triangle_limit = _validated_mesh_resource_limit("max_triangles", max_triangles)
    byte_limit = _validated_mesh_resource_limit("max_raw_bytes", max_raw_bytes)
    line_limit = _validated_mesh_resource_limit("max_line_bytes", max_line_bytes)
    return open(path, "r") do io
        file_size = _mesh_input_size(io, path; max_input_bytes)

        if file_size >= 84
            header = Vector{UInt8}(undef, 84)
            read!(io, header)
            ntri = _stl_binary_triangle_count(header, file_size)
            if !isnothing(ntri)
                return _read_stl_binary(
                    io, ntri; merge_tol=tolerance,
                    max_vertices=vertex_limit,
                    max_triangles=triangle_limit,
                    max_raw_bytes=byte_limit)
            end
            seekstart(io)
        end
        reader = _BoundedMeshTextIO(
            io, path; max_input_bytes, max_line_bytes=line_limit)
        return _read_stl_ascii(
            reader, path; merge_tol=tolerance,
            max_vertices=vertex_limit,
            max_triangles=triangle_limit,
            max_raw_bytes=byte_limit)
    end
end

function _stl_is_binary(data::Vector{UInt8})
    return !isnothing(_stl_binary_triangle_count(data, length(data)))
end

function _read_stl_binary(io::IO, ntri::Int; merge_tol::Float64=0.0,
                          max_vertices::Integer=_DEFAULT_MESH_MAX_VERTICES,
                          max_triangles::Integer=_DEFAULT_MESH_MAX_TRIANGLES,
                          max_raw_bytes::Integer=_DEFAULT_MESH_MAX_RAW_BYTES)
    ntri > 0 || error("STL binary file has 0 triangles.")
    tolerance = _validated_stl_merge_tol(merge_tol)
    vertex_limit = _validated_mesh_resource_limit("max_vertices", max_vertices)
    byte_limit = _validated_mesh_resource_limit("max_raw_bytes", max_raw_bytes)
    _validate_mesh_resource_request(
        0, ntri, "binary STL input";
        max_vertices=vertex_limit, max_triangles, max_raw_bytes)

    merger = _new_stl_vertex_merger(tolerance)
    tri = Matrix{Int}(undef, 3, ntri)
    record = Vector{UInt8}(undef, 50)
    for t in 1:ntri
        read!(io, record)
        for v in 1:3
            offset = 13 + 12 * (v - 1)
            coord = (
                Float64(_stl_float32_le(record, offset)),
                Float64(_stl_float32_le(record, offset + 4)),
                Float64(_stl_float32_le(record, offset + 8)),
            )
            tri[v, t] = _merge_stl_vertex!(merger, coord)
            length(merger.xyz) <= vertex_limit ||
                throw(ArgumentError(
                    "binary STL input exceeds max_vertices=$vertex_limit " *
                    "at triangle $t"))
            _mesh_raw_payload_bytes(length(merger.xyz), ntri) <= byte_limit ||
                throw(ArgumentError(
                    "binary STL input exceeds max_raw_bytes=$byte_limit " *
                    "at triangle $t"))
        end
    end
    return _stl_mesh_from_merger(merger, tri)
end

function _read_stl_binary(
        data::Vector{UInt8}; merge_tol::Float64=0.0,
        max_vertices::Integer=_DEFAULT_MESH_MAX_VERTICES,
        max_triangles::Integer=_DEFAULT_MESH_MAX_TRIANGLES,
        max_raw_bytes::Integer=_DEFAULT_MESH_MAX_RAW_BYTES,
        max_input_bytes::Integer=_DEFAULT_MESH_MAX_INPUT_BYTES)
    tolerance = _validated_stl_merge_tol(merge_tol)
    input_limit = _validated_mesh_resource_limit(
        "max_input_bytes", max_input_bytes)
    length(data) <= input_limit ||
        throw(ArgumentError(
            "binary STL data contains $(length(data)) bytes, exceeding " *
            "max_input_bytes=$input_limit"))
    ntri = _stl_binary_triangle_count(data, length(data))
    isnothing(ntri) && error("Invalid or truncated binary STL data.")
    io = IOBuffer(data)
    seek(io, 84)
    return _read_stl_binary(
        io, ntri; merge_tol=tolerance,
        max_vertices, max_triangles, max_raw_bytes)
end

function _parse_stl_ascii_vertex(s::AbstractString)
    position = firstindex(s)
    keyword, position = _required_ascii_field(s, position, "STL vertex line")
    keyword == "vertex" || error("Invalid STL vertex line: $s")
    x_field, position = _required_ascii_field(s, position, "STL vertex line")
    y_field, position = _required_ascii_field(s, position, "STL vertex line")
    z_field, position = _required_ascii_field(s, position, "STL vertex line")
    extra_first, _, _ = _ascii_field_bounds(s, position)
    iszero(extra_first) || error("Invalid STL vertex line: $s")

    return (
        parse(Float64, x_field),
        parse(Float64, y_field),
        parse(Float64, z_field),
    )
end

function _read_stl_ascii(io::IO, path::AbstractString; merge_tol::Float64=0.0,
                         max_vertices::Integer=_DEFAULT_MESH_MAX_VERTICES,
                         max_triangles::Integer=_DEFAULT_MESH_MAX_TRIANGLES,
                         max_raw_bytes::Integer=_DEFAULT_MESH_MAX_RAW_BYTES)
    tolerance = _validated_stl_merge_tol(merge_tol)
    vertex_limit = _validated_mesh_resource_limit("max_vertices", max_vertices)
    triangle_limit = _validated_mesh_resource_limit("max_triangles", max_triangles)
    byte_limit = _validated_mesh_resource_limit("max_raw_bytes", max_raw_bytes)
    merger = _new_stl_vertex_merger(tolerance)
    tri_ids = Int[]
    ntri = 0
    inside_facet = false
    facet_vertex_count = 0
    solid_ended = false

    for line in eachline(io)
        s = strip(line)
        first, last, position = _ascii_field_bounds(s, firstindex(s))
        keyword = iszero(first) ? nothing : SubString(s, first, last)
        if keyword == "solid" || keyword == "facet"
            solid_ended = false
        elseif keyword == "endsolid" || keyword == "end" && occursin(r"^end\s+solid", s)
            # Some programs write two words.
            solid_ended = true
        end
        if keyword == "facet"
            qualifier, _ = _required_ascii_field(
                s, position, "STL facet declaration", path)
            qualifier == "normal" ||
                error("Invalid STL facet declaration in $path: $s")
            !inside_facet ||
                error("STL ASCII contains a nested facet in $path: $s")
            ntri < triangle_limit ||
                throw(ArgumentError(
                    "ASCII STL input exceeds max_triangles=$triangle_limit " *
                    "in $path"))
            inside_facet = true
            facet_vertex_count = 0
        elseif keyword == "vertex"
            inside_facet ||
                error("STL ASCII contains a vertex outside a facet in $path: $s")
            facet_vertex_count < 3 ||
                error("STL ASCII facet $(ntri + 1) in $path has more than 3 vertices.")
            coord = _parse_stl_ascii_vertex(s)
            push!(tri_ids, _merge_stl_vertex!(merger, coord))
            length(merger.xyz) <= vertex_limit ||
                throw(ArgumentError(
                    "ASCII STL input exceeds max_vertices=$vertex_limit " *
                    "in $path"))
            _mesh_raw_payload_bytes(length(merger.xyz), ntri + 1) <= byte_limit ||
                throw(ArgumentError(
                    "ASCII STL input exceeds max_raw_bytes=$byte_limit in $path"))
            facet_vertex_count += 1
        elseif keyword == "endfacet"
            s == "endfacet" ||
                error("Invalid STL endfacet record in $path: $s")
            inside_facet ||
                error("STL ASCII contains endfacet without a matching facet in $path.")
            facet_vertex_count == 3 ||
                error(
                    "STL ASCII facet $(ntri + 1) in $path has " *
                    "$facet_vertex_count vertices; exactly 3 are required.")
            ntri += 1
            ntri <= triangle_limit ||
                throw(ArgumentError(
                    "ASCII STL input exceeds max_triangles=$triangle_limit " *
                    "in $path"))
            _mesh_raw_payload_bytes(length(merger.xyz), ntri) <= byte_limit ||
                throw(ArgumentError(
                    "ASCII STL input exceeds max_raw_bytes=$byte_limit in $path"))
            inside_facet = false
        end
    end

    !inside_facet ||
        error("STL ASCII has an unterminated facet $(ntri + 1) in $path.")
    ntri > 0 || error("STL ASCII file has 0 facets: $path")
    solid_ended ||
        error("STL ASCII file has no endsolid after facet $ntri and may be " *
              "cut off: $path")

    # Copy out of the geometrically grown vector so the returned mesh does not
    # retain unused capacity from ASCII parsing.
    tri = Matrix{Int}(undef, 3, ntri)
    copyto!(tri, tri_ids)
    return _stl_mesh_from_merger(merger, tri)
end

function _read_stl_ascii(
        path::AbstractString; merge_tol::Float64=0.0,
        max_vertices::Integer=_DEFAULT_MESH_MAX_VERTICES,
        max_triangles::Integer=_DEFAULT_MESH_MAX_TRIANGLES,
        max_raw_bytes::Integer=_DEFAULT_MESH_MAX_RAW_BYTES,
        max_input_bytes::Integer=_DEFAULT_MESH_MAX_INPUT_BYTES,
        max_line_bytes::Integer=_DEFAULT_MESH_MAX_LINE_BYTES)
    tolerance = _validated_stl_merge_tol(merge_tol)
    return open(path, "r") do io
        _mesh_input_size(io, path; max_input_bytes)
        reader = _BoundedMeshTextIO(
            io, path; max_input_bytes, max_line_bytes)
        _read_stl_ascii(
            reader, path; merge_tol=tolerance,
            max_vertices, max_triangles, max_raw_bytes)
    end
end

function _merge_stl_vertices(raw_verts::Vector{NTuple{3,Float64}}, ntri::Int;
                             merge_tol::Float64=0.0,
                             max_vertices::Integer=_DEFAULT_MESH_MAX_VERTICES,
                             max_triangles::Integer=_DEFAULT_MESH_MAX_TRIANGLES,
                             max_raw_bytes::Integer=_DEFAULT_MESH_MAX_RAW_BYTES)
    ntri >= 0 || throw(ArgumentError("ntri must be nonnegative, got $ntri."))
    tolerance = _validated_stl_merge_tol(merge_tol)
    expected_vertices = Base.checked_mul(3, ntri)
    length(raw_verts) == expected_vertices ||
        throw(DimensionMismatch(
            "expected $expected_vertices STL vertices, got $(length(raw_verts))"))
    vertex_limit = _validated_mesh_resource_limit("max_vertices", max_vertices)
    byte_limit = _validated_mesh_resource_limit("max_raw_bytes", max_raw_bytes)
    _validate_mesh_resource_request(
        0, ntri, "STL vertex merge";
        max_vertices=vertex_limit, max_triangles, max_raw_bytes=byte_limit)

    merger = _new_stl_vertex_merger(tolerance)
    tri = Matrix{Int}(undef, 3, ntri)
    @inbounds for t in 1:ntri
        for v in 1:3
            coord = raw_verts[3 * (t - 1) + v]
            tri[v, t] = _merge_stl_vertex!(merger, coord)
            length(merger.xyz) <= vertex_limit ||
                throw(ArgumentError(
                    "STL vertex merge exceeds max_vertices=$vertex_limit " *
                    "at triangle $t"))
            _mesh_raw_payload_bytes(length(merger.xyz), ntri) <= byte_limit ||
                throw(ArgumentError(
                    "STL vertex merge exceeds max_raw_bytes=$byte_limit " *
                    "at triangle $t"))
        end
    end
    return _stl_mesh_from_merger(merger, tri)
end

"""
    write_stl_mesh(path, mesh; header="Exported by DiffMoM", ascii=false)

Write a `TriMesh` to an STL file. Default is binary STL (compact, fast).
Set `ascii=true` for a human-readable ASCII STL. Binary output is rejected
before the destination is opened if Float32 coordinate quantization would
merge distinct Float64 vertices, reverse a facet, or make the round-trip
topology invalid.
"""
function write_stl_mesh(path::AbstractString, mesh::TriMesh;
                         header::AbstractString="Exported by DiffMoM",
                         ascii::Bool=false)
    if ascii
        return _write_stl_ascii(path, mesh; header=header)
    else
        return _write_stl_binary(path, mesh; header=header)
    end
end

@inline _write_stl_uint32_le(io::IO, value::UInt32) =
    write(io, htol(value))
@inline _write_stl_uint16_le(io::IO, value::UInt16) =
    write(io, htol(value))
@inline _write_stl_float32_le(io::IO, value) =
    _write_stl_uint32_le(io, reinterpret(UInt32, Float32(value)))

@inline _canonical_stl_float32_bits(value::Float32) =
    iszero(value) ? UInt32(0) : reinterpret(UInt32, value)

@inline _canonical_stl_float64_bits(value::Float64) =
    iszero(value) ? UInt64(0) : reinterpret(UInt64, value)

@inline function _binary_stl_coordinate(mesh::TriMesh, local_vertex::Int,
                                        triangle::Int)
    vertex = mesh.tri[local_vertex, triangle]
    return (
        Float32(mesh.xyz[1, vertex]),
        Float32(mesh.xyz[2, vertex]),
        Float32(mesh.xyz[3, vertex]),
    )
end

@inline function _binary_stl_coordinate_key(coord::NTuple{3,Float32})
    return (
        _canonical_stl_float32_bits(coord[1]),
        _canonical_stl_float32_bits(coord[2]),
        _canonical_stl_float32_bits(coord[3]),
    )
end

@inline function _binary_stl_original_coordinate_key(mesh::TriMesh,
                                                     vertex::Int)
    return (
        _canonical_stl_float64_bits(mesh.xyz[1, vertex]),
        _canonical_stl_float64_bits(mesh.xyz[2, vertex]),
        _canonical_stl_float64_bits(mesh.xyz[3, vertex]),
    )
end

@inline function _sorted_stl_face(first::Int, second::Int, third::Int)
    if first > second
        first, second = second, first
    end
    if second > third
        second, third = third, second
    end
    if first > second
        first, second = second, first
    end
    return (first, second, third)
end

function _binary_stl_unit_normal(first::NTuple{3,Float32},
                                 second::NTuple{3,Float32},
                                 third::NTuple{3,Float32},
                                 triangle::Int)
    v1 = Vec3(Float64(first[1]), Float64(first[2]), Float64(first[3]))
    v2 = Vec3(Float64(second[1]), Float64(second[2]), Float64(second[3]))
    v3 = Vec3(Float64(third[1]), Float64(third[2]), Float64(third[3]))
    fast, cx, cy, cz, _, _, cross_norm = _scaled_triangle_cross(v1, v2, v3)
    normal = if fast
        cross_norm > 0.0 ||
            throw(DomainError(
                triangle,
                "triangle $triangle is degenerate after binary STL Float32 quantization"))
        Vec3(cx / cross_norm, cy / cross_norm, cz / cross_norm)
    else
        _triangle_normal_big(v1, v2, v3, triangle)
    end
    return normal
end

@inline function _binary_stl_serialized_normal(normal::Vec3, triangle::Int)
    normal32 = (Float32(normal[1]), Float32(normal[2]), Float32(normal[3]))
    isfinite(normal32[1]) && isfinite(normal32[2]) && isfinite(normal32[3]) ||
        throw(OverflowError(
            "triangle $triangle normal is outside the binary STL Float32 range"))
    return normal32
end

@inline function _binary_stl_facet_normal(first::NTuple{3,Float32},
                                          second::NTuple{3,Float32},
                                          third::NTuple{3,Float32},
                                          triangle::Int)
    normal = _binary_stl_unit_normal(first, second, third, triangle)
    return _binary_stl_serialized_normal(normal, triangle)
end

function _validated_binary_stl_unit_normal(first::NTuple{3,Float32},
                                           second::NTuple{3,Float32},
                                           third::NTuple{3,Float32},
                                           triangle::Int)
    try
        return _binary_stl_unit_normal(first, second, third, triangle)
    catch err
        if err isa DomainError
            throw(ArgumentError(
                "Binary STL Float32 quantization makes triangle $triangle " *
                "degenerate; use ascii=true to preserve Float64 coordinates."))
        end
        rethrow()
    end
end

@noinline function _binary_stl_orientation_sign_exact(
        mesh::TriMesh, triangle::Int,
        first::NTuple{3,Float32}, second::NTuple{3,Float32},
        third::NTuple{3,Float32})
    source_vertices = ntuple(local_vertex -> begin
        vertex = mesh.tri[local_vertex, triangle]
        ntuple(component -> Rational{BigInt}(mesh.xyz[component, vertex]), 3)
    end, 3)
    quantized_coordinates = (first, second, third)
    quantized_vertices = ntuple(local_vertex -> begin
        vertex = quantized_coordinates[local_vertex]
        ntuple(
            component -> Rational{BigInt}(Float64(vertex[component])), 3)
    end, 3)

    function exact_cross(vertices)
        edge1 = ntuple(
            component -> vertices[2][component] - vertices[1][component], 3)
        edge2 = ntuple(
            component -> vertices[3][component] - vertices[1][component], 3)
        return (
            edge1[2] * edge2[3] - edge1[3] * edge2[2],
            edge1[3] * edge2[1] - edge1[1] * edge2[3],
            edge1[1] * edge2[2] - edge1[2] * edge2[1],
        )
    end

    source_cross = exact_cross(source_vertices)
    quantized_cross = exact_cross(quantized_vertices)
    orientation =
        source_cross[1] * quantized_cross[1] +
        source_cross[2] * quantized_cross[2] +
        source_cross[3] * quantized_cross[3]
    return orientation > 0 ? 1 : (orientation < 0 ? -1 : 0)
end

function _validate_binary_stl_quantization(mesh::TriMesh)
    quantized_vertices = Dict{NTuple{3,UInt32},Int}()
    faces = Set{NTuple{3,Int}}()

    @inbounds for triangle in 1:ntriangles(mesh)
        first = _binary_stl_coordinate(mesh, 1, triangle)
        second = _binary_stl_coordinate(mesh, 2, triangle)
        third = _binary_stl_coordinate(mesh, 3, triangle)
        coordinates = (first, second, third)
        vertex_ids = (0, 0, 0)

        for local_vertex in 1:3
            coord = coordinates[local_vertex]
            source_vertex = mesh.tri[local_vertex, triangle]
            quantized_key = _binary_stl_coordinate_key(coord)
            representative = get(quantized_vertices, quantized_key, 0)
            vertex_id = if iszero(representative)
                quantized_vertices[quantized_key] = source_vertex
                source_vertex
            else
                _binary_stl_original_coordinate_key(mesh, representative) ==
                    _binary_stl_original_coordinate_key(mesh, source_vertex) ||
                    throw(ArgumentError(
                        "Binary STL Float32 quantization merges distinct " *
                        "Float64 vertices at triangle $triangle, local vertex " *
                        "$local_vertex; use ascii=true to preserve the mesh topology."))
                representative
            end
            vertex_ids = Base.setindex(vertex_ids, vertex_id, local_vertex)
        end

        (vertex_ids[1] != vertex_ids[2] &&
         vertex_ids[2] != vertex_ids[3] &&
         vertex_ids[3] != vertex_ids[1]) ||
            throw(ArgumentError(
                "Triangle $triangle has two corners in the same place. Remove it " *
                "before the file is written."))
        original_normal = triangle_normal(mesh, triangle)
        quantized_normal = _validated_binary_stl_unit_normal(
            first, second, third, triangle)
        orientation_dot =
            original_normal[1] * quantized_normal[1] +
            original_normal[2] * quantized_normal[2] +
            original_normal[3] * quantized_normal[3]
        # The serialized Float32 normal can round across a nearly orthogonal
        # orientation test. Ordinary facets remain close to dot=1; settle the
        # ambiguous hemisphere from the exact stored and quantized endpoints.
        orientation_sign = orientation_dot > 0.5 ? 1 :
            _binary_stl_orientation_sign_exact(
                mesh, triangle, first, second, third)
        orientation_sign > 0 ||
            throw(ArgumentError(
                "Binary STL Float32 quantization reverses or destroys the " *
                "orientation of triangle $triangle; use ascii=true to " *
                "preserve the oriented surface."))

        face = _sorted_stl_face(vertex_ids...)
        face in faces &&
            throw(ArgumentError(
                "Triangle $triangle has the same three corners as another one. " *
                "Remove one of them, or write both with ascii=true."))
        push!(faces, face)
    end
    return nothing
end

function _validate_stl_mesh_for_write(mesh::TriMesh; binary::Bool)
    size(mesh.xyz, 1) == 3 ||
        throw(DimensionMismatch(
            "STL vertex coordinates must have size (3, Nv), got $(size(mesh.xyz))."))
    size(mesh.tri, 1) == 3 ||
        throw(DimensionMismatch(
            "STL triangle connectivity must have size (3, Nt), got $(size(mesh.tri))."))

    nt = ntriangles(mesh)
    nt > 0 || throw(ArgumentError("Cannot write an STL mesh with 0 triangles."))
    if binary
        nt <= typemax(UInt32) ||
            throw(ArgumentError(
                "Binary STL supports at most $(typemax(UInt32)) triangles."))
    end

    nv = nvertices(mesh)
    @inbounds for t in 1:nt
        for local_vertex in 1:3
            vertex = mesh.tri[local_vertex, t]
            1 <= vertex <= nv ||
                throw(ArgumentError(
                    "STL triangle $t references vertex $vertex outside 1:$nv."))
            coord = (mesh.xyz[1, vertex], mesh.xyz[2, vertex], mesh.xyz[3, vertex])
            _validated_stl_coordinate(coord)
            if binary
                coord32 = (Float32(coord[1]), Float32(coord[2]), Float32(coord[3]))
                isfinite(coord32[1]) && isfinite(coord32[2]) && isfinite(coord32[3]) ||
                    throw(ArgumentError(
                        "STL vertex coordinates at triangle $t, local vertex $local_vertex " *
                        "are outside the finite Float32 range required by binary STL: $coord."))
            end
        end
        # ASCII validation is complete here. Binary validation below checks
        # both the source and quantized facet normals.
        binary || triangle_normal(mesh, t)
    end
    binary && _validate_binary_stl_quantization(mesh)
    return nothing
end

function _write_stl_binary(path::AbstractString, mesh::TriMesh; header::AbstractString="")
    _validate_stl_mesh_for_write(mesh; binary=true)
    nt = ntriangles(mesh)
    open(path, "w") do io
        # 80-byte header (padded with zeros)
        hdr = zeros(UInt8, 80)
        header_bytes = codeunits(header)
        copyto!(hdr, 1, header_bytes, 1, min(length(header_bytes), length(hdr)))
        write(io, hdr)
        _write_stl_uint32_le(io, UInt32(nt))
        for t in 1:nt
            first = _binary_stl_coordinate(mesh, 1, t)
            second = _binary_stl_coordinate(mesh, 2, t)
            third = _binary_stl_coordinate(mesh, 3, t)
            n = _binary_stl_facet_normal(first, second, third, t)
            _write_stl_float32_le(io, n[1])
            _write_stl_float32_le(io, n[2])
            _write_stl_float32_le(io, n[3])
            for coord in (first, second, third)
                _write_stl_float32_le(io, coord[1])
                _write_stl_float32_le(io, coord[2])
                _write_stl_float32_le(io, coord[3])
            end
            _write_stl_uint16_le(io, UInt16(0))  # attribute byte count
        end
    end
    return path
end

function _write_stl_ascii(path::AbstractString, mesh::TriMesh; header::AbstractString="")
    _validate_stl_mesh_for_write(mesh; binary=false)
    _validate_text_mesh_header(header, "ASCII STL")
    nt = ntriangles(mesh)
    open(path, "w") do io
        println(io, "solid ", header)
        for t in 1:nt
            n = triangle_normal(mesh, t)
            println(io, "  facet normal $(n[1]) $(n[2]) $(n[3])")
            println(io, "    outer loop")
            for vi in 1:3
                idx = mesh.tri[vi, t]
                x = mesh.xyz[1, idx]
                y = mesh.xyz[2, idx]
                z = mesh.xyz[3, idx]
                println(io, "      vertex $x $y $z")
            end
            println(io, "    endloop")
            println(io, "  endfacet")
        end
        println(io, "endsolid ", header)
    end
    return path
end

# ───────────────────────────────────────────────────────────────
# Gmsh MSH: v2 and v4 ASCII reader
# ───────────────────────────────────────────────────────────────

"""
    read_msh_mesh(path; resource_limits...)

Read a triangle surface mesh from a Gmsh MSH file (ASCII v2.x or v4.1).
The parser streams each section and rejects binary or unsupported versions,
among them v4.0, which has a different layout.

Only 3-node triangle elements (Gmsh type 2) are extracted; all other
element types (lines, quads, tetrahedra, etc.) are silently ignored,
and a file without any 3-node triangle is an error.
Node IDs are remapped to 1-based contiguous indices. Section counts,
end markers, tag bounds, duplicate node tags, and missing references are
validated.

Declared node counts are validated before allocation. The limits
`max_vertices`, `max_triangles`, `max_raw_bytes` (output), `max_input_bytes`
(file) and `max_line_bytes` (text line) are configurable.

Returns a `TriMesh`.
"""
function read_msh_mesh(path::AbstractString;
                       max_vertices::Integer=_DEFAULT_MESH_MAX_VERTICES,
                       max_triangles::Integer=_DEFAULT_MESH_MAX_TRIANGLES,
                       max_raw_bytes::Integer=_DEFAULT_MESH_MAX_RAW_BYTES,
                       max_input_bytes::Integer=_DEFAULT_MESH_MAX_INPUT_BYTES,
                       max_line_bytes::Integer=_DEFAULT_MESH_MAX_LINE_BYTES)
    vertex_limit = _validated_mesh_resource_limit("max_vertices", max_vertices)
    triangle_limit = _validated_mesh_resource_limit("max_triangles", max_triangles)
    byte_limit = _validated_mesh_resource_limit("max_raw_bytes", max_raw_bytes)
    return open(path, "r") do io
        _mesh_input_size(io, path; max_input_bytes)
        reader = _BoundedMeshTextIO(
            io, path; max_input_bytes, max_line_bytes)
        version = _read_msh_format(reader, path)
        seekstart(reader)
        if 2.0 <= version < 3.0
            return _read_msh_v2(
                reader, path; max_vertices=vertex_limit,
                max_triangles=triangle_limit, max_raw_bytes=byte_limit)
        elseif 4.1 <= version < 5.0
            return _read_msh_v4(
                reader, path; max_vertices=vertex_limit,
                max_triangles=triangle_limit, max_raw_bytes=byte_limit)
        end
        error("Unsupported MSH version $version in $path; supported ASCII " *
              "versions are 2.x and 4.1. Open the file in Gmsh and save it " *
              "again in one of them.")
    end
end

function _required_msh_line(io::IO, path::AbstractString, context::AbstractString)
    while !eof(io)
        line = strip(readline(io))
        isempty(line) || return line
    end
    error("Unexpected end of MSH file $path while reading $context.")
end

function _parse_msh_format_line(line::AbstractString, path::AbstractString)
    position = firstindex(line)
    version_field, position =
        _required_ascii_field(line, position, "MSH format line", path)
    file_type_field, position =
        _required_ascii_field(line, position, "MSH format line", path)
    data_size_field, _ =
        _required_ascii_field(line, position, "MSH format line", path)

    version = parse(Float64, version_field)
    file_type = _file_integer(file_type_field)
    data_size = _file_integer(data_size_field)
    isfinite(version) && version > 0 ||
        error("Invalid MSH version $version in $path.")
    file_type == 0 ||
        error("Binary MSH files are not supported: $path.")
    data_size > 0 ||
        error("Invalid MSH data-size field $data_size in $path.")
    return version
end

function _read_msh_format(io::IO, path::AbstractString)
    while !eof(io)
        line = strip(readline(io))
        line == "\$MeshFormat" || continue
        format_line = _required_msh_line(io, path, "\$MeshFormat")
        version = _parse_msh_format_line(format_line, path)
        end_marker = _required_msh_line(io, path, "\$EndMeshFormat")
        end_marker == "\$EndMeshFormat" ||
            error("MSH file $path is missing \$EndMeshFormat.")
        return version
    end
    error("MSH file missing \$MeshFormat section: $path")
end

function _parse_msh_int(line::AbstractString, path::AbstractString,
                        context::AbstractString)
    value_field, _ = _required_ascii_field(
        line, firstindex(line), context, path)
    return _file_integer(value_field)
end

function _parse_msh_int4(line::AbstractString, path::AbstractString,
                         context::AbstractString)
    position = firstindex(line)
    field1, position = _required_ascii_field(
        line, position, context, path)
    field2, position = _required_ascii_field(
        line, position, context, path)
    field3, position = _required_ascii_field(
        line, position, context, path)
    field4, _ = _required_ascii_field(
        line, position, context, path)
    return (
        _file_integer(field1),
        _file_integer(field2),
        _file_integer(field3),
        _file_integer(field4),
    )
end

function _parse_msh_v2_node(line::AbstractString, path::AbstractString)
    position = firstindex(line)
    tag_field, position =
        _required_ascii_field(line, position, "MSH v2 node", path)
    x_field, position =
        _required_ascii_field(line, position, "MSH v2 node", path)
    y_field, position =
        _required_ascii_field(line, position, "MSH v2 node", path)
    z_field, _ =
        _required_ascii_field(line, position, "MSH v2 node", path)
    coord = (
        parse(Float64, x_field),
        parse(Float64, y_field),
        parse(Float64, z_field),
    )
    isfinite(coord[1]) && isfinite(coord[2]) && isfinite(coord[3]) ||
        error("MSH node coordinates must be finite in $path: $line")
    return _file_integer(tag_field), coord
end

# Codes of all surface elements in Gmsh except the triangle with three nodes
_other_msh_surface(element_type::Int) = element_type in (3, 9, 10, 16, 34) ||
    20 <= element_type <= 25 || 36 <= element_type <= 51

_warn_other_msh_surfaces(count::Int, path::AbstractString) = count == 0 ||
    @warn "$path contains $count surface elements that are not triangles with 3 nodes, " *
          "for example rectangles or curved triangles. They are left out, so the " *
          "surface has holes there."

# The type of an element and, for a triangle with three nodes, their tags
function _parse_msh_v2_element(line::AbstractString, path::AbstractString)
    position = firstindex(line)
    element_tag_field, position =
        _required_ascii_field(line, position, "MSH v2 element", path)
    type_field, position =
        _required_ascii_field(line, position, "MSH v2 element", path)
    ntags_field, position =
        _required_ascii_field(line, position, "MSH v2 element", path)

    element_tag = _file_integer(element_tag_field)
    element_tag > 0 || error("MSH element tags must be positive in $path.")
    element_type = _file_integer(type_field)
    ntags = _file_integer(ntags_field)
    ntags >= 0 || error("Negative MSH v2 element tag count in $path: $line")
    for _ in 1:ntags
        _, position = _required_ascii_field(
            line, position, "MSH v2 element tags", path)
    end
    element_type == 2 || return element_type, nothing

    n1_field, position =
        _required_ascii_field(line, position, "MSH v2 triangle", path)
    n2_field, position =
        _required_ascii_field(line, position, "MSH v2 triangle", path)
    n3_field, _ =
        _required_ascii_field(line, position, "MSH v2 triangle", path)
    return element_type,
           (_file_integer(n1_field), _file_integer(n2_field), _file_integer(n3_field))
end

function _read_msh_v2(
        io::IO, path::AbstractString;
        max_vertices::Integer=_DEFAULT_MESH_MAX_VERTICES,
        max_triangles::Integer=_DEFAULT_MESH_MAX_TRIANGLES,
        max_raw_bytes::Integer=_DEFAULT_MESH_MAX_RAW_BYTES)
    vertex_limit = _validated_mesh_resource_limit("max_vertices", max_vertices)
    triangle_limit = _validated_mesh_resource_limit("max_triangles", max_triangles)
    byte_limit = _validated_mesh_resource_limit("max_raw_bytes", max_raw_bytes)
    nodes = Dict{Int, NTuple{3,Float64}}()
    triangles = NTuple{3,Int}[]
    other_surfaces = 0

    while !eof(io)
        section = strip(readline(io))
        if section == "\$Nodes"
            count_line = _required_msh_line(io, path, "MSH v2 node count")
            n_nodes = _parse_msh_int(count_line, path, "MSH v2 node count")
            n_nodes >= 0 || error("Negative MSH v2 node count in $path.")
            requested_nodes = try
                Base.Checked.checked_add(length(nodes), n_nodes)
            catch err
                err isa OverflowError || rethrow()
                throw(ArgumentError(
                    "MSH v2 node count overflows the supported Int range in $path"))
            end
            requested_nodes <= vertex_limit ||
                throw(ArgumentError(
                    "MSH v2 input exceeds max_vertices=$vertex_limit in $path"))
            _mesh_raw_payload_bytes(requested_nodes, length(triangles)) <= byte_limit ||
                throw(ArgumentError(
                    "MSH v2 input exceeds max_raw_bytes=$byte_limit in $path"))
            # Do not size-hint from an untrusted declaration. The dictionary
            # grows only as node records are successfully parsed.
            for _ in 1:n_nodes
                line = _required_msh_line(io, path, "MSH v2 node")
                node_tag, coord = _parse_msh_v2_node(line, path)
                node_tag > 0 || error("MSH node tags must be positive in $path.")
                haskey(nodes, node_tag) &&
                    error("Duplicate MSH node tag $node_tag in $path.")
                nodes[node_tag] = coord
            end
            end_marker = _required_msh_line(io, path, "\$EndNodes")
            end_marker == "\$EndNodes" ||
                error("MSH file $path is missing \$EndNodes.")
        elseif section == "\$Elements"
            count_line = _required_msh_line(io, path, "MSH v2 element count")
            n_elems = _parse_msh_int(count_line, path, "MSH v2 element count")
            n_elems >= 0 || error("Negative MSH v2 element count in $path.")
            for _ in 1:n_elems
                line = _required_msh_line(io, path, "MSH v2 element")
                element_type, triangle = _parse_msh_v2_element(line, path)
                other_surfaces += _other_msh_surface(element_type)
                if !isnothing(triangle)
                    length(triangles) < triangle_limit ||
                        throw(ArgumentError(
                            "MSH v2 input exceeds max_triangles=$triangle_limit in $path"))
                    _mesh_raw_payload_bytes(
                        length(nodes), length(triangles) + 1) <= byte_limit ||
                        throw(ArgumentError(
                            "MSH v2 input exceeds max_raw_bytes=$byte_limit in $path"))
                    push!(triangles, triangle)
                end
            end
            end_marker = _required_msh_line(io, path, "\$EndElements")
            end_marker == "\$EndElements" ||
                error("MSH file $path is missing \$EndElements.")
        end
    end

    isempty(nodes) && error("MSH v2 file has no nodes: $path")
    isempty(triangles) && error("MSH v2 file has no 3-node triangles: $path")
    _warn_other_msh_surfaces(other_surfaces, path)

    return _build_trimesh_from_msh(nodes, triangles)
end

function _read_msh_integer_block(io::IO, path::AbstractString, count::Int,
                                 context::AbstractString)
    count >= 0 ||
        throw(ArgumentError("$context count must be nonnegative, got $count"))
    # Do not reserve from an untrusted section count. Grow only after actual
    # integer tokens have been read, so a truncated tiny file cannot force a
    # count-sized allocation before failing at EOF.
    values = Int[]
    while length(values) < count
        line = _required_msh_line(io, path, context)
        position = firstindex(line)
        while true
            first, last, next_position = _ascii_field_bounds(line, position)
            iszero(first) && break
            length(values) < count ||
                error("Too many integer values while reading $context in $path.")
            push!(values, _file_integer(SubString(line, first, last)))
            position = next_position
        end
    end
    return values
end

function _parse_msh_xyz(line::AbstractString, path::AbstractString)
    position = firstindex(line)
    x_field, position =
        _required_ascii_field(line, position, "MSH node coordinates", path)
    y_field, position =
        _required_ascii_field(line, position, "MSH node coordinates", path)
    z_field, _ =
        _required_ascii_field(line, position, "MSH node coordinates", path)
    coord = (
        parse(Float64, x_field),
        parse(Float64, y_field),
        parse(Float64, z_field),
    )
    isfinite(coord[1]) && isfinite(coord[2]) && isfinite(coord[3]) ||
        error("MSH node coordinates must be finite in $path: $line")
    return coord
end

function _parse_msh_v4_element(line::AbstractString, path::AbstractString,
                               is_triangle::Bool)
    position = firstindex(line)
    tag_field, position =
        _required_ascii_field(line, position, "MSH v4 element", path)
    element_tag = _file_integer(tag_field)
    is_triangle || return element_tag, nothing

    n1_field, position =
        _required_ascii_field(line, position, "MSH v4 triangle", path)
    n2_field, position =
        _required_ascii_field(line, position, "MSH v4 triangle", path)
    n3_field, _ =
        _required_ascii_field(line, position, "MSH v4 triangle", path)
    return element_tag, (
        _file_integer(n1_field),
        _file_integer(n2_field),
        _file_integer(n3_field),
    )
end

function _read_msh_v4(
        io::IO, path::AbstractString;
        max_vertices::Integer=_DEFAULT_MESH_MAX_VERTICES,
        max_triangles::Integer=_DEFAULT_MESH_MAX_TRIANGLES,
        max_raw_bytes::Integer=_DEFAULT_MESH_MAX_RAW_BYTES)
    vertex_limit = _validated_mesh_resource_limit("max_vertices", max_vertices)
    triangle_limit = _validated_mesh_resource_limit("max_triangles", max_triangles)
    byte_limit = _validated_mesh_resource_limit("max_raw_bytes", max_raw_bytes)
    nodes = Dict{Int, NTuple{3,Float64}}()
    triangles = NTuple{3,Int}[]
    other_surfaces = 0

    while !eof(io)
        section = strip(readline(io))
        if section == "\$Nodes"
            header_line = _required_msh_line(io, path, "MSH v4 node header")
            n_entity_blocks, total_nodes, min_node_tag, max_node_tag =
                _parse_msh_int4(header_line, path, "MSH v4 node header")
            n_entity_blocks >= 0 && total_nodes >= 0 ||
                error("Negative MSH v4 node count in $path.")
            requested_nodes = try
                Base.Checked.checked_add(length(nodes), total_nodes)
            catch err
                err isa OverflowError || rethrow()
                throw(ArgumentError(
                    "MSH v4 node count overflows the supported Int range in $path"))
            end
            requested_nodes <= vertex_limit ||
                throw(ArgumentError(
                    "MSH v4 input exceeds max_vertices=$vertex_limit in $path"))
            _mesh_raw_payload_bytes(requested_nodes, length(triangles)) <= byte_limit ||
                throw(ArgumentError(
                    "MSH v4 input exceeds max_raw_bytes=$byte_limit in $path"))
            # Do not size-hint from an untrusted declaration. The dictionary
            # grows only as node records are successfully parsed.

            nodes_read = 0
            actual_min_tag = typemax(Int)
            actual_max_tag = typemin(Int)
            for _ in 1:n_entity_blocks
                block_line = _required_msh_line(io, path, "MSH v4 node block header")
                entity_dim, _, parametric, n_nodes_in_block =
                    _parse_msh_int4(block_line, path, "MSH v4 node block header")
                0 <= entity_dim <= 3 ||
                    error("Invalid MSH entity dimension $entity_dim in $path.")
                parametric in (0, 1) ||
                    error("Invalid MSH parametric flag $parametric in $path.")
                n_nodes_in_block >= 0 ||
                    error("Negative MSH v4 node-block count in $path.")
                n_nodes_in_block <= total_nodes - nodes_read ||
                    error(
                        "MSH v4 node block declares $n_nodes_in_block nodes " *
                        "beyond the $total_nodes-node section total in $path.")

                node_tags = _read_msh_integer_block(
                    io, path, n_nodes_in_block, "MSH v4 node tags")
                for node_tag in node_tags
                    node_tag > 0 || error("MSH node tags must be positive in $path.")
                    haskey(nodes, node_tag) &&
                        error("Duplicate MSH node tag $node_tag in $path.")
                    line = _required_msh_line(io, path, "MSH v4 node coordinates")
                    nodes[node_tag] = _parse_msh_xyz(line, path)
                    actual_min_tag = min(actual_min_tag, node_tag)
                    actual_max_tag = max(actual_max_tag, node_tag)
                end
                nodes_read = Base.checked_add(nodes_read, n_nodes_in_block)
            end
            nodes_read == total_nodes ||
                error("MSH v4 node header declares $total_nodes nodes, read $nodes_read in $path.")
            if total_nodes > 0
                actual_min_tag == min_node_tag && actual_max_tag == max_node_tag ||
                    error("MSH v4 node-tag bounds do not match the header in $path.")
            end
            end_marker = _required_msh_line(io, path, "\$EndNodes")
            end_marker == "\$EndNodes" ||
                error("MSH file $path is missing \$EndNodes.")
        elseif section == "\$Elements"
            header_line = _required_msh_line(io, path, "MSH v4 element header")
            n_entity_blocks, total_elements, min_element_tag, max_element_tag =
                _parse_msh_int4(header_line, path, "MSH v4 element header")
            n_entity_blocks >= 0 && total_elements >= 0 ||
                error("Negative MSH v4 element count in $path.")

            elements_read = 0
            actual_min_tag = typemax(Int)
            actual_max_tag = typemin(Int)
            for _ in 1:n_entity_blocks
                block_line = _required_msh_line(io, path, "MSH v4 element block header")
                _, _, element_type, n_elems_in_block =
                    _parse_msh_int4(block_line, path, "MSH v4 element block header")
                n_elems_in_block >= 0 ||
                    error("Negative MSH v4 element-block count in $path.")
                n_elems_in_block <= total_elements - elements_read ||
                    error(
                        "MSH v4 element block declares $n_elems_in_block elements " *
                        "beyond the $total_elements-element section total in $path.")
                for _ in 1:n_elems_in_block
                    line = _required_msh_line(io, path, "MSH v4 element")
                    element_tag, triangle =
                        _parse_msh_v4_element(line, path, element_type == 2)
                    element_tag > 0 ||
                        error("MSH element tags must be positive in $path.")
                    actual_min_tag = min(actual_min_tag, element_tag)
                    actual_max_tag = max(actual_max_tag, element_tag)
                    if !isnothing(triangle)
                        length(triangles) < triangle_limit ||
                            throw(ArgumentError(
                                "MSH v4 input exceeds max_triangles=$triangle_limit in $path"))
                        _mesh_raw_payload_bytes(
                            length(nodes), length(triangles) + 1) <= byte_limit ||
                            throw(ArgumentError(
                                "MSH v4 input exceeds max_raw_bytes=$byte_limit in $path"))
                        push!(triangles, triangle)
                    end
                end
                elements_read = Base.checked_add(elements_read, n_elems_in_block)
                _other_msh_surface(element_type) && (other_surfaces += n_elems_in_block)
            end
            elements_read == total_elements ||
                error("MSH v4 element header declares $total_elements elements, read $elements_read in $path.")
            if total_elements > 0
                actual_min_tag == min_element_tag &&
                    actual_max_tag == max_element_tag ||
                    error("MSH v4 element-tag bounds do not match the header in $path.")
            end
            end_marker = _required_msh_line(io, path, "\$EndElements")
            end_marker == "\$EndElements" ||
                error("MSH file $path is missing \$EndElements.")
        end
    end

    isempty(nodes) && error("MSH v4 file has no nodes: $path")
    isempty(triangles) && error("MSH v4 file has no 3-node triangles: $path")
    _warn_other_msh_surfaces(other_surfaces, path)

    return _build_trimesh_from_msh(nodes, triangles)
end

function _build_trimesh_from_msh(nodes::Dict{Int, NTuple{3,Float64}},
                                  triangles::Vector{NTuple{3,Int}})
    # Remap node IDs to 1-based contiguous
    sorted_ids = sort!(collect(keys(nodes)))

    nv = length(sorted_ids)
    xyz = Matrix{Float64}(undef, 3, nv)
    @inbounds for (new_id, old_id) in enumerate(sorted_ids)
        c = nodes[old_id]
        xyz[1, new_id] = c[1]
        xyz[2, new_id] = c[2]
        xyz[3, new_id] = c[3]
    end

    nt = length(triangles)
    tri = Matrix{Int}(undef, 3, nt)
    contiguous_ids = true
    @inbounds for i in eachindex(sorted_ids)
        if sorted_ids[i] != i
            contiguous_ids = false
            break
        end
    end
    if contiguous_ids
        @inbounds for t in 1:nt
            for v in 1:3
                node_tag = triangles[t][v]
                1 <= node_tag <= nv ||
                    error("MSH triangle references missing node tag $node_tag.")
                tri[v, t] = node_tag
            end
        end
    else
        id_map = Dict{Int,Int}()
        sizehint!(id_map, nv)
        @inbounds for (new_id, old_id) in enumerate(sorted_ids)
            id_map[old_id] = new_id
        end
        @inbounds for t in 1:nt
            for v in 1:3
                node_tag = triangles[t][v]
                new_id = get(id_map, node_tag, 0)
                !iszero(new_id) ||
                    error("MSH triangle references missing node tag $node_tag.")
                tri[v, t] = new_id
            end
        end
    end

    return TriMesh(xyz, tri)
end

# ───────────────────────────────────────────────────────────────
# Unified dispatchers
# ───────────────────────────────────────────────────────────────

"""
    read_mesh(path; kwargs...)

Read a triangle mesh from a file, dispatching by file extension:
- `.obj` → `read_obj_mesh`
- `.stl` → `read_stl_mesh`
- `.msh` → `read_msh_mesh`

Keyword arguments are forwarded to the selected format reader.
"""
function read_mesh(path::AbstractString; kwargs...)
    ext = lowercase(splitext(path)[2])
    if ext == ".obj"
        return read_obj_mesh(path; kwargs...)
    elseif ext == ".stl"
        return read_stl_mesh(path; kwargs...)
    elseif ext == ".msh"
        return read_msh_mesh(path; kwargs...)
    else
        error("Unsupported mesh format '$(ext)'. Supported: .obj, .stl, .msh")
    end
end

"""
    write_mesh(path, mesh; kwargs...)

Write a `TriMesh` to a file, dispatching by file extension:
- `.obj` → `write_obj_mesh`
- `.stl` → `write_stl_mesh`
"""
function write_mesh(path::AbstractString, mesh::TriMesh; kwargs...)
    ext = lowercase(splitext(path)[2])
    if ext == ".obj"
        return write_obj_mesh(path, mesh; kwargs...)
    elseif ext == ".stl"
        return write_stl_mesh(path, mesh; kwargs...)
    else
        error("Unsupported mesh write format '$(ext)'. Supported: .obj, .stl")
    end
end

# ───────────────────────────────────────────────────────────────
# CAD conversion via external gmsh CLI
# ───────────────────────────────────────────────────────────────

"""
    convert_cad_to_mesh(cad_path, output_path;
                        mesh_size=0.0, gmsh_exe="gmsh",
                        reader_kwargs=NamedTuple())

Convert a CAD file (STEP, IGES, BREP) to a triangle surface mesh by
calling the Gmsh CLI. Gmsh must be installed and accessible from PATH
(or provide the full path via `gmsh_exe`).

If `mesh_size > 0`, it is passed as `-clmax` to control the maximum
element size. A zero value selects Gmsh's default sizing; negative and
non-finite values are rejected before filesystem or process work.

Returns the imported `TriMesh`.

**Example:**
```julia
mesh = convert_cad_to_mesh("model.step", "model.msh"; mesh_size=0.01)
```
"""
function convert_cad_to_mesh(cad_path::AbstractString, output_path::AbstractString;
                              mesh_size::Real=0.0,
                              gmsh_exe::AbstractString="gmsh",
                              reader_kwargs::NamedTuple=NamedTuple())
    mesh_size = _float64(mesh_size)
    (isfinite(mesh_size) && mesh_size >= 0.0) ||
        throw(ArgumentError(
            "mesh_size must be finite and nonnegative, got $mesh_size."))
    isfile(cad_path) || error("CAD file not found: $cad_path")

    cad_ext = lowercase(splitext(cad_path)[2])
    cad_ext in (".step", ".stp", ".iges", ".igs", ".brep") ||
        error("Unsupported CAD format '$(cad_ext)'. Supported: .step, .stp, .iges, .igs, .brep")

    out_ext = lowercase(splitext(output_path)[2])
    out_ext in (".msh", ".stl", ".obj") ||
        error("Unsupported output format '$(out_ext)'. Supported: .msh, .stl, .obj")

    # Check Gmsh availability without replacing the command failure with a
    # generic "not found" diagnosis.
    gmsh_found = try
        success(`$(gmsh_exe) --version`)
    catch err
        throw(ErrorException(
            "Could not run Gmsh executable '$gmsh_exe': " *
            "$(sprint(showerror, err)). Install Gmsh from https://gmsh.info, " *
            "add it to PATH, or pass a working path with gmsh_exe."))
    end
    gmsh_found || error(
        "Gmsh executable '$gmsh_exe' returned a nonzero status for --version. " *
        "Verify that it is executable, or pass a working path with gmsh_exe."
    )

    # Build command
    cmd = [gmsh_exe, "-2", cad_path, "-o", output_path, "-format",
           out_ext == ".msh" ? "msh2" : (out_ext == ".stl" ? "stl" : "obj")]
    if mesh_size > 0
        push!(cmd, "-clmax")
        push!(cmd, string(mesh_size))
    end

    # ignorestatus so a non-zero exit yields our explicit message (with the code)
    # rather than a bare ProcessFailedException thrown by run() before the check.
    result = run(ignorestatus(Cmd(cmd)); wait=true)
    result.exitcode == 0 || error("Gmsh conversion failed (exit code $(result.exitcode)).")
    isfile(output_path) || error("Gmsh did not produce output file: $output_path")

    return read_mesh(output_path; reader_kwargs...)
end
