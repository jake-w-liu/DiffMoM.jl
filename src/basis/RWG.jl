# RWG.jl — Rao-Wilton-Glisson basis function construction and evaluation

export build_rwg, build_rwg_periodic, eval_rwg, div_rwg, basis_triangles

function _build_edge_triangle_map(mesh::TriMesh)
    Nt = ntriangles(mesh)
    edge_tris = Dict{Tuple{Int,Int}, Vector{Tuple{Int,Int}}}()

    for t in 1:Nt
        for le in 1:3
            v1 = mesh.tri[le, t]
            v2 = mesh.tri[mod1(le + 1, 3), t]
            key = v1 < v2 ? (v1, v2) : (v2, v1)
            if !haskey(edge_tris, key)
                edge_tris[key] = Tuple{Int,Int}[]
            end
            push!(edge_tris[key], (t, le))
        end
    end

    return edge_tris
end

@inline function _opposite_vertex(mesh::TriMesh, t::Int, le::Int)
    # edge le connects tri[le,t] and tri[mod1(le+1,3),t]
    # opposite is tri[mod1(le+2,3),t]
    return mesh.tri[mod1(le + 2, 3), t]
end

function _finalize_rwg(mesh::TriMesh,
                       tplus_vec::Vector{Int},
                       tminus_vec::Vector{Int},
                       evert_arr::Vector{Tuple{Int,Int}},
                       vplus_opp_vec::Vector{Int},
                       vminus_opp_vec::Vector{Int},
                       len_vec::Vector{Float64},
                       area_p_vec::Vector{Float64},
                       area_m_vec::Vector{Float64},
                       coeff_plus_vec::Vector{T},
                       coeff_minus_vec::Vector{T};
                       has_periodic_bloch::Bool=false) where {T<:Number}
    nedges = length(tplus_vec)
    evert = zeros(Int, 2, nedges)
    for n in 1:nedges
        evert[1, n] = evert_arr[n][1]
        evert[2, n] = evert_arr[n][2]
    end

    return RWGData{T}(mesh, nedges, tplus_vec, tminus_vec, evert,
                      vplus_opp_vec, vminus_opp_vec, len_vec,
                      area_p_vec, area_m_vec, coeff_plus_vec, coeff_minus_vec,
                      has_periodic_bloch)
end

function _append_rwg_entry!(mesh::TriMesh,
                            tplus_vec::Vector{Int},
                            tminus_vec::Vector{Int},
                            evert_arr::Vector{Tuple{Int,Int}},
                            vplus_opp_vec::Vector{Int},
                            vminus_opp_vec::Vector{Int},
                            len_vec::Vector{Float64},
                            area_p_vec::Vector{Float64},
                            area_m_vec::Vector{Float64},
                            coeff_plus_vec::Vector{T},
                            coeff_minus_vec::Vector{T},
                            tplus::Int, le_plus::Int,
                            tminus::Int, le_minus::Int,
                            edge_key::Tuple{Int,Int},
                            cplus::T, cminus::T) where {T<:Number}
    push!(tplus_vec, tplus)
    push!(tminus_vec, tminus)
    push!(evert_arr, edge_key)
    push!(vplus_opp_vec, _opposite_vertex(mesh, tplus, le_plus))
    push!(vminus_opp_vec, _opposite_vertex(mesh, tminus, le_minus))

    r1 = _mesh_vertex(mesh, edge_key[1])
    r2 = _mesh_vertex(mesh, edge_key[2])
    edge_length = _coarsening_candidate_edge_length(r1, r2)
    edge_length > 0.0 ||
        throw(DomainError(
            edge_key,
            "RWG edge has zero or unrepresentable length"))
    push!(len_vec, edge_length)
    push!(area_p_vec, triangle_area(mesh, tplus))
    push!(area_m_vec, triangle_area(mesh, tminus))

    push!(coeff_plus_vec, cplus)
    push!(coeff_minus_vec, cminus)
    return nothing
end

function _precheck_rwg_mesh(mesh::TriMesh, allow_boundary::Bool,
                            require_closed::Bool, area_tol_rel::Float64,
                            allow_junctions::Bool)
    report = assert_mesh_quality(mesh;
        allow_boundary=allow_boundary,
        require_closed=require_closed,
        area_tol_rel=area_tol_rel,
        allow_junctions=allow_junctions,
    )
    report.n_unconnected_edges > 0 && @warn _unconnected_edge_message(report)
    return nothing
end

"""
    build_rwg(mesh::TriMesh; precheck=true, allow_boundary=true, require_closed=false, area_tol_rel=1e-12, allow_junctions=false)

Construct standard RWG basis functions from interior edges of the triangle mesh.
Each interior edge shared by two triangles defines one RWG basis function.

When `precheck=true` (default), run mesh-quality checks before basis
construction and error out on invalid/degenerate/non-manifold or
orientation-inconsistent meshes. A warning names surfaces that touch without a
common edge, because no current can cross there.

`allow_junctions=true` accepts edges where three or more surfaces meet. An edge
with `n` triangles gets `n - 1` functions, which all start on the triangle with
the lowest number. Every sum of them conserves the current at the edge. Only the
EFIE accepts such functions.
"""
function build_rwg(mesh::TriMesh;
                   precheck::Bool=true,
                   allow_boundary::Bool=true,
                   require_closed::Bool=false,
                   area_tol_rel::Real=1e-12,
                   allow_junctions::Bool=false)
    area_tol_rel = _float64(area_tol_rel)
    if precheck
        _precheck_rwg_mesh(mesh, allow_boundary, require_closed,
                           area_tol_rel, allow_junctions)
    end

    edge_tris = _build_edge_triangle_map(mesh)

    tplus_vec = Int[]
    tminus_vec = Int[]
    evert_arr = Tuple{Int,Int}[]
    vplus_opp_vec = Int[]
    vminus_opp_vec = Int[]
    len_vec = Float64[]
    area_p_vec = Float64[]
    area_m_vec = Float64[]
    coeff_plus_vec = Float64[]
    coeff_minus_vec = Float64[]

    # iterate in sorted edge-key order: Dict iteration order is
    # implementation-defined and differs across Julia versions, which
    # would make edge numbering (and any edge-indexed data) unstable
    for edge_key in sort!(collect(keys(edge_tris)))
        tlist = edge_tris[edge_key]
        # A boundary edge has one triangle and gets no function.
        (t1, le1) = tlist[1]
        for (t2, le2) in @view tlist[2:end]
            _append_rwg_entry!(mesh, tplus_vec, tminus_vec, evert_arr,
                               vplus_opp_vec, vminus_opp_vec, len_vec,
                               area_p_vec, area_m_vec,
                               coeff_plus_vec, coeff_minus_vec,
                               t1, le1, t2, le2, edge_key, 1.0, 1.0)
        end
    end

    return _finalize_rwg(mesh, tplus_vec, tminus_vec, evert_arr,
                         vplus_opp_vec, vminus_opp_vec, len_vec,
                         area_p_vec, area_m_vec, coeff_plus_vec, coeff_minus_vec;
                         has_periodic_bloch=false)
end

const _PERIODIC_RWG_PHASE_FALLBACK_PRECISION = 2304
const _PERIODIC_PAIR_SMALL_CELL_LIMIT = 1_073_741_824.0 # 2^30
const _PERIODIC_PAIR_CHECKS_PER_EDGE = 64
const _PERIODIC_PAIR_MIN_CHECK_BUDGET = 4096
const _RWG_EVALUATION_FALLBACK_PRECISION = 2304

struct _PeriodicBoundaryEdge
    edge_key::Tuple{Int,Int}
    t::Int
    le::Int
    r1::Vec3
    r2::Vec3
end

@noinline function _periodic_rwg_bloch_phase_exact(wavenumber::Float64,
                                                   period::Float64)
    return setprecision(BigFloat, _PERIODIC_RWG_PHASE_FALLBACK_PRECISION) do
        phase = cis(-BigFloat(wavenumber) * BigFloat(period))
        ComplexF64(phase)
    end
end

@inline function _periodic_rwg_bloch_phase(wavenumber::Float64,
                                           period::Float64)
    product_hi = wavenumber * period
    if isfinite(product_hi)
        product_lo = fma(wavenumber, period, -product_hi)
        if isfinite(product_lo)
            reduced = rem2pi(
                rem2pi(product_hi, RoundNearest) +
                rem2pi(product_lo, RoundNearest),
                RoundNearest,
            )
            phase = cis(-reduced)
            isfinite(real(phase)) && isfinite(imag(phase)) &&
                return ComplexF64(phase)
        end
    end
    return _periodic_rwg_bloch_phase_exact(wavenumber, period)
end

@inline function _periodic_coordinate_within(first::Float64,
                                             second::Float64,
                                             tolerance::Float64)
    iszero(tolerance) && return first == second
    distance = abs(first - second)
    distance == 0.0 && return true
    if isfinite(distance)
        uncertainty = 32 * eps(Float64) * max(distance, tolerance)
        separation = abs(distance - tolerance)
        separation > uncertainty && return distance <= tolerance
    end
    return abs(Rational{BigInt}(first) - Rational{BigInt}(second)) <=
           Rational{BigInt}(tolerance)
end

@inline function _periodic_boundary_coordinate_within(value::Float64,
                                                      boundary::Float64,
                                                      tolerance::Float64)
    iszero(tolerance) && return value == boundary
    distance = abs(value - boundary)
    distance == 0.0 && return true
    if isfinite(distance) && distance > tolerance
        uncertainty = 32 * eps(Float64) * max(distance, tolerance)
        distance - tolerance > uncertainty && return false
    end
    return abs(Rational{BigInt}(value) - Rational{BigInt}(boundary)) <=
           Rational{BigInt}(tolerance)
end

# First and last coordinate of the metal along one axis.
_metal_range(mesh::TriMesh, axis::Int) =
    extrema(vertex -> mesh.xyz[axis, vertex], mesh.tri; init=(Inf, -Inf))

# Metal that misses the period by less than this fraction of it was meant to extend
# over the whole period.
const _PERIOD_ROUNDING = 1.0e-5

function _wider_than_period(mesh::TriMesh, axis::Int, period::Float64,
                            tolerance::Float64)
    low, high = _metal_range(mesh, axis)
    return high - low - period > max(2tolerance, _PERIOD_ROUNDING * period)
end

# Positions of the two cell edges along one axis. Metal continues into the next cell
# only if it extends over the whole period, so the mesh itself shows where the cell
# lies. For other metal the result is `nothing`: narrower metal cannot meet its own
# image, and `_inner_image_contacts` finds the edges where wider metal does.
function _periodic_cell_edges(mesh::TriMesh, axis::Int, period::Float64,
                              tolerance::Float64)
    low, high = _metal_range(mesh, axis)
    extent = high - low
    isfinite(extent) || return nothing
    _periodic_boundary_coordinate_within(extent, period, 2tolerance) || return nothing
    center = low / 2 + high / 2
    abs(center) <= tolerance && (center = 0.0)
    return center - 0.5 * period, center + 0.5 * period
end

@inline _on_cell_edges(first::Float64, second::Float64, ::Nothing, ::Float64) =
    (false, false)
@inline _on_cell_edges(first::Float64, second::Float64,
                       edges::NTuple{2,Float64}, tolerance::Float64) =
    map(edge -> _periodic_boundary_coordinate_within(first, edge, tolerance) &&
                _periodic_boundary_coordinate_within(second, edge, tolerance), edges)

@inline function _boundary_side_flags(mesh::TriMesh, v1::Int, v2::Int,
                                      x_edges, y_edges,
                                      tol_x::Float64, tol_y::Float64)
    on_xmin, on_xmax = _on_cell_edges(
        mesh.xyz[1, v1], mesh.xyz[1, v2], x_edges, tol_x)
    on_ymin, on_ymax = _on_cell_edges(
        mesh.xyz[2, v1], mesh.xyz[2, v2], y_edges, tol_y)
    return (; on_xmin, on_xmax, on_ymin, on_ymax)
end

@inline _periodic_pair_zero(value::Float64) = iszero(value) ? 0.0 : value

@inline function _periodic_edge_signature(edge, axis::Symbol)
    if axis === :x
        first = (_periodic_pair_zero(edge.r1[2]),
                 _periodic_pair_zero(edge.r1[3]))
        second = (_periodic_pair_zero(edge.r2[2]),
                  _periodic_pair_zero(edge.r2[3]))
    else
        first = (_periodic_pair_zero(edge.r1[1]),
                 _periodic_pair_zero(edge.r1[3]))
        second = (_periodic_pair_zero(edge.r2[1]),
                  _periodic_pair_zero(edge.r2[3]))
    end
    return (first[1], first[2], second[1], second[2])
end

@inline function _periodic_bucket_signature(signature::NTuple{4,Float64})
    return (min(signature[1], signature[3]),
            max(signature[1], signature[3]),
            min(signature[2], signature[4]),
            max(signature[2], signature[4]))
end

@inline function _periodic_signatures_match(first::NTuple{4,Float64},
                                            second::NTuple{4,Float64},
                                            tolerances::NTuple{4,Float64})
    same = _periodic_coordinate_within(
               first[1], second[1], tolerances[1]) &&
           _periodic_coordinate_within(
               first[2], second[2], tolerances[2]) &&
           _periodic_coordinate_within(
               first[3], second[3], tolerances[3]) &&
           _periodic_coordinate_within(
               first[4], second[4], tolerances[4])
    same && return true
    return _periodic_coordinate_within(
               first[1], second[3], tolerances[1]) &&
           _periodic_coordinate_within(
               first[2], second[4], tolerances[2]) &&
           _periodic_coordinate_within(
               first[3], second[1], tolerances[3]) &&
           _periodic_coordinate_within(
               first[4], second[2], tolerances[4])
end

@inline function _periodic_exact_signature_key(signature::NTuple{4,Float64})
    return (reinterpret(UInt64, signature[1]),
            reinterpret(UInt64, signature[2]),
            reinterpret(UInt64, signature[3]),
            reinterpret(UInt64, signature[4]))
end

@inline function _periodic_small_cell_coordinate(value::Float64,
                                                 origin::Float64,
                                                 width::Float64)
    iszero(width) && return true, reinterpret(Int64, value)
    scaled = (value - origin) / width
    if isfinite(scaled) && abs(scaled) <= _PERIODIC_PAIR_SMALL_CELL_LIMIT
        return true, floor(Int64, scaled)
    end
    return false, Int64(0)
end

@inline function _periodic_small_signature_cell(
        signature::NTuple{4,Float64}, origin::NTuple{4,Float64},
        widths::NTuple{4,Float64})
    fit1, cell1 = _periodic_small_cell_coordinate(
        signature[1], origin[1], widths[1])
    fit2, cell2 = _periodic_small_cell_coordinate(
        signature[2], origin[2], widths[2])
    fit3, cell3 = _periodic_small_cell_coordinate(
        signature[3], origin[3], widths[3])
    fit4, cell4 = _periodic_small_cell_coordinate(
        signature[4], origin[4], widths[4])
    return fit1 && fit2 && fit3 && fit4, (cell1, cell2, cell3, cell4)
end

@noinline function _periodic_exact_cell_coordinate(value::Float64,
                                                   origin::Float64,
                                                   width::Float64)
    iszero(width) && return BigInt(reinterpret(Int64, value))
    quotient = (Rational{BigInt}(value) - Rational{BigInt}(origin)) /
               Rational{BigInt}(width)
    return fld(numerator(quotient), denominator(quotient))
end

@noinline function _periodic_exact_signature_cell(
        signature::NTuple{4,Float64}, origin::NTuple{4,Float64},
        widths::NTuple{4,Float64})
    return (_periodic_exact_cell_coordinate(signature[1], origin[1], widths[1]),
            _periodic_exact_cell_coordinate(signature[2], origin[2], widths[2]),
            _periodic_exact_cell_coordinate(signature[3], origin[3], widths[3]),
            _periodic_exact_cell_coordinate(signature[4], origin[4], widths[4]))
end

function _periodic_exact_boundary_matches(signatures_a, signatures_b,
                                          axis::Symbol)
    heads = Dict{NTuple{4,UInt64},Int}()
    next_in_bucket = zeros(Int, length(signatures_b))
    @inbounds for j in eachindex(signatures_b)
        key = _periodic_exact_signature_key(
            _periodic_bucket_signature(signatures_b[j]))
        next_in_bucket[j] = get(heads, key, 0)
        heads[key] = j
    end

    matches = zeros(Int, length(signatures_a))
    matched_b = falses(length(signatures_b))
    check_budget = _periodic_pair_check_budget(
        Base.checked_add(length(signatures_a), length(signatures_b)))
    candidate_checks = 0
    @inbounds for i in eachindex(signatures_a)
        key = _periodic_exact_signature_key(
            _periodic_bucket_signature(signatures_a[i]))
        j = get(heads, key, 0)
        found = 0
        nfound = 0
        while !iszero(j)
            candidate_checks += 1
            candidate_checks <= check_budget ||
                throw(ArgumentError(
                    "Periodic boundary pairing on axis $axis is too dense."))
            if _periodic_signatures_match(
                    signatures_a[i], signatures_b[j], (0.0, 0.0, 0.0, 0.0))
                nfound += 1
                found = j
                nfound > 1 && break
            end
            j = next_in_bucket[j]
        end
        nfound == 1 ||
            throw(ArgumentError(
                "Could not uniquely pair boundary edge on axis $axis."))
        !matched_b[found] ||
            throw(ArgumentError(
                "Boundary edge on axis $axis was paired more than once."))
        matches[i] = found
        matched_b[found] = true
    end
    all(matched_b) ||
        throw(ArgumentError(
            "Unmatched boundary edges remain on paired side for axis $axis."))
    return matches
end

@inline function _periodic_pair_check_budget(nedges::Int)
    product = Base.checked_mul(_PERIODIC_PAIR_CHECKS_PER_EDGE, nedges)
    return max(_PERIODIC_PAIR_MIN_CHECK_BUDGET, product)
end

function _periodic_hashed_boundary_matches(signatures_a, signatures_b,
                                           tolerances::NTuple{4,Float64},
                                           axis::Symbol)
    bucket_signatures_a = _periodic_bucket_signature.(signatures_a)
    bucket_signatures_b = _periodic_bucket_signature.(signatures_b)
    origin = bucket_signatures_b[1]
    # Bucket coordinates are `(min t1, max t1, min t2, max t2)`.
    widths = (2 * tolerances[1], 2 * tolerances[3],
              2 * tolerances[2], 2 * tolerances[4])
    use_small_cells = true
    @inbounds for signature in bucket_signatures_b
        fits, _ = _periodic_small_signature_cell(signature, origin, widths)
        if !fits
            use_small_cells = false
            break
        end
    end
    if use_small_cells
        @inbounds for signature in bucket_signatures_a
            fits, _ = _periodic_small_signature_cell(signature, origin, widths)
            if !fits
                use_small_cells = false
                break
            end
        end
    end

    matches = zeros(Int, length(signatures_a))
    matched_b = falses(length(signatures_b))
    next_in_bucket = zeros(Int, length(signatures_b))
    check_budget = _periodic_pair_check_budget(
        Base.checked_add(length(signatures_a), length(signatures_b)))
    candidate_checks = 0

    if use_small_cells
        heads = Dict{NTuple{4,Int64},Int}()
        @inbounds for j in eachindex(bucket_signatures_b)
            _, cell = _periodic_small_signature_cell(
                bucket_signatures_b[j], origin, widths)
            next_in_bucket[j] = get(heads, cell, 0)
            heads[cell] = j
        end

        @inbounds for i in eachindex(bucket_signatures_a)
            _, cell = _periodic_small_signature_cell(
                bucket_signatures_a[i], origin, widths)
            found = 0
            nfound = 0
            for d4 in -1:1, d3 in -1:1, d2 in -1:1, d1 in -1:1
                neighbor = (cell[1] + d1, cell[2] + d2,
                            cell[3] + d3, cell[4] + d4)
                j = get(heads, neighbor, 0)
                while !iszero(j)
                    candidate_checks += 1
                    candidate_checks <= check_budget ||
                        throw(ArgumentError(
                            "Periodic boundary pairing on axis $axis is " *
                            "too dense for the requested tolerance."))
                    if _periodic_signatures_match(
                            signatures_a[i], signatures_b[j], tolerances)
                        nfound += 1
                        found = j
                        nfound > 1 && break
                    end
                    j = next_in_bucket[j]
                end
                nfound > 1 && break
            end
            nfound == 1 ||
                throw(ArgumentError(
                    "Could not uniquely pair boundary edge on axis $axis."))
            !matched_b[found] ||
                throw(ArgumentError(
                    "Boundary edge on axis $axis was paired more than once."))
            matches[i] = found
            matched_b[found] = true
        end
    else
        heads = Dict{NTuple{4,BigInt},Int}()
        @inbounds for j in eachindex(bucket_signatures_b)
            cell = _periodic_exact_signature_cell(
                bucket_signatures_b[j], origin, widths)
            next_in_bucket[j] = get(heads, cell, 0)
            heads[cell] = j
        end

        @inbounds for i in eachindex(bucket_signatures_a)
            cell = _periodic_exact_signature_cell(
                bucket_signatures_a[i], origin, widths)
            found = 0
            nfound = 0
            for d4 in -1:1, d3 in -1:1, d2 in -1:1, d1 in -1:1
                neighbor = (cell[1] + d1, cell[2] + d2,
                            cell[3] + d3, cell[4] + d4)
                j = get(heads, neighbor, 0)
                while !iszero(j)
                    candidate_checks += 1
                    candidate_checks <= check_budget ||
                        throw(ArgumentError(
                            "Periodic boundary pairing on axis $axis is " *
                            "too dense for the requested tolerance."))
                    if _periodic_signatures_match(
                            signatures_a[i], signatures_b[j], tolerances)
                        nfound += 1
                        found = j
                        nfound > 1 && break
                    end
                    j = next_in_bucket[j]
                end
                nfound > 1 && break
            end
            nfound == 1 ||
                throw(ArgumentError(
                    "Could not uniquely pair boundary edge on axis $axis."))
            !matched_b[found] ||
                throw(ArgumentError(
                    "Boundary edge on axis $axis was paired more than once."))
            matches[i] = found
            matched_b[found] = true
        end
    end

    all(matched_b) ||
        throw(ArgumentError(
            "Unmatched boundary edges remain on paired side for axis $axis."))
    return matches
end

function _periodic_boundary_matches(side_a, side_b, axis::Symbol,
                                    tangential_tolerances::NTuple{2,Float64})
    length(side_a) == length(side_b) ||
        throw(ArgumentError(
            "Periodic boundary mismatch on $axis: side counts " *
            "$(length(side_a)) != $(length(side_b))."))
    isempty(side_a) && return Int[]
    signatures_a = [_periodic_edge_signature(edge, axis) for edge in side_a]
    signatures_b = [_periodic_edge_signature(edge, axis) for edge in side_b]
    tolerances = (tangential_tolerances[1], tangential_tolerances[2],
                  tangential_tolerances[1], tangential_tolerances[2])
    if iszero(tolerances[1]) && iszero(tolerances[2])
        return _periodic_exact_boundary_matches(
            signatures_a, signatures_b, axis)
    end
    return _periodic_hashed_boundary_matches(
        signatures_a, signatures_b, tolerances, axis)
end

# Keep the edges of each cell side that meet metal of the other side. The others are
# free edges, for example in staggered patches that are together as wide as the period.
# `tangent` is the coordinate along the two sides.
function _facing_boundary_edges(side_a, side_b, tangent::Int, tolerance::Float64)
    span(edge) = minmax(edge.r1[tangent], edge.r2[tangent])
    function facing(side, other)
        spans = sort!([span(edge) for edge in other])
        starts = first.(spans)
        reach = accumulate(max, last.(spans))
        return filter(side) do edge
            low, high = span(edge)
            high - low <= tolerance && return true
            index = searchsortedfirst(starts, high - tolerance) - 1
            return index > 0 && reach[index] > low + tolerance
        end
    end
    return facing(side_a, side_b), facing(side_b, side_a)
end

# Two triangles of one plane have no common area if a side of either separates them.
function _triangles_overlap(a, b, tolerance::Float64)
    separates(own, other) = any(1:3) do i
        p, q, r = own[i], own[mod1(i + 1, 3)], own[mod1(i + 2, 3)]
        normal = Vec3(p[2] - q[2], q[1] - p[1], 0)
        inward = copysign(1 / norm(normal), dot(normal, r - p)) * normal
        return all(corner -> dot(inward, corner - p) <= tolerance, other)
    end
    return !separates(a, b) && !separates(b, a)
end

# Metal wider than the period must not cover its own image. If it does, a triangle at
# its rim, moved by whole periods, overlaps another triangle.
function _assert_no_image_overlap(mesh::TriMesh, rim, periods::NTuple{2,Float64})
    tolerance = _PERIOD_ROUNDING * min(periods...)
    corners(t) = _triangle_corners(mesh, t)
    boxes = [(min.(corners(t)...), max.(corners(t)...)) for t in 1:ntriangles(mesh)]
    for t in rim, s in eachindex(boxes)
        (low, high), (image_low, image_high) = boxes[t], boxes[s]
        max(low[3], image_low[3]) - min(high[3], image_high[3]) <= tolerance || continue
        shifts = ntuple(2) do axis
            from = (image_low[axis] - high[axis] + tolerance) / periods[axis]
            to = (image_high[axis] - low[axis] - tolerance) / periods[axis]
            return ceil(Int, from):floor(Int, to)
        end
        for m in shifts[1], n in shifts[2]
            iszero(m) && iszero(n) && continue
            shift = Vec3(m * periods[1], n * periods[2], 0)
            _triangles_overlap(map(+, corners(t), (shift, shift, shift)), corners(s),
                               tolerance) &&
                throw(ArgumentError(
                    "The metal overlaps its own periodic image. Either the mesh " *
                    "holds more than one cell, or the period is too small."))
        end
    end
    return nothing
end

# Metal wider than the period can meet its own image inside the cell, for example if
# its rows are staggered. The result holds (i, j, m, n) for every open edge j that is
# the open edge i moved by m periods along x and n periods along y. Edges that miss
# each other by more than the tolerance, but by no more than rounded coordinates
# explain, stay open with a warning.
function _inner_image_contacts(edges, periods::NTuple{2,Float64}, tolerance::Float64)
    contacts = NTuple{4,Int}[]
    rounding = max(tolerance, _PERIOD_ROUNDING * min(periods...))
    missed = 0
    for (j, b) in enumerate(edges)
        side = b.r2 - b.r1
        length = norm(side)
        along = side / length
        for (i, a) in enumerate(edges)
            offset = (b.r1 + b.r2 - a.r1 - a.r2) / 2
            m, n = round(offset[1] / periods[1]), round(offset[2] / periods[2])
            (m, n) > (0, 0) || continue
            origin = b.r1 - Vec3(m * periods[1], n * periods[2], 0)
            s1, s2 = dot(a.r1 - origin, along), dot(a.r2 - origin, along)
            distance = max(norm(a.r1 - origin - s1 * along),
                           norm(a.r2 - origin - s2 * along))
            distance <= rounding || continue
            low, high = minmax(s1, s2)
            min(high, length) - max(low, 0.0) > rounding || continue
            mismatch = max(abs(low), abs(high - length))
            mismatch <= rounding ||
                throw(ArgumentError(
                    "The metal meets its own periodic image, but the edges of the " *
                    "two meshes do not match there."))
            if max(distance, mismatch) <= tolerance
                push!(contacts, (i, j, m, n))
            else
                missed += 1
            end
        end
    end
    missed > 0 &&
        @warn "$missed edge(s) of the metal just miss the edges of its periodic " *
              "image, so they stay unconnected. If the coordinates are rounded, set " *
              "boundary_atol_abs to connect them."
    return contacts
end

function _pair_boundary_edges!(mesh::TriMesh,
                               side_a, side_b,
                               axis::Symbol, phase::ComplexF64,
                               tangential_tolerances::NTuple{2,Float64},
                               tplus_vec::Vector{Int},
                               tminus_vec::Vector{Int},
                               evert_arr::Vector{Tuple{Int,Int}},
                               vplus_opp_vec::Vector{Int},
                               vminus_opp_vec::Vector{Int},
                               len_vec::Vector{Float64},
                               area_p_vec::Vector{Float64},
                               area_m_vec::Vector{Float64},
                               coeff_plus_vec::Vector{ComplexF64},
                               coeff_minus_vec::Vector{ComplexF64})
    isempty(side_a) && isempty(side_b) && return
    length(side_a) == length(side_b) ||
        throw(ArgumentError(
            "Periodic boundary mismatch on $axis: side counts " *
            "$(length(side_a)) != $(length(side_b))."))

    matches = _periodic_boundary_matches(
        side_a, side_b, axis, tangential_tolerances)
    for (i, ea) in enumerate(side_a)
        found_j = matches[i]
        eb = side_b[found_j]

        cplus = 1.0 + 0im
        cminus = phase
        _append_rwg_entry!(mesh, tplus_vec, tminus_vec, evert_arr,
                           vplus_opp_vec, vminus_opp_vec, len_vec,
                           area_p_vec, area_m_vec,
                           coeff_plus_vec, coeff_minus_vec,
                           ea.t, ea.le, eb.t, eb.le, ea.edge_key, cplus, cminus)
    end
    return nothing
end

"""
    build_rwg_periodic(mesh, lattice;
        precheck=true, allow_boundary=true, require_closed=false,
        area_tol_rel=1e-12, boundary_atol_abs=nothing,
        boundary_atol_rel=1e-9, allow_junctions=false)

Construct RWG data with Bloch-periodic pairing of opposite unit-cell boundary edges.
Interior edges are included as standard RWG functions. Boundary edges lying on
`xmin/xmax` and `ymin/ymax` are paired into additional RWG functions whose
`T-` side is multiplied by the Bloch phase.

The cell may lie anywhere, for example at `0:dx` or centered at the origin. Metal
that extends over a whole period marks the two cell edges itself. Metal that is
narrower than the period along an axis has no edges to pair along it. If its width
misses the period by less than `1e-5` of it, a warning asks for a larger tolerance,
because rounded coordinates are then more likely than a gap. Metal wider than the
period, for example with staggered rows, is paired wherever it meets its own image,
with the same warning for edges that just miss each other. Metal that overlaps its own
image is an error.

`lattice` must provide finite fields `dx`, `dy`, `kx_bloch`, and `ky_bloch`,
with positive periods. Numeric `boundary_atol_abs` values and
`boundary_atol_rel` are finite, nonnegative coordinate tolerances. The relative tolerance is applied separately
to each period. With the default `boundary_atol_abs=nothing`, a `1e-12` absolute
floor is retained only when both periods are greater than `2e-12`; smaller cells use
no absolute floor. Pass a numeric value to select an explicit absolute tolerance.
Each resulting x/y tolerance must be less than half of its period.

Where metal meets metal of the opposite side, the boundary edges must pair one-to-one.
All other edges are free edges of the conductor. Pairing across the cell edges uses a
bounded spatial index, so malformed or overly dense tolerance neighborhoods fail
rather than falling back to quadratic work. Bloch phases use the exact product of
the stored Float64 wavenumber and period, with high-precision range reduction only
when the product overflows. `allow_junctions` works as in [`build_rwg`](@ref) for
edges inside the cell.
"""
function build_rwg_periodic(mesh::TriMesh, lattice;
                            precheck::Bool=true,
                            allow_boundary::Bool=true,
                            require_closed::Bool=false,
                            area_tol_rel::Real=1e-12,
                            boundary_atol_abs::Union{Nothing,Real}=nothing,
                            boundary_atol_rel::Real=1e-9,
                            allow_junctions::Bool=false)
    area_tol_rel, boundary_atol_abs, boundary_atol_rel =
        map(_float64, (area_tol_rel, boundary_atol_abs, boundary_atol_rel))
    dx = Float64(getproperty(lattice, :dx))
    dy = Float64(getproperty(lattice, :dy))
    kx = Float64(getproperty(lattice, :kx_bloch))
    ky = Float64(getproperty(lattice, :ky_bloch))

    isfinite(dx) && dx > 0.0 ||
        throw(ArgumentError("lattice.dx must be finite and positive, got $dx."))
    isfinite(dy) && dy > 0.0 ||
        throw(ArgumentError("lattice.dy must be finite and positive, got $dy."))
    isfinite(kx) ||
        throw(ArgumentError("lattice.kx_bloch must be finite, got $kx."))
    isfinite(ky) ||
        throw(ArgumentError("lattice.ky_bloch must be finite, got $ky."))
    if boundary_atol_abs !== nothing
        isfinite(boundary_atol_abs) && boundary_atol_abs >= 0.0 ||
            throw(ArgumentError(
                "boundary_atol_abs must be finite and nonnegative, got " *
                "$boundary_atol_abs."))
    end
    isfinite(boundary_atol_rel) && 0.0 <= boundary_atol_rel < 0.5 ||
        throw(ArgumentError(
            "boundary_atol_rel must be finite and in [0, 0.5), got " *
            "$boundary_atol_rel."))

    if precheck
        _precheck_rwg_mesh(mesh, allow_boundary, require_closed,
                           area_tol_rel, allow_junctions)
    end

    -0.5 * dx < 0.5 * dx ||
        throw(ArgumentError(
            "lattice.dx=$dx is too small to form distinct Float64 boundaries."))
    -0.5 * dy < 0.5 * dy ||
        throw(ArgumentError(
            "lattice.dy=$dy is too small to form distinct Float64 boundaries."))

    absolute_tolerance = boundary_atol_abs === nothing ?
        (min(dx, dy) > 2e-12 ? 1e-12 : 0.0) : boundary_atol_abs
    tol_x = max(absolute_tolerance, boundary_atol_rel * dx)
    tol_y = max(absolute_tolerance, boundary_atol_rel * dy)
    tol_z = max(absolute_tolerance, boundary_atol_rel * min(dx, dy))
    tol_x < 0.5 * dx ||
        throw(ArgumentError(
            "x-boundary tolerance $tol_x must be less than half dx=$dx."))
    tol_y < 0.5 * dy ||
        throw(ArgumentError(
            "y-boundary tolerance $tol_y must be less than half dy=$dy."))
    x_edges = _periodic_cell_edges(mesh, 1, dx, tol_x)
    y_edges = _periodic_cell_edges(mesh, 2, dy, tol_y)
    for (axis, name, period, edges) in ((1, "x", dx, x_edges), (2, "y", dy, y_edges))
        isnothing(edges) || continue
        low, high = _metal_range(mesh, axis)
        gap = period - (high - low)
        abs(gap) <= _PERIOD_ROUNDING * period &&
            @warn "The metal misses the period along $name by $gap, so its edges there " *
                  "stay unconnected. If the coordinates are rounded, set " *
                  "boundary_atol_abs to connect them."
    end

    wide = _wider_than_period(mesh, 1, dx, tol_x) ||
           _wider_than_period(mesh, 2, dy, tol_y)

    edge_tris = _build_edge_triangle_map(mesh)

    tplus_vec = Int[]
    tminus_vec = Int[]
    evert_arr = Tuple{Int,Int}[]
    vplus_opp_vec = Int[]
    vminus_opp_vec = Int[]
    len_vec = Float64[]
    area_p_vec = Float64[]
    area_m_vec = Float64[]
    coeff_plus_vec = ComplexF64[]
    coeff_minus_vec = ComplexF64[]

    xmin_edges = _PeriodicBoundaryEdge[]
    xmax_edges = _PeriodicBoundaryEdge[]
    ymin_edges = _PeriodicBoundaryEdge[]
    ymax_edges = _PeriodicBoundaryEdge[]
    open_edges = _PeriodicBoundaryEdge[]

    for edge_key in sort!(collect(keys(edge_tris)))
        tlist = edge_tris[edge_key]
        if length(tlist) >= 2
            (t1, le1) = tlist[1]
            for (t2, le2) in @view tlist[2:end]
                _append_rwg_entry!(mesh, tplus_vec, tminus_vec, evert_arr,
                                   vplus_opp_vec, vminus_opp_vec, len_vec,
                                   area_p_vec, area_m_vec,
                                   coeff_plus_vec, coeff_minus_vec,
                                   t1, le1, t2, le2, edge_key,
                                   1.0 + 0im, 1.0 + 0im)
            end
            continue
        end

        (t, le) = tlist[1]
        v1 = mesh.tri[le, t]
        v2 = mesh.tri[mod1(le + 1, 3), t]
        flags = _boundary_side_flags(mesh, v1, v2, x_edges, y_edges, tol_x, tol_y)
        side_count = Int(flags.on_xmin) + Int(flags.on_xmax) + Int(flags.on_ymin) + Int(flags.on_ymax)
        side_count == 0 && !wide && continue
        side_count <= 1 ||
            throw(ArgumentError(
                "Ambiguous boundary-edge classification " *
                "(edge lies on multiple periodic sides)."))

        entry = _PeriodicBoundaryEdge(
            edge_key, t, le, _mesh_vertex(mesh, v1), _mesh_vertex(mesh, v2))
        wide && push!(open_edges, entry)

        if flags.on_xmin
            push!(xmin_edges, entry)
        elseif flags.on_xmax
            push!(xmax_edges, entry)
        elseif flags.on_ymin
            push!(ymin_edges, entry)
        elseif flags.on_ymax
            push!(ymax_edges, entry)
        end
    end

    wide && _assert_no_image_overlap(
        mesh, unique(edge.t for edge in open_edges), (dx, dy))
    xmin_edges, xmax_edges = _facing_boundary_edges(xmin_edges, xmax_edges, 2, tol_y)
    ymin_edges, ymax_edges = _facing_boundary_edges(ymin_edges, ymax_edges, 1, tol_x)
    phase_x = _periodic_rwg_bloch_phase(kx, dx)
    phase_y = _periodic_rwg_bloch_phase(ky, dy)
    _pair_boundary_edges!(mesh, xmin_edges, xmax_edges,
                          :x, phase_x, (tol_y, tol_z),
                          tplus_vec, tminus_vec, evert_arr,
                          vplus_opp_vec, vminus_opp_vec, len_vec,
                          area_p_vec, area_m_vec, coeff_plus_vec, coeff_minus_vec)
    _pair_boundary_edges!(mesh, ymin_edges, ymax_edges,
                          :y, phase_y, (tol_x, tol_z),
                          tplus_vec, tminus_vec, evert_arr,
                          vplus_opp_vec, vminus_opp_vec, len_vec,
                          area_p_vec, area_m_vec, coeff_plus_vec, coeff_minus_vec)

    if wide
        paired = Set(edge.edge_key for side in
                     (xmin_edges, xmax_edges, ymin_edges, ymax_edges) for edge in side)
        filter!(edge -> !(edge.edge_key in paired), open_edges)
        for (i, j, m, n) in _inner_image_contacts(
                open_edges, (dx, dy), max(tol_x, tol_y))
            ea, eb = open_edges[i], open_edges[j]
            phase = _periodic_rwg_bloch_phase(kx, m * dx) *
                    _periodic_rwg_bloch_phase(ky, n * dy)
            _append_rwg_entry!(mesh, tplus_vec, tminus_vec, evert_arr,
                               vplus_opp_vec, vminus_opp_vec, len_vec,
                               area_p_vec, area_m_vec, coeff_plus_vec, coeff_minus_vec,
                               ea.t, ea.le, eb.t, eb.le, ea.edge_key, 1.0 + 0im, phase)
        end
    end

    return _finalize_rwg(mesh, tplus_vec, tminus_vec, evert_arr,
                         vplus_opp_vec, vminus_opp_vec, len_vec,
                         area_p_vec, area_m_vec, coeff_plus_vec, coeff_minus_vec;
                         has_periodic_bloch=true)
end

@inline _rwg_evaluation_finite(value::Number) =
    isfinite(real(value)) && isfinite(imag(value))

@inline function _rwg_evaluation_convert(
        ::Type{T}, value::Complex{BigFloat}, label::AbstractString) where {T}
    converted = if T <: Real
        iszero(imag(value)) || throw(InexactError(:eval_rwg, T, value))
        convert(T, real(value))
    else
        convert(T, value)
    end
    _rwg_evaluation_finite(converted) ||
        throw(OverflowError("$label is outside the representable $T range"))
    return converted
end

@noinline function _eval_rwg_bigfloat(
        ::Type{T}, coefficient::Number, edge_length::Float64,
        area::Float64, delta::Vec3) where {T<:Number}
    return setprecision(BigFloat, _RWG_EVALUATION_FALLBACK_PRECISION) do
        scale = Complex{BigFloat}(coefficient) * BigFloat(edge_length) /
                (BigFloat(2) * BigFloat(area))
        first = _rwg_evaluation_convert(
            T, scale * BigFloat(delta[1]), "RWG value component 1")
        second = _rwg_evaluation_convert(
            T, scale * BigFloat(delta[2]), "RWG value component 2")
        third = _rwg_evaluation_convert(
            T, scale * BigFloat(delta[3]), "RWG value component 3")
        SVector{3,T}(first, second, third)
    end
end

@inline function _eval_rwg_scaled(
        ::Type{T}, coefficient::Number, edge_length::Float64,
        area::Float64, delta::Vec3) where {T<:Number}
    twice_area = 2.0 * area
    scale_ratio = edge_length / twice_area
    if !isfinite(twice_area) ||
       (iszero(scale_ratio) && !iszero(edge_length))
        return _eval_rwg_bigfloat(
            T, coefficient, edge_length, area, delta)
    end
    first = convert(T, coefficient * (scale_ratio * delta[1]))
    second = convert(T, coefficient * (scale_ratio * delta[2]))
    third = convert(T, coefficient * (scale_ratio * delta[3]))
    if _rwg_evaluation_finite(first) &&
       _rwg_evaluation_finite(second) &&
       _rwg_evaluation_finite(third)
        return SVector{3,T}(first, second, third)
    end
    return _eval_rwg_bigfloat(
        T, coefficient, edge_length, area, delta)
end

@noinline function _div_rwg_bigfloat(
        ::Type{T}, coefficient::Number, edge_length::Float64,
        area::Float64) where {T<:Number}
    return setprecision(BigFloat, _RWG_EVALUATION_FALLBACK_PRECISION) do
        value = Complex{BigFloat}(coefficient) * BigFloat(edge_length) /
                BigFloat(area)
        _rwg_evaluation_convert(T, value, "RWG divergence")
    end
end

@inline function _div_rwg_scaled(
        ::Type{T}, coefficient::Number, edge_length::Float64,
        area::Float64) where {T<:Number}
    scale_ratio = edge_length / area
    if iszero(scale_ratio) && !iszero(edge_length)
        return _div_rwg_bigfloat(T, coefficient, edge_length, area)
    end
    value = coefficient * scale_ratio
    if _rwg_evaluation_finite(value)
        return convert(T, value)
    end
    return _div_rwg_bigfloat(T, coefficient, edge_length, area)
end

"""
    eval_rwg(rwg, n, r, t)

Evaluate RWG basis function `n` at point `r` on triangle `t`.
Returns zero if `t` is not part of basis function `n`.

For T+: f_n(r) = c⁺ (l_n / 2A+) * (r - r_opp+)
For T-: f_n(r) = c⁻ (l_n / 2A-) * (r_opp- - r)
where `(c⁺, c⁻)` are side coefficients (unit for standard RWG).
"""
function eval_rwg(rwg::RWGData, n::Int, r::Vec3, t::Int)
    Tcoef = promote_type(eltype(rwg.coeff_plus), eltype(rwg.coeff_minus))
    z3 = SVector{3,Tcoef}(zero(Tcoef), zero(Tcoef), zero(Tcoef))

    if t == rwg.tplus[n]
        r_opp = _mesh_vertex(rwg.mesh, rwg.vplus_opp[n])
        return _eval_rwg_scaled(
            Tcoef, rwg.coeff_plus[n], rwg.len[n], rwg.area_plus[n],
            r - r_opp)
    elseif t == rwg.tminus[n]
        r_opp = _mesh_vertex(rwg.mesh, rwg.vminus_opp[n])
        return _eval_rwg_scaled(
            Tcoef, rwg.coeff_minus[n], rwg.len[n], rwg.area_minus[n],
            r_opp - r)
    else
        return z3
    end
end

"""
    div_rwg(rwg, n, t)

Compute the surface divergence of RWG basis function `n` on triangle `t`.
For T+: div f_n = c⁺ l_n / A+
For T-: div f_n = -c⁻ l_n / A-
"""
function div_rwg(rwg::RWGData, n::Int, t::Int)
    Tcoef = promote_type(eltype(rwg.coeff_plus), eltype(rwg.coeff_minus))
    if t == rwg.tplus[n]
        return _div_rwg_scaled(
            Tcoef, rwg.coeff_plus[n], rwg.len[n], rwg.area_plus[n])
    elseif t == rwg.tminus[n]
        return _div_rwg_scaled(
            Tcoef, -rwg.coeff_minus[n], rwg.len[n], rwg.area_minus[n])
    else
        return zero(Tcoef)
    end
end

"""
    basis_triangles(rwg, n)

Return the two triangle indices supporting basis function `n`.
"""
basis_triangles(rwg::RWGData, n::Int) = (rwg.tplus[n], rwg.tminus[n])
