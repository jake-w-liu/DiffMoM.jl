# EFIE.jl — Dense and matrix-free EFIE operators
#
# Z_mn = <f_m, T[f_n]>  (EFIE operator only, without impedance sheet)
#
# Uses mixed-potential form:
#   Z_mn = -iωμ₀ [ ∫∫ f_m(r)·f_n(r') G(r,r') dS dS'
#                   - (1/k²) ∫∫ (∇·f_m)(∇'·f_n) G(r,r') dS dS' ]

export assemble_Z_efie
export MatrixFreeEFIEOperator, MatrixFreeEFIEAdjointOperator
export matrixfree_efie_operator, matrixfree_efie_adjoint_operator
export efie_entry

const _DEFAULT_MAX_EFIE_ADJACENCY_PAIRS = 20_000_000
const _EFIE_EMPTY_VECTOR_BYTES = Base.summarysize(Vec3[])

"""
Compact row storage for a symmetric adjacency relation between mesh triangles.

Neighbors of triangle `t` occupy
`neighbors[offsets[t]:(offsets[t + 1] - 1)]`. Storage is `O(Nt + Nadj)`
instead of the `O(Nt^2)` bits required by a `BitMatrix`. The EFIE builder
stores edge neighbors; the dielectric-SIE builder stores vertex neighbors.
"""
struct TriangleAdjacency <: AbstractMatrix{Bool}
    offsets::Vector{Int}
    neighbors::Vector{Int}
end

Base.size(adjacency::TriangleAdjacency) = begin
    Nt = length(adjacency.offsets) - 1
    (Nt, Nt)
end
Base.IndexStyle(::Type{TriangleAdjacency}) = IndexCartesian()

@inline function _has_triangle_neighbor(adjacency::TriangleAdjacency,
                                        t1::Int, t2::Int)
    @inbounds for idx in adjacency.offsets[t1]:(adjacency.offsets[t1 + 1] - 1)
        adjacency.neighbors[idx] == t2 && return true
    end
    return false
end

@inline function Base.getindex(adjacency::TriangleAdjacency, t1::Int, t2::Int)
    @boundscheck checkbounds(adjacency, t1, t2)
    return t1 != t2 && _has_triangle_neighbor(adjacency, t1, t2)
end

function _triangle_adjacency_from_pairs!(pairs::Vector{NTuple{2,Int}}, Nt::Int)
    sort!(pairs)
    if !isempty(pairs)
        write_idx = 1
        @inbounds for read_idx in 2:length(pairs)
            if pairs[read_idx] != pairs[write_idx]
                write_idx += 1
                pairs[write_idx] = pairs[read_idx]
            end
        end
        resize!(pairs, write_idx)
    end

    degree = zeros(Int, Nt)
    @inbounds for (t1, t2) in pairs
        degree[t1] += 1
        degree[t2] += 1
    end

    offsets = Vector{Int}(undef, Nt + 1)
    offsets[1] = 1
    @inbounds for t in 1:Nt
        offsets[t + 1] = offsets[t] + degree[t]
        degree[t] = offsets[t]  # reuse as the fill cursor
    end

    neighbors = Vector{Int}(undef, offsets[end] - 1)
    @inbounds for (t1, t2) in pairs
        neighbors[degree[t1]] = t2
        degree[t1] += 1
        neighbors[degree[t2]] = t1
        degree[t2] += 1
    end

    return TriangleAdjacency(offsets, neighbors)
end

"""
Build a deduplicated triangle edge-adjacency table in compact row storage.

The temporary edge records and triangle pairs are sorted in place. This avoids
one heap-allocated vector per mesh edge and leaves only the two compact vectors
resident in `EFIEApplyCache`.
"""
function _efie_cache_work_bytes(
        fixed_payload_bytes::Int,
        triangle_count::Int,
        pair_records::Int)
    fixed_payload_bytes >= 0 ||
        throw(ArgumentError("fixed EFIE cache payload must be nonnegative"))
    triangle_count >= 0 ||
        throw(ArgumentError("triangle count must be nonnegative"))
    pair_records >= 0 ||
        throw(ArgumentError("adjacency-pair count must be nonnegative"))

    edge_record_bytes = BigInt(3) * triangle_count *
                        sizeof(NTuple{3,Int})
    pair_bytes = BigInt(pair_records) * sizeof(NTuple{2,Int})
    degree_bytes = BigInt(triangle_count) * sizeof(Int)
    offset_bytes = (BigInt(triangle_count) + 1) * sizeof(Int)
    neighbor_bytes = BigInt(2) * pair_records * sizeof(Int)
    adjacency_peak = edge_record_bytes + pair_bytes + degree_bytes +
                     offset_bytes + neighbor_bytes
    retained_peak = BigInt(fixed_payload_bytes) + offset_bytes +
                    neighbor_bytes
    estimated = cld(5 * max(adjacency_peak, retained_peak), 4)
    estimated <= typemax(Int) ||
        throw(ArgumentError("EFIE cache storage estimate overflows Int"))
    return Int(estimated)
end

function _efie_cache_retained_bytes(
        fixed_payload_bytes::Int,
        triangle_count::Int,
        adjacent_pairs::Int)
    fixed_payload_bytes >= 0 ||
        throw(ArgumentError("fixed EFIE cache payload must be nonnegative"))
    triangle_count >= 0 ||
        throw(ArgumentError("triangle count must be nonnegative"))
    adjacent_pairs >= 0 ||
        throw(ArgumentError("adjacent-pair count must be nonnegative"))
    raw_bytes = BigInt(fixed_payload_bytes) +
                (BigInt(triangle_count) + 1) * sizeof(Int) +
                BigInt(2) * adjacent_pairs * sizeof(Int)
    estimated = cld(5 * raw_bytes, 4)
    estimated <= typemax(Int) ||
        throw(ArgumentError("retained EFIE cache estimate overflows Int"))
    return Int(estimated)
end

function _build_triangle_adjacency(
        mesh::TriMesh;
        fixed_payload_bytes::Int=0,
        max_cache_bytes::Integer=_default_max_dense_payload_bytes(),
        max_adjacency_pairs::Integer=_DEFAULT_MAX_EFIE_ADJACENCY_PAIRS)
    Nt = ntriangles(mesh)
    cache_limit = _validated_resource_limit(
        "max_cache_bytes", max_cache_bytes)
    pair_limit = _validated_nonnegative_resource_limit(
        "max_adjacency_pairs", max_adjacency_pairs)
    minimum_bytes = _efie_cache_work_bytes(
        fixed_payload_bytes, Nt, 0)
    minimum_bytes <= cache_limit ||
        throw(ArgumentError(
            "EFIE cache requires at least $minimum_bytes estimated bytes, " *
            "exceeding max_cache_bytes=$cache_limit"))

    nrecords = Base.checked_mul(3, Nt)
    edge_records = Vector{NTuple{3,Int}}(undef, nrecords)

    record_idx = 1
    @inbounds for t in 1:Nt
        v1 = mesh.tri[1, t]
        v2 = mesh.tri[2, t]
        v3 = mesh.tri[3, t]
        for (va, vb) in ((v1, v2), (v2, v3), (v3, v1))
            edge_records[record_idx] =
                va < vb ? (va, vb, t) : (vb, va, t)
            record_idx += 1
        end
    end
    sort!(edge_records)

    pair_records = 0
    first_record = 1
    while first_record <= nrecords
        next_edge = first_record + 1
        @inbounds while next_edge <= nrecords &&
                        edge_records[next_edge][1] == edge_records[first_record][1] &&
                        edge_records[next_edge][2] == edge_records[first_record][2]
            next_edge += 1
        end

        group_count = next_edge - first_record
        first_factor, second_factor = iseven(group_count) ?
            (group_count ÷ 2, group_count - 1) :
            (group_count, (group_count - 1) ÷ 2)
        remaining_pairs = pair_limit - pair_records
        if !iszero(first_factor) &&
           second_factor > remaining_pairs ÷ first_factor
            throw(ArgumentError(
                "triangle adjacency exceeds " *
                "max_adjacency_pairs=$pair_limit"))
        end
        pair_records += first_factor * second_factor
        first_record = next_edge
    end
    work_bytes = _efie_cache_work_bytes(
        fixed_payload_bytes, Nt, pair_records)
    work_bytes <= cache_limit ||
        throw(ArgumentError(
            "EFIE cache requires at most $work_bytes estimated bytes, " *
            "exceeding max_cache_bytes=$cache_limit"))

    pairs = NTuple{2,Int}[]
    sizehint!(pairs, pair_records)
    first_record = 1
    while first_record <= nrecords
        next_edge = first_record + 1
        @inbounds while next_edge <= nrecords &&
                        edge_records[next_edge][1] == edge_records[first_record][1] &&
                        edge_records[next_edge][2] == edge_records[first_record][2]
            next_edge += 1
        end

        # All triangles in this group share the same mesh edge. Generating every
        # pair preserves the previous behavior for non-manifold edges as well.
        @inbounds for i in first_record:(next_edge - 1)
            for j in (i + 1):(next_edge - 1)
                t1 = edge_records[i][3]
                t2 = edge_records[j][3]
                t1 == t2 && continue
                push!(pairs, t1 < t2 ? (t1, t2) : (t2, t1))
            end
        end
        first_record = next_edge
    end

    # A malformed/duplicate face can make a triangle pair share more than one
    # recorded edge. The common converter sorts and compacts those duplicates.
    return _triangle_adjacency_from_pairs!(pairs, Nt)
end

function _efie_cache_fixed_payload_bytes(
        N::Int,
        Nt::Int,
        Nq::Int,
        Nq_hi::Int,
        ::Type{Tcoef},
        ::Type{TVec}) where {Tcoef,TVec}
    triangle_payload = BigInt(Nt) * (
        sizeof(Vector{Vec3}) + _EFIE_EMPTY_VECTOR_BYTES + Nq * sizeof(Vec3) +
        sizeof(Float64) + sizeof(Tuple{Vec3,Float64}) +
        sizeof(Vector{Vec3}) + _EFIE_EMPTY_VECTOR_BYTES +
        Nq_hi * sizeof(Vec3))
    basis_payload = BigInt(N) * (
        2 * sizeof(Int) + 2 * sizeof(Tcoef) +
        sizeof(NTuple{2,Vector{TVec}}) +
        2 * _EFIE_EMPTY_VECTOR_BYTES + 2 * Nq * sizeof(TVec) +
        sizeof(NTuple{2,Vector{TVec}}) +
        2 * _EFIE_EMPTY_VECTOR_BYTES + 2 * Nq_hi * sizeof(TVec))
    quadrature_payload = BigInt(Nq + Nq_hi) * sizeof(Float64)
    total = triangle_payload + basis_payload + quadrature_payload
    total <= typemax(Int) ||
        throw(ArgumentError("EFIE cache fixed-payload estimate overflows Int"))
    return Int(total)
end

@inline _adjacent_pair_count(adjacency::TriangleAdjacency) =
    length(adjacency.neighbors) ÷ 2

struct EFIEApplyCache{TK, Tω, TD, TV}
    mesh::TriMesh
    rwg::RWGData
    k::TK
    inv_k2::TK                           # precomputed 1/k²
    omega_mu0::Tω
    wq::Vector{Float64}
    Nq::Int
    quad_pts::Vector{Vector{Vec3}}
    areas::Vector{Float64}
    bounds::Vector{Tuple{Vec3,Float64}}
    tri_ids::Matrix{Int}                 # (2, N)
    div_vals::Matrix{TD}                 # (2, N)
    rwg_vals::Vector{NTuple{2,Vector{TV}}}
    adjacent::TriangleAdjacency          # triangles that share an edge
    wq_hi::Vector{Float64}              # high-order quadrature weights
    quad_pts_hi::Vector{Vector{Vec3}}    # high-order quadrature points per triangle
    rwg_vals_hi::Vector{NTuple{2,Vector{TV}}}  # RWG values at high-order quad pts
end

# Two finite ComplexF64 factors expand to four exact Float64 products. Their
# component sums need fewer than 4196 bits across the full IEEE exponent range;
# the remainder is a guard margin for conversion back to the original type.
const _EFIE_PRODUCT_FALLBACK_PRECISION = 4352

@noinline function _efie_product_bigfloat(
        first::Number, second::Number, ::Type{T}) where {T<:Number}
    return setprecision(BigFloat, _EFIE_PRODUCT_FALLBACK_PRECISION) do
        if T <: Real
            return convert(T, BigFloat(first) * BigFloat(second))
        end
        return convert(
            T, Complex{BigFloat}(first) * Complex{BigFloat}(second))
    end
end

@inline function _validated_efie_prefactors(k, eta0)
    k isa Number ||
        throw(ArgumentError(
            "EFIE wavenumber must be numeric, got $(typeof(k))"))
    isfinite(k) && !iszero(k) ||
        throw(ArgumentError(
            "EFIE wavenumber must be finite and nonzero, got $k"))
    eta0 isa Number ||
        throw(ArgumentError(
            "EFIE eta0 must be numeric, finite, and nonzero, got $eta0"))
    isfinite(eta0) && !iszero(eta0) ||
        throw(ArgumentError(
            "EFIE eta0 must be numeric, finite, and nonzero, got $eta0"))

    kw = float(k)
    eta = float(eta0)
    k2 = kw * kw
    isfinite(k2) && !iszero(k2) ||
        throw(OverflowError(
            "EFIE wavenumber squared is not representable for k=$k"))
    inv_k2 = inv(k2)
    isfinite(inv_k2) && !iszero(inv_k2) ||
        throw(OverflowError(
            "EFIE inverse wavenumber squared is not representable for k=$k"))
    omega_mu0 = kw * eta
    if !isfinite(omega_mu0) || iszero(omega_mu0)
        omega_mu0 = _efie_product_bigfloat(
            kw, eta, typeof(omega_mu0))
    end
    isfinite(omega_mu0) && !iszero(omega_mu0) ||
        throw(OverflowError(
            "EFIE k*eta0 prefactor is not representable for k=$k and eta0=$eta0"))
    return kw, inv_k2, omega_mu0
end

function _build_efie_cache(
        mesh::TriMesh,
        rwg::RWGData,
        k;
        quad_order::Int=3,
        eta0=376.730313668,
        max_cache_bytes::Integer=_default_max_dense_payload_bytes(),
        max_adjacency_pairs::Integer=_DEFAULT_MAX_EFIE_ADJACENCY_PAIRS)
    _validate_mesh_rwg_pair(mesh, rwg)
    kw, inv_k2, omega_mu0 = _validated_efie_prefactors(k, eta0)
    N = rwg.nedges
    Nt = ntriangles(mesh)
    Tcoef = promote_type(eltype(rwg.coeff_plus), eltype(rwg.coeff_minus))
    TVec = SVector{3,Tcoef}

    xi, wq = tri_quad_rule(quad_order)
    Nq = length(wq)
    xi_hi, wq_hi = tri_quad_rule(max(7, quad_order))
    Nq_hi = length(wq_hi)
    fixed_payload_bytes = _efie_cache_fixed_payload_bytes(
        N, Nt, Nq, Nq_hi, Tcoef, TVec)
    adjacent = _build_triangle_adjacency(
        mesh;
        fixed_payload_bytes=fixed_payload_bytes,
        max_cache_bytes=max_cache_bytes,
        max_adjacency_pairs=max_adjacency_pairs)

    # Precompute quadrature points and areas for all triangles
    quad_pts = Vector{Vector{Vec3}}(undef, Nt)
    areas = Vector{Float64}(undef, Nt)
    bounds = Vector{Tuple{Vec3,Float64}}(undef, Nt)
    for t in 1:Nt
        quad_pts[t] = tri_quad_points(mesh, t, xi)
        areas[t] = triangle_area(mesh, t)
        vertices = ntuple(i -> _mesh_vertex(mesh, mesh.tri[i, t]), 3)
        center = triangle_center(mesh, t)
        bounds[t] = (center, _panel_radius(vertices, center))
    end

    # High-order quadrature for triangles that touch or lie close together
    quad_pts_hi = Vector{Vector{Vec3}}(undef, Nt)
    for t in 1:Nt
        quad_pts_hi[t] = tri_quad_points(mesh, t, xi_hi)
    end

    tri_ids = zeros(Int, 2, N)
    div_vals = zeros(Tcoef, 2, N)
    rwg_vals = Vector{NTuple{2,Vector{TVec}}}(undef, N)
    rwg_vals_hi = Vector{NTuple{2,Vector{TVec}}}(undef, N)

    for n in 1:N
        tp = rwg.tplus[n]
        tm = rwg.tminus[n]
        tri_ids[1, n] = tp
        tri_ids[2, n] = tm
        div_vals[1, n] = div_rwg(rwg, n, tp)
        div_vals[2, n] = div_rwg(rwg, n, tm)

        vals_p = [eval_rwg(rwg, n, quad_pts[tp][q], tp) for q in 1:Nq]
        vals_m = [eval_rwg(rwg, n, quad_pts[tm][q], tm) for q in 1:Nq]
        rwg_vals[n] = (vals_p, vals_m)

        vals_p_hi = [eval_rwg(rwg, n, quad_pts_hi[tp][q], tp) for q in 1:Nq_hi]
        vals_m_hi = [eval_rwg(rwg, n, quad_pts_hi[tm][q], tm) for q in 1:Nq_hi]
        rwg_vals_hi[n] = (vals_p_hi, vals_m_hi)
    end

    return EFIEApplyCache(mesh, rwg, kw, inv_k2, omega_mu0, wq, Nq, quad_pts, areas, bounds,
                          tri_ids, div_vals, rwg_vals,
                          adjacent, wq_hi, quad_pts_hi, rwg_vals_hi)
end

function _efie_cache_with_prefactors(
        cache::EFIEApplyCache,
        k,
        eta0)
    kw, inv_k2, omega_mu0 = _validated_efie_prefactors(k, eta0)
    return EFIEApplyCache(
        cache.mesh,
        cache.rwg,
        kw,
        inv_k2,
        omega_mu0,
        cache.wq,
        cache.Nq,
        cache.quad_pts,
        cache.areas,
        cache.bounds,
        cache.tri_ids,
        cache.div_vals,
        cache.rwg_vals,
        cache.adjacent,
        cache.wq_hi,
        cache.quad_pts_hi,
        cache.rwg_vals_hi,
    )
end

# Triangles that coincide, touch or lie closer together than their size.
@inline function _near_panels(cache::EFIEApplyCache, t1::Int, t2::Int)
    return t1 == t2 ||
           _panel_bounds_overlap(cache.bounds[t1]..., cache.bounds[t2]...)
end

@inline function _finalize_efie_entry(
        cache::EFIEApplyCache, value, m::Int, n::Int)
    entry = -1im * cache.omega_mu0 * value
    isfinite(entry) ||
        throw(OverflowError(
            "EFIE entry ($m, $n) is outside the representable " *
            "ComplexF64 range."))
    return entry
end

# The eight integrals of a triangle pair, see `_moment_entry`. The reference points are
# the first quadrature points. Both orders of the triangles give the same bits, so that
# the matrix is exactly symmetric.
@inline function _efie_pair_moments(cache::EFIEApplyCache, tm::Int, tn::Int)
    tm < tn && return _ordered_pair_moments(cache, tm, tn)
    moments = _exchange_triangles(_ordered_pair_moments(cache, tn, tm))
    return tm == tn ? (moments + _exchange_triangles(moments)) / 2 : moments
end

function _ordered_pair_moments(c::EFIEApplyCache, tm::Int, tn::Int)
    r0, s0 = c.quad_pts[tm][1], c.quad_pts[tn][1]
    if _near_panels(c, tm, tn)
        a = ntuple(i -> _mesh_vertex(c.mesh, c.mesh.tri[i, tm]), 3)
        b = ntuple(i -> _mesh_vertex(c.mesh, c.mesh.tri[i, tn]), 3)
        return _close_moments(
            a, b, triangle_normal(c.mesh, tm), triangle_normal(c.mesh, tn),
            c.quad_pts_hi[tm], c.quad_pts_hi[tn], r0, s0,
            c.areas[tm], c.areas[tn], c.wq_hi, c.k)
    end
    return _product_moments(_greens_unchecked, c.quad_pts[tm], c.quad_pts[tn], c.wq,
                            r0, s0, c.k) * (4 * c.areas[tm] * c.areas[tn])
end

# Part of entry (m, n) from the triangles `itm` of m and `itn` of n.
@inline function _efie_pair_entry(cache::EFIEApplyCache, moments::SVector{8},
                                  m::Int, itm::Int, n::Int, itn::Int)
    return @inbounds _moment_entry(
        moments, _rwg_vals(cache, m, itm)[1], _rwg_vals(cache, n, itn)[1],
        cache.div_vals[itm, m], cache.div_vals[itn, n], cache.inv_k2)
end

# All fills add the four parts in this order, so their entries agree to the last bit.
@inline _sum_triangle_pairs(part::F) where {F} =
    (part(1, 1) + part(2, 1)) + (part(1, 2) + part(2, 2))

# Matrix-free entries. Dense, ACA and near-field fills evaluate each triangle pair
# once for all basis functions on it and give the same numbers.
@inline function _efie_entry(cache::EFIEApplyCache, m::Int, n::Int)
    # For non-Bloch RWG, normalize to canonical order (m ≤ n) so that
    # _efie_entry(c, i, j) == _efie_entry(c, j, i) bitwise.
    # This keeps dense assembly (symmetry exploit) and on-the-fly getindex consistent.
    if !cache.rwg.has_periodic_bloch && m > n
        return _efie_entry(cache, n, m)
    end
    value = _sum_triangle_pairs() do itm, itn
        tm, tn = @inbounds cache.tri_ids[itm, m], cache.tri_ids[itn, n]
        _efie_pair_entry(cache, _efie_pair_moments(cache, tm, tn), m, itm, n, itn)
    end
    return _finalize_efie_entry(cache, value, m, n)
end

@inline function _rwg_vals(cache::EFIEApplyCache, n::Int, it::Int)
    if it == 1
        return cache.rwg_vals[n][1]
    end
    return cache.rwg_vals[n][2]
end

@inline function _rwg_vals_hi(cache::EFIEApplyCache, n::Int, it::Int)
    if it == 1
        return cache.rwg_vals_hi[n][1]
    end
    return cache.rwg_vals_hi[n][2]
end

# `shift` moves the source triangle, for its image in a periodic cell.
function _close_cell(c::EFIEApplyCache, tm::Int, tn::Int, fm_hi, fn_hi,
                     div_m, div_n, shift::Vec3=zero(Vec3))
    a = ntuple(i -> _mesh_vertex(c.mesh, c.mesh.tri[i, tm]) - shift, 3)
    b = ntuple(i -> _mesh_vertex(c.mesh, c.mesh.tri[i, tn]), 3)
    return _close_cell(a, b, triangle_normal(c.mesh, tm), triangle_normal(c.mesh, tn),
                       c.quad_pts_hi[tm], c.quad_pts_hi[tn], fm_hi, fn_hi,
                       div_m, div_n, c.areas[tm], c.areas[tn],
                       c.wq_hi, c.k, c.inv_k2, shift)
end

"""
    assemble_Z_efie(mesh, rwg, k;
                    quad_order=3,
                    mesh_precheck=true,
                    allow_boundary=true,
                    require_closed=false,
                    max_output_bytes=Sys.free_memory(),
                    max_cache_bytes=Sys.free_memory(),
                    max_adjacency_pairs=20_000_000)

Assemble the dense EFIE matrix `Z_efie ∈ C^{N×N}`. For triangles that coincide,
touch or have overlapping centroid spheres, the static source integral uses the
closed-form scalar and first moments of `1/R`. Each such pair has one value for
all basis functions, so that the charge terms of a closed current loop cancel at
every wavenumber. Two conductors may be much closer than one triangle size.
`k` is the wavenumber (can be complex for complex-step).
"""
function assemble_Z_efie(mesh::TriMesh, rwg::RWGData, k;
                         quad_order::Int=3, eta0=376.730313668,
                         mesh_precheck::Bool=true,
                         allow_boundary::Bool=true,
                         require_closed::Bool=false,
                         area_tol_rel::Float64=1e-12,
                         max_output_bytes::Integer=
                             _default_max_dense_payload_bytes(),
                         max_cache_bytes::Integer=
                             _default_max_dense_payload_bytes(),
                         max_adjacency_pairs::Integer=
                             _DEFAULT_MAX_EFIE_ADJACENCY_PAIRS)
    _validate_mesh_rwg_pair(mesh, rwg)
    N = rwg.nedges
    matrix_bytes = _checked_array_payload_bytes(
        ComplexF64, N, N; label="dense EFIE matrix")
    _enforce_payload_limit(
        matrix_bytes, max_output_bytes,
        "dense EFIE matrix", "max_output_bytes")
    if mesh_precheck
        assert_mesh_quality(mesh;
            allow_boundary=allow_boundary,
            require_closed=require_closed,
            area_tol_rel=area_tol_rel,
            allow_junctions=true,
            check_contacts=false,
        )
    end

    cache = _build_efie_cache(
        mesh, rwg, k;
        quad_order=quad_order,
        eta0=eta0,
        max_cache_bytes=max_cache_bytes,
        max_adjacency_pairs=max_adjacency_pairs)
    CT = ComplexF64
    Z = zeros(CT, N, N)

    # Exploit Z symmetry for non-Bloch RWG (real coefficients → Z_mn = Z_nm)
    if !rwg.has_periodic_bloch
        _fill_symmetric_efie!(Z, cache)
    else
        rows = _triangle_groups(cache, 1:N)
        Threads.@threads for columns in collect(Iterators.partition(1:N, _EFIE_BLOCK_COLUMNS))
            _fill_efie_block!(view(Z, :, columns), cache, rows,
                              _triangle_groups(cache, columns))
        end
    end

    return Z
end

# The basis functions in `functions` by triangle. `members[offsets[t]:offsets[t + 1] - 1]`
# holds the position in `functions` and the side of each one on `triangles[t]`.
struct _TriangleGroups
    functions::Vector{Int}
    triangles::Vector{Int}
    offsets::Vector{Int}
    members::Vector{NTuple{2,Int}}
end

function _triangle_groups(cache::EFIEApplyCache, functions::AbstractVector{Int})
    sides = sort!([(cache.tri_ids[side, n], position, side)
                   for (position, n) in enumerate(functions) for side in 1:2])
    offsets = [i for i in eachindex(sides) if i == 1 || sides[i][1] != sides[i - 1][1]]
    triangles = [sides[i][1] for i in offsets]
    return _TriangleGroups(functions, triangles, push!(offsets, length(sides) + 1),
                           [(position, side) for (_, position, side) in sides])
end

@inline _members(groups::_TriangleGroups, t::Int) =
    @inbounds view(groups.members, groups.offsets[t]:(groups.offsets[t + 1] - 1))

# Dense fill that evaluates each triangle pair once for all entries (m, n), m ≤ n.
# The task of source triangle `tn` adds the parts of entry (m, n) in Z[m, n] if `tn`
# is the plus triangle of n, and in Z[n, m] if it is the minus triangle. No other task
# writes there, and the result does not depend on the number of threads.
function _fill_symmetric_efie!(Z::Matrix{ComplexF64}, cache::EFIEApplyCache)
    groups = _triangle_groups(cache, axes(Z, 1))
    diagonal = zeros(ComplexF64, size(Z, 1))
    # The work grows with the triangle number.
    Threads.@threads :greedy for t in eachindex(groups.triangles)
        tn, sources = groups.triangles[t], _members(groups, t)
        for (s, tm) in enumerate(groups.triangles)
            tests = _members(groups, s)
            tests[begin][1] > sources[end][1] && continue
            moments = _efie_pair_moments(cache, tm, tn)
            for (n, itn) in sources
                for (m, itm) in tests
                    m > n && break
                    part = _efie_pair_entry(cache, moments, m, itm, n, itn)
                    if itn == 1
                        Z[m, n] += part
                    elseif m < n
                        Z[n, m] += part
                    else
                        diagonal[n] += part
                    end
                end
            end
        end
    end
    Threads.@threads for n in axes(Z, 2)
        for m in 1:n
            value = Z[m, n] + (m == n ? diagonal[n] : Z[n, m])
            Z[m, n] = Z[n, m] = _finalize_efie_entry(cache, value, m, n)
        end
    end
    return Z
end

# Number of columns that one task fills together if the whole matrix is a set of blocks
const _EFIE_BLOCK_COLUMNS = 64

# Fill of the block with these rows and columns that evaluates each triangle pair once
function _fill_efie_block!(data::AbstractMatrix{ComplexF64}, cache::EFIEApplyCache,
                           rows::_TriangleGroups, columns::_TriangleGroups)
    symmetric = !cache.rwg.has_periodic_bloch
    halves = (fill!(data, zero(ComplexF64)), zeros(ComplexF64, size(data)))
    for (t, tn) in enumerate(columns.triangles), (s, tm) in enumerate(rows.triangles)
        moments = _efie_pair_moments(cache, tm, tn)
        for (j, itn) in _members(columns, t), (i, itm) in _members(rows, s)
            m, n = rows.functions[i], columns.functions[j]
            # The order of `_sum_triangle_pairs`
            half = halves[symmetric && m > n ? itm : itn]
            half[i, j] += _efie_pair_entry(cache, moments, m, itm, n, itn)
        end
    end
    for (j, n) in enumerate(columns.functions), (i, m) in enumerate(rows.functions)
        data[i, j] = _finalize_efie_entry(cache, halves[1][i, j] + halves[2][i, j], m, n)
    end
    return data
end

# Sparse fill that evaluates each triangle pair once per source triangle. The rows of
# `Z` are sorted, and its pattern is symmetric. At most `max_pairs` triangle pairs are
# kept for the other entries on the source triangle.
function _fill_nearfield_efie!(Z::SparseMatrixCSC{ComplexF64,Int}, cache::EFIEApplyCache,
                               max_pairs::Int=typemax(Int))
    rows, values = rowvals(Z), fill!(nonzeros(Z), zero(ComplexF64))
    symmetric = !cache.rwg.has_periodic_bloch
    groups = _triangle_groups(cache, axes(Z, 2))
    moments, tests, place = SVector{8,ComplexF64}[], Int[], zeros(Int, length(cache.areas))
    for (t, tn) in enumerate(groups.triangles)
        for tm in tests
            place[tm] = 0
        end
        empty!(tests)
        empty!(moments)
        for (n, itn) in _members(groups, t)
            for position in nzrange(Z, n)
                m = rows[position]
                symmetric && m > n && break
                parts = ntuple(Val(2)) do itm
                    tm = cache.tri_ids[itm, m]
                    known = place[tm]
                    known > 0 && return _efie_pair_entry(
                        cache, moments[known], m, itm, n, itn)
                    pair = _efie_pair_moments(cache, tm, tn)
                    if length(moments) < max_pairs
                        push!(moments, pair)
                        push!(tests, tm)
                        place[tm] = length(moments)
                    end
                    return _efie_pair_entry(cache, pair, m, itm, n, itn)
                end
                values[position] += parts[1] + parts[2]
            end
        end
    end
    # Row n of the lower triangle meets column n of the upper one in the same order.
    lower = [first(nzrange(Z, n)) + searchsortedlast(view(rows, nzrange(Z, n)), n)
             for n in axes(Z, 2)]
    for n in axes(Z, 2), position in nzrange(Z, n)
        m = rows[position]
        symmetric && m > n && continue
        values[position] = _finalize_efie_entry(cache, values[position], m, n)
        if symmetric && m < n
            rows[lower[m]] == n || error("the near-field pattern is not symmetric")
            values[lower[m]] = values[position]
            lower[m] += 1
        end
    end
    return Z
end

# Number of triangle pairs whose integrals fit in the limits of a batched fill.
function _retained_pair_count(max_bytes::Integer, max_entries::Integer)
    pair_bytes = sizeof(SVector{8,ComplexF64})
    limit = _validated_resource_limit("max_green_cache_bytes", max_bytes)
    limit >= pair_bytes || throw(ArgumentError(
        "the integrals of one triangle pair require $pair_bytes bytes, " *
        "exceeding max_green_cache_bytes=$limit"))
    return min(Int(max_entries), limit ÷ pair_bytes)
end

# Arrays of a matrix-free product, which needs no other memory
struct _PairProductWorkspace
    groups::_TriangleGroups
    sums::Vector{ComplexF64}
    exact::Vector{Bool}      # rows that need extended precision
    work_lock::ReentrantLock
end

function _PairProductWorkspace(cache::EFIEApplyCache)
    N = cache.rwg.nedges
    return _PairProductWorkspace(_triangle_groups(cache, 1:N), zeros(ComplexF64, N),
                                 zeros(Bool, N), ReentrantLock())
end

"""
Matrix-free EFIE operator `A` such that `A * x` computes the EFIE matvec
without allocating a dense `N×N` matrix.
"""
struct MatrixFreeEFIEOperator{T, TC<:EFIEApplyCache} <: AbstractMatrix{T}
    cache::TC
    workspace::_PairProductWorkspace
end
MatrixFreeEFIEOperator{T,TC}(cache::TC) where {T,TC<:EFIEApplyCache} =
    MatrixFreeEFIEOperator{T,TC}(cache, _PairProductWorkspace(cache))

"""
Adjoint matrix-free EFIE operator `Aᴴ` used by GMRES adjoint solves.
"""
struct MatrixFreeEFIEAdjointOperator{T, TO<:MatrixFreeEFIEOperator{T}} <: AbstractMatrix{T}
    op::TO
end

# A finite Float64 is an integer multiple of 2^-1074 with an integer
# coefficient of at most 2098 bits. A complex product therefore needs at most
# 4196 bits, and summing both real products across any Int-indexable row adds
# fewer than 64 bits. This precision makes the exceptional reduction exact for
# ComplexF64 inputs.
const _EFIE_MATVEC_FALLBACK_PRECISION = 4352

# With every real component exponent in [-128, 128], one ComplexF64 product
# and any Int-indexable row reduction remain inside the normal Float64 range.
# More extreme factors need the exact accumulator even when the rounded term
# itself is finite: individually lost products can later cancel to a
# representable row result.
@inline function _matrixfree_extreme_component(value::Real)
    magnitude = abs(Float64(value))
    isfinite(magnitude) || return true
    iszero(magnitude) && return false
    value_exponent = exponent(magnitude)
    return value_exponent < -128 || value_exponent > 128
end

@inline function _matrixfree_extreme_factor(value::Number)
    return _matrixfree_extreme_component(real(value)) ||
           _matrixfree_extreme_component(imag(value))
end

# The vector that an operator is applied to may span 2^±700: with operator
# factors in 2^±128, a term `a * x` or `a * b * x` can then neither overflow nor
# lose digits to underflow. The range has to be wide, because vector components
# that vanish by symmetry are rounding noise far below the other components.
const _SAFE_INPUT_EXPONENT = 700
@inline function _extreme_input(value::Number)
    for component in (real(value), imag(value))
        magnitude = abs(Float64(component))
        iszero(magnitude) && continue
        isfinite(magnitude) &&
            abs(exponent(magnitude)) <= _SAFE_INPUT_EXPONENT || return true
    end
    return false
end

@inline _larger(first::Float64, second::Float64) =
    ifelse(second > first, second, first)

@inline _largest_component(value::Number) =
    _larger(abs(Float64(real(value))), abs(Float64(imag(value))))

# Largest real or imaginary part of an array. NaN is ignored.
function _largest_component(values::AbstractArray)
    largest = 0.0
    @inbounds @simd for index in eachindex(values)
        largest = _larger(largest, _largest_component(values[index]))
    end
    return largest
end

@inline function _outside_safe_scale(largest::Float64, safe_exponent::Int)
    return !(iszero(largest) ||
             ldexp(1.0, -safe_exponent) <= largest < ldexp(1.0, safe_exponent))
end

# Products that underflow are smaller than 2^-1022, so they vanish beside a
# result of this size.
const _TINY_RESULT = 2.0^-900

@inline function _matrixfree_complex_reduction_requires_exact(
        value::Number,
        real_magnitude::Float64,
        imag_magnitude::Float64,
        term_count::Int)
    error_factor = min(
        1.0,
        16eps(Float64) * Float64(max(term_count, 1)),
    )
    return (!iszero(real_magnitude) &&
            abs(Float64(real(value))) <= error_factor * real_magnitude) ||
           (!iszero(imag_magnitude) &&
           abs(Float64(imag(value))) <= error_factor * imag_magnitude)
end

@noinline function _matrixfree_scaled_output_bigfloat(
        value::ComplexF64,
        previous::ComplexF64,
        alpha_scale::Number,
        beta_scale::Number,
        overwrite::Bool,
        row::Int,
        label::AbstractString)
    return setprecision(BigFloat, _EFIE_MATVEC_FALLBACK_PRECISION) do
        total = Complex{BigFloat}(alpha_scale) *
                Complex{BigFloat}(value)
        if !overwrite
            total += Complex{BigFloat}(beta_scale) *
                     Complex{BigFloat}(previous)
        end
        converted = ComplexF64(total)
        isfinite(converted) ||
            throw(OverflowError(
                "$label scaled output is outside the representable " *
                "ComplexF64 range at row $row."))
        return converted
    end
end

@inline function _matrixfree_scaled_output(
        value::ComplexF64,
        previous::ComplexF64,
        alpha_scale::Number,
        beta_scale::Number,
        overwrite::Bool,
        row::Int,
        label::AbstractString)
    needs_fallback =
        _matrixfree_extreme_factor(value) ||
        _matrixfree_extreme_factor(alpha_scale) ||
        (!overwrite &&
         (_matrixfree_extreme_factor(previous) ||
          _matrixfree_extreme_factor(beta_scale)))
    needs_fallback && return _matrixfree_scaled_output_bigfloat(
        value, previous, alpha_scale, beta_scale, overwrite, row, label)
    alpha_term = alpha_scale * value
    if overwrite
        converted = ComplexF64(alpha_term)
        return isfinite(converted) ? converted :
               _matrixfree_scaled_output_bigfloat(
                   value, previous, alpha_scale, beta_scale, true, row, label)
    end
    beta_term = beta_scale * previous
    combined = alpha_term + beta_term
    real_magnitude = abs(real(alpha_term)) + abs(real(beta_term))
    imag_magnitude = abs(imag(alpha_term)) + abs(imag(beta_term))
    converted = ComplexF64(combined)
    if isfinite(converted) && isfinite(real_magnitude) &&
       isfinite(imag_magnitude) &&
       !_scaled_sum_requires_exact(alpha_term, beta_term, combined)
        return converted
    end
    return _matrixfree_scaled_output_bigfloat(
        value, previous, alpha_scale, beta_scale, false, row, label)
end

Base.size(A::MatrixFreeEFIEOperator) = (A.cache.rwg.nedges, A.cache.rwg.nedges)
Base.eltype(::MatrixFreeEFIEOperator{T}) where {T} = T

Base.size(A::MatrixFreeEFIEAdjointOperator) = size(A.op)
Base.eltype(::MatrixFreeEFIEAdjointOperator{T}) where {T} = T

"""
    efie_entry(A, m, n)

Element `Z[m, n]` of the EFIE matrix. It is integrated when the function is
called, so no matrix is needed. `A` is a matrix-free EFIE operator, or an ACA
operator of the EFIE, for which the result does not contain the compression
error.
"""
function efie_entry(A::MatrixFreeEFIEOperator, m::Int, n::Int)
    return _efie_entry(A.cache, m, n)
end

function Base.getindex(A::MatrixFreeEFIEOperator, i::Int, j::Int)
    return efie_entry(A, i, j)
end

function Base.getindex(A::MatrixFreeEFIEAdjointOperator, i::Int, j::Int)
    return conj(efie_entry(A.op, j, i))
end

@noinline function _matrixfree_efie_row_bigfloat(
        A::MatrixFreeEFIEOperator{ComplexF64},
        x::AbstractVector,
        row::Int)
    return setprecision(BigFloat, _EFIE_MATVEC_FALLBACK_PRECISION) do
        total = zero(Complex{BigFloat})
        @inbounds for column in axes(A, 2)
            total += Complex{BigFloat}(efie_entry(A, row, column)) *
                     Complex{BigFloat}(x[column])
        end
        converted = ComplexF64(total)
        isfinite(converted) ||
            throw(OverflowError(
                "matrix-free EFIE output is outside the representable " *
                "ComplexF64 range at row $row."))
        return converted
    end
end

@noinline function _matrixfree_efie_adjoint_row_bigfloat(
        A::MatrixFreeEFIEAdjointOperator{ComplexF64},
        x::AbstractVector,
        row::Int)
    return setprecision(BigFloat, _EFIE_MATVEC_FALLBACK_PRECISION) do
        total = zero(Complex{BigFloat})
        @inbounds for column in axes(A, 2)
            total += conj(Complex{BigFloat}(
                         efie_entry(A.op, column, row))) *
                     Complex{BigFloat}(x[column])
        end
        converted = ComplexF64(total)
        isfinite(converted) ||
            throw(OverflowError(
                "adjoint matrix-free EFIE output is outside the " *
                "representable ComplexF64 range at row $row."))
        return converted
    end
end

# sum[row] += factor * input, or a mark if a number leaves the safe Float64 range
@inline function _add_product_term!(sums, exact, row::Int, factor, input)
    if !iszero(factor) && !iszero(input) &&
       (_matrixfree_extreme_factor(factor) || _extreme_input(input))
        exact[row] = true
    else
        sums[row] += factor * input
    end
    return nothing
end

# The sums over the triangle pairs for all rows of A x, or of A' x. Each unordered pair
# is evaluated once and enters the rows of both its triangles.
function _sum_pair_products!(work::_PairProductWorkspace, cache::EFIEApplyCache, x,
                             ::Val{adjoint}) where {adjoint}
    groups, sums, exact = work.groups, work.sums, work.exact
    fill!(sums, zero(ComplexF64))
    fill!(exact, _matrixfree_extreme_factor(cache.omega_mu0))
    symmetric = !cache.rwg.has_periodic_bloch
    @inbounds for (t, tn) in enumerate(groups.triangles), s in 1:t
        moments = _efie_pair_moments(cache, groups.triangles[s], tn)
        for (n, itn) in _members(groups, t), (m, itm) in _members(groups, s)
            part = _efie_pair_entry(cache, moments, m, itm, n, itn)
            exchanged = symmetric ? part : _efie_pair_entry(
                cache, _exchange_triangles(moments), n, itn, m, itm)
            _add_product_term!(sums, exact, m, adjoint ? conj(exchanged) : part, x[n])
            s < t && _add_product_term!(
                sums, exact, n, adjoint ? conj(part) : exchanged, x[m])
        end
    end
    return nothing
end

# y = α A x + β y, or the same with A'. `exact_row(x, row)` evaluates one row in
# extended precision.
function _matrixfree_product!(y, A::MatrixFreeEFIEOperator, x, alpha_scale, beta_scale,
                              adjoint::Val, label, exact_row::F) where {F}
    # A product in another task may be using the arrays of the operator.
    shared = trylock(A.workspace.work_lock)
    work = shared ? A.workspace : _PairProductWorkspace(A.cache)
    try
        xread = Base.mightalias(y, x) ? copy(x) : x
        overwrite = iszero(beta_scale)
        _sum_pair_products!(work, A.cache, xread, adjoint)
        prefactor = -1im * A.cache.omega_mu0
        adjoint === Val(true) && (prefactor = conj(prefactor))
        for row in eachindex(work.sums)
            product = prefactor * work.sums[row]
            (work.exact[row] || !isfinite(product)) && (product = exact_row(xread, row))
            previous = overwrite ? zero(ComplexF64) : y[row]
            y[row] = _matrixfree_scaled_output(
                product, previous, alpha_scale, beta_scale, overwrite, row, label)
        end
    finally
        shared && unlock(A.workspace.work_lock)
    end
    return y
end

function LinearAlgebra.mul!(
        y::AbstractVector{ComplexF64},
        A::MatrixFreeEFIEOperator{ComplexF64},
        x::AbstractVector,
        alpha_scale::Number,
        beta_scale::Number)
    N = size(A, 1)
    length(x) == N || throw(DimensionMismatch("x length $(length(x)) != $N"))
    length(y) == N || throw(DimensionMismatch("y length $(length(y)) != $N"))
    if iszero(alpha_scale)
        if iszero(beta_scale)
            fill!(y, zero(ComplexF64))
        elseif beta_scale != one(beta_scale)
            @inbounds for row in eachindex(y)
                y[row] = _matrixfree_scaled_output(
                    zero(ComplexF64), y[row], zero(ComplexF64), beta_scale,
                    false, row, "matrix-free EFIE")
            end
        end
        return y
    end

    return _matrixfree_product!(
        y, A, x, alpha_scale, beta_scale, Val(false), "matrix-free EFIE",
        (input, row) -> _matrixfree_efie_row_bigfloat(A, input, row))
end

LinearAlgebra.mul!(
    y::AbstractVector{ComplexF64},
    A::MatrixFreeEFIEOperator{ComplexF64},
    x::AbstractVector,
) = mul!(y, A, x, one(ComplexF64), zero(ComplexF64))

function Base.:*(A::MatrixFreeEFIEOperator{T}, x::AbstractVector) where {T<:Number}
    y = zeros(T, size(A, 1))
    mul!(y, A, x)
    return y
end

function LinearAlgebra.mul!(
        y::AbstractVector{ComplexF64},
        A::MatrixFreeEFIEAdjointOperator{ComplexF64},
        x::AbstractVector,
        alpha_scale::Number,
        beta_scale::Number)
    N = size(A, 1)
    length(x) == N || throw(DimensionMismatch("x length $(length(x)) != $N"))
    length(y) == N || throw(DimensionMismatch("y length $(length(y)) != $N"))
    if iszero(alpha_scale)
        if iszero(beta_scale)
            fill!(y, zero(ComplexF64))
        elseif beta_scale != one(beta_scale)
            @inbounds for row in eachindex(y)
                y[row] = _matrixfree_scaled_output(
                    zero(ComplexF64), y[row], zero(ComplexF64), beta_scale,
                    false, row, "adjoint matrix-free EFIE")
            end
        end
        return y
    end

    return _matrixfree_product!(
        y, A.op, x, alpha_scale, beta_scale, Val(true), "adjoint matrix-free EFIE",
        (input, row) -> _matrixfree_efie_adjoint_row_bigfloat(A, input, row))
end

LinearAlgebra.mul!(
    y::AbstractVector{ComplexF64},
    A::MatrixFreeEFIEAdjointOperator{ComplexF64},
    x::AbstractVector,
) = mul!(y, A, x, one(ComplexF64), zero(ComplexF64))

function Base.:*(A::MatrixFreeEFIEAdjointOperator{T}, x::AbstractVector) where {T<:Number}
    y = zeros(T, size(A, 1))
    mul!(y, A, x)
    return y
end

Base.adjoint(A::MatrixFreeEFIEOperator{T}) where {T<:Number} =
    MatrixFreeEFIEAdjointOperator{T,typeof(A)}(A)

"""
    matrixfree_efie_operator(mesh, rwg, k; kwargs...)

Create a matrix-free EFIE operator for GMRES matvecs without dense `Z` allocation.
"""
function matrixfree_efie_operator(mesh::TriMesh, rwg::RWGData, k;
                                  quad_order::Int=3, eta0=376.730313668,
                                  mesh_precheck::Bool=true,
                                  allow_boundary::Bool=true,
                                  require_closed::Bool=false,
                                  area_tol_rel::Float64=1e-12,
                                  max_cache_bytes::Integer=
                                      _default_max_dense_payload_bytes(),
                                  max_adjacency_pairs::Integer=
                                      _DEFAULT_MAX_EFIE_ADJACENCY_PAIRS)
    _validate_mesh_rwg_pair(mesh, rwg)
    if mesh_precheck
        assert_mesh_quality(mesh;
            allow_boundary=allow_boundary,
            require_closed=require_closed,
            area_tol_rel=area_tol_rel,
            allow_junctions=true,
            check_contacts=false,
        )
    end
    cache = _build_efie_cache(
        mesh, rwg, k;
        quad_order=quad_order,
        eta0=eta0,
        max_cache_bytes=max_cache_bytes,
        max_adjacency_pairs=max_adjacency_pairs)
    return MatrixFreeEFIEOperator{ComplexF64,typeof(cache)}(cache)
end

"""
    matrixfree_efie_adjoint_operator(A)

Return matrix-free adjoint operator `Aᴴ` for Krylov adjoint solves.
"""
matrixfree_efie_adjoint_operator(A::MatrixFreeEFIEOperator) = adjoint(A)
