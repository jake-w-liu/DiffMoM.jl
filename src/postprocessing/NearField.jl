# NearField.jl — Scattered electric near-field evaluation
#
# Evaluates the scattered electric field E_sca(r) from solved RWG current
# coefficients at arbitrary observation points using the mixed-potential form:
#
#   E_sca(r) = -i k eta0 ∫_Γ J(r') G(r,r') dS'
#              -i (eta0 / k) ∫_Γ (∇'·J(r')) ∇G(r,r') dS'
#
# This is consistent with the package's exp(+iωt) convention and the EFIE
# assembly sign convention after Galerkin testing.

export compute_nearfield, compute_nearfield_h, compute_total_field

const _DEFAULT_MAX_NEARFIELD_WORK_BYTES = 512 * 1024 * 1024
const _DEFAULT_MAX_NEARFIELD_INTERACTION_TERMS = 200_000_000
const _DEFAULT_MAX_NEARFIELD_EXACT_WORK = 20_000_000
# Bits that keep every digit of a sum over the whole range of Float64, and bits for a
# finite sum that only cancels, as on a symmetry axis.
const _NEARFIELD_EXACT_PRECISION = 8704
const _NEARFIELD_CANCELLATION_PRECISION = 256
const _NEARFIELD_TOTAL_CANCELLATION_THRESHOLD = sqrt(eps(Float64))
# Triangles closer than this many triangle sizes have their static kernels
# integrated in closed form. Beyond it the product rule is accurate.
const _NEARFIELD_STATIC_ZONE = 4

# sqrt(2A) for ordinary triangles. The rule must also resolve 1/R along a long
# thin triangle, whose area says nothing about its length.
@inline _nearfield_triangle_size(area::Float64, V1::Vec3, V2::Vec3, V3::Vec3) =
    max(sqrt(area) * sqrt(2.0),
        max(norm(V2 - V1), norm(V3 - V2), norm(V1 - V3)) / sqrt(2.0))

# The vertices of a triangle and a sphere that encloses it.
struct _NearfieldTriangle
    V1::Vec3
    V2::Vec3
    V3::Vec3
    center::Vec3
    radius::Float64
end

function _nearfield_triangles(mesh::TriMesh)
    return map(1:ntriangles(mesh)) do t
        V1 = _mesh_vertex(mesh, mesh.tri[1, t])
        V2 = _mesh_vertex(mesh, mesh.tri[2, t])
        V3 = _mesh_vertex(mesh, mesh.tri[3, t])
        center = V1 / 3 + V2 / 3 + V3 / 3
        radius = max(norm(V1 - center), norm(V2 - center), norm(V3 - center))
        _NearfieldTriangle(V1, V2, V3, center, radius)
    end
end

_nearfield_triangle_sizes(triangles::Vector{_NearfieldTriangle}, areas::Vector{Float64}) =
    [_nearfield_triangle_size(area, triangle.V1, triangle.V2, triangle.V3)
     for (triangle, area) in zip(triangles, areas)]

# Whether `p` is certainly farther than `distance` from the triangle. This settles most
# triangles at a fraction of the cost of the exact distance. Squares outside the
# number range decide nothing.
@inline function _nearfield_beyond(
        p::Vec3, triangle::_NearfieldTriangle, distance::Float64)
    offset = p - triangle.center
    reach = (1 + 1e-12) * (triangle.radius + distance)
    return 1e-280 < reach^2 < dot(offset, offset)
end

@inline function _in_static_zone(
        p::Vec3, triangle::_NearfieldTriangle, size::Float64)
    zone = _NEARFIELD_STATIC_ZONE * size
    return !_nearfield_beyond(p, triangle, zone) && _point_triangle_distance(
        p, triangle.V1, triangle.V2, triangle.V3) < zone
end

# The kernel is (1/R - ik - k²R/2 + ...)/4π. The gradient of its third term
# keeps unit direction (r - r')/R, which jumps at the observation point, so it
# is integrated in closed form as well. This pays on triangles smaller than
# 1/|k|. On larger ones the expansion is no longer dominated by its first terms.
@inline _nearfield_second_order(k, size::Float64) = abs(k) * size < 1

# In a strongly lossy medium the wave decays within a triangle. The kernel without its
# static part is not smooth then, and farther away both parts are much larger than the
# field. The closed forms cover the whole wave for such triangles.
@inline _nearfield_whole_wave(k, size::Float64) = _decays_on_panel(k, size^2 / 2)

# ∫ G dS', ∫ (r' - r'_*) G dS' and ∇_r ∫ G dS' over a triangle, with the projection r'_*
# of the point `p` onto its plane.
function _nearfield_wave_integrals(p::Vec3, V1::Vec3, V2::Vec3, V3::Vec3, k)
    potential, moment, _ = _decaying_source_integrals(p, V1, V2, V3, k)
    gradient = _wave_source_gradient(V1 - p, V2 - p, V3 - p, ComplexF64(k))
    return potential / 4π, moment / 4π, gradient / 4π
end

@inline function _nearfield_quadrature_count(quad_order::Int)
    quad_order == 1 && return 1
    quad_order == 3 && return 3
    quad_order == 4 && return 4
    quad_order == 7 && return 7
    throw(ArgumentError(
        "compute_nearfield: unsupported quadrature order $quad_order; " *
        "use 1, 3, 4, or 7"))
end

function _nearfield_work_bytes(
        triangle_count::Int,
        basis_count::Int,
        observation_count::Int,
        quadrature_count::Int)
    total = BigInt(0)
    # Output field and the owned observation snapshot.
    total += BigInt(
        3sizeof(ComplexF64) + sizeof(Vec3) + sizeof(Bool)) *
        observation_count
    # Per-triangle quadrature points, current samples, affine current values,
    # scalar samples, geometry caches, and the top-level vector references.
    total += BigInt(
        quadrature_count * (sizeof(Vec3) + sizeof(CVec3)) +
        3sizeof(CVec3) + sizeof(Float64) + sizeof(ComplexF64) +
        sizeof(_NearfieldTriangle) + sizeof(Float64) + sizeof(Vector{Vec3}) +
        sizeof(Vector{Int}),
    ) * triangle_count
    # Every RWG belongs to two triangle adjacency lists.  Include their stored
    # integer payload; object headers and allocator bookkeeping are excluded.
    total += BigInt(2sizeof(Int)) * basis_count
    # Reused component-magnitude bounds for cancellation detection while one
    # triangle's quadrature, vertex, and divergence currents are accumulated.
    total += BigInt(quadrature_count + 3) * sizeof(CVec3) +
             sizeof(ComplexF64)
    total <= typemax(Int) ||
        throw(ArgumentError("near-field raw-workspace estimate overflows Int"))
    return Int(total)
end

function _preflight_nearfield_work(
        triangle_count::Int,
        basis_count::Int,
        observation_count::Int,
        quadrature_count::Int,
        max_work_bytes::Integer,
        max_interaction_terms::Integer)
    work_bytes = _nearfield_work_bytes(
        triangle_count, basis_count, observation_count, quadrature_count)
    _enforce_payload_limit(
        work_bytes, max_work_bytes,
        "near-field output and workspace", "max_work_bytes")
    term_limit = _validated_resource_limit(
        "max_interaction_terms", max_interaction_terms)
    terms = BigInt(triangle_count) * observation_count * quadrature_count
    terms <= term_limit ||
        throw(ArgumentError(
            "near-field evaluation requires $terms triangle-quadrature " *
            "interaction terms, exceeding max_interaction_terms=$term_limit"))
    return work_bytes, Int(terms)
end

@inline function _nearfield_exact_point_work(
        nonzero_current_count::Int, quadrature_count::Int)
    # Each current has two triangle sides.  Charge every surface quadrature
    # value plus the two analytical terms used by the near-surface branch,
    # even when the observation takes the cheaper far-field branch.
    units = BigInt(2) * nonzero_current_count * (quadrature_count + 2)
    return units * _NEARFIELD_EXACT_PRECISION
end

@inline function _nearfield_exact_triangle_data_work(
        basis_count::Int, quadrature_count::Int)
    units = BigInt(basis_count) * (quadrature_count + 4)
    return units * _NEARFIELD_EXACT_PRECISION
end

@inline function _nearfield_total_reduction_requires_exact(
        total::CVec3, scattered::CVec3, incident::CVec3)
    @inbounds for component in 1:3
        combined = total[component]
        scattered_component = scattered[component]
        incident_component = incident[component]
        if !(isfinite(combined) && isfinite(scattered_component) &&
             isfinite(incident_component))
            return true
        end
        magnitude = abs(scattered_component) + abs(incident_component)
        isfinite(magnitude) || return true
        if !iszero(magnitude) &&
           abs(combined) <=
               _NEARFIELD_TOTAL_CANCELLATION_THRESHOLD * magnitude
            return true
        end
    end
    return false
end

@inline function _point_triangle_distance(p::Vec3, a::Vec3, b::Vec3, c::Vec3)
    ab_raw = b - a
    ac_raw = c - a
    ap_raw = p - a
    bp_raw = p - b
    cp_raw = p - c
    scale = max(
        maximum(abs, ab_raw), maximum(abs, ac_raw),
        maximum(abs, ap_raw), maximum(abs, bp_raw),
        maximum(abs, cp_raw))
    isfinite(scale) && scale > 0.0 ||
        throw(ArgumentError(
            "point-triangle distance geometry has no finite nonzero scale"))
    ab = ab_raw / scale
    ac = ac_raw / scale
    ap = ap_raw / scale
    d1 = dot(ab, ap)
    d2 = dot(ac, ap)
    if d1 <= 0.0 && d2 <= 0.0
        return scale * norm(ap)
    end

    bp = bp_raw / scale
    d3 = dot(ab, bp)
    d4 = dot(ac, bp)
    if d3 >= 0.0 && d4 <= d3
        return scale * norm(bp)
    end

    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0
        v = d1 / (d1 - d3)
        return scale * norm(ap - v * ab)
    end

    cp = cp_raw / scale
    d5 = dot(ab, cp)
    d6 = dot(ac, cp)
    if d6 >= 0.0 && d5 <= d6
        return scale * norm(cp)
    end

    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0
        w = d2 / (d2 - d6)
        return scale * norm(ap - w * ac)
    end

    va = d3 * d6 - d5 * d4
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        return scale * norm(bp - w * (ac - ab))
    end

    denom = 1.0 / (va + vb + vc)
    v = vb * denom
    w = vc * denom
    distance = scale * norm(ap - v * ab - w * ac)
    isfinite(distance) ||
        throw(OverflowError(
            "point-triangle distance is outside the Float64 range"))
    return distance
end

function _surface_distance(triangles::Vector{_NearfieldTriangle}, p::Vec3)
    dmin = Inf
    for triangle in triangles
        _nearfield_beyond(p, triangle, dmin) && continue
        d = _point_triangle_distance(p, triangle.V1, triangle.V2, triangle.V3)
        dmin = min(dmin, d)
    end
    return dmin
end

@inline _nearfield_exact_subtract(first, second) =
    ntuple(component -> first[component] - second[component], 3)

@inline _nearfield_exact_dot(first, second) =
    first[1] * second[1] + first[2] * second[2] +
    first[3] * second[3]

@inline _nearfield_exact_cross(first, second) = (
    first[2] * second[3] - first[3] * second[2],
    first[3] * second[1] - first[1] * second[3],
    first[1] * second[2] - first[2] * second[1],
)

@inline function _nearfield_point_segment_within_exact(
        point, first, second, tolerance_squared)
    edge = _nearfield_exact_subtract(second, first)
    offset = _nearfield_exact_subtract(point, first)
    edge_squared = _nearfield_exact_dot(edge, edge)
    iszero(edge_squared) &&
        return _nearfield_exact_dot(offset, offset) <= tolerance_squared

    projection = _nearfield_exact_dot(offset, edge)
    projection <= 0 &&
        return _nearfield_exact_dot(offset, offset) <= tolerance_squared
    if projection >= edge_squared
        endpoint_offset = _nearfield_exact_subtract(point, second)
        return _nearfield_exact_dot(endpoint_offset, endpoint_offset) <=
               tolerance_squared
    end

    # Compare the squared point-to-line distance without dividing by the
    # rational segment parameter.
    residual_numerator = ntuple(component ->
        offset[component] * edge_squared -
        edge[component] * projection, 3)
    return _nearfield_exact_dot(
               residual_numerator, residual_numerator) <=
           tolerance_squared * edge_squared * edge_squared
end

function _nearfield_point_triangle_within_exact(
        point, first, second, third, tolerance_squared)
    edge_ab = _nearfield_exact_subtract(second, first)
    edge_ac = _nearfield_exact_subtract(third, first)
    point_offset = _nearfield_exact_subtract(point, first)
    normal = _nearfield_exact_cross(edge_ab, edge_ac)
    normal_squared = _nearfield_exact_dot(normal, normal)

    # When the orthogonal plane projection lies inside a nondegenerate
    # triangle, its plane distance is the global minimum. All remaining
    # closest points lie on one of the three closed edges.
    if normal_squared > 0
        d00 = _nearfield_exact_dot(edge_ab, edge_ab)
        d01 = _nearfield_exact_dot(edge_ab, edge_ac)
        d11 = _nearfield_exact_dot(edge_ac, edge_ac)
        d20 = _nearfield_exact_dot(point_offset, edge_ab)
        d21 = _nearfield_exact_dot(point_offset, edge_ac)
        denominator = d00 * d11 - d01 * d01
        coordinate_b = d11 * d20 - d01 * d21
        coordinate_c = d00 * d21 - d01 * d20
        if coordinate_b >= 0 && coordinate_c >= 0 &&
           coordinate_b + coordinate_c <= denominator
            plane_numerator = _nearfield_exact_dot(point_offset, normal)
            plane_numerator * plane_numerator <=
                tolerance_squared * normal_squared && return true
        end
    end

    return _nearfield_point_segment_within_exact(
               point, first, second, tolerance_squared) ||
           _nearfield_point_segment_within_exact(
               point, second, third, tolerance_squared) ||
           _nearfield_point_segment_within_exact(
               point, third, first, tolerance_squared)
end

@noinline function _surface_within_tolerance_exact(
        mesh::TriMesh, point::Vec3, tolerance::Float64)
    point_exact = ntuple(
        component -> Rational{BigInt}(point[component]), 3)
    tolerance_exact = Rational{BigInt}(tolerance)
    tolerance_squared = tolerance_exact * tolerance_exact
    @inbounds for triangle in 1:ntriangles(mesh)
        first = ntuple(component -> Rational{BigInt}(
            mesh.xyz[component, mesh.tri[1, triangle]]), 3)
        second = ntuple(component -> Rational{BigInt}(
            mesh.xyz[component, mesh.tri[2, triangle]]), 3)
        third = ntuple(component -> Rational{BigInt}(
            mesh.xyz[component, mesh.tri[3, triangle]]), 3)
        _nearfield_point_triangle_within_exact(
            point_exact, first, second, third, tolerance_squared) &&
            return true
    end
    return false
end

@inline function _surface_within_tolerance(
        mesh::TriMesh, triangles::Vector{_NearfieldTriangle},
        point::Vec3, tolerance::Float64)
    distance = _surface_distance(triangles, point)
    isfinite(distance) || return false, distance
    scale = max(distance, tolerance)
    uncertainty = 64 * eps(scale)
    separation = abs(distance - tolerance)
    if isfinite(uncertainty) && separation > uncertainty
        return distance <= tolerance, distance
    end
    return _surface_within_tolerance_exact(mesh, point, tolerance), distance
end

@inline function _default_nearfield_surface_tol(mesh::TriMesh)
    diagonal = _bbox_diagonal(mesh)
    tolerance = 1e-10 * diagonal
    if iszero(tolerance) && diagonal > 0.0
        return nextfloat(0.0)
    end
    return tolerance
end

function _collect_observation_points(points::Vector{Vec3})
    return points
end

function _collect_observation_points(points::AbstractVector{<:Vec3})
    return collect(points)
end

function _preflight_observation_snapshot(
        observation_count::Int, max_work_bytes::Integer)
    snapshot_bytes = _checked_array_payload_bytes(
        Vec3, observation_count; label="near-field observation snapshot")
    _enforce_payload_limit(
        snapshot_bytes, max_work_bytes,
        "near-field observation snapshot", "max_work_bytes")
    return nothing
end

function _collect_observation_points(points::AbstractMatrix{<:Real})
    size(points, 1) == 3 ||
        throw(DimensionMismatch("Observation-point matrix must have size (3, Nobs), got $(size(points))."))
    Nobs = size(points, 2)
    obs = Vector{Vec3}(undef, Nobs)
    @inbounds for i in 1:Nobs
        obs[i] = Vec3(points[1, i], points[2, i], points[3, i])
    end
    return obs
end


function _prepare_nearfield_observations(
        observation_points::AbstractVector{<:Vec3},
        max_work_bytes::Integer)
    _preflight_observation_snapshot(
        length(observation_points), max_work_bytes)
    return _collect_observation_points(observation_points)
end

function _prepare_nearfield_observations(
        observation_points::AbstractMatrix{<:Real},
        max_work_bytes::Integer)
    size(observation_points, 1) == 3 ||
        throw(DimensionMismatch(
            "Observation-point matrix must have size (3, Nobs), got " *
            "$(size(observation_points))."))
    _preflight_observation_snapshot(
        size(observation_points, 2), max_work_bytes)
    return _collect_observation_points(observation_points)
end

@inline function _nearfield_add_product_bound(
        bound::ComplexF64, first::Number, second::Number)
    real_magnitude, imag_magnitude =
        _local_mass_product_component_bounds(first, second)
    return ComplexF64(
        real(bound) + real_magnitude,
        imag(bound) + imag_magnitude,
    )
end

@inline function _nearfield_reduction_requires_exact(
        value::ComplexF64, bound::ComplexF64, term_count::Int)
    return !isfinite(real(bound)) || !isfinite(imag(bound)) ||
           _matrixfree_complex_reduction_requires_exact(
               value, real(bound), imag(bound), term_count)
end

@inline function _nearfield_accumulate_product(
        total::ComplexF64,
        bound::ComplexF64,
        first::Number,
        second::Number,
        third::Number)
    product = ComplexF64(first * second * third)
    real_magnitude, imag_magnitude =
        _local_mass_product_component_bounds(first, second, third)
    updated_bound = ComplexF64(
        real(bound) + real_magnitude,
        imag(bound) + imag_magnitude,
    )
    return total + product, updated_bound
end

@inline function _nearfield_accumulate_vector_product(
        totals::CVec3,
        bounds::CVec3,
        first::Number,
        second::SVector{3,<:Number},
        third::Number)
    states = ntuple(component ->
        _nearfield_accumulate_product(
            totals[component],
            bounds[component],
            first,
            second[component],
            third,
        ), 3)
    return CVec3(ntuple(component -> states[component][1], 3)),
           CVec3(ntuple(component -> states[component][2], 3))
end

@inline function _nearfield_accumulate_scalar_vector_product(
        totals::CVec3,
        bounds::CVec3,
        first::Number,
        second::Number,
        third::Number,
        vector::SVector{3,<:Number})
    scalar = first * second * third
    scalar_real_magnitude, scalar_imag_magnitude =
        _local_mass_product_component_bounds(first, second, third)
    products = ntuple(component -> scalar * vector[component], 3)
    updated_totals = CVec3(ntuple(component ->
        totals[component] + products[component], 3))
    updated_bounds = CVec3(ntuple(component -> begin
        vector_real = abs(Float64(real(vector[component])))
        vector_imag = abs(Float64(imag(vector[component])))
        real_magnitude =
            scalar_real_magnitude * vector_real +
            scalar_imag_magnitude * vector_imag
        imag_magnitude =
            scalar_real_magnitude * vector_imag +
            scalar_imag_magnitude * vector_real
        ComplexF64(
            real(bounds[component]) + real_magnitude,
            imag(bounds[component]) + imag_magnitude,
        )
    end, 3))
    return updated_totals, updated_bounds
end

# A sum whose terms cancel to rounding level is repeated in high precision as
# far as the work limit permits. Beyond the limit its double-precision value
# stays. That value is off by a few units in the last place of the terms, which
# is also the effect of rounding the currents. A sum that overflows, or whose
# factors leave the safe exponent range, has no usable double-precision value.
# Work that is `required` for this reason must fit into the limit.
function _reserve_nearfield_exact_work!(
        used::Base.RefValue{BigInt},
        amount::BigInt,
        limit::Int,
        context::AbstractString;
        required::Bool)
    next_used = used[] + amount
    if next_used <= limit
        used[] = next_used
        return true
    end
    required &&
        throw(ArgumentError(
            "$context exact retries require $next_used " *
            "precision-weighted terms, exceeding max_exact_work=$limit"))
    return false
end

# Replace the fields at the marked points by their high-precision values.
function _retry_nearfield_points!(
        evaluate::F,
        E::Matrix{ComplexF64},
        retry::Vector{Bool},
        required::Vector{Bool},
        point_work::BigInt,
        used::Base.RefValue{BigInt},
        limit::Int,
        context::AbstractString) where {F}
    for unavoidable in (true, false)
        points = findall(i -> retry[i] && required[i] == unavoidable,
                         eachindex(retry))
        isempty(points) && continue
        _reserve_nearfield_exact_work!(
            used, length(points) * point_work, limit, context;
            required=unavoidable) || continue
        for i in points
            field = evaluate(i)
            E[1, i] = field[1]
            E[2, i] = field[2]
            E[3, i] = field[3]
        end
    end
    return E
end

# Currents and divergence of triangle `t`, summed in high precision over the
# functions `bases` that it carries.
function _nearfield_triangle_data_exact!(
        J_samples::Matrix{CVec3},
        J_verts::Matrix{CVec3},
        div_samples::Vector{ComplexF64},
        mesh::TriMesh,
        rwg::RWGData,
        I_coeffs::AbstractVector{<:Number},
        points::Vector{Vec3},
        bases::Vector{Int},
        t::Int)
    setprecision(BigFloat, _NEARFIELD_EXACT_PRECISION) do
        complex_big = Complex{BigFloat}
        function current(r::Vec3, index::Int, label::AbstractString)
            return CVec3(ntuple(component -> begin
                total = zero(complex_big)
                for n in bases
                    basis_value = eval_rwg(rwg, n, r, t)
                    total += complex_big(ComplexF64(I_coeffs[n])) *
                             complex_big(basis_value[component])
                end
                _local_mass_convert_bigfloat(
                    ComplexF64, total, label, (t, index, component))
            end, 3))
        end
        for q in eachindex(points)
            J_samples[q, t] = current(
                points[q], q, "near-field triangle current sample")
        end
        for i in 1:3
            J_verts[i, t] = current(
                _mesh_vertex(mesh, mesh.tri[i, t]), i,
                "near-field triangle vertex current")
        end
        divergence = zero(complex_big)
        for n in bases
            divergence += complex_big(ComplexF64(I_coeffs[n])) *
                          complex_big(div_rwg(rwg, n, t))
        end
        div_samples[t] = _local_mass_convert_bigfloat(
            ComplexF64, divergence, "near-field triangle divergence", t)
    end
    return nothing
end

function _precompute_nearfield_triangle_data(mesh::TriMesh, rwg::RWGData,
                                             I_coeffs::AbstractVector{<:Number},
                                             xi::Vector{<:SVector{2}};
                                             max_exact_work::Integer=
                                                 _DEFAULT_MAX_NEARFIELD_EXACT_WORK,
                                             exact_work_used::Base.RefValue{BigInt}=
                                                 Ref(BigInt(0)))
    Nt = ntriangles(mesh)
    Nq = length(xi)
    N = rwg.nedges
    exact_limit = _validated_resource_limit(
        "max_exact_work", max_exact_work)

    quad_pts = Vector{Vector{Vec3}}(undef, Nt)
    areas = Vector{Float64}(undef, Nt)
    tri_to_basis = [Int[] for _ in 1:Nt]

    @inbounds for n in 1:N
        push!(tri_to_basis[rwg.tplus[n]], n)
        push!(tri_to_basis[rwg.tminus[n]], n)
    end

    # Flat matrix avoids per-triangle Vector{CVec3} heap allocations
    J_samples = zeros(CVec3, Nq, Nt)
    div_samples = Vector{ComplexF64}(undef, Nt)

    # Vertex values of the surface current J(r') on each triangle.  Because the
    # RWG current is affine on a flat triangle, storing the three vertex values
    # lets us reconstruct J at ANY point (e.g. the near-singular projection
    # point) exactly via barycentric interpolation — needed by the
    # singularity-subtracted near-field branch.
    J_verts = Matrix{CVec3}(undef, 3, Nt)
    J_sample_bounds = zeros(CVec3, Nq)
    J_vertex_bounds = zeros(CVec3, 3)
    overflowed_triangles = Int[]
    cancelled_triangles = Int[]

    @inbounds for t in 1:Nt
        quad_pts[t] = tri_quad_points(mesh, t, xi)
        areas[t] = triangle_area(mesh, t)
        v1 = _mesh_vertex(mesh, mesh.tri[1, t])
        v2 = _mesh_vertex(mesh, mesh.tri[2, t])
        v3 = _mesh_vertex(mesh, mesh.tri[3, t])
        Jv1 = zero(CVec3); Jv2 = zero(CVec3); Jv3 = zero(CVec3)
        divt = 0.0 + 0im
        fill!(J_sample_bounds, zero(CVec3))
        fill!(J_vertex_bounds, zero(CVec3))
        div_bound = zero(ComplexF64)

        for n in tri_to_basis[t]
            In = ComplexF64(I_coeffs[n])
            divergence = div_rwg(rwg, n, t)
            divt += In * divergence
            div_bound = _nearfield_add_product_bound(
                div_bound, In, divergence)
            for q in 1:Nq
                basis_value = eval_rwg(rwg, n, quad_pts[t][q], t)
                J_samples[q, t] += In * basis_value
                J_sample_bounds[q] = CVec3(ntuple(component ->
                    _nearfield_add_product_bound(
                        J_sample_bounds[q][component],
                        In,
                        basis_value[component],
                    ), 3))
            end
            for (vertex_index, vertex) in enumerate((v1, v2, v3))
                basis_value = eval_rwg(rwg, n, vertex, t)
                contribution = In * basis_value
                if vertex_index == 1
                    Jv1 += contribution
                elseif vertex_index == 2
                    Jv2 += contribution
                else
                    Jv3 += contribution
                end
                J_vertex_bounds[vertex_index] = CVec3(ntuple(component ->
                    _nearfield_add_product_bound(
                        J_vertex_bounds[vertex_index][component],
                        In,
                        basis_value[component],
                    ), 3))
            end
        end

        basis_term_count = length(tri_to_basis[t])
        requires_exact = _nearfield_reduction_requires_exact(
            divt, div_bound, basis_term_count)
        for q in 1:Nq, component in 1:3
            requires_exact |= _nearfield_reduction_requires_exact(
                J_samples[q, t][component],
                J_sample_bounds[q][component],
                basis_term_count,
            )
        end
        vertex_values = (Jv1, Jv2, Jv3)
        for vertex_index in 1:3, component in 1:3
            requires_exact |= _nearfield_reduction_requires_exact(
                vertex_values[vertex_index][component],
                J_vertex_bounds[vertex_index][component],
                basis_term_count,
            )
        end

        if requires_exact
            usable = isfinite(divt) && isfinite(div_bound) &&
                all(q -> all(isfinite, J_samples[q, t]) &&
                         all(isfinite, J_sample_bounds[q]), 1:Nq) &&
                all(i -> all(isfinite, vertex_values[i]) &&
                         all(isfinite, J_vertex_bounds[i]), 1:3)
            push!(usable ? cancelled_triangles : overflowed_triangles, t)
        end

        J_verts[1, t] = Jv1
        J_verts[2, t] = Jv2
        J_verts[3, t] = Jv3
        div_samples[t] = divt
    end

    for (triangles, required) in ((overflowed_triangles, true),
                                  (cancelled_triangles, false))
        isempty(triangles) && continue
        work = sum(t -> _nearfield_exact_triangle_data_work(
            length(tri_to_basis[t]), Nq), triangles)
        _reserve_nearfield_exact_work!(
            exact_work_used, work, exact_limit,
            "compute_nearfield preprocessing"; required=required) || continue
        for t in triangles
            _nearfield_triangle_data_exact!(
                J_samples, J_verts, div_samples, mesh, rwg, I_coeffs,
                quad_pts[t], tri_to_basis[t], t)
        end
    end

    return quad_pts, areas, J_samples, div_samples, J_verts
end

# Reconstruct the (affine) RWG current J at point `r` on triangle `t` from its
# three precomputed vertex values, using barycentric interpolation.  Exact for
# the linear RWG basis.  Used for the near-singular leading-term evaluation.
@inline function _eval_J_affine(J_verts::AbstractMatrix{CVec3}, t::Int,
                                r::Vec3, V1::Vec3, V2::Vec3, V3::Vec3)
    e1 = V2 - V1
    e2 = V3 - V1
    rp = r - V1
    scale = max(maximum(abs, e1), maximum(abs, e2), maximum(abs, rp))
    isfinite(scale) && scale > 0.0 || return J_verts[1, t]
    e1 /= scale
    e2 /= scale
    rp /= scale
    cross_edges = cross(e1, e2)
    drop_axis = argmax(abs.(cross_edges))
    first_axis, second_axis = drop_axis == 1 ? (2, 3) :
                              drop_axis == 2 ? (1, 3) : (1, 2)
    denominator = e1[first_axis] * e2[second_axis] -
                  e1[second_axis] * e2[first_axis]
    if !(isfinite(denominator) && !iszero(denominator))
        return setprecision(BigFloat, 4352) do
            e1a = BigFloat(V2[first_axis]) - BigFloat(V1[first_axis])
            e1b = BigFloat(V2[second_axis]) - BigFloat(V1[second_axis])
            e2a = BigFloat(V3[first_axis]) - BigFloat(V1[first_axis])
            e2b = BigFloat(V3[second_axis]) - BigFloat(V1[second_axis])
            rpa = BigFloat(r[first_axis]) - BigFloat(V1[first_axis])
            rpb = BigFloat(r[second_axis]) - BigFloat(V1[second_axis])
            determinant = e1a * e2b - e1b * e2a
            iszero(determinant) && return J_verts[1, t]
            lam2_big = (rpa * e2b - rpb * e2a) / determinant
            lam3_big = (e1a * rpb - e1b * rpa) / determinant
            lam1_big = 1 - lam2_big - lam3_big
            ComplexF64(lam1_big) * J_verts[1, t] +
            ComplexF64(lam2_big) * J_verts[2, t] +
            ComplexF64(lam3_big) * J_verts[3, t]
        end
    end
    lam2 = (rp[first_axis] * e2[second_axis] -
            rp[second_axis] * e2[first_axis]) / denominator
    lam3 = (e1[first_axis] * rp[second_axis] -
            e1[second_axis] * rp[first_axis]) / denominator
    lam1 = 1.0 - lam2 - lam3                     # weight of V1
    return lam1 * J_verts[1, t] + lam2 * J_verts[2, t] + lam3 * J_verts[3, t]
end

@noinline function _nearfield_weighted_green_exact(
    observation::Vec3,
    source::Vec3,
    k,
    area::Float64,
    quadrature_weight::Float64,
)
    return setprecision(BigFloat, _GREEN_FALLBACK_PRECISION) do
        dx = BigFloat(observation[1]) - BigFloat(source[1])
        dy = BigFloat(observation[2]) - BigFloat(source[2])
        dz = BigFloat(observation[3]) - BigFloat(source[3])
        distance = sqrt(dx * dx + dy * dy + dz * dz)
        iszero(distance) && return 0.0 + 0.0im
        phase_rate = Complex{BigFloat}(
            BigFloat(imag(k)), -BigFloat(real(k)))
        surface_weight =
            2 * BigFloat(area) * BigFloat(quadrature_weight)
        value = ComplexF64(
            surface_weight * exp(phase_rate * distance) /
            (4 * BigFloat(π) * distance))
        isfinite(value) ||
            throw(OverflowError(
                "weighted near-field Green function is outside the " *
                "ComplexF64 range"))
        return value
    end
end

@inline function _nearfield_weighted_green(
    observation::Vec3,
    source::Vec3,
    k,
    area::Float64,
    quadrature_weight::Float64,
)
    surface_weight = area * (2 * quadrature_weight)
    green = _greens_unchecked(observation, source, k)
    value = surface_weight * green
    if isfinite(value) &&
       !(iszero(value) && !iszero(area) &&
         !iszero(quadrature_weight) && !iszero(green))
        return value
    end
    return _nearfield_weighted_green_exact(
        observation, source, k, area, quadrature_weight)
end

@noinline function _nearfield_weighted_smooth_green_exact(
    observation::Vec3,
    source::Vec3,
    k,
    area::Float64,
    quadrature_weight::Float64,
)
    return setprecision(BigFloat, _GREEN_FALLBACK_PRECISION) do
        dx = BigFloat(observation[1]) - BigFloat(source[1])
        dy = BigFloat(observation[2]) - BigFloat(source[2])
        dz = BigFloat(observation[3]) - BigFloat(source[3])
        distance = sqrt(dx * dx + dy * dy + dz * dz)
        phase_rate = Complex{BigFloat}(
            BigFloat(imag(k)), -BigFloat(real(k)))
        surface_weight =
            2 * BigFloat(area) * BigFloat(quadrature_weight)
        value = if iszero(distance)
            ComplexF64(surface_weight * phase_rate / (4 * BigFloat(π)))
        else
            ComplexF64(
                surface_weight * expm1(phase_rate * distance) /
                (4 * BigFloat(π) * distance))
        end
        isfinite(value) ||
            throw(OverflowError(
                "weighted smooth near-field Green function is outside " *
                "the ComplexF64 range"))
        return value
    end
end

@inline function _nearfield_weighted_smooth_green(
    observation::Vec3,
    source::Vec3,
    k,
    area::Float64,
    quadrature_weight::Float64,
)
    surface_weight = area * (2 * quadrature_weight)
    green = _greens_smooth_unchecked(observation, source, k)
    value = surface_weight * green
    if isfinite(value) &&
       !(iszero(value) && !iszero(area) &&
         !iszero(quadrature_weight) && !iszero(green))
        return value
    end
    return _nearfield_weighted_smooth_green_exact(
        observation, source, k, area, quadrature_weight)
end

@noinline function _nearfield_weighted_grad_green_exact(
    observation::Vec3,
    source::Vec3,
    k,
    area::Float64,
    quadrature_weight::Float64,
)
    return setprecision(BigFloat, _GREEN_FALLBACK_PRECISION) do
        dx = BigFloat(observation[1]) - BigFloat(source[1])
        dy = BigFloat(observation[2]) - BigFloat(source[2])
        dz = BigFloat(observation[3]) - BigFloat(source[3])
        distance = sqrt(dx * dx + dy * dy + dz * dz)
        if iszero(distance)
            return CVec3(0.0 + 0.0im, 0.0 + 0.0im, 0.0 + 0.0im)
        end
        phase_rate = Complex{BigFloat}(
            BigFloat(imag(k)), -BigFloat(real(k)))
        phase_argument = phase_rate * distance
        surface_weight =
            2 * BigFloat(area) * BigFloat(quadrature_weight)
        radial_factor = surface_weight * exp(phase_argument) *
                        (phase_argument - one(phase_argument)) /
                        (4 * BigFloat(π) * distance * distance)
        zero_value = zero(phase_argument)
        value = CVec3(
            ComplexF64(iszero(dx) ? zero_value :
                       radial_factor * (dx / distance)),
            ComplexF64(iszero(dy) ? zero_value :
                       radial_factor * (dy / distance)),
            ComplexF64(iszero(dz) ? zero_value :
                       radial_factor * (dz / distance)),
        )
        all(isfinite, value) ||
            throw(OverflowError(
                "weighted near-field Green-function gradient is outside " *
                "the ComplexF64 range"))
        return value
    end
end

@inline function _nearfield_weighted_grad_green(
    observation::Vec3,
    source::Vec3,
    k,
    area::Float64,
    quadrature_weight::Float64,
)
    surface_weight = area * (2 * quadrature_weight)
    gradient = _grad_greens_unchecked(observation, source, k)
    value = surface_weight * gradient
    input_weight_is_nonzero =
        !iszero(area) && !iszero(quadrature_weight)
    preserved_components =
        (!iszero(value[1]) || !input_weight_is_nonzero ||
         iszero(gradient[1])) &&
        (!iszero(value[2]) || !input_weight_is_nonzero ||
         iszero(gradient[2])) &&
        (!iszero(value[3]) || !input_weight_is_nonzero ||
         iszero(gradient[3]))
    if all(isfinite, value) && preserved_components
        return value
    end
    return _nearfield_weighted_grad_green_exact(
        observation, source, k, area, quadrature_weight)
end

@inline _nearfield_weighted_green_and_gradient(
        observation, source, k, area, quadrature_weight) =
    (_nearfield_weighted_green(observation, source, k, area, quadrature_weight),
     _nearfield_weighted_grad_green(observation, source, k, area, quadrature_weight))

# The same two values, bit for bit, with one distance, one set of range checks and, beyond
# small arguments, one exponential.
@inline function _nearfield_weighted_green_and_gradient(
        observation::Vec3, source::Vec3, k::_GreenFloatWavenumber,
        area::Float64, quadrature_weight::Float64)
    separation, distance = _green_float_geometry(observation, source)
    phase_argument = ComplexF64(imag(k), -real(k)) * distance
    surface_weight = area * (2 * quadrature_weight)
    # A wave that has nearly vanished can fall below the normal numbers when the
    # weight is applied. The separate functions keep its digits.
    if _green_float_component_requires_fallback(surface_weight) ||
       _green_float_requires_fallback(distance, k, phase_argument) ||
       real(phase_argument) < -400
        return _nearfield_weighted_green(
                   observation, source, k, area, quadrature_weight),
               _nearfield_weighted_grad_green(
                   observation, source, k, area, quadrature_weight)
    end
    exponential = _green_exponential(phase_argument)
    radial_factor = abs2(phase_argument) > 0.25 ?
        exponential * (phase_argument - one(phase_argument)) :
        _green_radial_exponential_factor(phase_argument)
    inverse = inv(distance)
    radial_scale = _INV_FOUR_PI * inverse * inverse * inverse
    return surface_weight * (exponential * (_INV_FOUR_PI / distance)),
           surface_weight * ((radial_factor * radial_scale) * separation)
end

@noinline function _nearfield_weighted_smooth_grad_green_exact(
    observation::Vec3,
    source::Vec3,
    k,
    area::Float64,
    quadrature_weight::Float64,
)
    return setprecision(BigFloat, _GREEN_FALLBACK_PRECISION) do
        dx = BigFloat(observation[1]) - BigFloat(source[1])
        dy = BigFloat(observation[2]) - BigFloat(source[2])
        dz = BigFloat(observation[3]) - BigFloat(source[3])
        distance = sqrt(dx * dx + dy * dy + dz * dz)
        if iszero(distance)
            return CVec3(0.0 + 0.0im, 0.0 + 0.0im, 0.0 + 0.0im)
        end
        phase_rate = Complex{BigFloat}(
            BigFloat(imag(k)), -BigFloat(real(k)))
        phase_argument = phase_rate * distance
        surface_weight =
            2 * BigFloat(area) * BigFloat(quadrature_weight)
        radial_factor = surface_weight * phase_rate * phase_rate /
                        (4 * BigFloat(π)) *
                        _green_smooth_radial_ratio(phase_argument)
        zero_value = zero(phase_argument)
        value = CVec3(
            ComplexF64(iszero(dx) ? zero_value :
                       radial_factor * (dx / distance)),
            ComplexF64(iszero(dy) ? zero_value :
                       radial_factor * (dy / distance)),
            ComplexF64(iszero(dz) ? zero_value :
                       radial_factor * (dz / distance)),
        )
        all(isfinite, value) ||
            throw(OverflowError(
                "weighted smooth near-field Green-function gradient is " *
                "outside the ComplexF64 range"))
        return value
    end
end

@inline function _nearfield_weighted_smooth_grad_green(
    observation::Vec3,
    source::Vec3,
    k,
    area::Float64,
    quadrature_weight::Float64,
)
    surface_weight = area * (2 * quadrature_weight)
    gradient = _grad_greens_smooth_unchecked(observation, source, k)
    value = surface_weight * gradient
    input_weight_is_nonzero =
        !iszero(area) && !iszero(quadrature_weight)
    preserved_components =
        (!iszero(value[1]) || !input_weight_is_nonzero ||
         iszero(gradient[1])) &&
        (!iszero(value[2]) || !input_weight_is_nonzero ||
         iszero(gradient[2])) &&
        (!iszero(value[3]) || !input_weight_is_nonzero ||
         iszero(gradient[3]))
    if all(isfinite, value) && preserved_components
        return value
    end
    return _nearfield_weighted_smooth_grad_green_exact(
        observation, source, k, area, quadrature_weight)
end

@noinline function _nearfield_static_moments_bigfloat(
        P::Vec3, V1::Vec3, V2::Vec3, V3::Vec3)
    return setprecision(
            BigFloat, _TRIANGLE_GEOMETRY_FALLBACK_PRECISION) do
        point, first, second, third, scale =
            _static_triangle_integral_big_geometry(P, V1, V2, V3)
        value, moment, _ = _analytical_integral_1overR_unchecked(
            (point - first) / scale, zero(point),
            (second - first) / scale, (third - first) / scale, Val(true))
        Float64(scale * value), Vec3(scale * moment), Float64(scale)
    end
end

# S = ∫ dS'/R over a triangle and ∫ (r' - r*) / R dS', where r* is the
# projection of P onto its plane. The second integral is the product of the
# returned vector and scale, which stays representable for extreme sizes.
@inline function _nearfield_static_moments(P::Vec3, V1::Vec3, V2::Vec3, V3::Vec3)
    geometry = _static_triangle_integral_fast_geometry(P, V1, V2, V3)
    geometry === nothing &&
        return _nearfield_static_moments_bigfloat(P, V1, V2, V3)
    scale = geometry.scale
    value, moment, _ = _analytical_integral_1overR_unchecked(
        (P - geometry.origin) / scale, zero(Vec3),
        (V2 - geometry.origin) / scale, (V3 - geometry.origin) / scale,
        Val(true))
    return scale * value, scale * moment, scale
end

# The part of a sampled gradient ∇G that belongs to -k²R/2, times the weight of
# the sample. The factors are grouped so that no product leaves the number range.
@inline function _nearfield_weighted_second_gradient(
        observation::Vec3, source::Vec3, ik::ComplexF64,
        area::Float64, quadrature_weight::Float64)
    separation = observation - source
    distance = hypot(separation[1], separation[2], separation[3])
    iszero(distance) && return zero(CVec3)
    return (quadrature_weight / (4π) * (ik * sqrt(area))^2) *
           CVec3(separation / distance)
end

# Closed form of the same part over the triangle. `S`, `moment` and `scale` come
# from `_nearfield_static_moments`, `height` is the distance from its plane.
@inline function _nearfield_second_gradient_integral(
        S, moment, scale, height::Float64, normal::Vec3, ik::ComplexF64)
    direction_integral = (height * S) * normal - scale * moment
    return (ik / (8π)) * (ik * direction_integral)
end

function _compute_nearfield_matrix(mesh::TriMesh, rwg::RWGData,
                                   I_coeffs::AbstractVector{<:Number},
                                   observation_points::Vector{Vec3}, k;
                                   quad_order::Int=3,
                                   eta0::Float64=376.730313668,
                                   check_surface::Bool=true,
                                   surface_tol::Union{Nothing,Float64}=nothing,
                                   max_work_bytes::Integer=
                                       _DEFAULT_MAX_NEARFIELD_WORK_BYTES,
                                   max_interaction_terms::Integer=
                                       _DEFAULT_MAX_NEARFIELD_INTERACTION_TERMS,
                                   max_exact_work::Integer=
                                       _DEFAULT_MAX_NEARFIELD_EXACT_WORK,
                                   exact_work_used::Base.RefValue{BigInt}=
                                       Ref(BigInt(0)),
                                   defer_exact_retries::Bool=false,
                                   exact_retry_output::Union{Nothing,Vector{Bool}}=
                                       nothing,
                                   exact_required_output::Union{Nothing,Vector{Bool}}=
                                       nothing)
    _validate_mesh_rwg_pair(mesh, rwg)
    length(I_coeffs) == rwg.nedges ||
        throw(DimensionMismatch("I_coeffs length $(length(I_coeffs)) != rwg.nedges=$(rwg.nedges)."))
    (isfinite(real(k)) && isfinite(imag(k)) && abs(k) > 0.0) ||
        throw(ArgumentError("compute_nearfield: k must be finite and nonzero, got $k."))
    (isfinite(eta0) && eta0 > 0.0) ||
        throw(ArgumentError(
            "compute_nearfield: eta0 must be finite and positive, got $eta0."))

    @inbounds for i in eachindex(I_coeffs)
        isfinite(I_coeffs[i]) ||
            throw(ArgumentError(
                "compute_nearfield: current coefficient $i must be finite, got $(I_coeffs[i])."))
    end
    @inbounds for i in eachindex(observation_points)
        p = observation_points[i]
        all(isfinite, p) ||
            throw(ArgumentError(
                "compute_nearfield: observation point $i must be finite, got $p."))
    end

    tol = isnothing(surface_tol) ? _default_nearfield_surface_tol(mesh) : surface_tol
    (isfinite(tol) && tol >= 0.0) ||
        throw(ArgumentError(
            "compute_nearfield: surface_tol must be finite and nonnegative, got $tol."))

    Nobs = length(observation_points)
    Nq = _nearfield_quadrature_count(quad_order)
    exact_limit = _validated_resource_limit(
        "max_exact_work", max_exact_work)
    _preflight_nearfield_work(
        ntriangles(mesh), rwg.nedges, Nobs, Nq,
        max_work_bytes, max_interaction_terms)
    Nobs == 0 && return zeros(ComplexF64, 3, 0)

    triangles = _nearfield_triangles(mesh)
    if check_surface
        for (i, p) in enumerate(observation_points)
            within_tolerance, d =
                _surface_within_tolerance(mesh, triangles, p, tol)
            if within_tolerance
                error(
                    "compute_nearfield does not support observation points on the surface " *
                    "or within surface_tol=$tol of it. Point $i has minimum distance $d."
                )
            end
        end
    end

    # Preserve the exact zero field without forming irrelevant mixed-scale
    # prefactors. Surface and input validation above still runs in full.
    all(iszero, I_coeffs) && return zeros(ComplexF64, 3, Nobs)

    effective_currents = I_coeffs
    effective_eta0 = eta0
    coupled_scaling_requires_exact =
        _source_scaling_extreme_value(k) ||
        _source_scaling_extreme_value(eta0) ||
        any(current ->
            _source_scaling_extreme_value(ComplexF64(current)), I_coeffs)
    pref_vec = -1im * k * effective_eta0
    pref_scl = -1im * effective_eta0 / k
    if !(isfinite(pref_vec) && isfinite(pref_scl))
        # Transfer an exact power of two from eta0 into every current.  Both
        # potential terms depend on eta0*I, so this leaves the physical field
        # unchanged while keeping the standalone prefactors representable.
        # The transfer is accepted only when every converted current survives
        # it exactly; otherwise a joint high-precision field kernel is needed
        # and this routine fails closed.
        shift = 0
        while shift < 2_150
            shift += 1
            candidate_eta0 = ldexp(eta0, -shift)
            iszero(candidate_eta0) && break
            candidate_vec = -1im * k * candidate_eta0
            candidate_scl = -1im * candidate_eta0 / k
            if isfinite(candidate_vec) && isfinite(candidate_scl)
                # This is the smallest scalar-feasible shift.  A larger
                # positive shift only increases every current magnitude, so
                # it cannot repair an overflow or an inexact round trip.
                representable = true
                @inbounds for index in eachindex(I_coeffs)
                    value = ComplexF64(I_coeffs[index])
                    real_scaled = ldexp(real(value), shift)
                    imag_scaled = ldexp(imag(value), shift)
                    if !isfinite(real_scaled) || !isfinite(imag_scaled) ||
                       ldexp(real_scaled, -shift) != real(value) ||
                       ldexp(imag_scaled, -shift) != imag(value)
                        representable = false
                        break
                    end
                end
                representable || break
                scaled = Vector{ComplexF64}(undef, length(I_coeffs))
                @inbounds for index in eachindex(I_coeffs)
                    value = ComplexF64(I_coeffs[index])
                    scaled[index] = ComplexF64(
                        ldexp(real(value), shift),
                        ldexp(imag(value), shift),
                    )
                end
                effective_currents = scaled
                effective_eta0 = candidate_eta0
                pref_vec = candidate_vec
                pref_scl = candidate_scl
                break
            end
        end
        (isfinite(pref_vec) && isfinite(pref_scl)) ||
            throw(OverflowError(
                "compute_nearfield cannot represent the coupled k, eta0, " *
                "and current scaling in ComplexF64"))
    end

    xi, wq = tri_quad_rule(quad_order)
    @assert length(wq) == Nq
    quad_pts, areas, J_samples, div_samples, J_verts =
        _precompute_nearfield_triangle_data(
            mesh,
            rwg,
            effective_currents,
            xi;
            max_exact_work=exact_limit,
            exact_work_used=exact_work_used,
        )

    Nt = ntriangles(mesh)
    sizes = _nearfield_triangle_sizes(triangles, areas)
    E = zeros(ComplexF64, 3, Nobs)
    exact_retry = exact_retry_output === nothing ?
        zeros(Bool, Nobs) : exact_retry_output
    length(exact_retry) == Nobs ||
        throw(DimensionMismatch(
            "near-field exact-retry output length $(length(exact_retry)) " *
            "must equal observation count $Nobs"))
    fill!(exact_retry, false)
    exact_required = exact_required_output === nothing ?
        zeros(Bool, Nobs) : exact_required_output
    length(exact_required) == Nobs ||
        throw(DimensionMismatch(
            "near-field exact-requirement output length " *
            "$(length(exact_required)) must equal observation count $Nobs"))
    fill!(exact_required, false)

    # At a distance d from a triangle of size h, a low-order rule integrates
    # ∇(1/R) with a relative error that falls only as a power of h/d. Triangles
    # within a few of their own sizes therefore use closed-form static
    # integrals, and the rule integrates only the smooth remainder. There is no
    # global threshold, because each triangle uses its own size.

    inv4pi = 1.0 / (4π)

    # The scaling setup may replace both prefactors. Snapshot their final
    # values so the threaded kernel captures concrete scalars rather than
    # Core.Box cells, which otherwise allocate on every quadrature reaction.
    let pref_vec = pref_vec, pref_scl = pref_scl, ik = ComplexF64(1im * k)
    Threads.@threads for i in 1:Nobs
        @inbounds begin
        robs = observation_points[i]
        field = zero(CVec3)
        field_bounds = zero(CVec3)
        field_term_count = 0

        for t in 1:Nt
            At = areas[t]
            divt = div_samples[t]

            triangle = triangles[t]
            near = _in_static_zone(robs, triangle, sizes[t])
            if near && _nearfield_whole_wave(k, sizes[t])
                (; V1, V2, V3) = triangle
                potential, moment, gradient =
                    _nearfield_wave_integrals(robs, V1, V2, V3, k)
                nhatT = triangle_normal(mesh, t)
                r_star = robs - dot(robs - V1, nhatT) * nhatT
                field, field_bounds = _nearfield_accumulate_vector_product(
                    field, field_bounds, pref_vec,
                    _eval_J_affine(J_verts, t, r_star, V1, V2, V3), potential)
                field, field_bounds = _nearfield_accumulate_scalar_vector_product(
                    field, field_bounds, pref_vec, divt, 0.5, moment)
                field, field_bounds = _nearfield_accumulate_scalar_vector_product(
                    field, field_bounds, pref_scl, divt, 1.0, gradient)
                field_term_count += 3
            elseif near
                (; V1, V2, V3) = triangle
                # ── Near-singular branch: singularity subtraction on BOTH the
                #    vector (1/R) and scalar-gradient (1/R²) potential terms. ──
                #
                # Vector term. On a flat triangle the RWG current is affine,
                #   J(r') = J(r'_*) + (∇·J/2) (r' − r'_*),
                # where r'_* is the in-plane projection of the observation
                # point. So ∫_T J(r')/(4πR) dS' follows in closed form from
                # S = ∫_T 1/R dS' and the moment ∫_T (r' − r'_*)/R dS'.
                #
                # Scalar term  ∫_T ∇_r G dS' splits as
                #   ∫_T ∇_r G_smooth dS'  +  (1/4π) ∇_r S
                # where ∇_r G_smooth = ∇_r G − ∇_r(1/4πR), ∇_r(1/4πR) =
                # −(r−r')/(4πR³), and ∇_r S is the analytical gradient of the
                # 1/R potential integral.  This subtracts the 1/R² singularity
                # that the old code integrated directly.
                S, moment, moment_scale = _nearfield_static_moments(
                    robs, V1, V2, V3)

                # In-plane projection r'_* of robs onto the triangle plane.
                nhatT = triangle_normal(mesh, t)
                h_proj = dot(robs - V1, nhatT)
                r_star = robs - h_proj * nhatT
                J_star = _eval_J_affine(J_verts, t, r_star, V1, V2, V3)
                second_order = _nearfield_second_order(k, sizes[t])

                for q in 1:Nq
                    rq = quad_pts[t][q]
                    weighted_smooth_green =
                        _nearfield_weighted_smooth_green(
                            robs, rq, k, At, wq[q])
                    Jq = J_samples[q, t]

                    # Vector smooth part
                    field, field_bounds =
                        _nearfield_accumulate_vector_product(
                            field,
                            field_bounds,
                            pref_vec,
                            Jq,
                            weighted_smooth_green,
                        )
                    field_term_count += 1

                    if abs(divt) > 0.0
                        # Evaluate ∇G_smooth directly.  Subtracting its two
                        # O(1/R²) constituents can overflow independently or
                        # cancel all significant bits even though their smooth
                        # remainder is finite.
                        weighted_smooth_gradient =
                            _nearfield_weighted_smooth_grad_green(
                                robs, rq, k, At, wq[q])
                        if second_order
                            weighted_smooth_gradient -=
                                _nearfield_weighted_second_gradient(
                                    robs, rq, ik, At, wq[q])
                        end
                        field, field_bounds =
                            _nearfield_accumulate_scalar_vector_product(
                                field,
                                field_bounds,
                                pref_scl,
                                divt,
                                one(Float64),
                                weighted_smooth_gradient,
                            )
                        field_term_count += 1
                    end
                end

                # Vector singular leading term: J(r'_*) · S/(4π)
                field, field_bounds =
                    _nearfield_accumulate_vector_product(
                        field,
                        field_bounds,
                        pref_vec,
                        J_star,
                        inv4pi * S,
                    )
                field_term_count += 1

                if abs(divt) > 0.0
                    # Vector singular moment: (∇·J/2) ∫(r' − r'_*)/(4πR) dS'
                    field, field_bounds =
                        _nearfield_accumulate_scalar_vector_product(
                            field,
                            field_bounds,
                            pref_vec,
                            divt * moment_scale,
                            inv4pi / 2,
                            moment,
                        )
                    field_term_count += 1

                    # Scalar singular term: (1/4π) ∇_r S (analytical)
                    gradS = grad_analytical_integral_1overR(
                        robs, V1, V2, V3)
                    field, field_bounds =
                        _nearfield_accumulate_scalar_vector_product(
                            field,
                            field_bounds,
                            pref_scl,
                            divt,
                            inv4pi,
                            gradS,
                        )
                    field_term_count += 1

                    if second_order
                        field, field_bounds =
                            _nearfield_accumulate_scalar_vector_product(
                                field,
                                field_bounds,
                                pref_scl,
                                divt,
                                one(Float64),
                                _nearfield_second_gradient_integral(
                                    S, moment, moment_scale, h_proj, nhatT, ik),
                            )
                        field_term_count += 1
                    end
                end
            else
                # ── Standard quadrature (far from surface) ──
                charged = abs(divt) > 0.0
                for q in 1:Nq
                    rq = quad_pts[t][q]
                    weighted_green, weighted_gradient = charged ?
                        _nearfield_weighted_green_and_gradient(
                            robs, rq, k, At, wq[q]) :
                        (_nearfield_weighted_green(robs, rq, k, At, wq[q]),
                         zero(CVec3))
                    Jq = J_samples[q, t]

                    field, field_bounds =
                        _nearfield_accumulate_vector_product(
                            field,
                            field_bounds,
                            pref_vec,
                            Jq,
                            weighted_green,
                        )
                    field_term_count += 1

                    if charged
                        field, field_bounds =
                            _nearfield_accumulate_scalar_vector_product(
                                field,
                                field_bounds,
                                pref_scl,
                                divt,
                                one(Float64),
                                weighted_gradient,
                            )
                        field_term_count += 1
                    end
                end
            end
        end

        needs_exact_retry = false
        for component in 1:3
            needs_exact_retry |= _nearfield_reduction_requires_exact(
                field[component],
                field_bounds[component],
                field_term_count,
            )
        end
        exact_retry[i] =
            coupled_scaling_requires_exact || needs_exact_retry
        exact_required[i] = coupled_scaling_requires_exact ||
            !(all(isfinite, field) && all(isfinite, field_bounds))
        E[1, i] = field[1]
        E[2, i] = field[2]
        E[3, i] = field[3]
        end  # @inbounds
    end
    end # concrete prefactor snapshots

    if !defer_exact_retries
        nonzero_current_count = count(current ->
            !iszero(ComplexF64(current)), I_coeffs)
        point_exact_work = _nearfield_exact_point_work(
            nonzero_current_count, Nq)
        _retry_nearfield_points!(
                E, exact_retry, exact_required, point_exact_work,
                exact_work_used, exact_limit, "compute_nearfield") do i
            _compute_total_field_point_exact(
                mesh,
                rwg,
                I_coeffs,
                nothing,
                observation_points[i],
                zero(CVec3),
                k,
                eta0,
                quad_order,
                i;
                precision=_nearfield_retry_precision(exact_required[i]),
            )
        end
    end

    all(isfinite, E) ||
        error(
            "compute_nearfield produced non-finite field values despite finite inputs; " *
            "check the observation distance and numerical scales.")
    return E
end

@inline function _nearfield_incident_big(
        ::AbstractExcitation, ::Vec3, cached::CVec3)
    return SVector{3,Complex{BigFloat}}(
        Complex{BigFloat}(cached[1]),
        Complex{BigFloat}(cached[2]),
        Complex{BigFloat}(cached[3]),
    )
end

@inline function _nearfield_incident_big(
        ::Nothing, ::Vec3, ::CVec3)
    zero_complex = zero(Complex{BigFloat})
    return SVector{3,Complex{BigFloat}}(
        zero_complex, zero_complex, zero_complex)
end

@inline function _nearfield_incident_big(
        excitation::PlaneWaveExcitation, observation::Vec3, ::CVec3)
    phase_argument = zero(BigFloat)
    @inbounds for component in 1:3
        phase_argument += BigFloat(excitation.k_vec[component]) *
                          BigFloat(observation[component])
    end
    phase = exp(Complex{BigFloat}(zero(BigFloat), -phase_argument))
    amplitude = BigFloat(excitation.E0)
    return SVector{3,Complex{BigFloat}}(ntuple(component ->
        amplitude * BigFloat(excitation.pol[component]) * phase, 3))
end

@inline function _nearfield_big_vertex(mesh::TriMesh, vertex::Int)
    value = _mesh_vertex(mesh, vertex)
    return SVector{3,BigFloat}(
        BigFloat(value[1]), BigFloat(value[2]), BigFloat(value[3]))
end

@inline function _nearfield_big_quadrature_point(
        first::SVector{3,BigFloat},
        second::SVector{3,BigFloat},
        third::SVector{3,BigFloat},
        reference::SVector{2,Float64})
    xi_first = BigFloat(reference[1])
    xi_second = BigFloat(reference[2])
    return first * (1 - xi_first - xi_second) +
           second * xi_first + third * xi_second
end

@inline function _nearfield_big_green_values(
        observation::SVector{3,BigFloat},
        source::SVector{3,BigFloat},
        phase_rate::Complex{BigFloat})
    offset = observation - source
    distance = norm(offset)
    if iszero(distance)
        zero_complex = zero(phase_rate)
        smooth_green = phase_rate / (4 * BigFloat(pi))
        return zero_complex, smooth_green,
               SVector{3,Complex{BigFloat}}(
                   zero_complex, zero_complex, zero_complex),
               SVector{3,Complex{BigFloat}}(
                   zero_complex, zero_complex, zero_complex),
               offset, distance
    end

    inv_four_pi = inv(4 * BigFloat(pi))
    phase_argument = phase_rate * distance
    inverse_distance = inv(distance)
    green = exp(phase_argument) * inv_four_pi * inverse_distance
    smooth_green = expm1(phase_argument) * inv_four_pi * inverse_distance
    direction = offset * inverse_distance
    gradient =
        ((phase_rate - inverse_distance) * green) * direction
    smooth_radial =
        (exp(phase_argument) * (phase_argument - 1) + 1) *
        inv_four_pi * inverse_distance * inverse_distance
    smooth_gradient = smooth_radial * direction
    return green, smooth_green, gradient, smooth_gradient,
           offset, distance
end

_nearfield_retry_precision(overflows::Bool) =
    overflows ? _NEARFIELD_EXACT_PRECISION : _NEARFIELD_CANCELLATION_PRECISION

@noinline function _compute_total_field_point_exact(
        mesh::TriMesh,
        rwg::RWGData,
        I_coeffs::AbstractVector{<:Number},
        excitation::Union{Nothing,AbstractExcitation},
        observation::Vec3,
        cached_incident::CVec3,
        k,
        eta0::Float64,
        quad_order::Int,
        observation_index::Int;
        precision::Int=_NEARFIELD_EXACT_PRECISION)
    return setprecision(BigFloat, precision) do
        complex_big = Complex{BigFloat}
        observation_big = SVector{3,BigFloat}(
            BigFloat(observation[1]),
            BigFloat(observation[2]),
            BigFloat(observation[3]))
        k_big = complex_big(k)
        eta_big = BigFloat(eta0)
        phase_rate = -complex_big(0, 1) * k_big
        vector_prefactor = phase_rate * eta_big
        scalar_prefactor = -complex_big(0, 1) * eta_big / k_big
        inverse_four_pi = inv(4 * BigFloat(pi))
        xi, quadrature_weights = tri_quad_rule(quad_order)
        total = zeros(complex_big, 3)

        @inbounds for basis in 1:rwg.nedges
            current = complex_big(ComplexF64(I_coeffs[basis]))
            iszero(current) && continue

            for is_plus in (true, false)
                triangle = is_plus ?
                    rwg.tplus[basis] : rwg.tminus[basis]
                first = _nearfield_big_vertex(
                    mesh, mesh.tri[1, triangle])
                second = _nearfield_big_vertex(
                    mesh, mesh.tri[2, triangle])
                third = _nearfield_big_vertex(
                    mesh, mesh.tri[3, triangle])
                opposite_vertex = is_plus ?
                    rwg.vplus_opp[basis] : rwg.vminus_opp[basis]
                opposite = _nearfield_big_vertex(mesh, opposite_vertex)
                coefficient = complex_big(is_plus ?
                    rwg.coeff_plus[basis] : rwg.coeff_minus[basis])
                area_float = triangle_area(mesh, triangle)
                area = BigFloat(area_float)
                edge_length = BigFloat(rwg.len[basis])
                basis_scale = coefficient * edge_length / (2 * area)
                divergence = current * coefficient * edge_length / area
                is_plus || (divergence = -divergence)

                vertices = ntuple(
                    corner -> _mesh_vertex(mesh, mesh.tri[corner, triangle]), 3)
                distance_float = _point_triangle_distance(observation, vertices...)
                characteristic_length = _nearfield_triangle_size(area_float, vertices...)
                near_surface = distance_float <
                    _NEARFIELD_STATIC_ZONE * characteristic_length
                second_factor =
                    _nearfield_second_order(k, characteristic_length) ?
                    phase_rate^2 * inverse_four_pi / 2 : zero(complex_big)

                if near_surface && _nearfield_whole_wave(k, characteristic_length)
                    potential, moment, gradient =
                        _nearfield_wave_integrals(observation, vertices..., k)
                    normal = cross(second - first, third - first)
                    projection = observation_big - normal *
                        (dot(observation_big - first, normal) / dot(normal, normal))
                    star_delta = is_plus ?
                        projection - opposite : opposite - projection
                    for component in 1:3
                        total[component] += vector_prefactor *
                            (current * basis_scale * star_delta[component] * potential +
                             divergence * moment[component] / 2) +
                            scalar_prefactor * divergence * gradient[component]
                    end
                elseif near_surface
                    static_integral, static_moment, _ =
                        _analytical_integral_1overR_unchecked(
                            observation_big, first, second, third, Val(true))
                    normal = cross(second - first, third - first)
                    normal /= norm(normal)
                    projection_height =
                        dot(observation_big - first, normal)
                    projected_observation =
                        observation_big - projection_height * normal
                    star_delta = is_plus ?
                        projected_observation - opposite :
                        opposite - projected_observation
                    current_at_projection =
                        current * basis_scale * star_delta

                    for quadrature in eachindex(quadrature_weights)
                        source = _nearfield_big_quadrature_point(
                            first, second, third, xi[quadrature])
                        _, smooth_green, _, smooth_gradient, _, _ =
                            _nearfield_big_green_values(
                                observation_big, source, phase_rate)
                        source_delta = is_plus ?
                            source - opposite : opposite - source
                        current_at_source =
                            current * basis_scale * source_delta
                        surface_weight =
                            2 * area * BigFloat(
                                quadrature_weights[quadrature])

                        for component in 1:3
                            total[component] +=
                                vector_prefactor *
                                current_at_source[component] *
                                (surface_weight * smooth_green)
                        end

                        if !iszero(divergence)
                            separation = observation_big - source
                            distance = sqrt(sum(abs2, separation))
                            iszero(distance) || (separation /= distance)
                            for component in 1:3
                                total[component] +=
                                    scalar_prefactor * divergence *
                                    (surface_weight *
                                     (smooth_gradient[component] -
                                      second_factor * separation[component]))
                            end
                        end
                    end

                    singular_weight = inverse_four_pi * static_integral
                    for component in 1:3
                        total[component] +=
                            vector_prefactor *
                            current_at_projection[component] *
                            singular_weight
                    end
                    if !iszero(divergence)
                        moment_weight = vector_prefactor * divergence *
                                        inverse_four_pi / 2
                        for component in 1:3
                            total[component] +=
                                moment_weight * static_moment[component]
                        end
                        static_gradient =
                            _grad_analytical_integral_1overR_unchecked(
                                observation_big, first, second, third)
                        scalar_scale = scalar_prefactor * divergence *
                                       inverse_four_pi
                        direction_integral =
                            projection_height * static_integral * normal -
                            static_moment
                        for component in 1:3
                            total[component] +=
                                scalar_scale * static_gradient[component] +
                                scalar_prefactor * divergence *
                                second_factor * direction_integral[component]
                        end
                    end
                else
                    for quadrature in eachindex(quadrature_weights)
                        source = _nearfield_big_quadrature_point(
                            first, second, third, xi[quadrature])
                        green, _, gradient, _, _, _ =
                            _nearfield_big_green_values(
                                observation_big, source, phase_rate)
                        source_delta = is_plus ?
                            source - opposite : opposite - source
                        current_at_source =
                            current * basis_scale * source_delta
                        surface_weight =
                            2 * area * BigFloat(
                                quadrature_weights[quadrature])
                        for component in 1:3
                            total[component] +=
                                vector_prefactor *
                                current_at_source[component] *
                                (surface_weight * green)
                            if !iszero(divergence)
                                total[component] +=
                                    scalar_prefactor * divergence *
                                    (surface_weight * gradient[component])
                            end
                        end
                    end
                end
            end
        end

        incident = _nearfield_incident_big(
            excitation, observation, cached_incident)
        return CVec3(ntuple(component -> begin
            converted = ComplexF64(total[component] + incident[component])
            isfinite(converted) ||
                throw(OverflowError(
                    "$(isnothing(excitation) ? "compute_nearfield" : "compute_total_field") " *
                    "result is outside the " *
                    "ComplexF64 range at observation $observation_index, " *
                    "component $component"))
            converted
        end, 3))
    end
end

function _compute_total_field_matrix(mesh::TriMesh, rwg::RWGData,
                                     I_coeffs::AbstractVector{<:Number},
                                     excitation::AbstractExcitation,
                                     observation_points::Vector{Vec3}, k;
                                     quad_order::Int=3,
                                     eta0::Float64=376.730313668,
                                     check_surface::Bool=true,
                                     surface_tol::Union{Nothing,Float64}=nothing,
                                     max_work_bytes::Integer=
                                         _DEFAULT_MAX_NEARFIELD_WORK_BYTES,
                                     max_interaction_terms::Integer=
                                         _DEFAULT_MAX_NEARFIELD_INTERACTION_TERMS,
                                     max_exact_work::Integer=
                                         _DEFAULT_MAX_NEARFIELD_EXACT_WORK)
    _validate_incident_electric_field_wavenumber(excitation, k)
    exact_limit = _validated_resource_limit(
        "max_exact_work", max_exact_work)
    exact_work_used = Ref(BigInt(0))
    exact_retry = zeros(Bool, length(observation_points))
    exact_required = zeros(Bool, length(observation_points))
    E_total = _compute_nearfield_matrix(mesh, rwg, I_coeffs, observation_points, k;
                                        quad_order=quad_order,
                                        eta0=eta0,
                                        check_surface=check_surface,
                                        surface_tol=surface_tol,
                                        max_work_bytes=max_work_bytes,
                                        max_interaction_terms=max_interaction_terms,
                                        max_exact_work=exact_limit,
                                        exact_work_used=exact_work_used,
                                        defer_exact_retries=true,
                                        exact_retry_output=exact_retry,
                                        exact_required_output=exact_required)
    nonzero_current_count = count(current ->
        !iszero(ComplexF64(current)), I_coeffs)
    quadrature_count = _nearfield_quadrature_count(quad_order)
    point_exact_work = _nearfield_exact_point_work(
        nonzero_current_count, quadrature_count)
    incident_field(i) = _check_finite_cvec3(
        _incident_electric_field(excitation, observation_points[i], k),
        "incident electric field",
    )
    @inbounds for i in eachindex(observation_points)
        E_inc = incident_field(i)
        scattered = CVec3(
            E_total[1, i], E_total[2, i], E_total[3, i])
        combined = scattered + E_inc
        exact_retry[i] |= _nearfield_total_reduction_requires_exact(
            combined, scattered, E_inc)
        exact_required[i] |= !all(isfinite, combined)
        E_total[1, i] = combined[1]
        E_total[2, i] = combined[2]
        E_total[3, i] = combined[3]
    end
    _retry_nearfield_points!(
            E_total, exact_retry, exact_required, point_exact_work,
            exact_work_used, exact_limit, "compute_total_field") do i
        _compute_total_field_point_exact(
            mesh, rwg, I_coeffs, excitation,
            observation_points[i], incident_field(i), k, eta0,
            quad_order, i;
            precision=_nearfield_retry_precision(exact_required[i]))
    end
    all(isfinite, E_total) ||
        error("compute_total_field produced non-finite field values.")
    return E_total
end

"""
    compute_nearfield(mesh, rwg, I_coeffs, observation_points, k; kwargs...)

Compute the scattered electric near field `E_sca(r)` at arbitrary observation
points from solved RWG current coefficients.

The implementation uses the same `exp(+iωt)` convention and mixed-potential EFIE
sign convention as the rest of the package:

`E_sca(r) = -i k eta0 ∫ J(r') G(r,r') dS' - i (eta0/k) ∫ (∇'·J(r')) ∇G(r,r') dS'`

# Arguments
- `mesh::TriMesh`: surface mesh
- `rwg::RWGData`: RWG basis data
- `I_coeffs`: current coefficients, length `rwg.nedges`
- `observation_points`: either a single `Vec3`, a `Vector{Vec3}`, or a `3 x Nobs`
  real matrix of points
- `k`: wavenumber

# Keyword arguments
- `quad_order=3`: triangle quadrature order
- `eta0=376.730313668`: free-space impedance
- `check_surface=true`: reject points on the surface
- `surface_tol=nothing`: optional minimum point-to-surface tolerance; defaults to
  `1e-10 * bbox_diagonal(mesh)` (rounded up to the least positive Float64
  when that product underflows)
- `max_work_bytes=536_870_912`: maximum raw payload of the output and retained
  construction workspaces, checked before geometry or field arrays are built
- `max_interaction_terms=200_000_000`: maximum number of direct
  triangle-quadrature interactions across all observation points
- `max_exact_work=20_000_000`: maximum precision-weighted basis-side terms for
  sums that are repeated in high precision. Sums that cancel to rounding level,
  such as a component that vanishes by symmetry, keep their double-precision
  value beyond this limit. Sums that overflow raise an error.

# Returns
- Single-point input: `CVec3`
- Multi-point input: `Matrix{ComplexF64}` of size `(3, Nobs)`

# Limitations
- This is a direct quadrature evaluator. On triangles within a few of their own
  sizes from the observation point, the static `1/R` and `∇(1/R)` parts of the
  kernel are integrated in closed form and only the smooth remainder uses the
  quadrature rule, so the field stays accurate close to the surface. If the wave
  decays within a triangle, as in a strongly lossy body, the closed forms cover
  the whole wave there.
- On-surface evaluation is not supported.
"""
function compute_nearfield(mesh::TriMesh, rwg::RWGData,
                           I_coeffs::AbstractVector{<:Number},
                           observation_point::Vec3, k;
                           quad_order::Int=3,
                           eta0::Real=376.730313668,
                           check_surface::Bool=true,
                           surface_tol::Union{Nothing,Real}=nothing,
                           max_work_bytes::Integer=
                               _DEFAULT_MAX_NEARFIELD_WORK_BYTES,
                           max_interaction_terms::Integer=
                               _DEFAULT_MAX_NEARFIELD_INTERACTION_TERMS,
                           max_exact_work::Integer=
                               _DEFAULT_MAX_NEARFIELD_EXACT_WORK)
    eta0, surface_tol = map(_float64, (eta0, surface_tol))
    E = _compute_nearfield_matrix(mesh, rwg, I_coeffs, [observation_point], k;
                                  quad_order=quad_order,
                                  eta0=eta0,
                                  check_surface=check_surface,
                                  surface_tol=surface_tol,
                                  max_work_bytes=max_work_bytes,
                                  max_interaction_terms=max_interaction_terms,
                                  max_exact_work=max_exact_work)
    return CVec3(E[:, 1])
end

function compute_nearfield(mesh::TriMesh, rwg::RWGData,
                           I_coeffs::AbstractVector{<:Number},
                           observation_points::AbstractVector{<:Vec3}, k;
                           quad_order::Int=3,
                           eta0::Real=376.730313668,
                           check_surface::Bool=true,
                           surface_tol::Union{Nothing,Real}=nothing,
                           max_work_bytes::Integer=
                               _DEFAULT_MAX_NEARFIELD_WORK_BYTES,
                           max_interaction_terms::Integer=
                               _DEFAULT_MAX_NEARFIELD_INTERACTION_TERMS,
                           max_exact_work::Integer=
                               _DEFAULT_MAX_NEARFIELD_EXACT_WORK)
    eta0, surface_tol = map(_float64, (eta0, surface_tol))
    _validate_mesh_rwg_pair(mesh, rwg)
    obs = _prepare_nearfield_observations(
        observation_points, max_work_bytes)
    return _compute_nearfield_matrix(mesh, rwg, I_coeffs, obs, k;
                                     quad_order=quad_order,
                                     eta0=eta0,
                                     check_surface=check_surface,
                                     surface_tol=surface_tol,
                                     max_work_bytes=max_work_bytes,
                                     max_interaction_terms=max_interaction_terms,
                                     max_exact_work=max_exact_work)
end

function compute_nearfield(mesh::TriMesh, rwg::RWGData,
                           I_coeffs::AbstractVector{<:Number},
                           observation_points::AbstractMatrix{<:Real}, k;
                           quad_order::Int=3,
                           eta0::Real=376.730313668,
                           check_surface::Bool=true,
                           surface_tol::Union{Nothing,Real}=nothing,
                           max_work_bytes::Integer=
                               _DEFAULT_MAX_NEARFIELD_WORK_BYTES,
                           max_interaction_terms::Integer=
                               _DEFAULT_MAX_NEARFIELD_INTERACTION_TERMS,
                           max_exact_work::Integer=
                               _DEFAULT_MAX_NEARFIELD_EXACT_WORK)
    eta0, surface_tol = map(_float64, (eta0, surface_tol))
    _validate_mesh_rwg_pair(mesh, rwg)
    obs = _prepare_nearfield_observations(
        observation_points, max_work_bytes)
    return _compute_nearfield_matrix(mesh, rwg, I_coeffs, obs, k;
                                     quad_order=quad_order,
                                     eta0=eta0,
                                     check_surface=check_surface,
                                     surface_tol=surface_tol,
                                     max_work_bytes=max_work_bytes,
                                     max_interaction_terms=max_interaction_terms,
                                     max_exact_work=max_exact_work)
end

"""
    compute_total_field(mesh, rwg, I_coeffs, excitation, observation_points, k; kwargs...)

Compute the total electric field `E_total(r) = E_inc(r) + E_sca(r)` at arbitrary
observation points from a solved RWG current distribution and its associated
incident excitation.

The scattered component `E_sca` uses the same mixed-potential EFIE
representation and `exp(+iωt)` sign convention as `compute_nearfield`.

# Arguments
- `mesh::TriMesh`: surface mesh
- `rwg::RWGData`: RWG basis data
- `I_coeffs`: current coefficients, length `rwg.nedges`
- `excitation::AbstractExcitation`: excitation used to define the incident field
- `observation_points`: either a single `Vec3`, a `Vector{Vec3}`, or a `3 x Nobs`
  real matrix of points
- `k`: wavenumber used in the forward solve

# Keyword arguments
- `quad_order=3`: triangle quadrature order for the scattered field
- `eta0=376.730313668`: free-space impedance
- `check_surface=true`: reject points on the surface
- `surface_tol=nothing`: optional minimum point-to-surface tolerance
- `max_work_bytes=536_870_912`: maximum raw payload of the scattered-field
  output and retained construction workspaces
- `max_interaction_terms=200_000_000`: maximum number of direct
  triangle-quadrature interactions across all observation points
- `max_exact_work=20_000_000`: maximum precision-weighted basis-side terms
  used by exceptional coupled incident/scattered cancellation retries

# Returns
- Single-point input: `CVec3`
- Multi-point input: `Matrix{ComplexF64}` of size `(3, Nobs)`

# Supported excitations
- `PlaneWaveExcitation`
- `DipoleExcitation`
- `LoopExcitation`
- `PatternFeedExcitation`
- `ImportedExcitation(kind=:electric_field)`
- `MultiExcitation` composed only of supported pointwise incident-field models

# Limitations
- `PortExcitation`, `DeltaGapExcitation`, and
  `ImportedExcitation(kind=:surface_current_density)` are not supported because
  they do not define rigorous observation-point incident electric fields in the
  current formulation.
- On-surface evaluation is not supported.
"""
function compute_total_field(mesh::TriMesh, rwg::RWGData,
                             I_coeffs::AbstractVector{<:Number},
                             excitation::AbstractExcitation,
                             observation_point::Vec3, k;
                             quad_order::Int=3,
                             eta0::Real=376.730313668,
                             check_surface::Bool=true,
                             surface_tol::Union{Nothing,Real}=nothing,
                             max_work_bytes::Integer=
                                 _DEFAULT_MAX_NEARFIELD_WORK_BYTES,
                             max_interaction_terms::Integer=
                                 _DEFAULT_MAX_NEARFIELD_INTERACTION_TERMS,
                             max_exact_work::Integer=
                                 _DEFAULT_MAX_NEARFIELD_EXACT_WORK)
    eta0, surface_tol = map(_float64, (eta0, surface_tol))
    E = _compute_total_field_matrix(mesh, rwg, I_coeffs, excitation, [observation_point], k;
                                    quad_order=quad_order,
                                    eta0=eta0,
                                    check_surface=check_surface,
                                    surface_tol=surface_tol,
                                    max_work_bytes=max_work_bytes,
                                    max_interaction_terms=max_interaction_terms,
                                    max_exact_work=max_exact_work)
    return CVec3(E[:, 1])
end

function compute_total_field(mesh::TriMesh, rwg::RWGData,
                             I_coeffs::AbstractVector{<:Number},
                             excitation::AbstractExcitation,
                             observation_points::AbstractVector{<:Vec3}, k;
                             quad_order::Int=3,
                             eta0::Real=376.730313668,
                             check_surface::Bool=true,
                             surface_tol::Union{Nothing,Real}=nothing,
                             max_work_bytes::Integer=
                                 _DEFAULT_MAX_NEARFIELD_WORK_BYTES,
                             max_interaction_terms::Integer=
                                 _DEFAULT_MAX_NEARFIELD_INTERACTION_TERMS,
                             max_exact_work::Integer=
                                 _DEFAULT_MAX_NEARFIELD_EXACT_WORK)
    eta0, surface_tol = map(_float64, (eta0, surface_tol))
    _validate_mesh_rwg_pair(mesh, rwg)
    obs = _prepare_nearfield_observations(
        observation_points, max_work_bytes)
    return _compute_total_field_matrix(mesh, rwg, I_coeffs, excitation, obs, k;
                                       quad_order=quad_order,
                                       eta0=eta0,
                                       check_surface=check_surface,
                                       surface_tol=surface_tol,
                                       max_work_bytes=max_work_bytes,
                                       max_interaction_terms=max_interaction_terms,
                                       max_exact_work=max_exact_work)
end

function compute_total_field(mesh::TriMesh, rwg::RWGData,
                             I_coeffs::AbstractVector{<:Number},
                             excitation::AbstractExcitation,
                             observation_points::AbstractMatrix{<:Real}, k;
                             quad_order::Int=3,
                             eta0::Real=376.730313668,
                             check_surface::Bool=true,
                             surface_tol::Union{Nothing,Real}=nothing,
                             max_work_bytes::Integer=
                                 _DEFAULT_MAX_NEARFIELD_WORK_BYTES,
                             max_interaction_terms::Integer=
                                 _DEFAULT_MAX_NEARFIELD_INTERACTION_TERMS,
                             max_exact_work::Integer=
                                 _DEFAULT_MAX_NEARFIELD_EXACT_WORK)
    eta0, surface_tol = map(_float64, (eta0, surface_tol))
    _validate_mesh_rwg_pair(mesh, rwg)
    obs = _prepare_nearfield_observations(
        observation_points, max_work_bytes)
    return _compute_total_field_matrix(mesh, rwg, I_coeffs, excitation, obs, k;
                                       quad_order=quad_order,
                                       eta0=eta0,
                                       check_surface=check_surface,
                                       surface_tol=surface_tol,
                                       max_work_bytes=max_work_bytes,
                                       max_interaction_terms=max_interaction_terms,
                                       max_exact_work=max_exact_work)
end

# 1 - (1 + x) exp(-x), the factor that remains of ∇G once ∇(1/4πR) is taken
# out, with x = i k R. The two parts cancel to second order in x, so small
# arguments use the series Σ_{n≥2} (n - 1) (-x)^n / n!.
@inline function _nearfield_smooth_gradient_factor(x::ComplexF64)
    abs(x) >= 0.5 && return 1 - (1 + x) * exp(-x)
    term = -x
    total = zero(ComplexF64)
    for n in 2:16
        term *= -x / n
        total += (n - 1) * term
    end
    return total
end

function _compute_nearfield_h_matrix(mesh::TriMesh, rwg::RWGData,
                                     I_coeffs::AbstractVector{<:Number},
                                     observation_points::Vector{Vec3}, k;
                                     quad_order::Int,
                                     check_surface::Bool,
                                     surface_tol::Union{Nothing,Float64},
                                     max_work_bytes::Integer,
                                     max_interaction_terms::Integer,
                                     max_exact_work::Integer)
    _validate_mesh_rwg_pair(mesh, rwg)
    length(I_coeffs) == rwg.nedges ||
        throw(DimensionMismatch(
            "I_coeffs length $(length(I_coeffs)) != rwg.nedges=$(rwg.nedges)."))
    (isfinite(real(k)) && isfinite(imag(k)) && abs(k) > 0.0) ||
        throw(ArgumentError(
            "compute_nearfield_h: k must be finite and nonzero, got $k."))
    all(isfinite, I_coeffs) ||
        throw(ArgumentError(
            "compute_nearfield_h: current coefficients must be finite."))
    for (i, p) in enumerate(observation_points)
        all(isfinite, p) ||
            throw(ArgumentError(
                "compute_nearfield_h: observation point $i must be finite, got $p."))
    end
    tol = isnothing(surface_tol) ? _default_nearfield_surface_tol(mesh) : surface_tol
    (isfinite(tol) && tol >= 0.0) ||
        throw(ArgumentError(
            "compute_nearfield_h: surface_tol must be finite and nonnegative, got $tol."))

    Nobs = length(observation_points)
    Nt = ntriangles(mesh)
    Nq = _nearfield_quadrature_count(quad_order)
    _preflight_nearfield_work(
        Nt, rwg.nedges, Nobs, Nq, max_work_bytes, max_interaction_terms)
    H = zeros(ComplexF64, 3, Nobs)
    Nobs == 0 && return H
    triangles = _nearfield_triangles(mesh)
    if check_surface
        for (i, p) in enumerate(observation_points)
            within_tolerance, d =
                _surface_within_tolerance(mesh, triangles, p, tol)
            within_tolerance && error(
                "compute_nearfield_h does not support observation points on the " *
                "surface or within surface_tol=$tol of it. Point $i has minimum " *
                "distance $d.")
        end
    end
    all(iszero, I_coeffs) && return H

    xi, wq = tri_quad_rule(quad_order)
    quad_pts, areas, J_samples, div_samples, J_verts =
        _precompute_nearfield_triangle_data(
            mesh, rwg, I_coeffs, xi; max_exact_work=max_exact_work)
    sizes = _nearfield_triangle_sizes(triangles, areas)
    ik = ComplexF64(1im * k)
    inv4pi = 1.0 / (4π)
    Threads.@threads for i in 1:Nobs
        robs = observation_points[i]
        field = zero(CVec3)
        @inbounds for t in 1:Nt
            triangle = triangles[t]
            # Within a few triangle sizes the static part of the kernel is
            # integrated in closed form. On a triangle J(r') = J(r) + c (r' - r),
            # and the second part is parallel to ∇(1/R), so it drops out:
            # ∫ ∇(1/R) × J dS' = ∇[∫ dS'/R] × J(r), with J continued linearly to
            # the observation point.
            # The next kernel term is treated the same way.
            near = _in_static_zone(robs, triangle, sizes[t])
            J_here = near ? (J_verts[1, t] + J_verts[2, t] + J_verts[3, t]) / 3 +
                (div_samples[t] / 2) * (robs - triangle.center) : zero(CVec3)
            if near && _nearfield_whole_wave(k, sizes[t])
                _, _, gradient = _nearfield_wave_integrals(
                    robs, triangle.V1, triangle.V2, triangle.V3, k)
                field += cross(gradient, J_here)
                continue
            end
            second_order = near && _nearfield_second_order(k, sizes[t])
            for q in 1:Nq
                separation = robs - quad_pts[t][q]
                R = norm(separation)
                iszero(R) && continue
                x = ik * R
                factor = near ? _nearfield_smooth_gradient_factor(x) :
                         -(1 + x) * exp(-x)
                second_order && (factor -= x^2 / 2)
                weight = factor * (2 * wq[q] * inv4pi * (areas[t] / R) / R)
                field += weight * cross(separation / R, J_samples[q, t])
            end
            if near
                (; V1, V2, V3) = triangle
                gradient = grad_analytical_integral_1overR(robs, V1, V2, V3)
                field += inv4pi * cross(gradient, J_here)
                if second_order
                    normal = triangle_normal(mesh, t)
                    S, moment, scale =
                        _nearfield_static_moments(robs, V1, V2, V3)
                    field += cross(_nearfield_second_gradient_integral(
                        S, moment, scale, dot(robs - V1, normal), normal, ik),
                        J_here)
                end
            end
        end
        H[:, i] .= field
    end
    all(isfinite, H) ||
        throw(OverflowError(
            "compute_nearfield_h produced field values outside the " *
            "representable ComplexF64 range"))
    return H
end

"""
    compute_nearfield_h(mesh, rwg, I_coeffs, observation_points, k; kwargs...)

Compute the magnetic near field radiated by solved RWG surface currents,

`H_sca(r) = ∫ ∇G(r,r') × J(r') dS'`,

with the `exp(+iωt)` convention of [`compute_nearfield`](@ref). The two
functions together give the Poynting vector, for example for the power that
crosses a closed surface. For magnetic surface currents `M` the same integral
gives the electric field `-∫ ∇G × M dS'`.

# Arguments
- `mesh::TriMesh`, `rwg::RWGData`, `I_coeffs`: solved surface current
- `observation_points`: a single `Vec3`, a `Vector{Vec3}`, or a `3 x Nobs` real
  matrix
- `k`: wavenumber, which may be complex

# Keyword arguments
- `quad_order=3`: triangle quadrature order (1, 3, 4, or 7)
- `check_surface=true`, `surface_tol=nothing`: reject points on the surface, as
  in [`compute_nearfield`](@ref)
- `max_work_bytes`, `max_interaction_terms`, `max_exact_work`: resource limits,
  as in [`compute_nearfield`](@ref)

# Returns
- Single-point input: `CVec3`
- Multi-point input: `Matrix{ComplexF64}` of size `(3, Nobs)`

The static part of the kernel is integrated in closed form on triangles near
the observation point, so the field stays accurate close to the surface. Across
the surface the tangential field jumps by `J`.
"""
function compute_nearfield_h(mesh::TriMesh, rwg::RWGData,
                             I_coeffs::AbstractVector{<:Number},
                             observation_points, k;
                             quad_order::Int=3,
                             check_surface::Bool=true,
                             surface_tol::Union{Nothing,Real}=nothing,
                             max_work_bytes::Integer=
                                 _DEFAULT_MAX_NEARFIELD_WORK_BYTES,
                             max_interaction_terms::Integer=
                                 _DEFAULT_MAX_NEARFIELD_INTERACTION_TERMS,
                             max_exact_work::Integer=
                                 _DEFAULT_MAX_NEARFIELD_EXACT_WORK)
    surface_tol = _float64(surface_tol)
    single = observation_points isa Vec3
    observations = single ? [observation_points] :
        _prepare_nearfield_observations(observation_points, max_work_bytes)
    H = _compute_nearfield_h_matrix(
        mesh, rwg, I_coeffs, observations, k;
        quad_order=quad_order, check_surface=check_surface,
        surface_tol=surface_tol, max_work_bytes=max_work_bytes,
        max_interaction_terms=max_interaction_terms,
        max_exact_work=max_exact_work)
    return single ? CVec3(H[:, 1]) : H
end
