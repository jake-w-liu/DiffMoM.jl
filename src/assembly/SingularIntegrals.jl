# SingularIntegrals.jl — Singularity extraction for EFIE self-cell integrals
#
# When source and observation triangles coincide (self-cell), the Green's
# function G = exp(-ikR)/(4πR) has a 1/R singularity that standard Gaussian
# quadrature cannot resolve.  We split G = G_smooth + 1/(4πR) and compute:
#   - Smooth part: standard product quadrature with G_smooth (bounded)
#   - Singular part: semi-analytical (outer quadrature, analytical inner)

export analytical_integral_1overR, grad_analytical_integral_1overR,
       self_cell_contribution, adjacent_cell_contribution

@inline function _static_triangle_integral_fast_geometry(
    P::Vec3,
    V1::Vec3,
    V2::Vec3,
    V3::Vec3,
)
    all(isfinite, P) ||
        throw(ArgumentError(
            "static-integral observation point must be finite"))
    all(isfinite, V1) && all(isfinite, V2) && all(isfinite, V3) ||
        throw(ArgumentError(
            "static-integral triangle vertices must be finite"))

    edge1 = V2 - V1
    edge2 = V3 - V1
    scale1 = max(abs(edge1[1]), abs(edge1[2]), abs(edge1[3]))
    scale2 = max(abs(edge2[1]), abs(edge2[2]), abs(edge2[3]))
    (isfinite(scale1) && isfinite(scale2) &&
     scale1 > 0.0 && scale2 > 0.0) || return nothing
    # Using a separate length for each edge would hide a very short
    # side when V1 is a right-angle vertex of a thin triangle.
    edge_scale = max(scale1, scale2)
    scaled_normal = cross(edge1 / edge_scale, edge2 / edge_scale)
    normal_norm = norm(scaled_normal)
    (isfinite(normal_norm) && normal_norm > 0.0) || return nothing
    scale = maximum((
        scale1, scale2, maximum(abs, P - V1)))
    isfinite(scale) && scale > 0.0 || return nothing
    # Far observations cancel edge logarithms against the solid-angle term, and
    # `_far_static_integrals` takes their place. Thin triangles lose their normal under
    # a common normalization. They need the closed form in extended precision.
    (scale > _FAR_TRIANGLE_DISTANCE * edge_scale ||
     normal_norm < sqrt(eps(Float64))) && return nothing
    # A single normalization scale is useful only if it preserves every
    # nonzero stored difference.  Otherwise an off-plane observation or a thin
    # edge can become exactly coplanar/degenerate and change the closed form.
    point_offset = P - V1
    @inbounds for vector in (edge1, edge2, point_offset)
        for component in vector
            if !iszero(component) && iszero(component / scale)
                return nothing
            end
        end
    end
    return (origin=V1, scale=scale)
end

# Beyond this distance, in units of the longest edge, a product of two Gauss rules with
# six points gives all digits of the integrals over a triangle.
const _FAR_TRIANGLE_DISTANCE = 16
const _FAR_TRIANGLE_RULE = let rule = Tuple(zip(gauss_legendre(6)...))
    [(u=(1 + x) / 2, v=(1 - x) * (1 + y) / 4, weight=(1 - x) * wx * wy / 8)
     for (x, wx) in rule, (y, wy) in rule]
end

# ∫ 1/R dS' and its gradient at a point P far from the triangle (V1, V2, V3), or
# `nothing` if P is close, the triangle is thin or the lengths are extreme.
function _far_static_integrals(P::Vec3, V1::Vec3, V2::Vec3, V3::Vec3)
    edge1, edge2 = V2 - V1, V3 - V1
    scale = max(maximum(abs, edge1), maximum(abs, edge2))
    isfinite(scale) && scale > ldexp(1.0, -900) || return nothing
    a, b, point = edge1 / scale, edge2 / scale, (P - V1) / scale
    _FAR_TRIANGLE_DISTANCE < maximum(abs, point) < ldexp(1.0, 200) || return nothing
    jacobian = norm(cross(a, b))
    jacobian >= sqrt(eps(Float64)) || return nothing
    potential, gradient = 0.0, zero(Vec3)
    for (; u, v, weight) in _FAR_TRIANGLE_RULE
        separation = point - u * a - v * b
        R2 = dot(separation, separation)
        term = weight / sqrt(R2)
        potential += term
        gradient -= (term / R2) * separation
    end
    return (potential=scale * (jacobian * potential), gradient=jacobian * gradient)
end

# The normal component of the gradient jumps where P passes through the triangle
# (0, a, b). There the side of P must be certain, and a nonzero rounded height
# does not certify it for a tilted triangle. Beside the triangle the gradient is
# continuous across the plane, so a rounding error of the height does no harm.
@inline function _static_gradient_side_is_certain(P::Vec3, a::Vec3, b::Vec3)
    # An axis-parallel panel needs no cancellation check.
    for d in 1:3
        iszero(a[d]) && iszero(b[d]) && return true
    end
    normal = cross(a, b)
    # Include the terms that cancel inside each component of a × b.
    terms = abs(P[1]) * (abs(a[2] * b[3]) + abs(a[3] * b[2])) +
            abs(P[2]) * (abs(a[3] * b[1]) + abs(a[1] * b[3])) +
            abs(P[3]) * (abs(a[1] * b[2]) + abs(a[2] * b[1]))
    abs(dot(P, normal)) > max(32eps(Float64) * terms, floatmin(Float64)) &&
        return true
    # Barycentric coordinates of the projection of P, times |a × b|².
    second = dot(cross(P, b), normal)
    third = dot(cross(a, P), normal)
    rounding = 32eps(Float64) * norm(P) * (norm(a) + norm(b)) * norm(normal)
    return min(second, third, dot(normal, normal) - second - third) < -rounding
end

@noinline function _static_triangle_integral_big_geometry(
        P::Vec3, V1::Vec3, V2::Vec3, V3::Vec3)
    return setprecision(
            BigFloat, _TRIANGLE_GEOMETRY_FALLBACK_PRECISION) do
        point = SVector{3,BigFloat}(BigFloat.(P))
        first = SVector{3,BigFloat}(BigFloat.(V1))
        second = SVector{3,BigFloat}(BigFloat.(V2))
        third = SVector{3,BigFloat}(BigFloat.(V3))
        edge1 = second - first
        edge2 = third - first
        normal = cross(edge1, edge2)
        normal_norm = norm(normal)
        normal_norm > 0 ||
            throw(ArgumentError(
                "static-integral triangle must be nondegenerate"))
        scale = max(
            maximum(abs, edge1), maximum(abs, edge2),
            maximum(abs, point - first))
        scale > 0 ||
            throw(ArgumentError("static-integral geometry has zero extent"))
        return point, first, second, third, scale
    end
end

"""
    analytical_integral_1overR(P, V1, V2, V3)

Compute ∫_T 1/|P - r'| dS' analytically for observation point P and
flat triangle T = (V1, V2, V3).  Works for both coplanar and off-plane P.

Uses the Graglia (1993) / Wilton et al. (1984) formula:

  ∫_T 1/R dS' = Σ_edges d_i log[(s⁺+R⁺)/(s⁻+R⁻)]
                − |h| Σ_edges [atan(d_i s⁺/(R₀²+|h|R⁺)) − atan(d_i s⁻/(R₀²+|h|R⁻))]

where h = signed height of P above the triangle plane, R₀² = d_i² + h²,
and all other quantities are in-plane projections relative to the projection
of P onto the triangle plane.
"""
function analytical_integral_1overR(P::Vec3, V1::Vec3, V2::Vec3, V3::Vec3)
    geometry = _static_triangle_integral_fast_geometry(P, V1, V2, V3)
    if geometry === nothing
        far = _far_static_integrals(P, V1, V2, V3)
        return far === nothing ? _analytical_integral_1overR_big(P, V1, V2, V3) :
            far.potential
    end
    value = geometry.scale * _analytical_integral_1overR_unchecked(
        (P - geometry.origin) / geometry.scale,
        Vec3(0.0, 0.0, 0.0),
        (V2 - geometry.origin) / geometry.scale,
        (V3 - geometry.origin) / geometry.scale,
    )
    isfinite(value) ||
        throw(OverflowError(
            "analytical static triangle integral is non-finite"))
    return value
end


@noinline function _analytical_integral_1overR_big(
        P::Vec3, V1::Vec3, V2::Vec3, V3::Vec3)
    return setprecision(
            BigFloat, _TRIANGLE_GEOMETRY_FALLBACK_PRECISION) do
        point, first, second, third, scale =
            _static_triangle_integral_big_geometry(P, V1, V2, V3)
        value = scale * _analytical_integral_1overR_unchecked(
            (point - first) / scale,
            SVector{3,BigFloat}(0, 0, 0),
            (second - first) / scale,
            (third - first) / scale,
        )
        converted = Float64(value)
        isfinite(converted) ||
            throw(OverflowError(
                "analytical static triangle integral is non-finite"))
        converted
    end
end

# Integral of 1/R along an oriented edge. For negative s, R+s loses
# its leading bits close to the edge line. Reverse two negative endpoints
# together or rationalize the negative endpoint using R²-s² = d²+h².
@inline function _static_edge_log(s0, s1, r0, r1, d, h, rho2)
    if s0 < 0 && s1 > 0
        left, right = r0 - s0, r1 + s1
        if rho2 >= floatmin(typeof(rho2))
            ratio = (left * right) / rho2
            isfinite(ratio) && ratio > 0 && return log(ratio)
        end
        rho = hypot(d, h)
        iszero(rho) && return zero(rho)  # retain the on-edge convention
        return log(left) + log(right) - 2log(rho)
    end
    num, den = s1 <= 0 ? (r0 - s0, r1 - s1) : (r1 + s1, r0 + s0)
    den > 0 && num > 0 || return zero(den)
    ratio = num / den
    return isfinite(ratio) ? log(ratio) : log(num) - log(den)
end

# With `Val(true)` the result is S = ∫_T dS′/R, the first moment ∫_T (r′-ξ)/R dS′
# about the projection ξ of P onto the plane of T, the vector from ξ to P, and the
# gradient ∇S. If rounding moves P to the other side of T, the normal part of the
# gradient has the wrong sign. `grad_analytical_integral_1overR` checks this.
function _analytical_integral_1overR_unchecked(
    P::SVector{3,T},
    V1::SVector{3,T},
    V2::SVector{3,T},
    V3::SVector{3,T},
    ::Val{moment} = Val(false),
) where {T<:AbstractFloat,moment}
    n_T = cross(V2 - V1, V3 - V1)
    n_norm = norm(n_T)
    if iszero(n_norm)
        return moment ? (zero(T), zero(P), zero(P), zero(P)) : zero(T)
    end
    n_T = n_T / n_norm

    # Signed height and in-plane projection
    h = dot(P - V1, n_T)
    abs_h = abs(h)
    xi = P - h * n_T   # projection of P onto triangle plane

    edges = ((V1, V2), (V2, V3), (V3, V1))
    log_sum = zero(T)
    atan_sum = zero(T)
    first_moment = zero(P)
    tangential = zero(P)

    for (A, B) in edges
        edge_vec = B - A
        edge_len = norm(edge_vec)
        if iszero(edge_len)
            continue
        end
        lhat = edge_vec / edge_len
        nhat = cross(lhat, n_T)

        d_i = dot(A - xi, nhat)

        s_minus = dot(A - xi, lhat)
        s_plus  = dot(B - xi, lhat)
        R_minus = norm(P - A)
        R_plus  = norm(P - B)
        R0_sq = d_i^2 + h^2

        # Log term: d_i * log[(s⁺ + R⁺)/(s⁻ + R⁻)]
        if moment || !iszero(d_i)
            edge_log = _static_edge_log(
                s_minus, s_plus, R_minus, R_plus, d_i, h, R0_sq)
            log_sum += d_i * edge_log
            if moment
                # ∫(r′ - ξ)/R dS′ = ∮ R n_edge dl by the planar divergence theorem.
                line = (s_plus * R_plus - s_minus * R_minus + R0_sq * edge_log) / 2
                first_moment += line * nhat
                tangential -= edge_log * nhat
            end
        end

        # Arctan term (only contributes when P is off-plane)
        if !iszero(abs_h) && !iszero(d_i)
            atan_plus  = atan(d_i * s_plus  / (R0_sq + abs_h * R_plus))
            atan_minus = atan(d_i * s_minus / (R0_sq + abs_h * R_minus))
            atan_sum += atan_plus - atan_minus
        end
    end

    value = log_sum - abs_h * atan_sum
    return moment ? (value, first_moment, h * n_T,
                     tangential - flipsign(atan_sum, h) * n_T) : value
end

"""
    grad_analytical_integral_1overR(P, V1, V2, V3)

Analytical gradient (with respect to the observation point `P`) of the static
potential integral `S(P) = ∫_T 1/|P - r'| dS'` over the flat triangle
`T = (V1, V2, V3)`:

  ∇_P S(P) = -∫_T (P - r') / |P - r'|³ dS'

Closed form (Graglia 1993; Wilton et al. 1984), split into an in-plane part
and a part along the triangle normal `n̂`:

  ∇_P S = -Σ_edges û_i · log[(R⁺ + s⁺)/(R⁻ + s⁻)]
          - n̂ · sign(h) · Σ_edges [atan(d_i s⁺/(R₀²+|h|R⁺)) − atan(d_i s⁻/(R₀²+|h|R⁻))]

where `û_i = l̂_i × n̂` is the in-plane unit vector normal to edge `i`, `h` is the
signed height of `P` above the triangle plane, and the remaining quantities are
the same in-plane projections used by [`analytical_integral_1overR`](@ref).

An interior point on the face gives the principal value, with zero
normal component. Returns an `SVector{3,Float64}`. This is the gradient counterpart of the scalar
`analytical_integral_1overR`, used to subtract the `1/R²` singularity of the
mixed-potential scalar term `∫_T ∇_r G dS'` near the surface.
"""
function grad_analytical_integral_1overR(P::Vec3, V1::Vec3, V2::Vec3, V3::Vec3)
    geometry = _static_triangle_integral_fast_geometry(P, V1, V2, V3)
    if geometry === nothing
        far = _far_static_integrals(P, V1, V2, V3)
        return far === nothing ? _grad_analytical_integral_1overR_big(P, V1, V2, V3) :
            far.gradient
    end
    point = (P - geometry.origin) / geometry.scale
    edge1 = (V2 - geometry.origin) / geometry.scale
    edge2 = (V3 - geometry.origin) / geometry.scale
    _static_gradient_side_is_certain(point, edge1, edge2) ||
        return _grad_analytical_integral_1overR_big(P, V1, V2, V3)
    # The gradient of this degree-one homogeneous potential is degree zero.
    value = _grad_analytical_integral_1overR_unchecked(
        point, Vec3(0.0, 0.0, 0.0), edge1, edge2)
    value === nothing && return _grad_analytical_integral_1overR_big(P, V1, V2, V3)
    all(isfinite, value) ||
        throw(OverflowError(
            "analytical static triangle-integral gradient is non-finite"))
    return value
end


@noinline function _grad_analytical_integral_1overR_big(
        P::Vec3, V1::Vec3, V2::Vec3, V3::Vec3)
    return setprecision(
            BigFloat, _TRIANGLE_GEOMETRY_FALLBACK_PRECISION) do
        point, first, second, third, _ =
            _static_triangle_integral_big_geometry(P, V1, V2, V3)
        # Compute signed distances from unnormalized differences.
        # A product of four Float64 differences needs at most 8396
        # bits, even across the full exponent span. The extra bits
        # cover additions in both cross products and the dot product.
        distances = setprecision(BigFloat, 8448) do
            N = cross(second - first, third - first)
            length_N = norm(N)
            h = dot(point - first, N) / length_N
            corners = (first, second, third)
            d = ntuple(3) do i
                A = corners[i]
                e = corners[mod1(i + 1, 3)] - A
                dot(A - point, cross(e, N)) / (norm(e) * length_N)
            end
            (h, d)
        end
        value = _grad_analytical_integral_1overR_unchecked(
            point, first, second, third, distances)
        converted = Vec3(Float64.(value))
        all(isfinite, converted) ||
            throw(OverflowError(
                "analytical static triangle-integral gradient is non-finite"))
        converted
    end
end

function _grad_analytical_integral_1overR_unchecked(
    P::SVector{3,T},
    V1::SVector{3,T},
    V2::SVector{3,T},
    V3::SVector{3,T},
    distances=nothing,
) where {T<:AbstractFloat}
    n_T = cross(V2 - V1, V3 - V1)
    n_norm = norm(n_T)
    if iszero(n_norm)
        return SVector{3,T}(zero(T), zero(T), zero(T))
    end
    n_T = n_T / n_norm

    h = isnothing(distances) ? dot(P - V1, n_T) : distances[1]
    abs_h = abs(h)
    sgn_h = h >= 0.0 ? 1.0 : -1.0
    xi = P - h * n_T   # projection of P onto triangle plane

    edges = ((V1, V2), (V2, V3), (V3, V1))
    tang = SVector{3,T}(zero(T), zero(T), zero(T))
    atan_sum = zero(T)

    for (i, (A, B)) in enumerate(edges)
        edge_vec = B - A
        edge_len = norm(edge_vec)
        if iszero(edge_len)
            continue
        end
        lhat = edge_vec / edge_len
        nhat = cross(lhat, n_T)

        d_i = isnothing(distances) ? dot(A - xi, nhat) : distances[2][i]
        s_minus = dot(A - xi, lhat)
        s_plus  = dot(B - xi, lhat)
        # Near an edge, a rounded distance can change the solid
        # angle by π. The Float64 caller uses normalized geometry.
        if T === Float64 && max(abs_h, abs(d_i), s_minus, -s_plus) <= sqrt(eps(Float64))
            return nothing
        end
        R_minus = norm(P - A)
        R_plus  = norm(P - B)
        R0_sq = d_i^2 + h^2

        # In-plane part: û_i log[(R⁺ + s⁺)/(R⁻ + s⁻)]
        tang += nhat * _static_edge_log(
            s_minus, s_plus, R_minus, R_plus, d_i, h, R0_sq)

        # Normal part: arctan terms (vanish for P in-plane, where h = 0)
        if !iszero(abs_h) && !iszero(d_i)
            atan_plus  = atan(d_i * s_plus  / (R0_sq + abs_h * R_plus))
            atan_minus = atan(d_i * s_minus / (R0_sq + abs_h * R_minus))
            atan_sum += atan_plus - atan_minus
        end
    end

    return -tang - n_T * (sgn_h * atan_sum)
end

"""
    self_cell_contribution(mesh, rwg, m, n, tm,
                           quad_pts_tm, rwg_vals_m, rwg_vals_n,
                           div_m, div_n, Am, wq, k,
                           [wq_hi, quad_pts_tm_hi])

Compute the EFIE self-cell integral for basis functions m, n on the same
triangle tm.

Returns `(vec_part - scl_part)` before multiplication by `-iωμ₀`.

The static kernel `1/(4πR)` is integrated over the source in closed form, for
the constant and the affine part of the RWG function. The smooth rest of the
Green function uses the product rule. If `wq_hi` and `quad_pts_tm_hi` are given,
both parts use this higher rule. This is the rule of `assemble_Z_efie`.
"""
function self_cell_contribution(
    mesh::TriMesh, rwg::RWGData,
    m_test::Int, n_src::Int, tm::Int,
    quad_pts_tm::Vector{Vec3},
    rwg_vals_m::Vector{<:SVector{3,<:Number}},
    rwg_vals_n::Vector{<:SVector{3,<:Number}},
    div_m::Number, div_n::Number,
    Am::Real, wq, k,
    wq_hi=wq, quad_pts_tm_hi::Vector{Vec3}=quad_pts_tm)

    return adjacent_cell_contribution(
        mesh, rwg, m_test, n_src, tm, tm, quad_pts_tm, quad_pts_tm,
        rwg_vals_m, rwg_vals_n, div_m, div_n, Am, Am, wq, k,
        wq_hi, quad_pts_tm_hi, quad_pts_tm_hi)
end

# After projection onto either panel, the two wedges at a common
# vertex overlap in their interiors if none of the four rays
# separates them. For a shared edge this tests which side of the
# edge contains each opposite vertex. Use either projection to
# keep classification independent of source/test order.
@inline function _wedges_overlap(a, b, c, d, normal, same_orientation)
    ac = dot(normal, cross(a, c))
    ad = dot(normal, cross(a, d))
    bc = dot(normal, cross(b, c))
    bd = dot(normal, cross(b, d))
    # Directions are normalized. A common ray alone has zero overlap.
    tol = 64eps(Float64)
    (max(ac, ad) > tol && min(bc, bd) < -tol) || return false
    return same_orientation ?
        (min(ac, bc) < -tol && max(ad, bd) > tol) :
        (max(ac, bc) > tol && min(ad, bd) < -tol)
end

@inline function _folded_panels(mesh, tm, tn, i, j)
    tri = mesh.tri
    v = _mesh_vertex(mesh, tri[i, tm])
    a = LinearAlgebra.normalize(_mesh_vertex(mesh, tri[mod1(i + 1, 3), tm]) - v)
    b = LinearAlgebra.normalize(_mesh_vertex(mesh, tri[mod1(i + 2, 3), tm]) - v)
    c = LinearAlgebra.normalize(_mesh_vertex(mesh, tri[mod1(j + 1, 3), tn]) - v)
    d = LinearAlgebra.normalize(_mesh_vertex(mesh, tri[mod1(j + 2, 3), tn]) - v)
    u, w = LinearAlgebra.normalize(cross(a, b)), LinearAlgebra.normalize(cross(c, d))
    t = dot(u, w)
    # A perpendicular panel projects onto a line. Leave the ordinary
    # rule unchanged even if a rotation rounded the dot product away from zero.
    abs(t) <= 64eps(Float64) && return false
    return _wedges_overlap(a, b, c, d, u, t > 0) ||
           _wedges_overlap(c, d, a, b, w, t > 0)
end

@inline function _folded_panels(mesh, tm, tn)
    for i in 1:3, j in 1:3
        mesh.tri[i, tm] == mesh.tri[j, tn] &&
            return _folded_panels(mesh, tm, tn, i, j)
    end
    return false
end

"""
    adjacent_cell_contribution(mesh, rwg, m_test, n_src, tm, tn,
                                quad_pts_tm, quad_pts_tn,
                                rwg_vals_m, rwg_vals_n,
                                div_m, div_n, Am, An,
                                wq, k,
                                wq_hi, quad_pts_tm_hi, quad_pts_tn_hi)

Compute the EFIE integral for two triangles that touch or lie close together.

The static kernel `1/(4πR)` is integrated over one triangle in closed form, for
the constant and the affine part of the RWG function. The outer rule covers the
other triangle, cut along the projected edges of the first. The result is the
weighted mean of both orders, in which the outer rule on the smaller triangle has
the larger weight. The smooth rest of the Green function uses the product rule.
Both parts use the high rule. This is the rule of `assemble_Z_efie`.

Returns `(vec_part - scl_part)` before multiplication by `-iωμ₀`.
"""
function adjacent_cell_contribution(
    mesh::TriMesh, rwg::RWGData,
    m_test::Int, n_src::Int, tm::Int, tn::Int,
    quad_pts_tm::Vector{Vec3},
    quad_pts_tn::Vector{Vec3},
    rwg_vals_m::Vector{<:SVector{3,<:Number}},
    rwg_vals_n::Vector{<:SVector{3,<:Number}},
    div_m::Number, div_n::Number,
    Am::Real, An::Real,
    wq, k,
    wq_hi, quad_pts_tm_hi::Vector{Vec3}, quad_pts_tn_hi::Vector{Vec3})
    Am, An = map(_float64, (Am, An))

    _validate_mesh_rwg_pair(mesh, rwg)
    a = ntuple(i -> _mesh_vertex(mesh, mesh.tri[i, tm]), 3)
    b = ntuple(i -> _mesh_vertex(mesh, mesh.tri[i, tn]), 3)
    r0, s0 = quad_pts_tm_hi[1], quad_pts_tn_hi[1]
    moments = _close_moments(a, b, triangle_normal(mesh, tm), triangle_normal(mesh, tn),
                             quad_pts_tm_hi, quad_pts_tn_hi, r0, s0, Am, An, wq_hi, k)
    return _moment_entry(moments, eval_rwg(rwg, m_test, r0, tm),
                         eval_rwg(rwg, n_src, s0, tn), div_m, div_n, inv(k^2))
end

# An enclosing sphere per panel gives a conservative, rotation-invariant
# rejection test. The pair loop uses a squared distance, with no square roots.
@inline function _panel_radius(vertices, center)
    return max(norm(vertices[1] - center), norm(vertices[2] - center),
               norm(vertices[3] - center))
end

# Many meshes contain pairs whose spheres touch exactly. The margin of 5 % in the
# distance puts them on the same side of the test whatever the rounding errors
# are. It also covers the copy of such a pair across a thin gap between two
# sheets, or between a sheet and its mirror image. The field in the gap is the
# small difference of the two integrals, so both must use the same rule.
const _CLOSE_PAIR_MARGIN = 1.05
@inline function _panel_bounds_overlap(c1, r1, c2, r2)
    d = c1 - c2
    return dot(d, d) <= (_CLOSE_PAIR_MARGIN * (r1 + r2))^2
end

# Integrate a convex polygon as a fan about its vertex mean.
@inline function _sum_close_polygon(f, total, polygon, count)
    count < 3 && return total
    origin = @inbounds polygon[1]
    offset = zero(Vec3)
    @inbounds for i in 2:count
        offset += polygon[i] - origin
    end
    center = origin + offset / count
    p = @inbounds polygon[count]
    @inbounds for i in 1:count
        q = polygon[i]
        jac = norm(cross(q - p, center - p))
        jac > 0 && (total += f(p, q, center, jac))
        p = q
    end
    return total
end

# The normal field approaches a half-jump over a parallel source triangle.
# Split the test panel along the three projected source edges before outer
# quadrature. Each cut leaves a convex remainder and at most one outside piece.
#
# The line with the least of the panel on its inner side comes first. The pieces
# then depend on the shape of the two triangles and not on the order of their
# vertices. A sheet and its copy across a thin gap get the same pieces even if
# their normals are opposite.
function _sum_close_panels(f::F, total, a, b, normal) where {F}
    first, second, third = ntuple(Val(3)) do j
        x = b[j]
        inward = cross(normal, b[mod1(j + 1, 3)] - x)
        len, radius = norm(inward), _panel_radius(a, x)
        reach = max(dot(a[1] - x, inward), dot(a[2] - x, inward),
                    dot(a[3] - x, inward)) / len
        # Far from the origin the rounding errors of the coordinates are
        # larger than those of their differences.
        tol = 32eps(Float64) * (len + radius) * (norm(x) + radius)
        (reach, x, inward, tol)
    end
    second[1] < first[1] && ((first, second) = (second, first))
    third[1] < second[1] && ((second, third) = (third, second))
    second[1] < first[1] && ((first, second) = (second, first))

    # A cut adds at most one vertex to a piece: 3 → 4 → 5 → 6.
    polygon = MVector{6,Vec3}(undef)
    inside = MVector{6,Vec3}(undef)
    outside = MVector{6,Vec3}(undef)
    for i in 1:3
        polygon[i] = a[i]
    end
    count = 3
    for (_, x, inward, tol) in (first, second, third)
        p = @inbounds polygon[count]
        dp = dot(p - x, inward)
        ni = no = shared = 0
        @inbounds for i in 1:count
            q = polygon[i]
            dq = dot(q - x, inward)
            crosses = min(dp, dq) < -tol && max(dp, dq) > tol
            shared += crosses + (abs(dq) <= tol)
            shared > 2 && break
            if crosses
                cut = p + (dp / (dp - dq)) * (q - p)
                ni += 1
                no += 1
                inside[ni] = cut
                outside[no] = cut
            end
            if dq >= -tol
                ni += 1
                inside[ni] = q
            end
            if dq <= tol
                no += 1
                outside[no] = q
            end
            p, dp = q, dq
        end
        # The two sides share the two ends of the cut and nothing else. With a
        # third common point the panel lies in the cutting plane, as a wall that
        # stands on the source triangle does, and both sides would count it.
        shared > 2 && continue
        ni < 3 && break
        no < 3 && continue
        total = _sum_close_polygon(f, total, outside, no)
        @inbounds for i in 1:ni
            polygon[i] = inside[i]
        end
        count = ni
    end
    return _sum_close_polygon(f, total, polygon, count)
end

# The Green function without its static part is smooth on a triangle only if the
# wave decays little there. Beyond this limit of `-imag(k) * sqrt(area)` the
# source integral covers the whole wave.
const _DECAY_LIMIT = 0.3
_decays_on_panel(k, area) = -imag(k) * sqrt(area) > _DECAY_LIMIT

# Positive half of the Gauss-Legendre rule with six points.
const _EDGE_NODES = ((0.2386191860831969, 0.4679139345726910),
                     (0.6612093864662645, 0.3607615730481386),
                     (0.9324695142031521, 0.1713244923791704))
const _EDGE_PANEL_LENGTH = 2.0

"""
Integrals of `w = e^{-ikR}/R` over the flat triangle `(V1, V2, V3)` with the
distance `R` from `P`: `∫ w dS'` and `∫ (r' - ξ) w dS'` with the projection `ξ` of
`P`, followed by the vector `P - ξ`.

In polar coordinates about `ξ` the radial part of the first integral is
elementary, and the divergence theorem gives the second one, so both are integrals
along the edges:

    ∫ w dS'          = ∮ (e^{-ik|h|} - e^{-ikR})/(ik) dφ
    ∫ (r' - ξ) w dS' = (i/k) ∮ n_edge e^{-ikR} dl

This holds however fast the wave decays. With `s = R0 sinh(u)` along an edge at the
distance `R0` from `P`, the integrands are smooth in `u`.
"""
function _decaying_source_integrals(P::Vec3, V1::Vec3, V2::Vec3, V3::Vec3, k)
    normal = cross(V2 - V1, V3 - V1)
    normal /= norm(normal)
    h = dot(P - V1, normal)
    height = h * normal
    abs_h = abs(h)
    ik = im * k
    potential = zero(ik)
    moment = zero(ik) * V1
    for (A, B) in ((V1, V2), (V2, V3), (V3, V1))
        edge = B - A
        len = norm(edge)
        along = edge / len
        outward = cross(along, normal)
        offset = A - (P - height)
        d = dot(offset, outward)
        s = dot(offset, along)
        R0 = hypot(d, h, eps(len))
        u0, u1 = asinh(s / R0), asinh((s + len) / R0)
        panels = max(1, ceil(Int, (u1 - u0) / _EDGE_PANEL_LENGTH))
        half = (u1 - u0) / (2panels)
        radial = wave = zero(ik)
        for panel in 1:panels, (node, weight) in _EDGE_NODES, x in (-node, node)
            R = R0 * cosh(u0 + (2panel - 1 + x) * half)
            phase = ik * (R - abs_h)
            mean = iszero(phase) ? one(phase) : -expm1(-phase) / phase
            radial += weight * mean * R / (R + abs_h)
            wave += weight * exp(-ik * R) * R
        end
        potential += half * d * radial
        moment += half * wave * outward
    end
    return exp(-ik * abs_h) * potential, (im / k) * moment, height
end

# Outer rules of `_close_moments`: nodes and weights with 7, 28 and 112 points.
const _CLOSE_CELL_RULES = map(tri_quad_rule, (7, 28, 112))

# A basis function is affine on a triangle. The integrals of a kernel G over a pair
# of triangles with the weights 1, r - r0, r' - s0 and (r - r0)⋅(r' - s0) therefore
# give the entries of all basis functions on the pair. `r0` is a point of the first
# triangle and `s0` one of the second.
@inline _pair_moments(potential, test, source, both) = SVector(
    potential, test[1], test[2], test[3], source[1], source[2], source[3], both)
@inline _exchange_triangles(M::SVector{8}) = M[SVector(1, 5, 6, 7, 2, 3, 4, 8)]

# ∫∫ [conj(f)⋅g - conj(∇⋅f) (∇⋅g)/k²] G from these eight integrals `M`, the values of
# `f` at r0 and of `g` at s0, and the two divergences. The terms are ordered so that
# an exchange of the triangles and of two real functions does not change any bit.
# `dot(f, g)` is written out: it permits fused operations, and Julia 1.14 uses them in
# some of the loops that this function is inlined into and not in others.
@inline function _moment_entry(M::SVector{8}, f, g, div_f, div_g, inv_k2)
    half_f, half_g = conj(div_f) / 2, div_g / 2
    affine = half_f * (M[2] * g[1] + M[3] * g[2] + M[4] * g[3]) +
             half_g * (M[5] * conj(f[1]) + M[6] * conj(f[2]) + M[7] * conj(f[3]))
    product = conj(f[1]) * g[1] + conj(f[2]) * g[2] + conj(f[3]) * g[3]
    return (product * M[1] + affine) + (half_f * half_g) * (M[8] - 4 * inv_k2 * M[1])
end

# The eight integrals of the kernel `green` with a product rule. `shift` moves the
# second triangle, for its image in a periodic cell.
@inline function _product_moments(green::F, test, src, w, r0, s0, k,
                                  shift::Vec3=zero(Vec3)) where {F}
    T = complex(promote_type(Float64, typeof(k)))
    total = zero(SVector{8,T})
    @inbounds for i in eachindex(w)
        r = test[i] - shift
        potential, moment = zero(T), zero(SVector{3,T})
        for j in eachindex(w)
            G = green(r, src[j], k) * w[j]
            potential += G
            moment += G * (src[j] - s0)
        end
        x = r - r0
        total += _pair_moments(potential, potential * x, moment, dot(x, moment)) * w[i]
    end
    return total
end

# The eight integrals of the Green function for two flat triangles that coincide,
# touch or lie close together. `a` and `b` are their vertices, `test` and `src`
# quadrature points with the weights `w`.
#
# The static part is exact in one triangle and numerical in the other. It is the
# weighted mean of both orders, for two reasons.
#   * Each pair needs one value for all basis functions on it. Otherwise the
#     charge terms of a closed current loop do not cancel, and the quadrature
#     error that remains grows as 1/k².
#   * A pair on one sheet and its copy across a thin gap must have the same
#     error, whatever the numbers of the triangles are. It then cancels in their
#     small difference, which is the field in the gap.
# The potential of a small triangle varies rapidly over a large one. The squared
# areas as weights leave the numerical integral to the smaller triangle if the
# sizes differ much. The smooth rest of G keeps the product rule. If the wave
# decays within a triangle, all of G takes the place of its static part.
function _close_moments(a, b, normal_a, normal_b, test, src, r0, s0, area_a, area_b,
                        w, k, shift::Vec3=zero(Vec3))
    rule = _CLOSE_CELL_RULES[length(w) <= 7 ? 1 : length(w) <= 28 ? 2 : 3]
    share = inv(1 + (area_a / area_b)^2)
    both_orders(kernel) =
        share * _close_outer_moments(kernel, a, b, normal_b, rule, r0, s0) +
        (1 - share) * _exchange_triangles(
            _close_outer_moments(kernel, b, a, normal_a, rule, s0, r0))
    _decays_on_panel(k, max(area_a, area_b)) && return both_orders(k) / (4π)
    smooth = _product_moments(_greens_smooth_unchecked, test, src, w, r0, s0, k, shift)
    return both_orders(nothing) / (4π) + smooth * (4 * area_a * area_b)
end

# Integrals over the triangle (a, b, c) for a point at the origin: of 1/R without a
# kernel, and of exp(-ikR)/R for the wavenumber k as the kernel.
@inline _source_integrals(::Nothing, a, b, c) =
    _analytical_integral_1overR_unchecked(zero(Vec3), a, b, c, Val(true))
@inline _source_integrals(k, a, b, c) =
    _decaying_source_integrals(zero(Vec3), a, b, c, k)

# The eight integrals of this kernel with the outer rule on the triangle `a` and the
# exact integral over `b`, which needs the scalar integral and the first moment of the
# kernel. The outer rule covers `a`, cut along the projected edges of `b`, where the
# potential bends when the triangles almost coincide.
@inline function _close_outer_moments(kernel, a, b, normal, (nodes, weights), r0, s0)
    init = zero(SVector{8,isnothing(kernel) ? Float64 : ComplexF64})
    return _sum_close_panels(init, a, b, normal) do p, q, center, jac
        panel = init
        @inbounds for i in eachindex(weights)
            u, v = nodes[i]
            r = p + u * (q - p) + v * (center - p)
            S, moment, height = _source_integrals(kernel, b[1] - r, b[2] - r, b[3] - r)
            source = S * ((r - s0) - height) + moment
            x = r - r0
            panel += _pair_moments(S, S * x, source, dot(x, source)) * weights[i]
        end
        return panel * jac
    end
end
