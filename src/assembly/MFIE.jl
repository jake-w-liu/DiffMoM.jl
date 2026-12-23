# MFIE.jl — Magnetic-field (MFIE) and combined-field (CFIE) integral equations
# for closed perfectly conducting (PEC) surfaces.
#
# Conventions: exp(+iωt), G(r,r') = exp(-ikR)/(4πR) with R = |r - r'|, RWG
# basis functions f_n on a closed triangle mesh, Galerkin (RWG) testing, and
# the unit normal n̂ pointing out of the conductor into the field region.
#
# Every DiffMoM PEC system is Z I = v with Z the tested scattered-field
# operator and v minus the tested incident field:
#
#   EFIE:  Z^E_mn = <f_m, E^s[f_n]>,                v^E_m = -<f_m, E^inc>
#   MFIE:  Z^M_mn = <f_m, n̂ × H^s_-[f_n]>
#                 = -(1/2)<f_m, f_n> + <f_m, n̂ × K[f_n]>,
#                                                    v^M_m = -<f_m, n̂ × H^inc>
#   CFIE:  Z^C = α Z^E + (1-α) η Z^M,                v^C = α v^E + (1-α) η v^M
#
# K[J](r) = PV ∫_S ∇G(r,r') × J(r') dS', and H^s_- is the scattered magnetic
# field on the conductor side of S. Z^M I = v^M is -1 times the textbook MFIE
# J/2 - n̂ × K[J] = n̂ × H^inc: it states that the total tangential magnetic
# field vanishes just inside S, the same orientation as the EFIE statement
# (E^s + E^inc)_tan = 0. α = 1 recovers the EFIE and α = 0 gives η times the
# MFIE. For 0 < α < 1, a homogeneous CFIE solution would radiate an interior
# field with E_tan + ((1-α)/α) η n̂ × H = 0 on S, an absorbing condition under
# which the source-free interior problem has only the zero solution at real
# frequencies; the CFIE therefore has no interior resonances.
#
# Discretization of the magnetic-field term on triangle pairs (t_m, t_n). With
# f_n = s_n (r' - p_n) on t_n and ∇G ∥ (r - r'),
#       ∫_{t_n} ∇_r G × f_n dS' = s_n A(r) × (r - p_n),  A(r) = ∫_{t_n} ∇_r G dS',
# so one vector A serves the three functions on t_n.
#   * t_m == t_n, or two triangles on one flat face: f_m · [n̂ × (∇G × f_n)]
#     vanishes identically, because ∇G and f_n lie in the common plane. Only
#     the Gram term -(1/2)<f_m, f_n> remains; the three-point degree-two rule
#     integrates the quadratic product exactly.
#   * t_m and t_n share a vertex or an edge: the terms 1/(4πR) and -k²R/(8π) of G
#     are not smooth at R = 0. Their part of A has a closed form (Graglia 1993).
#     It is logarithmically singular on the shared edge or vertex, so the outer
#     integral uses a tensor Gauss-Legendre rule graded toward it
#     (`_mfie_graded_rules`). The rest of G uses the `near_quad_order` rule on
#     both triangles. If a triangle is not small against the wavelength and the
#     skin depth, this rest is not smooth either. A then contains the whole wave.
#   * folded neighbors with overlapping projections, neighbors with a small
#     angle between them at their only common vertex, or disjoint panels with
#     overlapping centroid spheres: use the same inner extraction and split the
#     outer rule at projected source edges.
#   * remaining pairs: product quadrature with the `quad_order` rule.

export assemble_Z_mfie, assemble_Z_cfie, assemble_Z_pec

const _PEC_FORMULATIONS = (:efie, :mfie, :cfie)
const _DEFAULT_CFIE_ALPHA = 0.5
const _MFIE_GRAM_QUAD_ORDER = 3   # degree-two rule: exact for f_m · f_n

"""
Precomputed geometry and quadrature data for MFIE entries on a closed,
outward-oriented RWG mesh. `half_scale[s, n]` and `half_vertex[s, n]` store
`f_n = half_scale * (r - half_vertex)` on side `s` (1 = T+, 2 = T-).
"""
struct MFIEApplyCache
    mesh::TriMesh
    rwg::RWGData
    k::ComplexF64
    tri_ids::Matrix{Int}               # (2, N) supporting triangles
    half_scale::Matrix{Float64}        # (2, N)
    half_vertex::Matrix{Vec3}          # (2, N)
    tri_bases::Matrix{Int}             # (3, Nt) basis indices on each triangle
    tri_sides::Matrix{Int}             # (3, Nt) side of that basis (1 or 2)
    normals::Vector{Vec3}              # outward unit normals
    centroids::Vector{Vec3}
    radii::Vector{Float64}
    areas::Vector{Float64}
    vertices::Vector{NTuple{3,Vec3}}
    wq::Vector{Float64}                # rule for pairs without a common vertex
    pts::Vector{Vector{Vec3}}
    wq_hi::Vector{Float64}             # rule for the smooth part of ∇G on close pairs
    pts_hi::Vector{Vector{Vec3}}
    wq_gram::Vector{Float64}           # exact Gram rule
    pts_gram::Vector{Vector{Vec3}}
    # Graded outer rules on the test triangle of a touching pair, weights
    # excluding the factor 2A_m:
    #   edge pair (shared P,Q; third vertex O): r = E + y (O - E), E = P + x (Q - P)
    #   vertex pair (shared V; others A,B):     r = V + ρ ((1-t)(A-V) + t(B-V))
    edge_rule::Vector{NTuple{3,Float64}}       # (x, y, weight)
    vertex_rule::Vector{NTuple{3,Float64}}     # (t, ρ, weight)
end

"""
Entry evaluator for the CFIE `α Z^E + (1-α) η Z^M`. A zero weight skips the
corresponding operator, so `α = 1` and `α = 0` reproduce the EFIE and
`η` times the MFIE entries exactly.
"""
struct CFIEApplyCache{TE<:EFIEApplyCache}
    efie::TE
    mfie::MFIEApplyCache
    alpha::Float64
    efie_weight::Float64          # α
    mfie_weight::ComplexF64       # (1 - α) η
end

function _validated_pec_formulation(formulation::Symbol)
    formulation in _PEC_FORMULATIONS ||
        throw(ArgumentError(
            "formulation must be :efie, :mfie, or :cfie, got :$formulation"))
    return formulation
end

function _validated_cfie_alpha(alpha)
    alpha isa Real ||
        throw(ArgumentError("CFIE alpha must be real, got $(typeof(alpha))"))
    value = Float64(alpha)
    isfinite(value) && 0.0 <= value <= 1.0 ||
        throw(ArgumentError(
            "CFIE alpha must be finite and lie in [0, 1], got $alpha"))
    return value
end

function _validated_mfie_wavenumber(k)
    k isa Number ||
        throw(ArgumentError(
            "MFIE wavenumber must be numeric, got $(typeof(k))"))
    kc = try
        ComplexF64(k)
    catch err
        err isa InexactError || rethrow()
        throw(ArgumentError("MFIE wavenumber is outside the ComplexF64 range"))
    end
    isfinite(kc) && !iszero(kc) ||
        throw(ArgumentError(
            "MFIE wavenumber must be finite and nonzero, got $k"))
    return kc
end

function _validated_cfie_eta(eta0)
    eta0 isa Number ||
        throw(ArgumentError(
            "CFIE eta0 must be numeric, got $(typeof(eta0))"))
    eta = ComplexF64(eta0)
    isfinite(eta) && !iszero(eta) ||
        throw(ArgumentError(
            "CFIE eta0 must be finite and nonzero, got $eta0"))
    return eta
end

"""
Check that every triangle carries exactly three RWG half-functions, i.e. that
all mesh edges are interior two-triangle edges of a closed surface, and
return the per-triangle basis/side tables.
"""
function _closed_surface_triangle_bases(mesh::TriMesh, rwg::RWGData)
    _validate_mesh_rwg_pair(mesh, rwg)
    rwg.has_periodic_bloch &&
        throw(ArgumentError(
            "MFIE, CFIE and dielectric surface equations require " *
            "non-periodic RWG functions on a closed surface"))
    eltype(rwg.coeff_plus) <: Real && eltype(rwg.coeff_minus) <: Real ||
        throw(ArgumentError(
            "MFIE, CFIE and dielectric surface equations require real RWG " *
            "side coefficients"))
    Nt = ntriangles(mesh)
    N = rwg.nedges
    counts = zeros(Int, Nt)
    tri_bases = zeros(Int, 3, Nt)
    tri_sides = zeros(Int, 3, Nt)
    @inbounds for n in 1:N
        for (side, t) in ((1, rwg.tplus[n]), (2, rwg.tminus[n]))
            1 <= t <= Nt ||
                throw(ArgumentError("RWG function $n references triangle $t"))
            counts[t] += 1
            counts[t] <= 3 ||
                throw(ArgumentError(
                    "triangle $t supports more than three RWG functions"))
            tri_bases[counts[t], t] = n
            tri_sides[counts[t], t] = side
        end
        rwg.tplus[n] != rwg.tminus[n] ||
            throw(ArgumentError("RWG function $n has coincident triangles"))
    end
    open_triangles = count(!=(3), counts)
    open_triangles == 0 ||
        throw(ArgumentError(
            "MFIE, CFIE and dielectric surface equations require a closed " *
            "surface: $open_triangles triangle(s) " *
            "have boundary or non-manifold edges. Use the EFIE for open " *
            "surfaces."))
    return tri_bases, tri_sides
end

# Number of the first triangle of the connected component of every triangle.
function _surface_component_roots(rwg::RWGData, Nt::Int)
    parent = collect(1:Nt)
    @inline function find_root(x::Int)
        @inbounds while parent[x] != x
            parent[x] = parent[parent[x]]
            x = parent[x]
        end
        return x
    end
    @inbounds for n in 1:rwg.nedges
        a = find_root(rwg.tplus[n])
        b = find_root(rwg.tminus[n])
        a == b && continue
        a < b ? (parent[b] = a) : (parent[a] = b)
    end
    roots = Vector{Int}(undef, Nt)
    @inbounds for t in 1:Nt
        roots[t] = find_root(t)
    end
    return roots
end

# True when triangle `t` traverses its edge from vertex `a` to vertex `b`.
@inline function _triangle_traverses_edge(mesh::TriMesh, t::Int, a::Int, b::Int)
    @inbounds for i in 1:3
        mesh.tri[i, t] == a && return mesh.tri[mod1(i + 1, 3), t] == b
    end
    throw(ArgumentError("vertex $a does not belong to triangle $t"))
end

"""
    _closed_surface_outward_normals(mesh, rwg)

Return outward unit normals for a closed RWG mesh. Connected components are
found through the RWG edges; the sign of each component's enclosed signed
volume decides whether its triangle winding points outward. The volume sum is
compared with a floating-point summation bound, so an undetermined
orientation (e.g. a zero-volume surface) raises an error instead of guessing.
"""
function _closed_surface_outward_normals(mesh::TriMesh, rwg::RWGData)
    _validate_mesh_rwg_pair(mesh, rwg)
    # A consistently oriented surface traverses every shared edge in opposite
    # directions from its two triangles; otherwise no single normal sign per
    # component exists.
    @inbounds for n in 1:rwg.nedges
        a = rwg.evert[1, n]
        b = rwg.evert[2, n]
        _triangle_traverses_edge(mesh, rwg.tplus[n], a, b) !=
            _triangle_traverses_edge(mesh, rwg.tminus[n], a, b) ||
            throw(ArgumentError(
                "triangles $(rwg.tplus[n]) and $(rwg.tminus[n]) traverse " *
                "their shared edge in the same direction; MFIE, CFIE and " *
                "dielectric surface equations need a consistently oriented " *
                "closed surface"))
    end
    Nt = ntriangles(mesh)
    roots = _surface_component_roots(rwg, Nt)
    volume = zeros(Float64, Nt)
    magnitude = zeros(Float64, Nt)
    members = zeros(Int, Nt)
    @inbounds for t in 1:Nt
        root = roots[t]
        origin = _mesh_vertex(mesh, mesh.tri[1, root])
        a = _mesh_vertex(mesh, mesh.tri[1, t]) - origin
        b = _mesh_vertex(mesh, mesh.tri[2, t]) - origin
        c = _mesh_vertex(mesh, mesh.tri[3, t]) - origin
        volume[root] += dot(a, cross(b, c))
        magnitude[root] += norm(a) * norm(b) * norm(c)
        members[root] += 1
    end
    orientation = zeros(Float64, Nt)
    @inbounds for t in 1:Nt
        roots[t] == t || continue
        # Each triple product carries a rounding error below 8u‖a‖‖b‖‖c‖ and
        # the summation adds at most (members-1)u times the absolute sum.
        bound = (members[t] + 8) * eps(Float64) * magnitude[t]
        isfinite(volume[t]) && abs(volume[t]) > bound ||
            throw(ArgumentError(
                "cannot determine the outward normal of the closed surface " *
                "component containing triangle $t: its signed volume " *
                "$(volume[t] / 6) is not resolved by the rounding bound"))
        orientation[t] = volume[t] > 0 ? 1.0 : -1.0
    end
    normals = Vector{Vec3}(undef, Nt)
    @inbounds for t in 1:Nt
        normals[t] = orientation[roots[t]] * triangle_normal(mesh, t)
    end
    return normals
end

function _mfie_cache_fixed_payload_bytes(N::Int, Nt::Int, Nq::Int,
                                         Nq_hi::Int, Nq_gram::Int,
                                         singular_quad_points::Int=0)
    per_triangle = BigInt(Nq + Nq_hi + Nq_gram) * sizeof(Vec3) +
                   3 * (sizeof(Vector{Vec3}) + _EFIE_EMPTY_VECTOR_BYTES) +
                   2 * sizeof(Vec3) + 2 * sizeof(Float64) +
                   sizeof(NTuple{3,Vec3}) + 6 * sizeof(Int)
    per_basis = BigInt(2) * (sizeof(Int) + sizeof(Float64) + sizeof(Vec3))
    total = BigInt(Nt) * per_triangle + BigInt(N) * per_basis +
            BigInt(Nq + Nq_hi + Nq_gram) * sizeof(Float64)
    total += 2 * big(singular_quad_points)^2 * sizeof(NTuple{3,Float64})
    total <= typemax(Int) ||
        throw(ArgumentError("MFIE cache fixed-payload estimate overflows Int"))
    return Int(total)
end

"""
Tensor Gauss-Legendre rules on the test triangle of a touching pair. With the
exact inner integral of `∇(1/R)`, the outer integrand of a pair sharing an
edge is logarithmically singular along that edge, and of a pair sharing a
vertex at that vertex; an ungraded rule then converges only at first order.
The edge rule is graded in the distance from the shared edge, `y = u^q`, and
uses plain Gauss-Legendre along the edge; the vertex rule is graded in the
distance from the shared vertex, `ρ = u^q`. The substitution turns
`log y dy` into `q² u^(q-1) log u du`, which Gauss-Legendre integrates at a
high algebraic rate.
"""
function _mfie_graded_rules(points::Int, grading::Int)
    points >= 1 ||
        throw(ArgumentError(
            "singular_quad_points must be positive, got $points"))
    grading >= 1 ||
        throw(ArgumentError("MFIE grading exponent must be positive"))
    nodes, weights = gauss_legendre(points)
    s = (nodes .+ 1) ./ 2
    ws = weights ./ 2
    q = grading
    edge_rule = NTuple{3,Float64}[]
    vertex_rule = NTuple{3,Float64}[]
    sizehint!(edge_rule, points^2)
    sizehint!(vertex_rule, points^2)
    for (x, wx) in zip(s, ws), (u, wu) in zip(s, ws)
        y = u^q
        push!(edge_rule, (x, y, wx * wu * q * u^(q - 1) * (1 - y)))
    end
    for (t, wt) in zip(s, ws), (u, wu) in zip(s, ws)
        rho = u^q
        push!(vertex_rule, (t, rho, wt * wu * q * u^(q - 1) * rho))
    end
    return edge_rule, vertex_rule
end

# Grading exponent of the touching-pair outer rules (y = u^3, ρ = u^3); chosen
# from a convergence study against an independent reference quadrature.
const _MFIE_SINGULAR_GRADING = 3
const _MFIE_SINGULAR_POINTS = 8

_build_mfie_cache(mesh::TriMesh, rwg::RWGData, k; kwargs...) =
    _build_magnetic_cache(mesh, rwg, _validated_mfie_wavenumber(k); kwargs...)

function _build_magnetic_cache(mesh::TriMesh, rwg::RWGData, kc::ComplexF64;
                               quad_order::Int=3,
                               near_quad_order::Int=7,
                               singular_quad_points::Int=_MFIE_SINGULAR_POINTS,
                               singular_grading::Int=_MFIE_SINGULAR_GRADING,
                               max_cache_bytes::Integer=
                                   _default_max_dense_payload_bytes())
    _validate_mesh_rwg_pair(mesh, rwg)
    singular_quad_points >= 1 ||
        throw(ArgumentError("singular_quad_points must be positive, got $singular_quad_points"))
    xi, wq = tri_quad_rule(quad_order)
    xi_hi, wq_hi = tri_quad_rule(near_quad_order)
    xi_gram, wq_gram = tri_quad_rule(_MFIE_GRAM_QUAD_ORDER)
    N = rwg.nedges
    Nt = ntriangles(mesh)
    fixed_payload = _mfie_cache_fixed_payload_bytes(
        N, Nt, length(wq), length(wq_hi), length(wq_gram), singular_quad_points)
    _enforce_payload_limit(
        fixed_payload, max_cache_bytes, "MFIE cache", "max_cache_bytes")
    tri_bases, tri_sides = _closed_surface_triangle_bases(mesh, rwg)
    edge_rule, vertex_rule = _mfie_graded_rules(
        singular_quad_points, singular_grading)
    normals = _closed_surface_outward_normals(mesh, rwg)

    centroids = Vector{Vec3}(undef, Nt)
    radii = Vector{Float64}(undef, Nt)
    areas = Vector{Float64}(undef, Nt)
    vertices = Vector{NTuple{3,Vec3}}(undef, Nt)
    pts = Vector{Vector{Vec3}}(undef, Nt)
    pts_hi = Vector{Vector{Vec3}}(undef, Nt)
    pts_gram = Vector{Vector{Vec3}}(undef, Nt)
    for t in 1:Nt
        vertices[t] = (_mesh_vertex(mesh, mesh.tri[1, t]),
                       _mesh_vertex(mesh, mesh.tri[2, t]),
                       _mesh_vertex(mesh, mesh.tri[3, t]))
        centroids[t] = triangle_center(mesh, t)
        radii[t] = _panel_radius(vertices[t], centroids[t])
        areas[t] = triangle_area(mesh, t)
        isfinite(areas[t]) && areas[t] > 0 ||
            throw(ArgumentError("triangle $t has zero or non-finite area"))
        pts[t] = tri_quad_points(mesh, t, xi)
        pts_hi[t] = tri_quad_points(mesh, t, xi_hi)
        pts_gram[t] = tri_quad_points(mesh, t, xi_gram)
    end

    tri_ids = Matrix{Int}(undef, 2, N)
    half_scale = Matrix{Float64}(undef, 2, N)
    half_vertex = Matrix{Vec3}(undef, 2, N)
    @inbounds for n in 1:N
        tri_ids[1, n] = rwg.tplus[n]
        tri_ids[2, n] = rwg.tminus[n]
        # f_n = c+ (l / 2A+) (r - p+) on T+ and c- (l / 2A-) (p- - r) on T-.
        half_scale[1, n] = Float64(rwg.coeff_plus[n]) * rwg.len[n] /
                           (2 * rwg.area_plus[n])
        half_scale[2, n] = -Float64(rwg.coeff_minus[n]) * rwg.len[n] /
                           (2 * rwg.area_minus[n])
        half_vertex[1, n] = _mesh_vertex(mesh, rwg.vplus_opp[n])
        half_vertex[2, n] = _mesh_vertex(mesh, rwg.vminus_opp[n])
        isfinite(half_scale[1, n]) && isfinite(half_scale[2, n]) ||
            throw(ArgumentError(
                "RWG function $n has a non-finite amplitude l/(2A)"))
    end

    return MFIEApplyCache(mesh, rwg, kc, tri_ids, half_scale, half_vertex,
                          tri_bases, tri_sides, normals, centroids, radii, areas,
                          vertices, wq, pts, wq_hi, pts_hi, wq_gram, pts_gram,
                          edge_rule, vertex_rule)
end

# The same geometry at another wavenumber.
_magnetic_cache_with_wavenumber(cache::MFIEApplyCache, kc::ComplexF64) =
    MFIEApplyCache(cache.mesh, cache.rwg, kc,
                   (getfield(cache, i) for i in 4:fieldcount(MFIEApplyCache))...)

# A(r) = ∫_{t_n} ∇_r G dS' at a test point r ∉ t_n with the product rule
@inline function _mfie_gradient(cache::MFIEApplyCache, tn::Int, r::Vec3)
    A = zero(CVec3)
    @inbounds for (rp, w) in zip(cache.pts[tn], cache.wq)
        A += w * _grad_greens_unchecked(r, rp, cache.k)
    end
    return 2 * cache.areas[tn] * A
end

# G without the terms 1/(4πR) - k²R/(8π) is smooth on a pair of triangles only below
# this limit of |k|·sqrt(area). Above it the graded rules integrate all of G.
const _MFIE_WAVE_LIMIT = 1.5
@inline _spans_wave(cache::MFIEApplyCache, tm::Int, tn::Int) =
    abs(cache.k) * sqrt(max(cache.areas[tm], cache.areas[tn])) > _MFIE_WAVE_LIMIT

const _WAVE_EDGE_RULE = Tuple(zip(gauss_legendre(8)...))
const _WAVE_EDGE_PANEL = 3.0

"""
`∫ ∇_r (e^{-ikR}/R) dS'` over the flat triangle `(V1, V2, V3)` for the observation
point `r = 0`.

The component along the plane of the triangle is `-∮ n_edge e^{-ikR}/R dl`. In polar
coordinates about the projection of `r` the radial integral of the normal component
is elementary. For the height `h` of `r` above the plane it leaves

    -sign(h) ∮ [e^{-ik|h|} - (|h|/R) e^{-ikR}] dφ .

This holds however fast the wave decays. With `s = R0 sinh(u)` along an edge at the
distance `R0` from `r`, both integrands are smooth in `u`.
"""
function _wave_source_gradient(V1::Vec3, V2::Vec3, V3::Vec3, k::ComplexF64)
    normal = cross(V2 - V1, V3 - V1)
    normal /= norm(normal)
    h = -dot(V1, normal)
    abs_h = abs(h)
    ik = im * k
    front = exp(-ik * abs_h)
    in_plane = zero(CVec3)
    across = zero(ik)
    for (A, B) in ((V1, V2), (V2, V3), (V3, V1))
        len = norm(B - A)
        along = (B - A) / len
        outward = cross(along, normal)
        d, s = dot(A, outward), dot(A, along)
        R0 = sqrt(d^2 + h^2 + (eps() * len)^2)
        u0, u1 = asinh(s / R0), asinh((s + len) / R0)
        panels = max(1, ceil(Int, (u1 - u0) / _WAVE_EDGE_PANEL))
        half = (u1 - u0) / (2panels)
        line = angle = zero(ik)
        for panel in 1:panels, (x, w) in _WAVE_EDGE_RULE
            R = R0 * cosh(u0 + (2panel - 1 + x) * half)
            wave = exp(-ik * R)
            phase = ik * (R - abs_h)
            slope = abs2(phase) > 0.25 ? (front - wave) / (R - abs_h) :
                    ik * front * _green_exprel(-phase)
            line += w * wave
            angle += w * (wave + R * slope) / (R + abs_h)
        end
        in_plane -= half * line * outward
        across += half * d * angle
    end
    return in_plane - sign(h) * across * normal
end

# A(r) for the terms 1/(4πR) - k²R/(8π) of G in closed form, or for all of G
@inline function _mfie_singular_gradient(cache::MFIEApplyCache, tn::Int, r::Vec3,
                                         whole_wave::Bool)
    V1, V2, V3 = cache.vertices[tn]
    whole_wave && return _INV_FOUR_PI * _wave_source_gradient(
        V1 - r, V2 - r, V3 - r, cache.k)
    S, moment, height, gradient = _analytical_integral_1overR_unchecked(
        zero(Vec3), V1 - r, V2 - r, V3 - r, Val(true))
    # Near the plane, far away, or for a thin triangle the gradient needs the checks.
    radius = cache.radii[tn]
    if norm(height) < 1e-6 * radius || cache.areas[tn] < 1e-4 * radius^2 ||
       norm(r - cache.centroids[tn]) > 5 * radius
        gradient = grad_analytical_integral_1overR(r, V1, V2, V3)
    end
    return _INV_FOUR_PI * (gradient - cache.k^2 / 2 * (S * height - moment))
end

# and for the other terms with the `near_quad_order` rule
@inline function _mfie_smooth_gradient(cache::MFIEApplyCache, tn::Int, r::Vec3)
    A = zero(CVec3)
    @inbounds for (rp, w) in zip(cache.pts_hi[tn], cache.wq_hi)
        A += w * _grad_greens_smooth_unchecked(r, rp, cache.k)
        distance = norm(r - rp)
        iszero(distance) ||
            (A += (w * cache.k^2 * _INV_FOUR_PI / 2distance) * (r - rp))
    end
    return 2 * cache.areas[tn] * A
end

# The MFIE and the CFIE test n̂ × I with f_m, the dielectric equations test I,
# where I = ∫ ∇G × f_n dS'. Since f_m · (n̂ × I) = (f_m × n̂) · I, the two differ
# only in the vector that multiplies I.
struct _RotatedTest end
struct _DirectTest end
@inline _mfie_test_vector(::_RotatedTest, f::Vec3, normal::Vec3) = cross(f, normal)
@inline _mfie_test_vector(::_DirectTest, f::Vec3, ::Vec3) = f

# Add the test point r with the weight W to the block, from A(r).
@inline function _mfie_accumulate_point!(block::MMatrix{3,3,ComplexF64},
                                         cache::MFIEApplyCache,
                                         tm::Int, tn::Int, r::Vec3,
                                         W::Float64, A, test)
    normal = cache.normals[tm]
    tested = ntuple(Val(3)) do lm
        @inbounds m, side_m = cache.tri_bases[lm, tm], cache.tri_sides[lm, tm]
        @inbounds (W * cache.half_scale[side_m, m]) * _mfie_test_vector(
            test, r - cache.half_vertex[side_m, m], normal)
    end
    @inbounds for ln in 1:3
        n = cache.tri_bases[ln, tn]
        side_n = cache.tri_sides[ln, tn]
        In = cache.half_scale[side_n, n] * cross(A, r - cache.half_vertex[side_n, n])
        for lm in 1:3
            block[lm, ln] += dot(tested[lm], In)
        end
    end
    return block
end

# True when two triangles lie in one coordinate plane, which certifies that they
# are exactly coplanar.
@inline _share_coordinate_plane(a, b) = any(1:3) do d
    a[1][d] == a[2][d] == a[3][d] == b[1][d] == b[2][d] == b[3][d]
end

# True when two triangles lie in one plane. Both ∇G and the source half-RWG are
# tangent there, so ∇G × f is normal to the plane and vanishes with either test
# vector. Triangles with the same outward normal lie on one flat face when their
# offset is within the rounding errors of the coordinates. Opposite normals can
# belong to the two sides of a gap. The field jumps across it however small it is,
# so these triangles must be exactly coplanar.
@inline function _coplanar_panels(cache::MFIEApplyCache, tm::Int, tn::Int)
    na, nb = cache.normals[tm], cache.normals[tn]
    alignment = dot(na, nb)
    abs(alignment) > 0.999 || return false
    alignment > 0 ||
        return _share_coordinate_plane(cache.vertices[tm], cache.vertices[tn])
    a, b = cache.centroids[tm], cache.centroids[tn]
    ra, rb = cache.radii[tm], cache.radii[tn]
    offset = b - a
    reach = norm(offset) + ra + rb
    # Rounded coordinates tilt a normal by eps·|x|·radius/area.
    tolerance = 8eps(Float64) * (max(norm(a), norm(b)) + reach) * reach *
                max(ra / cache.areas[tm], rb / cache.areas[tn])
    return max(abs(dot(offset, na)), abs(dot(offset, nb)),
               max(ra, rb) * norm(na - nb)) <= tolerance
end

# Sine of the angle between the unit vector `a` and the wedge between `c` and `d`
@inline function _wedge_distance(a::Vec3, c::Vec3, d::Vec3)
    normal = LinearAlgebra.normalize(cross(c, d))
    dot(normal, cross(c, a)) > 0 && dot(normal, cross(a, d)) > 0 &&
        return abs(dot(a, normal))
    return sqrt(max(0.0, 1 - max(0.0, dot(a, c), dot(a, d))^2))
end

# True when less than 17 degrees separate the triangles `x` and `y` at their only
# common vertex x[i] = y[j]. On the narrow wall of a thin body they stay close along
# a whole edge, and the rule graded toward the vertex is too coarse there.
@inline function _narrow_vertex_gap(x, y, i::Int, j::Int)
    direction(z, l, m) = LinearAlgebra.normalize(z[mod1(l + m, 3)] - z[l])
    a, b = direction(x, i, 1), direction(x, i, 2)
    c, d = direction(y, j, 1), direction(y, j, 2)
    return min(_wedge_distance(a, c, d), _wedge_distance(b, c, d),
               _wedge_distance(c, a, b), _wedge_distance(d, a, b)) < 0.3
end

# Part of the height of a triangle above a corner or an edge that a wave from there
# reaches before it has decayed by a factor of 3000
@inline _wave_reach(k, height) = 8 / max(8.0, -imag(k) * height)

function _mfie_close_block(cache, tm, tn, whole_wave, test)
    a, b = cache.vertices[tm], cache.vertices[tn]
    init = zero(SMatrix{3,3,ComplexF64,9})
    normal = triangle_normal(cache.mesh, tn)
    return _sum_close_panels(init, a, b, normal) do p, q, center, jac
        block = zero(MMatrix{3,3,ComplexF64})
        @inbounds for (x, y, w) in cache.edge_rule
            e = p + x * (q - p)
            r = e + y * (center - e)
            _mfie_accumulate_point!(
                block, cache, tm, tn, r, w * jac,
                _mfie_singular_gradient(cache, tn, r, whole_wave), test)
        end
        return SMatrix(block)
    end
end

"""
Local 3×3 block of `<f_m, n̂ × ∫_{t_n} ∇G × f_n dS'>` restricted to the test
triangle `tm` for the three RWG half-functions on `tm` (rows) and on `tn`
(columns), `tm != tn`. Pairs sharing a vertex or an edge use the analytical
inner integral of the terms of `∇G` that are not smooth, and the graded outer
rules. Folded neighbors with overlapping projections, vertex neighbors with a
small angle between them and disjoint pairs with overlapping centroid spheres
use a graded polygon rule. If a triangle is not small against the wavelength and
the skin depth, these pairs integrate the whole wave over the source triangle.
Remaining pairs use the product rule. With `test=_DirectTest()` the block is
`<f_m, ∫_{t_n} ∇G × f_n dS'>`, the coupling of the dielectric equations.
"""
function _mfie_pair_block(cache::MFIEApplyCache, tm::Int, tn::Int,
                          test=_RotatedTest())
    tri = cache.mesh.tri
    shared = 0
    first_shared = 0
    second_shared = 0
    source_shared = 0
    @inbounds for i in 1:3, j in 1:3
        if tri[i, tm] == tri[j, tn]
            shared += 1
            shared == 1 ? (first_shared = i) : (second_shared = i)
            source_shared = j
        end
    end
    shared <= 2 ||
        throw(ArgumentError("triangles $tm and $tn coincide"))
    _coplanar_panels(cache, tm, tn) && return zero(SMatrix{3,3,ComplexF64,9})
    twice_area = 2 * cache.areas[tm]
    block = zero(MMatrix{3,3,ComplexF64})
    if shared == 0 && !_panel_bounds_overlap(
            cache.centroids[tm], cache.radii[tm], cache.centroids[tn], cache.radii[tn])
        @inbounds for (r, w) in zip(cache.pts[tm], cache.wq)
            _mfie_accumulate_point!(block, cache, tm, tn, r, w * twice_area,
                                    _mfie_gradient(cache, tn, r), test)
        end
        return SMatrix(block)
    end
    whole_wave = _spans_wave(cache, tm, tn)
    if !whole_wave
        @inbounds for (r, w) in zip(cache.pts_hi[tm], cache.wq_hi)
            _mfie_accumulate_point!(block, cache, tm, tn, r, w * twice_area,
                                    _mfie_smooth_gradient(cache, tn, r), test)
        end
    end
    vertices = cache.vertices[tm]
    if shared == 0 || _folded_panels(cache.mesh, tm, tn) ||
       (shared == 1 && _narrow_vertex_gap(
           vertices, cache.vertices[tn], first_shared, source_shared))
        return SMatrix(block) + _mfie_close_block(cache, tm, tn, whole_wave, test)
    elseif shared == 1
        V = vertices[first_shared]
        A = vertices[mod1(first_shared + 1, 3)]
        B = vertices[mod1(first_shared + 2, 3)]
        reach = whole_wave ? _wave_reach(cache.k, twice_area / norm(B - A)) : 1.0
        @inbounds for (t, rho, w) in cache.vertex_rule
            r = V + reach * rho * ((1 - t) * (A - V) + t * (B - V))
            _mfie_accumulate_point!(
                block, cache, tm, tn, r, reach^2 * w * twice_area,
                _mfie_singular_gradient(cache, tn, r, whole_wave), test)
        end
    else
        P = vertices[first_shared]
        Q = vertices[second_shared]
        O = vertices[6 - first_shared - second_shared]
        reach = whole_wave ? _wave_reach(cache.k, twice_area / norm(Q - P)) : 1.0
        @inbounds for (x, y, w) in cache.edge_rule
            E = P + x * (Q - P)
            r = E + reach * y * (O - E)
            # The weights contain the width 1 - y of the triangle at the height y.
            width = (1 - reach * y) / (1 - y)
            _mfie_accumulate_point!(
                block, cache, tm, tn, r, reach * width * w * twice_area,
                _mfie_singular_gradient(cache, tn, r, whole_wave), test)
        end
    end
    return SMatrix(block)
end

"""Local 3×3 Gram block `∫_t f_m · f_n dS` on triangle `t` (exact rule)."""
function _mfie_gram_block(cache::MFIEApplyCache, t::Int)
    twice_area = 2 * cache.areas[t]
    points = cache.pts_gram[t]
    block = zero(MMatrix{3,3,Float64})
    @inbounds for q in eachindex(cache.wq_gram)
        r = points[q]
        W = cache.wq_gram[q] * twice_area
        for ln in 1:3
            n = cache.tri_bases[ln, t]
            side_n = cache.tri_sides[ln, t]
            fn = cache.half_scale[side_n, n] * (r - cache.half_vertex[side_n, n])
            for lm in 1:3
                m = cache.tri_bases[lm, t]
                side_m = cache.tri_sides[lm, t]
                fm = cache.half_scale[side_m, m] *
                     (r - cache.half_vertex[side_m, m])
                block[lm, ln] += W * dot(fm, fn)
            end
        end
    end
    return SMatrix(block)
end

@inline function _mfie_local_index(cache::MFIEApplyCache, t::Int, n::Int)
    @inbounds for l in 1:3
        cache.tri_bases[l, t] == n && return l
    end
    throw(ArgumentError("RWG function $n is not supported on triangle $t"))
end

@inline function _finalize_mfie_entry(value::ComplexF64, m::Int, n::Int)
    isfinite(value) ||
        throw(OverflowError(
            "MFIE entry ($m, $n) is outside the representable ComplexF64 range"))
    return value
end

"""
    _mfie_entry(cache, m, n)

MFIE entry `Z^M_mn = -(1/2)<f_m, f_n> + <f_m, n̂ × K[f_n]>` evaluated from the
same triangle-pair blocks as the dense assembly.
"""
function _mfie_entry(cache::MFIEApplyCache, m::Int, n::Int)
    value = zero(ComplexF64)
    @inbounds for side_m in 1:2
        tm = cache.tri_ids[side_m, m]
        lm = _mfie_local_index(cache, tm, m)
        for side_n in 1:2
            tn = cache.tri_ids[side_n, n]
            ln = _mfie_local_index(cache, tn, n)
            if tm == tn
                value -= 0.5 * _mfie_gram_block(cache, tm)[lm, ln]
            else
                value += _mfie_pair_block(cache, tm, tn)[lm, ln]
            end
        end
    end
    return _finalize_mfie_entry(value, m, n)
end

function _cfie_entry(cache::CFIEApplyCache, m::Int, n::Int)
    value = zero(ComplexF64)
    iszero(cache.efie_weight) ||
        (value += cache.efie_weight * _efie_entry(cache.efie, m, n))
    iszero(cache.mfie_weight) ||
        (value += cache.mfie_weight * _mfie_entry(cache.mfie, m, n))
    isfinite(value) ||
        throw(OverflowError(
            "CFIE entry ($m, $n) is outside the representable ComplexF64 range"))
    return value
end

# Entry caches accepted by the ACA, MLFMA near-field, and preconditioner paths.
const _PECKernelCache = Union{EFIEApplyCache,MFIEApplyCache,CFIEApplyCache}

_pec_cache_rwg(cache::EFIEApplyCache) = cache.rwg
_pec_cache_rwg(cache::MFIEApplyCache) = cache.rwg
_pec_cache_rwg(cache::CFIEApplyCache) = cache.mfie.rwg

# Uniform entry evaluator used by the ACA and near-field preconditioner paths.
@inline _pec_kernel_entry(cache::EFIEApplyCache, m::Int, n::Int) =
    _efie_entry(cache, m, n)
@inline _pec_kernel_entry(cache::MFIEApplyCache, m::Int, n::Int) =
    _mfie_entry(cache, m, n)
@inline _pec_kernel_entry(cache::CFIEApplyCache, m::Int, n::Int) =
    _cfie_entry(cache, m, n)

"""
Greedy coloring of the triangle edge-adjacency graph. Triangles of one color
share no RWG function, so threads assembling different test (source) triangles
of one color write disjoint matrix rows (columns). A closed mesh has edge degree
three, so at most four colors are used.
"""
function _mfie_triangle_color_classes(cache::MFIEApplyCache)
    Nt = length(cache.areas)
    colors = zeros(Int, Nt)
    @inbounds for t in 1:Nt
        used = 0
        for l in 1:3
            n = cache.tri_bases[l, t]
            other = cache.tri_ids[3 - cache.tri_sides[l, t], n]
            colors[other] > 0 && (used |= 1 << (colors[other] - 1))
        end
        color = 1
        while (used >> (color - 1)) & 1 == 1
            color += 1
        end
        colors[t] = color
    end
    classes = [Int[] for _ in 1:maximum(colors; init=0)]
    @inbounds for t in 1:Nt
        push!(classes[colors[t]], t)
    end
    return classes
end

# Sine and cosine without branches, so that a loop with them can be vectorized. The
# reduction is exact up to the limit, and the polynomials are those of fdlibm.
const _LOOP_SINCOS_LIMIT = 2.0^16
@inline function _loop_sincos(x::Float64)
    n = round(x * 0.6366197723675814)
    y = x - n * 1.5707963267341256
    y -= n * 6.077100506303966e-11
    y -= n * 2.0222662487959506e-21
    z = y * y
    s = muladd(y * z, evalpoly(z, (
        -0.16666666666666632, 0.00833333333332249, -0.00019841269829857949,
        2.7557313707070068e-6, -2.5050760253406863e-8, 1.58969099521155e-10)), y)
    c = muladd(z * z, evalpoly(z, (
        0.0416666666666666, -0.001388888888887411, 2.480158728947673e-5,
        -2.7557314351390663e-7, 2.087572321298175e-9, -1.1359647557788195e-11)),
        muladd(z, -0.5, 1.0))
    quadrant = n - 4 * floor(0.25 * n)
    second, third = quadrant == 1, quadrant == 2
    swapped = second | (quadrant == 3)
    a, b = ifelse(swapped, c, s), ifelse(swapped, s, c)
    return ifelse(quadrant >= 2, -a, a), ifelse(second | third, -b, b)
end

# Number of test triangles whose separated pairs with a source triangle share a loop
const _MFIE_TILE = 64

# Arrays of a task of the dense fill. The first index runs over the test triangles.
struct _MFIETile
    points::Array{Float64,3}     # [i, d, p], test point p
    tested::Array{Float64,4}     # [i, d, l, p], test vector of the function l
    gradient::Matrix{Float64}    # [i, 1:6], real and imaginary part of A(r)
    vectors::Array{Float64,3}    # [i, 1:6, l], sums of t × A
    scalars::Array{Float64,3}    # [i, 1:2, l], sums of (t × A) · (r - c_n)
    separated::Vector{Bool}
end
_MFIETile(Nq::Int) = _MFIETile(
    zeros(_MFIE_TILE, 3, Nq), zeros(_MFIE_TILE, 3, 3, Nq), zeros(_MFIE_TILE, 6),
    zeros(_MFIE_TILE, 6, 3), zeros(_MFIE_TILE, 2, 3), fill(false, _MFIE_TILE))

function _load_tests!(tile::_MFIETile, cache::MFIEApplyCache, tests)
    @inbounds for (p, w) in enumerate(cache.wq), (i, tm) in enumerate(tests)
        r = cache.pts[tm][p]
        for d in 1:3
            tile.points[i, d, p] = r[d]
        end
        for l in 1:3
            m, side = cache.tri_bases[l, tm], cache.tri_sides[l, tm]
            t = (2 * cache.areas[tm] * w * cache.half_scale[side, m]) * _mfie_test_vector(
                _RotatedTest(), r - cache.half_vertex[side, m], cache.normals[tm])
            for d in 1:3
                tile.tested[i, d, l, p] = t[d]
            end
        end
    end
    return tile
end

# Add w ∇(exp(-ikR)/R) at the test points p for one source point. The loop is
# vectorized for a real k, which needs no call of `exp`.
function _add_tile_gradient!(tile::_MFIETile, p::Int, count::Int, source::Vec3,
                             w::Float64, k::Union{Float64,ComplexF64})
    A, points = tile.gradient, tile.points
    kr, ki = reim(k)
    @inbounds @simd ivdep for i in 1:count
        x = points[i, 1, p] - source[1]
        y = points[i, 2, p] - source[2]
        z = points[i, 3, p] - source[3]
        R2 = x * x + y * y + z * z
        R = sqrt(R2)
        s, c = _loop_sincos(kr * R)
        f = w / (R2 * R)
        k isa Real || (f *= exp(ki * R))
        g = 1 - ki * R
        a = -f * (g * c + kr * R * s)
        b = f * (g * s - kr * R * c)
        A[i, 1] += a * x
        A[i, 2] += a * y
        A[i, 3] += a * z
        A[i, 4] += b * x
        A[i, 5] += b * y
        A[i, 6] += b * z
    end
    return tile
end

# Add the test points p to the sums for the test function l. The entry with the free
# vertex v of the source function follows from t · (A × (r - v)) = (t × A) · (r - v).
function _add_tile_moments!(tile::_MFIETile, p::Int, l::Int, count::Int, center::Vec3)
    A, U, S = tile.gradient, tile.vectors, tile.scalars
    tested, points = tile.tested, tile.points
    @inbounds @simd ivdep for i in 1:count
        x = points[i, 1, p] - center[1]
        y = points[i, 2, p] - center[2]
        z = points[i, 3, p] - center[3]
        t1, t2, t3 = tested[i, 1, l, p], tested[i, 2, l, p], tested[i, 3, l, p]
        u1 = t2 * A[i, 3] - t3 * A[i, 2]
        u2 = t3 * A[i, 1] - t1 * A[i, 3]
        u3 = t1 * A[i, 2] - t2 * A[i, 1]
        v1 = t2 * A[i, 6] - t3 * A[i, 5]
        v2 = t3 * A[i, 4] - t1 * A[i, 6]
        v3 = t1 * A[i, 5] - t2 * A[i, 4]
        U[i, 1, l] += u1
        U[i, 2, l] += u2
        U[i, 3, l] += u3
        U[i, 4, l] += v1
        U[i, 5, l] += v2
        U[i, 6, l] += v3
        S[i, 1, l] += u1 * x + u2 * y + u3 * z
        S[i, 2, l] += v1 * x + v2 * y + v3 * z
    end
    return tile
end

# Add the pairs of the source triangle `tn` with the loaded test triangles to `Z`
function _add_mfie_tile!(Z::Matrix{ComplexF64}, tile::_MFIETile, cache::MFIEApplyCache,
                         tests, tn::Int, vectorized::Bool)
    @inbounds for (i, tm) in enumerate(tests)
        separated = vectorized && !_panel_bounds_overlap(
            cache.centroids[tm], cache.radii[tm], cache.centroids[tn], cache.radii[tn])
        tile.separated[i] = separated && !_coplanar_panels(cache, tm, tn)
        (separated || tm == tn) && continue
        block = _mfie_pair_block(cache, tm, tn)
        for ln in 1:3, lm in 1:3
            Z[cache.tri_bases[lm, tm], cache.tri_bases[ln, tn]] += block[lm, ln]
        end
    end
    count = length(tests)
    any(view(tile.separated, 1:count)) || return Z
    center, k = cache.centroids[tn], cache.k
    U, S = fill!(tile.vectors, 0.0), fill!(tile.scalars, 0.0)
    @inbounds for p in eachindex(cache.wq)
        fill!(tile.gradient, 0.0)
        for (source, w) in zip(cache.pts[tn], cache.wq)
            iszero(imag(k)) ? _add_tile_gradient!(tile, p, count, source, w, real(k)) :
                              _add_tile_gradient!(tile, p, count, source, w, k)
        end
        for l in 1:3
            _add_tile_moments!(tile, p, l, count, center)
        end
    end
    @inbounds for ln in 1:3
        n, side = cache.tri_bases[ln, tn], cache.tri_sides[ln, tn]
        scale = 2 * cache.areas[tn] * _INV_FOUR_PI * cache.half_scale[side, n]
        x, y, z = cache.half_vertex[side, n] - center
        for l in 1:3, (i, tm) in enumerate(tests)
            tile.separated[i] || continue
            Z[cache.tri_bases[l, tm], n] += scale * complex(
                S[i, 1, l] - (U[i, 1, l] * x + U[i, 2, l] * y + U[i, 3, l] * z),
                S[i, 2, l] - (U[i, 4, l] * x + U[i, 5, l] * y + U[i, 6, l] * z))
        end
    end
    return Z
end

# The vectorized loops have no fallback for extreme numbers. The distance of two
# separated triangles lies between a fraction of the smaller radius and the size of
# the mesh.
function _mfie_loops_in_range(cache::MFIEApplyCache)
    origin = first(cache.centroids)
    size = 2 * maximum(norm(c - origin) + r for (c, r) in zip(cache.centroids, cache.radii))
    return minimum(cache.radii) > ldexp(1.0, -100) && size < ldexp(1.0, 100) &&
           abs(cache.k) * size < _LOOP_SINCOS_LIMIT && imag(cache.k) * size < 100
end

"""
Accumulate the dense MFIE matrix into `Z` (no scaling): the Gram blocks and the
interactions of each source triangle with every other triangle. The pairs that use
the product rule are summed for `_MFIE_TILE` test triangles at once. The result does
not depend on the number of threads.
"""
function _accumulate_mfie_dense!(Z::Matrix{ComplexF64}, cache::MFIEApplyCache)
    triangles = eachindex(cache.areas)
    @inbounds for t in triangles
        gram = _mfie_gram_block(cache, t)
        for ln in 1:3, lm in 1:3
            Z[cache.tri_bases[lm, t], cache.tri_bases[ln, t]] -= 0.5 * gram[lm, ln]
        end
    end
    vectorized = _mfie_loops_in_range(cache)
    for class in _mfie_triangle_color_classes(cache)
        Threads.@threads :greedy for sources in collect(Iterators.partition(class, 8))
            tile = _MFIETile(length(cache.wq))
            for tests in Iterators.partition(triangles, _MFIE_TILE)
                _load_tests!(tile, cache, tests)
                for tn in sources
                    _add_mfie_tile!(Z, tile, cache, tests, tn, vectorized)
                end
            end
        end
    end
    return Z
end

function _assert_finite_pec_matrix(Z::Matrix{ComplexF64}, label::AbstractString)
    @inbounds for j in axes(Z, 2), i in axes(Z, 1)
        isfinite(Z[i, j]) ||
            throw(OverflowError(
                "$label entry ($i, $j) is outside the representable " *
                "ComplexF64 range"))
    end
    return Z
end

function _pec_closed_mesh_precheck(mesh::TriMesh, mesh_precheck::Bool,
                                   area_tol_rel::Float64)
    mesh_precheck || return nothing
    assert_mesh_quality(mesh;
        allow_boundary=false,
        require_closed=true,
        area_tol_rel=area_tol_rel)
    return nothing
end

"""
    assemble_Z_mfie(mesh, rwg, k;
                    quad_order=3, near_quad_order=7,
                    mesh_precheck=true, area_tol_rel=1e-12,
                    max_output_bytes=Sys.free_memory(),
                    max_cache_bytes=Sys.free_memory(),
                    singular_quad_points=8)

Assemble the dense MFIE matrix for a closed PEC surface,

    Z^M_mn = -(1/2) ∫ f_m · f_n dS + ∫ f_m · [n̂ × PV ∫ ∇G(r,r') × f_n(r') dS'] dS,

with RWG testing, `G = exp(-ikR)/(4πR)` (`exp(+iωt)`), and the outward unit
normal `n̂`. With `v = assemble_excitation(...; formulation=:mfie)`,
`Z^M I = v` is `-1` times the textbook MFIE `J/2 - n̂ × K[J] = n̂ × H^inc`,
i.e. the same scattered-field/incident-field orientation as
[`assemble_Z_efie`](@ref). The current coefficients `I` are the RWG
coefficients used by every far- and near-field routine.

Magnetic-field terms between triangles on one flat face vanish. Triangle pairs
sharing a vertex or an edge integrate the gradients of `1/R` and `R` over the
source triangle in closed form, and the logarithmically singular outer integrand
with a tensor Gauss-Legendre rule of `singular_quad_points` points per direction
graded toward the shared edge or vertex. The rest of the kernel is smooth and uses
the `near_quad_order` rule on both triangles. Folded neighbors with overlapping
projections, vertex neighbors with a small angle between them and disjoint
triangles with overlapping centroid spheres use the same inner extraction and a
graded outer rule split at projected source edges. If a triangle is not small
against the wavelength and the skin depth (`abs(k) * sqrt(area) > 1.5`), these
pairs integrate the whole kernel over the source triangle.
Remaining pairs use the `quad_order` product rule. The mesh must
be a closed, orientable surface (every triangle edge shared by two
triangles); each connected component is treated as the boundary of a solid
conductor, and its outward normal is taken from the sign of its enclosed
volume, so the input winding may point either way. Nested surfaces
(cavities) are not supported. `k` may be complex.
"""
function assemble_Z_mfie(mesh::TriMesh, rwg::RWGData, k;
                         quad_order::Int=3,
                         near_quad_order::Int=7,
                         mesh_precheck::Bool=true,
                         area_tol_rel::Real=1e-12,
                         max_output_bytes::Integer=
                             _default_max_dense_payload_bytes(),
                         max_cache_bytes::Integer=
                             _default_max_dense_payload_bytes(),
                         singular_quad_points::Int=8)
    area_tol_rel = _float64(area_tol_rel)
    _validate_mesh_rwg_pair(mesh, rwg)
    N = rwg.nedges
    matrix_bytes = _checked_array_payload_bytes(
        ComplexF64, N, N; label="dense MFIE matrix")
    _enforce_payload_limit(
        matrix_bytes, max_output_bytes, "dense MFIE matrix", "max_output_bytes")
    _pec_closed_mesh_precheck(mesh, mesh_precheck, area_tol_rel)
    cache = _build_mfie_cache(mesh, rwg, k;
        quad_order=quad_order,
        near_quad_order=near_quad_order,
        max_cache_bytes=max_cache_bytes,
        singular_quad_points=singular_quad_points)
    Z = zeros(ComplexF64, N, N)
    _accumulate_mfie_dense!(Z, cache)
    return _assert_finite_pec_matrix(Z, "MFIE")
end

"""
    assemble_Z_cfie(mesh, rwg, k; alpha=0.5, eta0=376.730313668,
                    quad_order=3, near_quad_order=7,
                    mesh_precheck=true, area_tol_rel=1e-12,
                    max_output_bytes=Sys.free_memory(),
                    max_cache_bytes=Sys.free_memory(),
                    max_adjacency_pairs=20_000_000,
                    singular_quad_points=8)

Assemble the dense CFIE matrix `Z^C = α Z^E + (1-α) η Z^M` for a closed PEC
surface, where `Z^E = assemble_Z_efie(...)`, `Z^M = assemble_Z_mfie(...)`,
`η = eta0`, and `α = alpha ∈ [0, 1]` (default `0.5`). Both parts use RWG
testing and the same scattered-field orientation, and the matching
right-hand side is `assemble_excitation(...; formulation=:cfie,
cfie_alpha=alpha, eta0=eta0)`. `α = 1` returns the EFIE matrix and `α = 0`
returns `η` times the MFIE matrix exactly. For `0 < α < 1` the CFIE is free
of the interior resonances of the EFIE and MFIE. Only one `N × N` matrix is
allocated. The cache budget includes the retained MFIE arrays during EFIE
cache construction.
"""
function assemble_Z_cfie(mesh::TriMesh, rwg::RWGData, k;
                         alpha::Real=_DEFAULT_CFIE_ALPHA,
                         eta0=376.730313668,
                         quad_order::Int=3,
                         near_quad_order::Int=7,
                         mesh_precheck::Bool=true,
                         area_tol_rel::Real=1e-12,
                         max_output_bytes::Integer=
                             _default_max_dense_payload_bytes(),
                         max_cache_bytes::Integer=
                             _default_max_dense_payload_bytes(),
                         max_adjacency_pairs::Integer=
                             _DEFAULT_MAX_EFIE_ADJACENCY_PAIRS,
                         singular_quad_points::Int=8)
    area_tol_rel = _float64(area_tol_rel)
    _validate_mesh_rwg_pair(mesh, rwg)
    _validated_cfie_alpha(alpha)
    _validated_cfie_eta(eta0)
    N = rwg.nedges
    matrix_bytes = _checked_array_payload_bytes(
        ComplexF64, N, N; label="dense CFIE matrix")
    _enforce_payload_limit(
        matrix_bytes, max_output_bytes, "dense CFIE matrix", "max_output_bytes")
    _pec_closed_mesh_precheck(mesh, mesh_precheck, area_tol_rel)
    cache = _build_cfie_cache(mesh, rwg, k;
        alpha=alpha, eta0=eta0, quad_order=quad_order,
        near_quad_order=near_quad_order,
        max_cache_bytes=max_cache_bytes,
        max_adjacency_pairs=max_adjacency_pairs,
        singular_quad_points=singular_quad_points)
    Z = zeros(ComplexF64, N, N)
    if !iszero(cache.mfie_weight)
        _accumulate_mfie_dense!(Z, cache.mfie)
        isone(cache.mfie_weight) || rmul!(Z, cache.mfie_weight)
    end
    if !iszero(cache.efie_weight)
        # Each (m, n) pair is visited by exactly one task: columns n, rows
        # m <= n, with the symmetric EFIE entry added to (m, n) and (n, m).
        efie = cache.efie
        weight = cache.efie_weight
        Threads.@threads :greedy for columns in
                collect(Iterators.partition(1:N, _EFIE_BLOCK_COLUMNS))
            block = Matrix{ComplexF64}(undef, last(columns), length(columns))
            _fill_efie_block!(block, efie, _triangle_groups(efie, 1:last(columns)),
                              _triangle_groups(efie, columns))
            @inbounds for (j, n) in enumerate(columns), m in 1:n
                z = weight * block[m, j]
                Z[m, n] += z
                m == n || (Z[n, m] += z)
            end
        end
    end
    return _assert_finite_pec_matrix(Z, "CFIE")
end

function _build_cfie_cache(mesh::TriMesh, rwg::RWGData, k;
                           alpha::Real=_DEFAULT_CFIE_ALPHA,
                           eta0=376.730313668,
                           quad_order::Int=3,
                           near_quad_order::Int=7,
                           max_cache_bytes::Integer=
                               _default_max_dense_payload_bytes(),
                           max_adjacency_pairs::Integer=
                               _DEFAULT_MAX_EFIE_ADJACENCY_PAIRS,
                           singular_quad_points::Int=8)
    alpha_value = _validated_cfie_alpha(alpha)
    eta = _validated_cfie_eta(eta0)
    mfie = _build_mfie_cache(mesh, rwg, k;
        quad_order=quad_order,
        near_quad_order=near_quad_order,
        max_cache_bytes=max_cache_bytes,
        singular_quad_points=singular_quad_points)
    # Both caches remain live. Charge the retained MFIE arrays before
    # allocating the EFIE adjacency workspace and quadrature storage.
    retained = _mfie_cache_fixed_payload_bytes(
        rwg.nedges, ntriangles(mesh), length(mfie.wq), length(mfie.wq_hi),
        length(mfie.wq_gram), singular_quad_points)
    remaining = Int(max_cache_bytes) - retained
    remaining > 0 || throw(ArgumentError(
        "CFIE cache has no EFIE workspace after reserving $retained MFIE bytes"))
    efie = _build_efie_cache(mesh, rwg, k;
        quad_order=quad_order,
        eta0=eta0,
        max_cache_bytes=remaining,
        max_adjacency_pairs=max_adjacency_pairs)
    mfie_weight = (1.0 - alpha_value) * eta
    return CFIEApplyCache(efie, mfie, alpha_value, alpha_value, mfie_weight)
end

"""
    assemble_Z_pec(mesh, rwg, k; formulation=:efie, cfie_alpha=0.5,
                   eta0=376.730313668, quad_order=3, near_quad_order=7,
                   mesh_precheck=true, kwargs...)

Assemble the dense PEC system matrix for `formulation = :efie`, `:mfie`, or
`:cfie` (see [`assemble_Z_efie`](@ref), [`assemble_Z_mfie`](@ref),
[`assemble_Z_cfie`](@ref)). Pair it with
`assemble_excitation(mesh, rwg, excitation; formulation, cfie_alpha, eta0)`.
The EFIE applies to open and closed surfaces; the MFIE and CFIE require a
closed surface. The other keywords, `singular_quad_points`, `area_tol_rel` and
the limits `max_output_bytes`, `max_cache_bytes` and `max_adjacency_pairs`, are
those of [`assemble_Z_mfie`](@ref).
"""
function assemble_Z_pec(mesh::TriMesh, rwg::RWGData, k;
                        formulation::Symbol=:efie,
                        cfie_alpha::Real=_DEFAULT_CFIE_ALPHA,
                        eta0=376.730313668,
                        quad_order::Int=3,
                        near_quad_order::Int=7,
                        mesh_precheck::Bool=true,
                        area_tol_rel::Real=1e-12,
                        max_output_bytes::Integer=
                            _default_max_dense_payload_bytes(),
                        max_cache_bytes::Integer=
                            _default_max_dense_payload_bytes(),
                        max_adjacency_pairs::Integer=
                            _DEFAULT_MAX_EFIE_ADJACENCY_PAIRS,
                        singular_quad_points::Int=8)
    area_tol_rel = _float64(area_tol_rel)
    _validated_pec_formulation(formulation)
    if formulation === :efie
        return assemble_Z_efie(mesh, rwg, k;
            quad_order=quad_order, eta0=eta0,
            mesh_precheck=mesh_precheck, area_tol_rel=area_tol_rel,
            max_output_bytes=max_output_bytes,
            max_cache_bytes=max_cache_bytes,
            max_adjacency_pairs=max_adjacency_pairs)
    elseif formulation === :mfie
        return assemble_Z_mfie(mesh, rwg, k;
            quad_order=quad_order, near_quad_order=near_quad_order,
            mesh_precheck=mesh_precheck, area_tol_rel=area_tol_rel,
            max_output_bytes=max_output_bytes,
            max_cache_bytes=max_cache_bytes,
            singular_quad_points=singular_quad_points)
    end
    return assemble_Z_cfie(mesh, rwg, k;
        alpha=cfie_alpha, eta0=eta0,
        quad_order=quad_order, near_quad_order=near_quad_order,
        mesh_precheck=mesh_precheck, area_tol_rel=area_tol_rel,
        max_output_bytes=max_output_bytes,
        max_cache_bytes=max_cache_bytes,
        max_adjacency_pairs=max_adjacency_pairs,
        singular_quad_points=singular_quad_points)
end

"""
Fill `data[ii, jj] = Z^M[rows[ii], cols[jj]]`, evaluating each triangle-pair
block once per call. Values and summation order match `_mfie_entry`.
"""
function _fill_mfie_block!(data::AbstractMatrix{ComplexF64},
                           cache::MFIEApplyCache,
                           rows::AbstractVector{Int},
                           cols::AbstractVector{Int})
    size(data) == (length(rows), length(cols)) ||
        throw(DimensionMismatch("MFIE block storage has the wrong size"))
    pair_blocks = Dict{Tuple{Int,Int},SMatrix{3,3,ComplexF64,9}}()
    gram_blocks = Dict{Int,SMatrix{3,3,Float64,9}}()
    @inbounds for (jj, n) in enumerate(cols), (ii, m) in enumerate(rows)
        value = zero(ComplexF64)
        for side_m in 1:2
            tm = cache.tri_ids[side_m, m]
            lm = _mfie_local_index(cache, tm, m)
            for side_n in 1:2
                tn = cache.tri_ids[side_n, n]
                ln = _mfie_local_index(cache, tn, n)
                if tm == tn
                    gram = get!(() -> _mfie_gram_block(cache, tm),
                                gram_blocks, tm)
                    value -= 0.5 * gram[lm, ln]
                else
                    block = get!(() -> _mfie_pair_block(cache, tm, tn),
                                 pair_blocks, (tm, tn))
                    value += block[lm, ln]
                end
            end
        end
        data[ii, jj] = _finalize_mfie_entry(value, m, n)
    end
    return data
end
