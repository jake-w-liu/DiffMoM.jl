# PTD.jl — Physical theory of diffraction: physical optics plus edge currents
#
# Physical optics gives each lit face the current of an infinite plane. Near an
# edge the exact current of the wedge differs from it. The far field of this
# difference, the fringe current, is added here for each edge and each of its
# two faces.
#
# On each face the fringe current is integrated along strips that leave the
# edge in the direction of the diffracted ray that grazes the face. For the
# exact wedge solution this integral has a closed form for any direction of
# incidence and observation, see `_ptd_strip_integrals`.
#
# Convention: exp(+jωt) time dependence throughout.
#
# References: P. Y. Ufimtsev, "Fundamentals of the Physical Theory of
# Diffraction". A. Michaeli, "Elimination of infinities in equivalent edge
# currents, part I: fringe current components", IEEE Trans. Antennas Propag.,
# vol. 34, no. 7, pp. 912-918, 1986.

export DiffractionEdge, extract_diffraction_edges, PTDResult, solve_ptd

# ═══════════════════════════════════════════════════════════════════
# DiffractionEdge struct
# ═══════════════════════════════════════════════════════════════════

"""
    DiffractionEdge

A diffraction edge extracted from a triangle mesh, storing the local wedge
geometry needed for PTD computations.

For interior edges, `face_o` and `face_n` are the two adjacent faces and
`alpha` is the exterior wedge angle, measured through the free space into which
the normals point. It is `3π/2` at the edge of a cube with outward normals. For
boundary edges, `face_n == 0` and `alpha == 2π` (half-plane).
"""
struct DiffractionEdge
    v1::Int                    # vertex index 1
    v2::Int                    # vertex index 2
    p1::Vec3                   # vertex 1 position
    p2::Vec3                   # vertex 2 position
    center::Vec3               # edge midpoint
    tangent::Vec3              # unit tangent (p2-p1)/|p2-p1|
    length::Float64            # edge length
    face_o::Int                # canonical first wedge face
    face_n::Int                # second wedge face (0 for boundary)
    normal_o::Vec3             # unit normal of face_o
    normal_n::Vec3             # unit normal of face_n (zero for boundary)
    alpha::Float64             # exterior wedge angle (radians), in (0, 2π]
    uo::Vec3                   # outward unit vector in o-face plane, perp to tangent
end

# ═══════════════════════════════════════════════════════════════════
# PTDResult struct
# ═══════════════════════════════════════════════════════════════════

"""
    PTDResult

Result from the PTD solver containing combined PO+PTD far-field,
individual components for diagnostics, and diffraction edge data.
"""
struct PTDResult
    E_ff::Matrix{ComplexF64}       # (3, NΩ) combined PO+PTD far-field
    E_ff_po::Matrix{ComplexF64}    # (3, NΩ) PO-only far-field
    E_ff_ptd::Matrix{ComplexF64}   # (3, NΩ) PTD edge correction only
    J_s::Vector{CVec3}             # PO surface currents
    illuminated::BitVector         # PO illumination mask
    edges::Vector{DiffractionEdge} # diffraction edges found
    grid::SphGrid
    freq_hz::Float64
    k::Float64
end

const _DEFAULT_MAX_PTD_WORK_BYTES = 512 * 1024 * 1024
# Real numbers of a lit edge that all observation directions share
const _PTD_NUMBERS_PER_EDGE = 40

function _ptd_additional_work_bytes(edge_count::Int, direction_count::Int)
    total = BigInt(sizeof(DiffractionEdge) + _PTD_NUMBERS_PER_EDGE * sizeof(Float64)) *
        edge_count
    # Far fields of the edges alone and together with physical optics
    total += BigInt(6 * sizeof(ComplexF64)) * direction_count
    total <= typemax(Int) ||
        throw(ArgumentError("PTD raw-workspace estimate overflows Int"))
    return Int(total)
end

function _preflight_ptd_work(
        Nt::Int,
        Nv::Int,
        edge_count::Int,
        direction_count::Int,
        max_work_bytes::Integer)
    limit = _validated_resource_limit("max_work_bytes", max_work_bytes)
    required = try
        Base.Checked.checked_add(
            _po_work_bytes(Nt, Nv, direction_count),
            _ptd_additional_work_bytes(edge_count, direction_count))
    catch err
        err isa OverflowError || rethrow()
        throw(ArgumentError("PO+PTD raw-workspace estimate overflows Int"))
    end
    required <= limit ||
        throw(ArgumentError(
            "PO+PTD output and workspace requires $required raw bytes, " *
            "exceeding max_work_bytes=$limit"))
    return required, limit
end

# ═══════════════════════════════════════════════════════════════════
# Edge extraction
# ═══════════════════════════════════════════════════════════════════

@inline function _safe_uo(t::Vec3, n::Vec3)
    u = cross(t, n)
    nu = norm(u)
    if nu <= 1e-12
        ref = abs(t[1]) < 0.9 ? Vec3(1.0, 0.0, 0.0) : Vec3(0.0, 1.0, 0.0)
        u = cross(t, ref)
        nu = norm(u)
        nu <= 1e-12 && return Vec3(0.0, 0.0, 1.0)
    end
    return u / nu
end

@inline function _validated_min_dihedral(min_dihedral_deg::Float64)
    (isfinite(min_dihedral_deg) &&
     0.0 <= min_dihedral_deg <= 180.0) ||
        throw(ArgumentError(
            "min_dihedral_deg must be finite and in [0, 180], got $min_dihedral_deg"))
    return deg2rad(min_dihedral_deg)
end

function _extract_diffraction_edges_validated(
    mesh::TriMesh,
    min_dihedral::Float64,
    include_boundary::Bool,
)
    Nt = ntriangles(mesh)

    edgemap = Dict{Tuple{Int,Int}, Vector{NTuple{3,Int}}}()
    for t in 1:Nt
        i1, i2, i3 = mesh.tri[1, t], mesh.tri[2, t], mesh.tri[3, t]
        for (a, b) in ((i1, i2), (i2, i3), (i3, i1))
            key = a < b ? (a, b) : (b, a)
            push!(get!(edgemap, key, NTuple{3,Int}[]), (t, a, b))
        end
    end

    out = DiffractionEdge[]
    # deterministic edge order: Dict iteration order is version-dependent
    for edge_key in sort!(collect(keys(edgemap)))
        recs = edgemap[edge_key]
        if length(recs) == 1
            include_boundary || continue
            rec = recs[1]
            fo = rec[1]; va, vb = rec[2], rec[3]
            p1 = _mesh_vertex(mesh, va); p2 = _mesh_vertex(mesh, vb)
            e = p2 - p1; le = norm(e)
            isfinite(le) && le > 0.0 ||
                error("boundary edge ($va, $vb) has invalid length $le")
            t = e / le; c = _safe_edge_midpoint(p1, p2)
            no = triangle_normal(mesh, fo)
            nn = Vec3(0.0, 0.0, 0.0)
            uo = _safe_uo(t, no)
            push!(out, DiffractionEdge(va, vb, p1, p2, c, t, le,
                                        fo, 0, no, nn, 2π, uo))
            continue
        end
        length(recs) == 2 || continue
        rec1, rec2 = recs[1], recs[2]
        # Each record retains the edge direction induced by its consistently
        # oriented face.  Swapping the two faces also reverses that direction,
        # so dot(t, cross(no, nn)) and the exterior wedge angle are invariant.
        # Select by the face's mesh-independent canonical vertex key: unlike
        # sorting normals or coordinates independently, this keeps the whole
        # oriented face record together under rigid rotations and face-column
        # permutations.
        face1 = sort((mesh.tri[1, rec1[1]],
                      mesh.tri[2, rec1[1]],
                      mesh.tri[3, rec1[1]]))
        face2 = sort((mesh.tri[1, rec2[1]],
                      mesh.tri[2, rec2[1]],
                      mesh.tri[3, rec2[1]]))
        key1 = (face1[1], face1[2], face1[3])
        key2 = (face2[1], face2[2], face2[3])
        rec_o, rec_n = isless(key2, key1) ? (rec2, rec1) : (rec1, rec2)
        no = triangle_normal(mesh, rec_o[1])
        nn = triangle_normal(mesh, rec_n[1])
        fo, fn = rec_o[1], rec_n[1]
        va, vb = rec_o[2], rec_o[3]
        p1 = _mesh_vertex(mesh, va); p2 = _mesh_vertex(mesh, vb)
        e = p2 - p1; le = norm(e)
        isfinite(le) && le > 0.0 ||
            error("interior edge ($va, $vb) has invalid length $le")
        t = e / le; c = _safe_edge_midpoint(p1, p2)
        y = dot(t, cross(no, nn))
        x = clamp(dot(no, nn), -1.0, 1.0)
        δ = atan(y, x)
        abs(δ) > min_dihedral || continue

        # The normals point into free space and face_o lies to the left of t.
        # A positive δ then bends the surface away from its normals, as at the
        # edges of a cube, and the free-space angle is larger than π.
        α = π + δ
        (α > 1e-10 && α <= 2π) || continue
        uo = _safe_uo(t, no)
        push!(out, DiffractionEdge(va, vb, p1, p2, c, t, le,
                                    fo, fn, no, nn, α, uo))
    end
    return out
end

function _check_diffraction_mesh(mesh::TriMesh)
    report = assert_mesh_quality(
        mesh; allow_boundary=true, require_closed=false)
    report.n_unconnected_edges > 0 && @warn _unconnected_edge_message(report)
    return nothing
end

"""
    extract_diffraction_edges(mesh; min_dihedral_deg=5.0, include_boundary=true)

Extract diffraction-feature edges from a triangle mesh.
Interior edges with dihedral angle above `min_dihedral_deg` are kept.
Boundary edges (single adjacent face) are treated as half-planes (α = 2π).
"""
function extract_diffraction_edges(mesh::TriMesh;
                                    min_dihedral_deg::Real=5.0,
                                    include_boundary::Bool=true)
    min_dihedral_deg = _float64(min_dihedral_deg)
    min_dihedral = _validated_min_dihedral(min_dihedral_deg)
    _check_diffraction_mesh(mesh)
    return _extract_diffraction_edges_validated(
        mesh, min_dihedral, include_boundary)
end

# ═══════════════════════════════════════════════════════════════════
# Far field of the fringe currents of one edge
# ═══════════════════════════════════════════════════════════════════

# E∞ = -jkη/(4π) (N - r̂ r̂·N), with -jkη taken into `_ptd_edge_vectors`.
const _PTD_PREFACTOR = 1 / (4π)

# cot(x/2n)/n, minus cot(x/2) on a lit face, where the poles at x = 0 cancel. Any
# other pole belongs to grazing incidence. Within 1e-5 of it the finite part is used.
@inline function _ptd_cotangents(x::Number, n::Float64, lit::Bool)
    lit && abs(x) < 0.1 && return x * evalpoly(x^2, (
        (1 - n^-2) / 6, (1 - n^-4) / 360,
        (1 - n^-6) / 15120, (1 - n^-8) / 604800))
    function finite_cot(period)
        t = tan(x / period)
        return abs(period * t) < 1e-5 ? zero(t) : inv(t)
    end
    value = finite_cot(2n) / n
    return lit ? value - finite_cot(2.0) : value
end

"""
    _ptd_strip_integrals(face, n, one_minus_mu) -> (hard, soft)

Integrals of the fringe current over a face of a PEC wedge with exterior angle
`nπ`. The face is the half-plane `x > 0, y = 0` and free space begins at its
side `y > 0`. A unit wave arrives from the angle `azimuth`, measured from the
face through free space. With `u` the total field on the face, relative to the
incident field at the edge, and `κ` the wavenumber across the edge,

- `hard` is `-jκ∫ (u - u_PO) exp(jκμx) dx` for a field along the edge with zero
  normal derivative on the metal (magnetic field),
- `soft` is `∫ ∂y(u - u_PO) exp(jκμx) dx` for a field along the edge that
  vanishes on the metal (electric field).

`u_PO` is the field of physical optics on a face that is `lit` and zero
otherwise. The Bessel series of the wedge field gives, with `μ = -cos(β)` and
the function `C` of `_ptd_cotangents`,

`hard = [C(β + azimuth) + C(β - azimuth)] / sin(β)`,
`soft = C(β + azimuth) - C(β - azimuth)`.

Both are real, also for `μ < -1`, where `β` is imaginary.
"""
@inline function _ptd_strip_integrals(
        face::NamedTuple, n::Float64, one_minus_mu::Float64)
    (; lit, azimuth) = face
    if one_minus_mu <= 2
        # Both integrals are even in β, so a least value removes 0/0 at β = 0. The
        # pole at β = π belongs to the ray along the face, whose field lacks it.
        beta = max(π - 2asin(sqrt(one_minus_mu / 2)), 1e-8)
        sine = sin(min(beta, π - 1e-5))
        if abs(beta - azimuth) < 0.1
            first = _ptd_cotangents(beta + azimuth, n, lit)
            second = _ptd_cotangents(beta - azimuth, n, lit)
            return (first + second) / sine, first - second
        end
        sine_n, cosine_n = sincos(beta / n)
        ratio = sine_n / sine
    else
        decay = acosh(one_minus_mu - 1)
        if hypot(decay, azimuth) < 0.1
            value = _ptd_cotangents(complex(azimuth, decay), n, lit)
            return 2imag(value) / sinh(decay), 2real(value)
        end
        cosine_n = cosh(decay / n)
        ratio = sinh(decay / n) / sinh(decay)
    end
    # Away from the poles the cotangents combine to fewer functions.
    sin_azimuth, cos_azimuth = face.sincos_azimuth
    sin_azimuth_n, cos_azimuth_n = face.sincos_azimuth_n
    difference = cosine_n - cos_azimuth_n
    hard = -2 / n * ratio / difference
    soft = 2 / n * sin_azimuth_n / difference
    if lit
        optics = 1 - one_minus_mu + cos_azimuth
        hard -= 2 / optics
        soft += 2 * sin_azimuth / optics
    end
    return hard, soft
end

# Which of the two faces carries a physical-optics current. `solve_po` lights a
# triangle from the side of its normal only, so the back of a sheet is dark.
@inline function _ptd_lit_faces(edge::DiffractionEdge, k_hat::Vec3)
    return _faces_source(k_hat, edge.normal_o),
           edge.face_n != 0 && _faces_source(k_hat, edge.normal_n)
end

# The part of `_ptd_edge_vectors` that all observation directions share.
@inline function _ptd_edge_incidence(edge::DiffractionEdge, k_hat::Vec3)
    tangent = edge.tangent
    cos_i = dot(tangent, k_hat)
    sin_i = norm(cross(tangent, k_hat))
    n = edge.alpha / π
    lit_o, lit_n = _ptd_lit_faces(edge, k_hat)
    # In each face: the direction away from the edge, the diffracted ray along the
    # face, and the sense of inward × normal along the edge. The normal points into
    # free space. A wave along a sheet has azimuth 0 on both sides, which sees them
    # alike. Their currents then cancel if E is normal to the sheet, as they must.
    function face(inward, normal, sense, lit)
        azimuth = clamp(mod2pi(atan(
            0.0 - _grazing_cosine(k_hat, normal), -dot(k_hat, inward))), 0.0, edge.alpha)
        return (; inward, ray=sin_i * inward + cos_i * tangent, sense, lit, azimuth,
                sincos_azimuth=sincos(azimuth), sincos_azimuth_n=sincos(azimuth / n))
    end
    faces = edge.face_n == 0 ?
        (face(-edge.uo, edge.normal_o, 1.0, lit_o),
         face(-edge.uo, -edge.normal_o, -1.0, false)) :
        (face(-edge.uo, edge.normal_o, 1.0, lit_o),
         face(cross(tangent, edge.normal_n), edge.normal_n, -1.0, lit_n))
    return (; tangent, cos_i, sin_i, n, faces)
end

"""
    _ptd_edge_vectors(incidence, r_hat) -> (electric, magnetic)

Far field of the fringe currents per unit edge length, up to the factor
`_PTD_PREFACTOR` and the phase, for the components of the incident `E` and
`k̂ × E` along the edge. Both vectors are perpendicular to `r_hat`. `incidence`
comes from `_ptd_edge_incidence`.
"""
@inline function _ptd_edge_vectors(incidence::NamedTuple, r_hat::Vec3)
    (; tangent, cos_i, sin_i, n, faces) = incidence
    across(v) = v - dot(v, r_hat) * r_hat
    tangent_across = across(tangent)
    electric = zero(Vec3)
    magnetic = zero(Vec3)
    for face in faces
        # μ sin_i² = sin_i r̂·inward + cos_i (r̂·tangent - cos_i). Next to the ray along
        # the face, 1 - μ keeps its digits only in this form.
        offset = r_hat - face.ray
        one_minus_mu = dot(offset, offset) / (2 * sin_i^2)
        hard, soft = _ptd_strip_integrals(face, n, one_minus_mu)
        at_edge = 2 / n - 2 * face.lit
        electric -= (soft / sin_i^2) * tangent_across
        magnetic += face.sense * ((hard / sin_i) * across(face.inward) -
            (cos_i * (at_edge - (1 - one_minus_mu) * hard) / sin_i^2) *
            tangent_across)
    end
    return electric, magnetic
end

# Far field of all prepared edges in one direction, for unit amplitude and in the units
# of `_body_frame`
function _ptd_direction_sum(edges::Vector, k::Float64, k_hat::Vec3, r_hat::Vec3)
    delta_k = r_hat - k_hat
    total = zero(CVec3)
    for edge in edges
        electric, magnetic = _ptd_edge_vectors(edge.incidence, r_hat)
        # The phase varies along the edge.
        half_turn = k * dot(delta_k, edge.incidence.tangent) * edge.length / 2
        mean = abs(half_turn) > 1e-15 ? sin(half_turn) / half_turn : 1.0
        total += (edge.length * mean * cis(k * dot(delta_k, edge.center))) *
            (edge.tangent_electric * electric + edge.tangent_magnetic * magnetic)
    end
    return _PTD_PREFACTOR * total
end

# ═══════════════════════════════════════════════════════════════════
# Main PTD solver
# ═══════════════════════════════════════════════════════════════════

"""
    solve_ptd(mesh, freq_hz, excitation; grid, c0, eta0,
              min_dihedral_deg, include_boundary,
              max_work_bytes=536_870_912)

Compute the PO+PTD scattered far-field for a PEC sheet or body.

Calls `solve_po` for the PO contribution, then adds the far field of the fringe
currents at each edge. The fringe current is the exact current of a wedge with
the local angle minus the PO current, on both faces. Edges flatter than
`min_dihedral_deg` are ignored. Raise it above the facet angle of a curved
surface, so that only its true edges count.

As in `solve_po`, a triangle is lit when its normal faces the source or when it
is edge-on. Point the normals of a body outward and those of a sheet toward the
source. An edge between two dark triangles adds nothing.

Limits: PO has no multiple reflections, so re-entrant edges raise an
`ArgumentError`. Edges are treated one by one, without repeated diffraction and
without shadows cast by other parts. Within a few degrees of grazing incidence
the fringe current reaches across the face, and the correction is unreliable
near the forward direction. This includes a box at exactly normal incidence,
whose side faces are at grazing: on its far side physical optics alone is then
closer to the full solution.

`max_work_bytes` bounds the combined raw payload of the PO and PTD outputs and
construction workspaces before either solver allocates its field arrays.

# Returns
`PTDResult` with combined PO+PTD far-field, individual components, and edge data.
"""
function solve_ptd(mesh::TriMesh, freq_hz::Real, excitation::PlaneWaveExcitation;
                   grid::SphGrid=make_sph_grid(36, 72),
                   c0::Real=299792458.0,
                   eta0::Real=376.730313668,
                   min_dihedral_deg::Real=5.0,
                   include_boundary::Bool=true,
                   max_work_bytes::Integer=_DEFAULT_MAX_PTD_WORK_BYTES)
    c0, eta0, min_dihedral_deg = map(_float64, (c0, eta0, min_dihedral_deg))
    min_dihedral = _validated_min_dihedral(min_dihedral_deg)

    # Validate and reject unsupported interior wedges before the potentially
    # expensive PO integration.  `solve_po` repeats these inexpensive guards
    # for its own public contract once the geometry is known to be supported.
    _, _, _, validated_k_hat =
        _validate_po_inputs(grid, freq_hz, excitation, c0, eta0)
    _check_diffraction_mesh(mesh)
    edges = _extract_diffraction_edges_validated(
        mesh, min_dihedral, include_boundary)

    # Between the faces of a re-entrant edge waves bounce more than once. This
    # part of the exact field reaches far from the edge and PO lacks it.
    any(edge -> edge.alpha < π, edges) &&
        throw(ArgumentError(
            "solve_ptd does not support re-entrant edges, and this mesh has " *
            "one between triangles whose normals point toward each other. " *
            "If the body is convex there, turn its normals outward."))

    _, work_limit = _preflight_ptd_work(
        ntriangles(mesh), nvertices(mesh), length(edges), length(grid.w), max_work_bytes)

    # ── Phase 1: PO solution ──
    po = solve_po(
        mesh, freq_hz, excitation;
        grid=grid, c0=c0, eta0=eta0,
        max_work_bytes=work_limit)

    k = po.k
    NΩ = length(grid.w)

    k_vec = excitation.k_vec
    k_hat = validated_k_hat
    E0    = excitation.E0
    pol   = Vec3(excitation.pol)

    # ── Phase 2: far field of the fringe currents ──
    #
    # E∞ = 1/(4π) Σ_edges L sinc(kL q/2) exp(jk(r̂ - k̂)·c)
    #      [t̂·Eⁱ v_E + t̂·(k̂×Eⁱ) v_H],   q = (r̂ - k̂)·t̂
    #
    # for edges of length L and center c, with the vectors v_E and v_H of
    # `_ptd_edge_vectors`. As in `solve_po`, lengths are relative to the body, and the
    # phase of its center is a factor of its own.
    center, shift = _body_frame(mesh)
    body_k = _body_wavenumber(k, shift)
    magnetic_pol = cross(k_hat, pol)
    lit_edges = [
        (; center=ldexp.(edge.center - center, -shift), length=ldexp(edge.length, -shift),
         incidence=_ptd_edge_incidence(edge, k_hat),
         tangent_electric=dot(edge.tangent, pol),
         tangent_magnetic=dot(edge.tangent, magnetic_pol))
        for edge in edges
        if any(_ptd_lit_faces(edge, k_hat)) && norm(cross(edge.tangent, k_hat)) > 1e-4]
    incident_phase = _source_directional_phase(
        k, k_vec, k_hat, center, -1.0, "PTD incident phase")

    E_ff_ptd = zeros(ComplexF64, 3, NΩ)
    _divide_directions(NΩ, 4 * length(lit_edges)) do directions
        for q in directions
            supplied = Vec3(grid.rhat[1, q], grid.rhat[2, q], grid.rhat[3, q])
            r_hat = _validated_farfield_direction(supplied)
            center_phase = incident_phase * _source_directional_phase(
                k, supplied, r_hat, center, 1.0, "PTD scattered phase")
            E_ff_ptd[1, q], E_ff_ptd[2, q], E_ff_ptd[3, q] = _scaled_field(
                center_phase * _ptd_direction_sum(lit_edges, body_k, k_hat, r_hat), E0, shift)
        end
    end
    E_ff = po.E_ff + E_ff_ptd
    all(isfinite, E_ff) ||
        throw(OverflowError("PO+PTD far field is outside the ComplexF64 range"))

    return PTDResult(E_ff, po.E_ff, E_ff_ptd,
                     po.J_s, po.illuminated, edges,
                     grid, po.freq_hz, k)
end
