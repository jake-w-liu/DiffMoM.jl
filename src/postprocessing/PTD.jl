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

const _PTD_EXACT_PRECISION = 8704
const _MAX_PTD_EXACT_DIRECTION_VALUES = 12_288
const _DEFAULT_MAX_PTD_WORK_BYTES = 512 * 1024 * 1024
const _PTD_COMBINED_CANCELLATION_THRESHOLD = sqrt(eps(Float64))

function _ptd_additional_work_bytes(edge_count::Int, direction_count::Int)
    total = BigInt(sizeof(DiffractionEdge)) * edge_count
    # PTD-only and combined far fields, cached observation directions, and
    # componentwise reduction magnitudes used to detect finite cancellation.
    total += BigInt(
        6 * sizeof(ComplexF64) + sizeof(Vec3) + 6 * sizeof(Float64)) *
        direction_count
    # One bit records whether a direction needs an exact retry.
    total += cld(BigInt(direction_count), 8)
    total <= typemax(Int) ||
        throw(ArgumentError("PTD raw-workspace estimate overflows Int"))
    return Int(total)
end

function _preflight_ptd_work(
        Nt::Int,
        edge_count::Int,
        direction_count::Int,
        max_work_bytes::Integer)
    limit = _validated_resource_limit("max_work_bytes", max_work_bytes)
    required = try
        Base.Checked.checked_add(
            _po_work_bytes(Nt, direction_count),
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

@inline function _ptd_register_exact_direction!(
        exact_directions::BitVector,
        direction::Int,
        current_count::Int)
    exact_directions[direction] && return current_count
    next_count = Base.checked_add(current_count, 1)
    next_count <= _MAX_PTD_EXACT_DIRECTION_VALUES ÷ 3 ||
        throw(ArgumentError(
            "solve_ptd exact-direction accumulation exceeds the " *
            "$_MAX_PTD_EXACT_DIRECTION_VALUES-value resource limit"))
    exact_directions[direction] = true
    return next_count
end

@noinline function _ptd_incident_components_exact(
    amplitude::Float64,
    polarization::Vec3,
    incident_direction::Vec3,
    tangent::Vec3,
)
    return setprecision(BigFloat, _PTD_EXACT_PRECISION) do
        incident = ntuple(component ->
            BigFloat(amplitude) * BigFloat(polarization[component]), 3)
        tangent_electric = sum(
            BigFloat(tangent[component]) * incident[component]
            for component in 1:3)
        magnetic = (
            BigFloat(incident_direction[2]) * incident[3] -
                BigFloat(incident_direction[3]) * incident[2],
            BigFloat(incident_direction[3]) * incident[1] -
                BigFloat(incident_direction[1]) * incident[3],
            BigFloat(incident_direction[1]) * incident[2] -
                BigFloat(incident_direction[2]) * incident[1],
        )
        tangent_magnetic = sum(
            BigFloat(tangent[component]) * magnetic[component]
            for component in 1:3)
        return tangent_electric, tangent_magnetic
    end
end

@inline function _ptd_incident_components_require_exact(
    amplitude::Float64,
    polarization::Vec3,
    incident_direction::Vec3,
    tangent::Vec3,
    tangent_electric::Float64,
    tangent_magnetic::Float64,
)
    amplitude_magnitude = abs(amplitude)
    electric_magnitude = 0.0
    @inbounds for component in 1:3
        electric_magnitude += amplitude_magnitude *
                              abs(tangent[component] *
                                  polarization[component])
    end

    magnetic_magnitude = amplitude_magnitude * (
        abs(tangent[1] * incident_direction[2] * polarization[3]) +
        abs(tangent[1] * incident_direction[3] * polarization[2]) +
        abs(tangent[2] * incident_direction[3] * polarization[1]) +
        abs(tangent[2] * incident_direction[1] * polarization[3]) +
        abs(tangent[3] * incident_direction[1] * polarization[2]) +
        abs(tangent[3] * incident_direction[2] * polarization[1]))
    electric_error = _ieee_product_error_factor(Float64, 3, 3)
    magnetic_error = _ieee_product_error_factor(Float64, 4, 6)
    return _ieee_product_component_is_suspicious(
               tangent_electric, electric_magnitude, electric_error) ||
           _ieee_product_component_is_suspicious(
               tangent_magnetic, magnetic_magnitude, magnetic_error)
end

@inline function _ptd_incident_components(
    amplitude::Float64,
    polarization::Vec3,
    incident_direction::Vec3,
    tangent::Vec3,
)
    needs_exact = _ieee_dense_extreme_factor(amplitude, Float64)
    @inbounds for component in 1:3
        needs_exact |=
            _ieee_dense_extreme_factor(polarization[component], Float64) ||
            _ieee_dense_extreme_factor(
                incident_direction[component], Float64) ||
            _ieee_dense_extreme_factor(tangent[component], Float64)
    end
    needs_exact && return (
        _ptd_incident_components_exact(
            amplitude, polarization, incident_direction, tangent)...,
        true,
    )

    incident_amplitude = polarization * amplitude
    all(isfinite, incident_amplitude) || return (
        _ptd_incident_components_exact(
            amplitude, polarization, incident_direction, tangent)...,
        true,
    )
    tangent_electric = dot(tangent, incident_amplitude)
    tangent_magnetic = dot(
        tangent, cross(incident_direction, incident_amplitude))
    if _ptd_incident_components_require_exact(
            amplitude, polarization, incident_direction, tangent,
            tangent_electric, tangent_magnetic)
        # An edge across the field. The products below lose nothing more, so the
        # directions need no exact evaluation.
        electric, magnetic = _ptd_incident_components_exact(
            amplitude, polarization, incident_direction, tangent)
        return Float64(electric), Float64(magnetic), false
    end
    return tangent_electric, tangent_magnetic, false
end

@inline function _ptd_edge_sinc_value(
    k::Float64,
    q_edge::Float64,
    length::Float64,
)
    argument = (k * q_edge) * (length / 2.0)
    if isfinite(argument)
        return abs(argument) > 1e-15 ? sin(argument) / argument : 1.0
    end
    return setprecision(BigFloat, 4352) do
        exact_argument = BigFloat(k) * BigFloat(q_edge) *
                         BigFloat(length) / 2
        converted = Float64(sin(exact_argument) / exact_argument)
        isfinite(converted) ||
            throw(OverflowError(
                "PTD edge sinc factor is outside the Float64 range"))
        converted
    end
end

@inline function _ptd_accumulate_exact_contribution!(
    totals::Vector{Complex{BigFloat}},
    electric::Vec3,
    magnetic::Vec3,
    tE::Real,
    tH::Real,
    length::Float64,
    sinc_value::Float64,
    phase::ComplexF64,
)
    common = BigFloat(_PTD_PREFACTOR) * BigFloat(length) *
             BigFloat(sinc_value) * Complex{BigFloat}(phase)
    @inbounds for component in 1:3
        totals[component] += common * (
            BigFloat(tE) * BigFloat(electric[component]) +
            BigFloat(tH) * BigFloat(magnetic[component]))
    end
    return nothing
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

function _ptd_direction_big(
    edges::Vector{DiffractionEdge},
    supplied_r_hat::Vec3,
    k::Float64,
    k_vec::Vec3,
    k_hat::Vec3,
    amplitude::Float64,
    polarization::Vec3,
)
    totals = zeros(Complex{BigFloat}, 3)
    r_hat = _validated_farfield_direction(supplied_r_hat)

    for edge in edges
        any(_ptd_lit_faces(edge, k_hat)) || continue
        tangent = edge.tangent
        norm(cross(tangent, k_hat)) > 1e-4 || continue

        tangent_electric, tangent_magnetic, _ =
            _ptd_incident_components(
                amplitude, polarization, k_hat, tangent)
        incident_center_phase = _source_directional_phase(
            k, k_vec, k_hat, edge.center, -1.0,
            "PTD incident edge phase")
        electric, magnetic = _ptd_edge_vectors(
            _ptd_edge_incidence(edge, k_hat), r_hat)

        q_edge = dot(r_hat - k_hat, tangent)
        sinc_value = _ptd_edge_sinc_value(k, q_edge, edge.length)
        outgoing_center_phase = _source_directional_phase(
            k, supplied_r_hat, r_hat, edge.center, 1.0,
            "PTD scattered edge phase")

        _ptd_accumulate_exact_contribution!(
            totals, electric, magnetic,
            tangent_electric, tangent_magnetic,
            edge.length, sinc_value,
            outgoing_center_phase * incident_center_phase)
    end
    return totals
end

@noinline function _ptd_direction_exact(
    edges::Vector{DiffractionEdge},
    supplied_r_hat::Vec3,
    k::Float64,
    k_vec::Vec3,
    k_hat::Vec3,
    amplitude::Float64,
    polarization::Vec3,
    direction::Int,
)
    return setprecision(BigFloat, _PTD_EXACT_PRECISION) do
        totals = _ptd_direction_big(
            edges, supplied_r_hat, k, k_vec, k_hat,
            amplitude, polarization)
        converted = ntuple(3) do component
            value = ComplexF64(totals[component])
            isfinite(value) ||
                throw(OverflowError(
                    "PTD far field is outside the ComplexF64 range at " *
                    "direction $direction"))
            value
        end
        return CVec3(converted)
    end
end

@inline function _ptd_combined_requires_exact(
        combined::CVec3, po_value::CVec3, ptd_value::CVec3)
    @inbounds for component in 1:3
        total_component = combined[component]
        po_component = po_value[component]
        ptd_component = ptd_value[component]
        if !(isfinite(total_component) && isfinite(po_component) &&
             isfinite(ptd_component))
            return true
        end
        magnitude = abs(po_component) + abs(ptd_component)
        isfinite(magnitude) || return true
        if !iszero(magnitude) &&
           abs(total_component) <=
               _PTD_COMBINED_CANCELLATION_THRESHOLD * magnitude
            return true
        end
    end
    return false
end

@noinline function _ptd_combined_direction_exact(
        mesh::TriMesh,
        edges::Vector{DiffractionEdge},
        supplied_r_hat::Vec3,
        k::Float64,
        k_vec::Vec3,
        k_hat::Vec3,
        amplitude::Float64,
        polarization::Vec3,
        direction::Int)
    return setprecision(BigFloat, _PTD_EXACT_PRECISION) do
        po_totals = _po_farfield_direction_mesh_big(
            mesh, k, amplitude, supplied_r_hat,
            k_vec, k_hat, polarization)
        ptd_totals = _ptd_direction_big(
            edges, supplied_r_hat, k, k_vec, k_hat,
            amplitude, polarization)
        return CVec3(ntuple(component -> begin
            converted = ComplexF64(
                po_totals[component] + ptd_totals[component])
            isfinite(converted) ||
                throw(OverflowError(
                    "combined PO+PTD far field is outside the " *
                    "ComplexF64 range at direction $direction"))
            converted
        end, 3))
    end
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
        ntriangles(mesh), length(edges), length(grid.w), max_work_bytes)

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
    # `_ptd_edge_vectors`.

    E_ff_ptd = zeros(ComplexF64, 3, NΩ)
    # Six componentwise absolute sums bound the forward error of the three
    # complex reductions. A bit marks directions that must be recomputed from
    # the first edge so an exact retry never inherits a rounded prefix.
    reduction_magnitudes = zeros(Float64, 6, NΩ)
    exact_directions = falses(NΩ)
    exact_direction_count = 0

    # Precompute direction Vec3s once (avoids a column-slice allocation per direction).
    rhat_vec = Vector{Vec3}(undef, NΩ)
    @inbounds for q in 1:NΩ
        rhat_vec[q] = Vec3(grid.rhat[1, q], grid.rhat[2, q], grid.rhat[3, q])
    end

    # Edge-dependent incident quantities are invariant across observation
    # directions. Keeping the edge loop outermost avoids recomputing them NΩ
    # times without allocating an O(number-of-edges) workspace.
    for edge in edges
        any(_ptd_lit_faces(edge, k_hat)) || continue
        ê = edge.tangent
        L = edge.length
        Q₀ = edge.center
        norm(cross(ê, k_hat)) > 1e-4 || continue

        # The edge-line phase below already contains the incident propagation
        # term.  Keep these coefficients as the unphased incident amplitudes
        # so translating the edge does not apply that phase twice.
        # The exact path reads them again, so the loop can keep one number type.
        exact_tE, exact_tH, incident_requires_exact =
            _ptd_incident_components(E0, pol, k_hat, ê)
        tE, tH = Float64(exact_tE), Float64(exact_tH)
        incident_center_phase = _source_directional_phase(
            k, k_vec, k_hat, Q₀, -1.0, "PTD incident edge phase")
        incidence = _ptd_edge_incidence(edge, k_hat)

        for q in 1:NΩ
            exact_directions[q] && continue
            supplied_r_hat = rhat_vec[q]
            r_hat = _validated_farfield_direction(supplied_r_hat)
            electric, magnetic = _ptd_edge_vectors(incidence, r_hat)

            # ── Edge line integral (sinc × phase) ──
            delta_k = r_hat - k_hat
            q_edge = dot(delta_k, ê)
            sinc_val = _ptd_edge_sinc_value(k, q_edge, L)
            outgoing_center_phase = _source_directional_phase(
                k, supplied_r_hat, r_hat, Q₀, 1.0,
                "PTD scattered edge phase")
            phase = outgoing_center_phase * incident_center_phase

            # Treat the complete edge contribution as one product.  Forming
            # the field coefficient before multiplying by a tiny edge length
            # can overflow even when the physical contribution is finite.
            needs_exact = incident_requires_exact
            @inbounds for factor in (
                real(tE), imag(tE), real(tH), imag(tH),
                L, sinc_val, real(phase), imag(phase),
            )
                needs_exact |= _ieee_dense_extreme_factor(factor, Float64)
            end
            if needs_exact
                exact_direction_count = _ptd_register_exact_direction!(
                    exact_directions, q, exact_direction_count)
                continue
            end

            common = _PTD_PREFACTOR * L * sinc_val * phase
            E_vec = common * (tE * electric + tH * magnetic)
            if !all(isfinite, E_vec)
                exact_direction_count = _ptd_register_exact_direction!(
                    exact_directions, q, exact_direction_count)
                continue
            end

            magnitudes_are_finite = true
            @inbounds for component in 1:3
                real_index = component
                imag_index = component + 3
                reduction_magnitudes[real_index, q] +=
                    abs(real(E_vec[component]))
                reduction_magnitudes[imag_index, q] +=
                    abs(imag(E_vec[component]))
                magnitudes_are_finite &=
                    isfinite(reduction_magnitudes[real_index, q]) &&
                    isfinite(reduction_magnitudes[imag_index, q])
            end
            updated = CVec3(
                E_ff_ptd[1, q] + E_vec[1],
                E_ff_ptd[2, q] + E_vec[2],
                E_ff_ptd[3, q] + E_vec[3],
            )
            if !magnitudes_are_finite || !all(isfinite, updated)
                exact_direction_count = _ptd_register_exact_direction!(
                    exact_directions, q, exact_direction_count)
                continue
            end
            E_ff_ptd[1, q] = updated[1]
            E_ff_ptd[2, q] = updated[2]
            E_ff_ptd[3, q] = updated[3]
        end
    end

    # Retry only reductions whose aggregate vector can be dominated by the
    # accumulated Float64 forward-error bound. Componentwise classification
    # would unnecessarily retry physically transverse fields with a zero
    # Cartesian component.
    @inbounds for q in 1:NΩ
        exact_directions[q] && continue
        real_magnitudes = MVector{3,Float64}(
            reduction_magnitudes[1, q],
            reduction_magnitudes[2, q],
            reduction_magnitudes[3, q])
        imag_magnitudes = MVector{3,Float64}(
            reduction_magnitudes[4, q],
            reduction_magnitudes[5, q],
            reduction_magnitudes[6, q])
        value = CVec3(
            E_ff_ptd[1, q], E_ff_ptd[2, q], E_ff_ptd[3, q])
        if _farfield_vector_reduction_requires_exact(
                value, real_magnitudes, imag_magnitudes, length(edges))
            exact_direction_count = _ptd_register_exact_direction!(
                exact_directions, q, exact_direction_count)
        end
    end

    @inbounds for direction in 1:NΩ
        exact_directions[direction] || continue
        exact_value = _ptd_direction_exact(
            edges, rhat_vec[direction], k, k_vec, k_hat,
            E0, pol, direction)
        E_ff_ptd[1, direction] = exact_value[1]
        E_ff_ptd[2, direction] = exact_value[2]
        E_ff_ptd[3, direction] = exact_value[3]
    end
    all(isfinite, E_ff_ptd) ||
        throw(OverflowError("PTD far field contains non-finite values"))

    # ── Phase 3: Combine PO + PTD ──
    # Recompute the complete physical expression when independently rounded
    # PO and edge fields nearly cancel.  Adding their stored Float64 values
    # cannot recover a residual below either component's rounding error.
    fill!(exact_directions, false)
    exact_direction_count = 0
    E_ff_combined = Matrix{ComplexF64}(undef, 3, NΩ)
    @inbounds for direction in 1:NΩ
        po_value = CVec3(
            po.E_ff[1, direction],
            po.E_ff[2, direction],
            po.E_ff[3, direction])
        ptd_value = CVec3(
            E_ff_ptd[1, direction],
            E_ff_ptd[2, direction],
            E_ff_ptd[3, direction])
        combined = po_value + ptd_value
        E_ff_combined[1, direction] = combined[1]
        E_ff_combined[2, direction] = combined[2]
        E_ff_combined[3, direction] = combined[3]
        if _ptd_combined_requires_exact(combined, po_value, ptd_value)
            exact_direction_count = _ptd_register_exact_direction!(
                exact_directions, direction, exact_direction_count)
        end
    end

    @inbounds for direction in 1:NΩ
        exact_directions[direction] || continue
        exact_value = _ptd_combined_direction_exact(
            mesh, edges, rhat_vec[direction], k, k_vec, k_hat,
            E0, pol, direction)
        E_ff_combined[1, direction] = exact_value[1]
        E_ff_combined[2, direction] = exact_value[2]
        E_ff_combined[3, direction] = exact_value[3]
    end
    all(isfinite, E_ff_combined) ||
        throw(OverflowError("combined PO+PTD far field is non-finite"))

    return PTDResult(E_ff_combined, po.E_ff, E_ff_ptd,
                     po.J_s, po.illuminated, edges,
                     grid, po.freq_hz, k)
end
