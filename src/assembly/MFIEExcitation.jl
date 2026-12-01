# MFIEExcitation.jl — Incident magnetic fields and MFIE/CFIE right-hand sides
#
# exp(+iωt) convention throughout. The incident magnetic fields below are the
# Maxwell partners of the electric fields in Excitation.jl
# (∇ × E = -iωμ₀ H), using the same physical constants:
#
#   plane wave:        H = k̂ × E / η
#   electric dipole p: H = iω ∇G × p
#                        = (c k² / 4πR) e^{-ikR} (1 - i/(kR)) (R̂ × p)
#   magnetic dipole m: H = ∇ × ∇ × (G m)
#                        = e^{-ikR}/(4πR) [k² (R̂ × m) × R̂
#                                          + (3R̂(R̂·m) - m)(1/R² + ik/R)]
#   small loop:        magnetic dipole with m = I π a² n̂ (as for its E field)
#
# MFIE right-hand side: v^M_m = -<f_m, n̂ × H^inc> with the outward normal n̂.
# CFIE right-hand side: v^C = α v^E + (1-α) η v^M.

export incident_magnetic_field

const _MFIE_EPS0 = 8.854187817e-12
const _MFIE_MU0 = 4π * 1e-7

_mfie_supports_excitation(::AbstractExcitation) = false
_mfie_supports_excitation(::PlaneWaveExcitation) = true
_mfie_supports_excitation(::DipoleExcitation) = true
_mfie_supports_excitation(::LoopExcitation) = true
_mfie_supports_excitation(multi::MultiExcitation) =
    all(_mfie_supports_excitation, multi.excitations)

function _validate_mfie_excitation(excitation::AbstractExcitation)
    _validate_excitation_model(excitation)
    _mfie_supports_excitation(excitation) ||
        throw(ArgumentError(
            "the MFIE/CFIE right-hand side needs the incident magnetic field; " *
            "it is defined for PlaneWaveExcitation, DipoleExcitation, " *
            "LoopExcitation, and MultiExcitation combinations of them, not " *
            "for $(typeof(excitation)). Use formulation=:efie, or assemble " *
            "the right-hand side -<f_m, n̂ × H^inc> yourself."))
    return nothing
end

@inline function _incident_magnetic_field(pw::PlaneWaveExcitation, r::Vec3,
                                          eta::ComplexF64)
    E = _plane_wave_field_unchecked(r, pw.k_vec, pw.E0, pw.pol)
    khat = pw.k_vec / norm(pw.k_vec)
    return CVec3(cross(khat, E) / eta)
end

@inline function _dipole_magnetic_field(position::Vec3, moment::CVec3,
                                        type::Symbol, frequency::Float64,
                                        r::Vec3)
    c0 = 1 / sqrt(_MFIE_EPS0 * _MFIE_MU0)
    k = _frequency_to_wavenumber(frequency, c0, "DipoleExcitation")
    R_vec = r - position
    R = norm(R_vec)
    iszero(R) && return zero(CVec3)
    R_hat = R_vec / R
    phase = exp(-1im * k * R)
    if type === :electric
        factor = (c0 * k^2 / (4π * R)) * (1 - 1im / (k * R)) * phase
        return CVec3(factor * cross(R_hat, moment))
    elseif type === :magnetic
        transverse = k^2 * cross(cross(R_hat, moment), R_hat)
        near = (3 * R_hat * sum(R_hat .* moment) - moment) *
               (1 / R^2 + 1im * k / R)
        return CVec3((transverse + near) * (phase / (4π * R)))
    end
    throw(ArgumentError(
        "Dipole type must be :electric or :magnetic, got $type."))
end

@inline _incident_magnetic_field(dipole::DipoleExcitation, r::Vec3, ::ComplexF64) =
    _dipole_magnetic_field(dipole.position, CVec3(dipole.moment), dipole.type,
                           dipole.frequency, r)

@inline _incident_magnetic_field(loop::LoopExcitation, r::Vec3, ::ComplexF64) =
    _dipole_magnetic_field(loop.center, _loop_equivalent_moment(loop),
                           :magnetic, loop.frequency, r)

function _incident_magnetic_field(multi::MultiExcitation, r::Vec3, eta::ComplexF64)
    H = zero(CVec3)
    @inbounds for (excitation, weight) in zip(multi.excitations, multi.weights)
        H += weight * _incident_magnetic_field(excitation, r, eta)
    end
    return H
end

function _incident_magnetic_field(excitation::AbstractExcitation, ::Vec3, ::ComplexF64)
    _validate_mfie_excitation(excitation)
    error("unreachable: unsupported MFIE excitation $(typeof(excitation))")
end

"""
    incident_magnetic_field(excitation, r; eta0=376.730313668) -> CVec3

Incident magnetic field `H^inc(r)` (A/m, `exp(+iωt)`) of a plane wave,
electric or magnetic Hertzian dipole, small loop, or a `MultiExcitation` of
these. It is the Maxwell partner of the electric field used by
`assemble_excitation` (`∇ × E = -iωμ₀ H`). `eta0` is the wave impedance used
for the plane-wave relation `H = k̂ × E / η`; dipole and loop fields use the
package's vacuum constants.
"""
function incident_magnetic_field(excitation::AbstractExcitation, r;
                                 eta0=376.730313668)
    point = Vec3(r)
    _validate_finite_vec3(point, "incident magnetic-field observation point")
    _validate_mfie_excitation(excitation)
    H = _incident_magnetic_field(excitation, point, _validated_cfie_eta(eta0))
    _check_finite_field(H, "incident magnetic field")
    return H
end

"""
Assemble `v^M_m = -∫ f_m · (n̂ × H^inc) dS` for a closed, outward-oriented
RWG mesh. `n̂ × H^inc` is evaluated once per surface quadrature point.
"""
function _assemble_mfie_rhs(mesh::TriMesh, rwg::RWGData,
                            excitation::AbstractExcitation;
                            quad_order::Int=3,
                            eta0=376.730313668,
                            quad_cache::Union{Nothing,ExcitationQuadCache}=nothing)
    _validate_mesh_rwg_pair(mesh, rwg)
    _validate_mfie_excitation(excitation)
    _closed_surface_triangle_bases(mesh, rwg)
    eta = _validated_cfie_eta(eta0)
    normals = _closed_surface_outward_normals(mesh, rwg)
    wq, quad_pts, areas = quad_cache === nothing ?
        _excitation_quadrature_cache(mesh, quad_order) :
        _quad_cache_for(quad_cache, mesh, quad_order)
    Nt = ntriangles(mesh)
    Nq = length(wq)
    tangential = Matrix{CVec3}(undef, Nq, Nt)
    @inbounds for t in 1:Nt
        normal = normals[t]
        for q in 1:Nq
            H = _incident_magnetic_field(excitation, quad_pts[t][q], eta)
            tangential[q, t] = CVec3(cross(normal, H))
        end
    end
    N = rwg.nedges
    v = zeros(ComplexF64, N)
    @inbounds for n in 1:N
        acc = zero(ComplexF64)
        for t in (rwg.tplus[n], rwg.tminus[n])
            twice_area = 2 * areas[t]
            for q in 1:Nq
                r = quad_pts[t][q]
                f = eval_rwg(rwg, n, r, t)
                nxH = tangential[q, t]
                acc += (wq[q] * twice_area) *
                       (f[1] * nxH[1] + f[2] * nxH[2] + f[3] * nxH[3])
            end
        end
        v[n] = -acc
    end
    all(isfinite, v) ||
        error("MFIE right-hand side for $(typeof(excitation)) is non-finite.")
    return v
end

"""
Assemble the right-hand side for `formulation` (`:efie`, `:mfie`, `:cfie`)
consistently with [`assemble_Z_pec`](@ref).
"""
function _assemble_pec_rhs(mesh::TriMesh, rwg::RWGData,
                           excitation::AbstractExcitation,
                           formulation::Symbol, cfie_alpha, eta0;
                           quad_order::Int=3,
                           quad_cache::Union{Nothing,ExcitationQuadCache}=nothing,
                           max_exact_bytes::Integer=
                               _DEFAULT_MAX_MULTI_EXACT_BYTES)
    _validated_pec_formulation(formulation)
    if formulation === :mfie
        return _assemble_mfie_rhs(mesh, rwg, excitation;
            quad_order=quad_order, eta0=eta0, quad_cache=quad_cache)
    end
    alpha = _validated_cfie_alpha(cfie_alpha)
    eta = _validated_cfie_eta(eta0)
    _validate_mfie_excitation(excitation)
    mfie_weight = (1.0 - alpha) * eta
    v = iszero(alpha) ? zeros(ComplexF64, rwg.nedges) :
        alpha * assemble_excitation(mesh, rwg, excitation;
            quad_order=quad_order, quad_cache=quad_cache,
            max_exact_bytes=max_exact_bytes)
    if !iszero(mfie_weight)
        v .+= mfie_weight .* _assemble_mfie_rhs(mesh, rwg, excitation;
            quad_order=quad_order, eta0=eta, quad_cache=quad_cache)
    end
    all(isfinite, v) ||
        error("CFIE right-hand side for $(typeof(excitation)) is non-finite.")
    return v
end
