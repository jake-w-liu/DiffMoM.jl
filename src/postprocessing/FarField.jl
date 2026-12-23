# FarField.jl — Far-field radiation pattern computation
#
# E∞(r̂) = (ik η₀)/(4π) r̂ × [r̂ × ∫ J(r') exp(ik r̂·r') dS']
#        = Σ_n I_n g_n(r̂)

export make_sph_grid, radiation_vectors, compute_farfield, incident_farfield
export rcs_output_map

const _DEFAULT_MAX_SPH_GRID_POINTS = 2_100_000
const _DEFAULT_MAX_SPH_GRID_RAW_BYTES = 134_400_000
const _SPH_GRID_RAW_BYTES_PER_POINT = 6sizeof(Float64)
const _DEFAULT_MAX_RADIATION_WORK_BYTES = 512 * 1024 * 1024
const _DEFAULT_MAX_RADIATION_TERMS = 200_000_000
const _DEFAULT_MAX_RADIATION_EXACT_WORK = 2_000_000
const _RADIATION_EXACT_PRECISION = 4352
const _SPH_GRID_DIRECTION_ATOL = 64eps(Float64)
# Directions computed together for one triangle.
const _RADIATION_DIRECTION_BLOCK = 32

function _radiation_vectors_work_bytes(
        Nt::Int, Nq::Int, NΩ::Int, output_bytes::Integer)
    total = BigInt(output_bytes)
    # Quadrature points/areas, cached observation directions, quadrature-rule
    # arrays, and the outer quadrature-vector references coexist with G_mat.
    total += BigInt(sizeof(Ptr{Cvoid}) + sizeof(Float64)) * Nt
    total += BigInt(sizeof(Vec3)) * Nt * Nq
    total += BigInt(sizeof(Vec3)) * NΩ
    total += BigInt(sizeof(SVector{2,Float64}) + sizeof(Float64)) * Nq
    N = BigInt(output_bytes) ÷ (3 * sizeof(ComplexF64) * NΩ)
    # One byte records whether each direction/basis entry needs exact retry.
    total += N * NΩ
    # Lists of the basis functions on each triangle.
    total += sizeof(Int) * (Nt + 2N)
    total <= typemax(Int) ||
        throw(ArgumentError(
            "radiation-vector raw-workspace estimate overflows Int"))
    return Int(total)
end

function _radiation_vectors_term_count(N::Int, Nq::Int, NΩ::Int)
    terms = BigInt(2) * N * Nq * NΩ
    terms <= typemax(Int) ||
        throw(ArgumentError("radiation-vector term estimate overflows Int"))
    return Int(terms)
end

@inline function _radiation_scale_requires_exact(k::Number, eta0::Number)
    product = k * eta0
    return !isfinite(product) ||
           (!iszero(k) && !iszero(eta0) &&
            (iszero(product) || abs(product) < floatmin(Float64)))
end

@inline function _farfield_vector_reduction_requires_exact(
    value::CVec3,
    real_magnitudes::Union{Vec3,MVector{3,Float64}},
    imag_magnitudes::Union{Vec3,MVector{3,Float64}},
    term_count::Int,
)
    scale = max(maximum(real_magnitudes), maximum(imag_magnitudes))
    isfinite(scale) || return true
    iszero(scale) && return false

    value_norm_squared = 0.0
    bound_norm_squared = 0.0
    @inbounds for component in 1:3
        value_real = real(value[component]) / scale
        value_imag = imag(value[component]) / scale
        bound_real = real_magnitudes[component] / scale
        bound_imag = imag_magnitudes[component] / scale
        value_norm_squared = muladd(
            value_real, value_real, value_norm_squared)
        value_norm_squared = muladd(
            value_imag, value_imag, value_norm_squared)
        bound_norm_squared = muladd(
            bound_real, bound_real, bound_norm_squared)
        bound_norm_squared = muladd(
            bound_imag, bound_imag, bound_norm_squared)
    end
    error_factor = min(
        1.0, 16eps(Float64) * Float64(max(term_count, 1)))
    return sqrt(value_norm_squared) <=
           error_factor * sqrt(bound_norm_squared)
end

@inline function _radiation_geometry_requires_exact(
        mesh::TriMesh, rwg::RWGData, grid::SphGrid,
        k::Number, eta0::Number)
    (_ieee_dense_extreme_factor(k, Float64) ||
     _ieee_dense_extreme_factor(eta0, Float64)) && return true
    maximum_coordinates = MVector{3,Float64}(0.0, 0.0, 0.0)
    @inbounds for vertex in axes(mesh.xyz, 2), component in 1:3
        value = mesh.xyz[component, vertex]
        _ieee_dense_extreme_factor(value, Float64) && return true
        maximum_coordinates[component] = max(
            maximum_coordinates[component], abs(value))
    end
    @inbounds for values in (
            rwg.len, rwg.area_plus, rwg.area_minus,
            rwg.coeff_plus, rwg.coeff_minus)
        for value in values
            _ieee_dense_extreme_factor(value, Float64) && return true
        end
    end
    @inbounds for component in grid.rhat
        _ieee_dense_extreme_factor(component, Float64) && return true
    end
    coordinate_bound = Vec3(maximum_coordinates)
    real_k = Float64(real(k))
    imag_k = Float64(imag(k))
    @inbounds for direction in axes(grid.rhat, 2)
        rhat = Vec3(
            grid.rhat[1, direction],
            grid.rhat[2, direction],
            grid.rhat[3, direction])
        _source_phase_requires_fallback(
            real_k, rhat, coordinate_bound) && return true
        _source_phase_requires_fallback(
            imag_k, rhat, coordinate_bound) && return true
    end
    return false
end

function _radiation_vector_entry_big(
        n::Int, q_dir::Int, rhat::Vec3,
        rwg::RWGData, xi::Vector{<:SVector{2}},
        areas::Vector{Float64}, wq::Vector{Float64},
        k_big::Complex{BigFloat},
        prefactor_big::Complex{BigFloat})
    rh_big = SVector{3,BigFloat}(BigFloat.(rhat))
    rh_norm_squared = sum(abs2, rh_big)
    rh_unit_big = rh_big / sqrt(rh_norm_squared)
    total = zeros(Complex{BigFloat}, 3)
    @inbounds for t in (rwg.tplus[n], rwg.tminus[n])
        weight_scale = 2 * BigFloat(areas[t])
        is_plus = t == rwg.tplus[n]
        coefficient_big = Complex{BigFloat}(
            is_plus ? rwg.coeff_plus[n] : rwg.coeff_minus[n])
        edge_scale_big = coefficient_big * BigFloat(rwg.len[n]) /
                         (2 * BigFloat(areas[t]))
        opposite_vertex = is_plus ?
            rwg.vplus_opp[n] : rwg.vminus_opp[n]
        opposite_big = SVector{3,BigFloat}(
            BigFloat.(Tuple(_mesh_vertex(rwg.mesh, opposite_vertex))))
        vertex1_big = SVector{3,BigFloat}(BigFloat.(Tuple(
            _mesh_vertex(rwg.mesh, rwg.mesh.tri[1, t]))))
        vertex2_big = SVector{3,BigFloat}(BigFloat.(Tuple(
            _mesh_vertex(rwg.mesh, rwg.mesh.tri[2, t]))))
        vertex3_big = SVector{3,BigFloat}(BigFloat.(Tuple(
            _mesh_vertex(rwg.mesh, rwg.mesh.tri[3, t]))))
        for q_surf in eachindex(wq)
            xi1 = BigFloat(xi[q_surf][1])
            xi2 = BigFloat(xi[q_surf][2])
            rp_big = vertex1_big * (1 - xi1 - xi2) +
                     vertex2_big * xi1 + vertex3_big * xi2
            delta_big = is_plus ?
                rp_big - opposite_big : opposite_big - rp_big
            fn_big = edge_scale_big * delta_big
            phase = exp(im * k_big * dot(rh_unit_big, rp_big))
            contribution = fn_big *
                (BigFloat(wq[q_surf]) * weight_scale * phase)
            projected = cross(rh_big, cross(rh_big, contribution)) /
                        rh_norm_squared
            total .+= prefactor_big .* projected
        end
    end
    return CVec3(ntuple(component -> begin
        converted = ComplexF64(total[component])
        isfinite(converted) ||
            throw(OverflowError(
                "radiation-vector result is outside the ComplexF64 " *
                "range at direction $q_dir, basis $n, component $component"))
        converted
    end, 3))
end

@noinline function _radiation_vector_entry_exact(
        n::Int, q_dir::Int, rhat::Vec3,
        rwg::RWGData, xi::Vector{<:SVector{2}},
        areas::Vector{Float64}, wq::Vector{Float64},
        k::Number, eta0::Number)
    return setprecision(BigFloat, _RADIATION_EXACT_PRECISION) do
        k_big = Complex{BigFloat}(k)
        prefactor_big = im * k_big * Complex{BigFloat}(eta0) /
                        (4 * BigFloat(pi))
        _radiation_vector_entry_big(
            n, q_dir, rhat, rwg, xi, areas, wq,
            k_big, prefactor_big)
    end
end

@noinline function _radiation_vector_column_exact!(
        G_mat::Matrix{ComplexF64}, n::Int,
        rwg::RWGData, rhat_vec::Vector{Vec3},
        xi::Vector{<:SVector{2}}, areas::Vector{Float64},
        wq::Vector{Float64}, k::Number, eta0::Number)
    setprecision(BigFloat, _RADIATION_EXACT_PRECISION) do
        k_big = Complex{BigFloat}(k)
        prefactor_big = im * k_big * Complex{BigFloat}(eta0) /
                        (4 * BigFloat(pi))
        @inbounds for q_dir in eachindex(rhat_vec)
            value = _radiation_vector_entry_big(
                n, q_dir, rhat_vec[q_dir], rwg, xi, areas, wq,
                k_big, prefactor_big)
            idx = 3 * (q_dir - 1)
            G_mat[idx + 1, n] = value[1]
            G_mat[idx + 2, n] = value[2]
            G_mat[idx + 3, n] = value[3]
        end
    end
    return nothing
end

"""
    make_sph_grid(Ntheta, Nphi;
                  max_points=2_100_000,
                  max_raw_bytes=134_400_000)

Create a spherical grid using a uniform midpoint rule in θ and φ, with
quadrature weights w = sin(θ) dθ dφ.
Returns a SphGrid.
"""
function make_sph_grid(
        Ntheta::Int, Nphi::Int;
        max_points::Int=_DEFAULT_MAX_SPH_GRID_POINTS,
        max_raw_bytes::Int=_DEFAULT_MAX_SPH_GRID_RAW_BYTES)
    Ntheta > 0 ||
        throw(ArgumentError("Ntheta must be positive, got $Ntheta"))
    Nphi > 0 ||
        throw(ArgumentError("Nphi must be positive, got $Nphi"))
    max_points > 0 ||
        throw(ArgumentError("max_points must be positive, got $max_points"))
    max_raw_bytes > 0 ||
        throw(ArgumentError(
            "max_raw_bytes must be positive, got $max_raw_bytes"))

    # Simple uniform grid (sufficient for moderate resolution)
    dtheta = π / Ntheta
    dphi   = 2π / Nphi

    NΩ = try
        Base.checked_mul(Ntheta, Nphi)
    catch err
        err isa OverflowError || rethrow()
        throw(ArgumentError(
            "Ntheta*Nphi overflows Int: $Ntheta*$Nphi"))
    end
    NΩ <= max_points ||
        throw(ArgumentError(
            "spherical grid requires $NΩ points, exceeding " *
            "max_points=$max_points"))
    raw_bytes = try
        Base.checked_mul(NΩ, _SPH_GRID_RAW_BYTES_PER_POINT)
    catch err
        err isa OverflowError || rethrow()
        throw(ArgumentError(
            "spherical-grid raw storage estimate overflows Int"))
    end
    raw_bytes <= max_raw_bytes ||
        throw(ArgumentError(
            "spherical grid requires $raw_bytes raw bytes, exceeding " *
            "max_raw_bytes=$max_raw_bytes"))
    rhat  = zeros(3, NΩ)
    theta = zeros(NΩ)
    phi   = zeros(NΩ)
    w     = zeros(NΩ)

    idx = 0
    for it in 1:Ntheta
        θ = (it - 0.5) * dtheta
        for ip in 1:Nphi
            φ = (ip - 0.5) * dphi
            idx += 1
            theta[idx] = θ
            phi[idx]   = φ
            rhat[1, idx] = sin(θ) * cos(φ)
            rhat[2, idx] = sin(θ) * sin(φ)
            rhat[3, idx] = cos(θ)
            w[idx] = sin(θ) * dtheta * dphi
        end
    end

    return SphGrid(rhat, theta, phi, w)
end

function _validate_sph_grid(grid::SphGrid)
    NΩ = length(grid.w)
    NΩ > 0 ||
        throw(ArgumentError("spherical grid must contain at least one direction"))
    size(grid.rhat) == (3, NΩ) ||
        throw(DimensionMismatch(
            "grid.rhat has size $(size(grid.rhat)), expected (3, $NΩ)"))
    length(grid.theta) == NΩ ||
        throw(DimensionMismatch(
            "grid.theta length $(length(grid.theta)) != $NΩ"))
    length(grid.phi) == NΩ ||
        throw(DimensionMismatch(
            "grid.phi length $(length(grid.phi)) != $NΩ"))

    @inbounds for q in 1:NΩ
        θ = grid.theta[q]
        ϕ = grid.phi[q]
        wq = grid.w[q]
        (isfinite(θ) && isfinite(ϕ)) ||
            throw(ArgumentError(
                "spherical grid angles must be finite; direction $q has theta=$θ, phi=$ϕ"))
        0.0 <= θ <= π ||
            throw(ArgumentError(
                "spherical grid theta must lie in [0, π]; direction $q has theta=$θ"))
        0.0 <= ϕ < 2π ||
            throw(ArgumentError(
                "spherical grid phi must lie in [0, 2π); direction $q has phi=$ϕ"))
        (isfinite(wq) && wq >= 0.0) ||
            throw(ArgumentError(
                "spherical grid weights must be finite and nonnegative; weight $q is $wq"))

        x = grid.rhat[1, q]
        y = grid.rhat[2, q]
        z = grid.rhat[3, q]
        (isfinite(x) && isfinite(y) && isfinite(z)) ||
            throw(ArgumentError(
                "spherical grid directions must be finite; direction $q is ($x, $y, $z)"))
        nrm = hypot(x, y, z)
        (isfinite(nrm) && isapprox(nrm, 1.0; rtol=1e-10, atol=1e-12)) ||
            throw(ArgumentError(
                "spherical grid directions must be unit vectors; direction $q has norm $nrm"))

        sin_theta, cos_theta = sincos(θ)
        sin_phi, cos_phi = sincos(ϕ)
        inverse_norm = inv(nrm)
        expected_x = sin_theta * cos_phi
        expected_y = sin_theta * sin_phi
        expected_z = cos_theta
        (abs(x * inverse_norm - expected_x) <= _SPH_GRID_DIRECTION_ATOL &&
         abs(y * inverse_norm - expected_y) <= _SPH_GRID_DIRECTION_ATOL &&
         abs(z * inverse_norm - expected_z) <= _SPH_GRID_DIRECTION_ATOL) ||
            throw(ArgumentError(
                "spherical grid direction $q does not match its stored " *
                "theta=$θ and phi=$ϕ angles"))
    end
    return NΩ
end

@inline function _validated_farfield_scalar(value::Number,
                                            label::AbstractString;
                                            positive_real::Bool=false)
    (isfinite(real(value)) && isfinite(imag(value))) ||
        throw(ArgumentError("$label must be finite, got $value"))
    if positive_real
        isreal(value) && real(value) > 0.0 ||
            throw(ArgumentError("$label must be real and positive, got $value"))
    else
        abs(value) > 0.0 ||
            throw(ArgumentError("$label must be nonzero, got $value"))
    end
    return value
end

@inline function _validated_farfield_direction(r_hat::Vec3)
    x = r_hat[1]
    y = r_hat[2]
    z = r_hat[3]
    (isfinite(x) && isfinite(y) && isfinite(z)) ||
        throw(ArgumentError("far-field direction components must be finite, got $r_hat"))

    # Scale before taking the norm so valid very large or subnormal direction
    # vectors do not overflow or underflow during normalization.
    scale = max(abs(x), abs(y), abs(z))
    scale > 0.0 ||
        throw(ArgumentError("far-field direction must be nonzero"))
    scaled = r_hat / scale
    scaled_norm = norm(scaled)
    (isfinite(scaled_norm) && scaled_norm > 0.0) ||
        throw(ArgumentError("far-field direction must have a finite, nonzero norm"))
    return scaled / scaled_norm
end

@inline function _validated_incident_farfield_args(r_hat::Vec3, k::Real)
    kf = Float64(k)
    _validated_farfield_scalar(kf, "far-field wavenumber"; positive_real=true)
    return _validated_farfield_direction(r_hat), kf
end

@inline function _validate_incident_farfield_frequency(frequency::Float64,
                                                       k::Float64,
                                                       label::AbstractString)
    (isfinite(frequency) && frequency > 0.0) ||
        throw(ArgumentError(
            "$label frequency must be finite and positive, got $frequency"))
    expected_k = _frequency_to_wavenumber(frequency, _C0, label)
    isapprox(k, expected_k; rtol=1e-8, atol=0.0) ||
        throw(ArgumentError(
            "$label frequency implies wavenumber $expected_k, got $k"))
    return nothing
end

@inline function _validate_incident_farfield_source(
    excitation::Union{DipoleExcitation,LoopExcitation,MonopoleExcitation},
    k::Float64,
)
    _validate_excitation_model(excitation)
    _validate_incident_farfield_frequency(
        excitation.frequency, k, _incident_farfield_source_label(excitation))
    return nothing
end

@inline _incident_farfield_source_label(::DipoleExcitation) = "DipoleExcitation"
@inline _incident_farfield_source_label(::LoopExcitation) = "LoopExcitation"
@inline _incident_farfield_source_label(::MonopoleExcitation) = "MonopoleExcitation"

@inline function _validate_incident_farfield_source(
    excitation::PatternFeedExcitation,
    k::Float64,
)
    # Keep the per-direction path O(1): construction and assembly perform the
    # full coefficient-grid scan, while interpolation output is checked below.
    (isfinite(excitation.frequency) && excitation.frequency > 0.0) ||
        throw(ArgumentError(
            "PatternFeedExcitation frequency must be finite and positive"))
    all(isfinite, excitation.phase_center) ||
        throw(ArgumentError("PatternFeedExcitation phase_center must be finite"))
    excitation.convention in (:exp_plus_iwt, :exp_minus_iwt) ||
        throw(ArgumentError(
            "Unsupported pattern convention: $(excitation.convention)"))
    _validate_incident_farfield_frequency(
        excitation.frequency, k, "PatternFeedExcitation")
    return nothing
end

# Lists of the basis functions on each triangle. Side 2n - 1 is function n on its plus
# triangle and side 2n on its minus triangle. `first_side[t]` starts the list of triangle
# t, `next_side` continues it, and 0 ends it.
function _radiation_sides(rwg::RWGData, Nt::Int)
    first_side = zeros(Int, Nt)
    next_side = Vector{Int}(undef, 2 * rwg.nedges)
    for n in 1:rwg.nedges, (side, t) in ((2n - 1, rwg.tplus[n]), (2n, rwg.tminus[n]))
        next_side[side] = first_side[t]
        first_side[t] = side
    end
    return first_side, next_side
end

# ∫ exp(ik r̂·r') dS' and ∫ (r' - corner) exp(ik r̂·r') dS' over one triangle.
@inline function _radiation_moments(
        rhat::Vec3, points::Vector{Vec3}, corner::Vec3, area::Float64,
        wq::Vector{Float64}, k::ComplexF64)
    phase = zero(ComplexF64)
    offset = zero(CVec3)
    @inbounds for q in eachindex(wq)
        path = dot(rhat, points[q])
        growth = iszero(imag(k)) ? 1.0 : exp(-imag(k) * path)
        sample = 2 * area * wq[q] * growth * cis(real(k) * path)
        phase += sample
        offset += sample * (points[q] - corner)
    end
    return phase, offset
end

# Upper bound of ∫ |f_n| dS' and the vertices of both triangles of the function.
@inline function _radiation_bound(mesh::TriMesh, rwg::RWGData, n::Int)
    corners(t) = ntuple(index -> _mesh_vertex(mesh, mesh.tri[index, t]), 3)
    reach(vertices, free) = maximum(ntuple(
        index -> norm(vertices[index] - _mesh_vertex(mesh, free)), 3))
    plus, minus = corners(rwg.tplus[n]), corners(rwg.tminus[n])
    bound = rwg.len[n] / 2 * (
        abs(rwg.coeff_plus[n]) * reach(plus, rwg.vplus_opp[n]) +
        abs(rwg.coeff_minus[n]) * reach(minus, rwg.vminus_opp[n]))
    return bound, (plus..., minus...)
end

# Turn the radiation integrals of function n into r̂ × (r̂ × integral), and mark the sums
# that cancelled to rounding level (1) or overflowed (2).
@inline function _finish_radiation_vectors!(
        G_mat::Matrix{ComplexF64}, exact_entries::Matrix{UInt8},
        directions::UnitRange{Int}, n::Int,
        mesh::TriMesh, rwg::RWGData, rhat_vec::Vector{Vec3},
        k::ComplexF64, prefactor::ComplexF64, entry_term_count::Int)
    magnitude, vertices = _radiation_bound(mesh, rwg, n)
    magnitude *= abs(prefactor)
    @inbounds for q_dir in directions
        rh = rhat_vec[q_dir]
        idx = 3 * (q_dir - 1)
        integral = CVec3(G_mat[idx + 1, n], G_mat[idx + 2, n], G_mat[idx + 3, n])
        value = _dipole_cross(rh, _dipole_cross(rh, integral)) / sum(abs2, rh)
        G_mat[idx + 1, n] = value[1]
        G_mat[idx + 2, n] = value[2]
        G_mat[idx + 3, n] = value[3]
        bound = iszero(imag(k)) ? magnitude : magnitude * exp(
            maximum(map(vertex -> -imag(k) * dot(rh, vertex), vertices)))
        if !all(isfinite, value) ||
           _farfield_vector_reduction_requires_exact(
               value, Vec3(bound, 0, 0), zero(Vec3), entry_term_count)
            exact_entries[q_dir, n] =
                all(isfinite, value) && isfinite(bound) ? 1 : 2
        end
    end
    return nothing
end

# Radiation vectors of all basis functions for a few directions. The phases depend on the
# triangle and not on the basis function, so each of them is computed once. An RWG
# function is affine on a triangle, and two moments of the phase give its integral.
function _radiation_vector_block!(
        G_mat::Matrix{ComplexF64}, exact_entries::Matrix{UInt8},
        moments::Vector{Tuple{ComplexF64,CVec3}}, directions::UnitRange{Int},
        first_side::Vector{Int}, next_side::Vector{Int},
        mesh::TriMesh, rwg::RWGData, rhat_vec::Vector{Vec3},
        quad_pts::Vector{Vector{Vec3}}, areas::Vector{Float64},
        wq::Vector{Float64}, k::ComplexF64, prefactor::ComplexF64,
        entry_term_count::Int)
    for t in eachindex(areas)
        corner = _mesh_vertex(mesh, mesh.tri[1, t])
        @inbounds for (slot, q_dir) in enumerate(directions)
            moments[slot] = _radiation_moments(
                rhat_vec[q_dir], quad_pts[t], corner, areas[t], wq, k)
        end
        side = first_side[t]
        while side != 0
            n = (side + 1) ÷ 2
            free_vertex, strength = isodd(side) ?
                (rwg.vplus_opp[n], rwg.coeff_plus[n]) :
                (rwg.vminus_opp[n], -rwg.coeff_minus[n])
            factor = prefactor * strength * rwg.len[n] / (2 * areas[t])
            free_offset = _mesh_vertex(mesh, free_vertex) - corner
            @inbounds for (slot, q_dir) in enumerate(directions)
                phase, offset = moments[slot]
                integral = factor * (offset - phase * free_offset)
                idx = 3 * (q_dir - 1)
                G_mat[idx + 1, n] += integral[1]
                G_mat[idx + 2, n] += integral[2]
                G_mat[idx + 3, n] += integral[3]
            end
            # The second of its two triangles completes a function.
            t == max(rwg.tplus[n], rwg.tminus[n]) && _finish_radiation_vectors!(
                G_mat, exact_entries, directions, n, mesh, rwg, rhat_vec,
                k, prefactor, entry_term_count)
            side = next_side[side]
        end
    end
    return nothing
end

"""
    radiation_vectors(mesh, rwg, grid, k;
                      quad_order=3,
                      eta0=376.730313668,
                      max_output_bytes=Sys.free_memory(),
                      max_work_bytes=536_870_912,
                      max_terms=200_000_000,
                      max_exact_work=2_000_000)

Compute the per-basis radiation vectors g_n(r̂_q) for all basis functions
and all grid directions.

`max_output_bytes` bounds the returned matrix. `max_work_bytes` bounds that
matrix together with the workspaces, while `max_terms` bounds the number of
basis/support/quadrature/direction terms.
Entries of exceptional scale, and entries that cancel to rounding level, are
summed in high precision. `max_exact_work` bounds this work, counted as
quadrature terms times BigFloat precision. Beyond it, cancelled entries keep
their double-precision value, for example a function that does not radiate along
its own current. Entries that overflow raise an error.

Returns G_mat of size (3*NΩ, N) such that
  G_mat[(3*(q-1)+1):(3*q), n] = g_n(r̂_q) ∈ C³
"""
function radiation_vectors(
        mesh::TriMesh, rwg::RWGData, grid::SphGrid, k;
        quad_order::Int=3,
        eta0=376.730313668,
        max_output_bytes::Integer=_default_max_dense_payload_bytes(),
        max_work_bytes::Integer=_DEFAULT_MAX_RADIATION_WORK_BYTES,
        max_terms::Integer=_DEFAULT_MAX_RADIATION_TERMS,
        max_exact_work::Integer=_DEFAULT_MAX_RADIATION_EXACT_WORK)
    _validate_mesh_rwg_pair(mesh, rwg)
    N = rwg.nedges
    NΩ = _validate_sph_grid(grid)
    _validated_farfield_scalar(k, "radiation_vectors wavenumber")
    _validated_farfield_scalar(eta0, "radiation_vectors eta0")
    output_rows = try
        Base.Checked.checked_mul(3, NΩ)
    catch err
        err isa OverflowError || rethrow()
        throw(ArgumentError(
            "radiation-vector row count overflows Int"))
    end
    output_bytes = _checked_array_payload_bytes(
        ComplexF64, output_rows, N; label="radiation-vector matrix")
    _enforce_payload_limit(
        output_bytes, max_output_bytes,
        "radiation-vector matrix", "max_output_bytes")
    Nt = ntriangles(mesh)

    xi, wq = tri_quad_rule(quad_order)
    Nq = length(wq)
    _enforce_payload_limit(
        _radiation_vectors_work_bytes(Nt, Nq, NΩ, output_bytes),
        max_work_bytes,
        "radiation-vector output and workspace", "max_work_bytes")
    term_count = _radiation_vectors_term_count(N, Nq, NΩ)
    term_limit = _validated_resource_limit("max_terms", max_terms)
    term_count <= term_limit ||
        throw(ArgumentError(
            "radiation-vector assembly requires $term_count terms, " *
            "exceeding max_terms=$term_limit"))
    exact_scale = _radiation_scale_requires_exact(k, eta0)
    exact_geometry = exact_scale ||
        _radiation_geometry_requires_exact(mesh, rwg, grid, k, eta0)
    exact_limit = _validated_resource_limit("max_exact_work", max_exact_work)
    if exact_geometry
        exact_work = BigInt(term_count) * _RADIATION_EXACT_PRECISION
        exact_work <= exact_limit ||
            throw(ArgumentError(
                "exact radiation-vector assembly requires $exact_work " *
                "precision-weighted terms, exceeding " *
                "max_exact_work=$exact_limit"))
    end
    prefactor = exact_geometry ? 0.0im : 1im * k * eta0 / (4π)

    areas = Vector{Float64}(undef, Nt)
    @inbounds for t in 1:Nt
        areas[t] = triangle_area(mesh, t)
    end
    quad_pts = exact_geometry ? Vector{Vector{Vec3}}() :
        [tri_quad_points(mesh, t, xi) for t in 1:Nt]

    # Precompute rhat Vec3
    rhat_vec = Vector{Vec3}(undef, NΩ)
    @inbounds for q in 1:NΩ
        supplied_direction = Vec3(
            grid.rhat[1, q], grid.rhat[2, q], grid.rhat[3, q])
        rhat_vec[q] = exact_geometry ? supplied_direction :
            _validated_farfield_direction(supplied_direction)
    end

    G_mat = zeros(ComplexF64, output_rows, N)

    if exact_geometry
        for n in 1:N
            _radiation_vector_column_exact!(
                G_mat, n, rwg, rhat_vec, xi, areas, wq, k, eta0)
        end
    else
        exact_entries = zeros(UInt8, NΩ, N)
        entry_term_count = Base.checked_mul(2, Nq)
        first_side, next_side = _radiation_sides(rwg, Nt)
        # Each task writes only to the rows of its own directions.
        tasks = min(Threads.nthreads(), NΩ)
        Threads.@threads for task in 1:tasks
            own = (task - 1) * NΩ ÷ tasks + 1:task * NΩ ÷ tasks
            moments = Vector{Tuple{ComplexF64,CVec3}}(
                undef, _RADIATION_DIRECTION_BLOCK)
            for directions in Iterators.partition(own, _RADIATION_DIRECTION_BLOCK)
                _radiation_vector_block!(
                    G_mat, exact_entries, moments, directions,
                    first_side, next_side, mesh, rwg, rhat_vec, quad_pts,
                    areas, wq, ComplexF64(k), ComplexF64(prefactor),
                    entry_term_count)
            end
        end

        exact_entry_work = BigInt(entry_term_count) *
                           _RADIATION_EXACT_PRECISION
        exact_work_used = big(0)
        for mark in (0x02, 0x01)
            marked_entries = count(==(mark), exact_entries)
            iszero(marked_entries) && continue
            required_work = exact_work_used + marked_entries * exact_entry_work
            if required_work > exact_limit
                mark == 0x01 && continue
                throw(ArgumentError(
                    "exact radiation-vector retries require " *
                    "$required_work precision-weighted terms, " *
                    "exceeding max_exact_work=$exact_limit"))
            end
            exact_work_used = required_work
            @inbounds for n in 1:N, q_dir in 1:NΩ
                exact_entries[q_dir, n] == mark || continue
                value = _radiation_vector_entry_exact(
                    n, q_dir, rhat_vec[q_dir], rwg, xi, areas, wq,
                    k, eta0)
                idx = 3 * (q_dir - 1)
                G_mat[idx + 1, n] = value[1]
                G_mat[idx + 2, n] = value[2]
                G_mat[idx + 3, n] = value[3]
            end
        end
    end

    return G_mat
end

"""
    compute_farfield(G_mat, I_coeffs, NΩ)

Compute the far-field E∞(r̂_q) = Σ_n I_n g_n(r̂_q) for all grid points.
Returns a (3, NΩ) complex matrix.
"""
function compute_farfield(G_mat::Matrix{ComplexF64}, I_coeffs::Vector{ComplexF64}, NΩ::Int)
    NΩ > 0 ||
        throw(ArgumentError("NΩ must be positive, got $NΩ"))
    expected_rows = Base.checked_mul(3, NΩ)
    size(G_mat, 1) == expected_rows ||
        throw(DimensionMismatch(
            "G_mat has $(size(G_mat, 1)) rows, expected $expected_rows"))
    length(I_coeffs) == size(G_mat, 2) ||
        throw(DimensionMismatch(
            "I_coeffs length $(length(I_coeffs)) != $(size(G_mat, 2))"))
    all(isfinite, G_mat) ||
        throw(ArgumentError(
            "G_mat must contain only finite values"))
    all(isfinite, I_coeffs) ||
        throw(ArgumentError(
            "I_coeffs must contain only finite values"))

    E_flat = _finite_matrix_vector_product(
        G_mat, I_coeffs, "far-field product") # (3*NΩ,)
    E = reshape(E_flat, 3, NΩ)
    return E
end

"""
    rcs_output_map(mesh, rwg, grid, k; quad_order=3,
                   max_work_bytes=536_870_912)

Construct two orthonormal transverse far-field rows per prescribed look,
ordered theta, phi. Reuse the canonical radiation-vector assembly and phase
convention. Summing the squared magnitudes of each row pair gives the same
field norm as the three Cartesian components. Grid weights do not enter RCS.
`eta0` and the limits `max_terms` and `max_exact_work` are those of
[`radiation_vectors`](@ref).
"""
function rcs_output_map(mesh::TriMesh, rwg::RWGData, grid::SphGrid, k;
        quad_order::Int=3, eta0=376.730313668,
        max_work_bytes::Integer=_DEFAULT_MAX_RADIATION_WORK_BYTES,
        max_terms::Integer=_DEFAULT_MAX_RADIATION_TERMS,
        max_exact_work::Integer=_DEFAULT_MAX_RADIATION_EXACT_WORK)
    looks = _validate_sph_grid(grid)
    output_bytes = _checked_array_payload_bytes(
        ComplexF64, 2, looks, rwg.nedges; label="transverse output map")
    limit = _validated_resource_limit("max_work_bytes", max_work_bytes)
    other_bytes = _checked_payload_sum(
        "transverse output map", output_bytes,
        _checked_array_payload_bytes(ComplexF64, 16))
    _enforce_payload_limit(other_bytes, limit, "transverse output map", "max_work_bytes")
    cartesian = radiation_vectors(
        mesh, rwg, grid, k; quad_order=quad_order, eta0=eta0,
        max_output_bytes=limit - other_bytes, max_work_bytes=limit - other_bytes,
        max_terms=max_terms, max_exact_work=max_exact_work)
    output = Matrix{ComplexF64}(undef, 2looks, rwg.nedges)
    frame = Matrix{ComplexF64}(undef, 2, 3)
    projected = Vector{ComplexF64}(undef, 2)
    for look in 1:looks
        _, theta_direction, phi_direction = _spherical_basis(grid.theta[look], grid.phi[look])
        frame[1, :] .= theta_direction
        frame[2, :] .= phi_direction
        rows = (3look - 2):(3look)
        for edge in 1:rwg.nedges
            _finite_matrix_vector_product_status!(
                projected, frame, view(cartesian, rows, edge),
                "transverse far-field projection")
            output[2look-1, edge] = projected[1]
            output[2look, edge] = projected[2]
        end
    end
    return output
end

# ══════════════════════════════════════════════════════════════════════
# Incident-field far-field amplitudes
# ══════════════════════════════════════════════════════════════════════
#
# `incident_farfield(excitation, r_hat, k)` returns the asymptotic
# amplitude `E_inc^∞(r̂)` such that `E_inc(r·r̂) ~ E_inc^∞(r̂)·e^{-ikr}/r`
# as `r → ∞`. Summed with `compute_farfield` (scattered contribution
# from solved currents) this gives the **total** far-field pattern of a
# finite scatterer illuminated by a point-like source — the true
# `r → ∞` limit, not a workaround evaluated at large finite `r`.
#
# `PlaneWave` has no 1/r decay in the incident field and is excluded
# (its "far-field" contribution is a delta function in the incident
# direction — not a radiation pattern).

"""
    incident_farfield(excitation, r_hat, k) -> CVec3

Asymptotic amplitude of the incident electric field radiated by
`excitation` in direction `r̂`, such that
`E_inc(r·r̂) ~ incident_farfield(...)·exp(-ikr)/r` as `r → ∞`.
"""
function incident_farfield(excitation::AbstractExcitation, ::Vec3, ::Real)
    error("incident_farfield is not defined for excitation type $(typeof(excitation)).")
end

# Rounding puts a direction along the ground plane on either side of it. It belongs to
# the upper half-space, with the same tolerance as in the near field.
const _HORIZON_COSINE_TOLERANCE = 1e-12

@inline function _monopole_farfield_requires_exact(
        mono::MonopoleExcitation, k::Float64)
    return _source_scaling_extreme_value(mono.amplitude) ||
           _source_scaling_extreme_value(mono.height) ||
           _source_scaling_extreme_value(k)
end

# Far-field amplitude of the wire divided by sin(θ), in closed form. The quotients
# sin(x)/x keep both axial limits. The second result bounds the relative error in units
# of eps(T).
@inline function _monopole_farfield_angular_factor(
        mono::MonopoleExcitation, k::T, cosine::T) where {T<:AbstractFloat}
    electrical_height = k * T(mono.height)
    first_argument = electrical_height * (1 + cosine) / 2
    second_argument = electrical_height * (1 - cosine) / 2
    quotient(x) = iszero(x) ? one(x) : sin(x) / x
    first_quotient = quotient(first_argument)
    second_quotient = quotient(second_argument)
    if mono.include_image
        factor = complex(electrical_height^2 * first_quotient * second_quotient / 2)
        error_bound = 8 + 4 / abs(first_quotient) + 4 / abs(second_quotient)
    else
        backward = first_quotient * cis(-first_argument)
        forward = second_quotient * cis(second_argument)
        factor = im * electrical_height * cis(electrical_height * cosine) *
                 (backward - forward) / 4
        error_bound = 8 * (1 + electrical_height) *
                      (abs(backward) + abs(forward)) / abs(backward - forward)
    end
    return Complex{T}(mono.amplitude) * factor, error_bound
end

# The integer part of the electrical height needs its own digits.
_monopole_farfield_precision(mono::MonopoleExcitation, k::Float64) =
    _MONOPOLE_EXACT_BASE_PRECISION + max(0, exponent(k) + exponent(mono.height) + 2)

@noinline function _monopole_farfield_angular_factor_exact(
        mono::MonopoleExcitation, k::Float64,
        cosine::Float64)
    return setprecision(BigFloat, _monopole_farfield_precision(mono, k)) do
        factor, _ = _monopole_farfield_angular_factor(
            mono, BigFloat(k), BigFloat(cosine))
        value = ComplexF64(factor)
        isfinite(value) ||
            throw(OverflowError(
                "MonopoleExcitation far-field amplitude is outside the " *
                "representable ComplexF64 range"))
        return value
    end
end

@noinline function _monopole_farfield_exact(
    mono::MonopoleExcitation,
    r_hat::Vec3,
    k::Float64,
    ::Val{wide}=Val(false),
) where {wide}
    axis_moment = CVec3(ntuple(
        index -> ComplexF64(mono.axis[index]), 3))
    precision = max(
        _monopole_farfield_precision(mono, k),
        _dipole_angular_precision(axis_moment, r_hat),
        _source_directional_phase_precision(k, r_hat, mono.position),
        wide ? Base.precision(BigFloat) : 0,
    )
    return setprecision(BigFloat, precision) do
        direction = SVector{3,BigFloat}(
            ntuple(index -> BigFloat(r_hat[index]), 3))
        direction_norm_squared = sum(abs2, direction)
        direction_norm = sqrt(direction_norm_squared)
        axis = SVector{3,BigFloat}(
            ntuple(index -> BigFloat(mono.axis[index]), 3))
        axis_norm = sqrt(sum(abs2, axis))
        cosine = clamp(
            dot(direction, axis) / (direction_norm * axis_norm),
            -one(BigFloat),
            one(BigFloat),
        )
        mono.include_image && cosine < -_HORIZON_COSINE_TOLERANCE &&
            return zero(CVec3)
        angular_factor, _ = _monopole_farfield_angular_factor(
            mono, BigFloat(k), cosine)
        theta_numerator = cross(direction, cross(direction, axis)) /
                          (direction_norm_squared * axis_norm)
        phase_argument = BigFloat(k) * sum(
            direction[index] * BigFloat(mono.position[index])
            for index in 1:3) / direction_norm
        phase = exp(Complex{BigFloat}(0, phase_argument))
        value = SVector{3,Complex{BigFloat}}(ntuple(
            index -> angular_factor * theta_numerator[index] * phase,
            3,
        ))
        return wide ? value :
            _finite_source_vector(value, "MonopoleExcitation far field")
    end
end

function incident_farfield(mono::MonopoleExcitation, r_hat::Vec3, k::Real)
    # Returns zero below the ground plane when image theory is in effect, and at the
    # axial null (sinθ = 0).
    rh, kf = _validated_incident_farfield_args(r_hat, k)
    _validate_incident_farfield_source(mono, kf)
    ax = Vec3(mono.axis)
    supplied_direction = _source_power_of_two_scaled_direction(r_hat)
    supplied_direction_norm_squared = sum(abs2, supplied_direction)
    axis_direction = _source_power_of_two_scaled_direction(ax)
    axis_direction_norm = sqrt(sum(abs2, axis_direction))
    cosθ = clamp(
        dot(supplied_direction, axis_direction) /
        (sqrt(supplied_direction_norm_squared) * axis_direction_norm),
        -1.0, 1.0)

    mono.include_image && cosθ < -_HORIZON_COSINE_TOLERANCE &&
        return CVec3(0.0 + 0im, 0.0 + 0im, 0.0 + 0im)

    theta_numerator = _dipole_cross(
        supplied_direction,
        _dipole_cross(supplied_direction, axis_direction)) /
        (supplied_direction_norm_squared * axis_direction_norm)

    exact = _monopole_farfield_requires_exact(mono, kf)
    if !exact
        angular_factor, error_bound = _monopole_farfield_angular_factor(mono, kf, cosθ)
        exact = !isfinite(angular_factor) || !(error_bound * eps() <= 1e-12)
    end
    exact &&
        (angular_factor = _monopole_farfield_angular_factor_exact(mono, kf, cosθ))
    phase = _source_directional_phase(
        kf, r_hat, rh, mono.position, 1.0,
        "MonopoleExcitation far field")
    rotated_angular_factor = angular_factor * phase
    (isfinite(rotated_angular_factor) &&
     !_source_product_requires_exact(
        angular_factor, phase, rotated_angular_factor)) ||
        return _monopole_farfield_exact(mono, r_hat, kf)
    unphased = CVec3(angular_factor * theta_numerator)
    value = unphased * phase
    all(isfinite, value) ||
        return _monopole_farfield_exact(mono, r_hat, kf)
    return value
end

function incident_farfield(dipole::DipoleExcitation, r_hat::Vec3, k::Real)
    # Cross-checked against `dipole_incident_field` in this file (keep the
    # 1/R term, multiply by R·exp(+ikR)):
    #   Electric: E∞(r̂) = +k²/(4πε₀) · (r̂×p)×r̂ = +k²/(4πε₀) · perp(p)
    #   Magnetic: E∞(r̂) = +η₀·k²/(4π) · (m × r̂)   (real coeff, dual to electric)
    rh, kf = _validated_incident_farfield_args(r_hat, k)
    _validate_incident_farfield_source(dipole, kf)
    # Preserve the supplied component ratios for the angular projection.
    # Explicitly rounding all three normalized components can dominate a
    # physically small field when the moment is almost parallel to r_hat.
    E_far = _dipole_farfield_unphased(dipole, r_hat, kf)
    phase = _source_directional_phase(
        kf, r_hat, rh, dipole.position, 1.0,
        "DipoleExcitation far field")
    value = CVec3(E_far) * phase
    all(isfinite, value) ||
        return _dipole_farfield_exact(dipole, r_hat, kf)
    @inbounds for component in 1:3
        _source_product_requires_exact(
            E_far[component], phase, value[component]) &&
            return _dipole_farfield_exact(dipole, r_hat, kf)
    end
    return value
end

@inline function _loop_farfield_precision(
    loop::LoopExcitation,
    r_hat::Vec3,
    k::Float64,
)
    direction_minimum = typemax(Int)
    direction_maximum = typemin(Int)
    @inbounds for component in r_hat
        iszero(component) && continue
        component_exponent = exponent(abs(component))
        direction_minimum = min(direction_minimum, component_exponent)
        direction_maximum = max(direction_maximum, component_exponent)
    end

    normal_minimum = typemax(Int)
    normal_maximum = typemin(Int)
    @inbounds for component in loop.normal
        iszero(component) && continue
        component_exponent = exponent(abs(component))
        normal_minimum = min(normal_minimum, component_exponent)
        normal_maximum = max(normal_maximum, component_exponent)
    end

    current_minimum = typemax(Int)
    current_maximum = typemin(Int)
    for component in (real(loop.current), imag(loop.current))
        iszero(component) && continue
        component_exponent = exponent(abs(component))
        current_minimum = min(current_minimum, component_exponent)
        current_maximum = max(current_maximum, component_exponent)
    end
    current_span = current_minimum == typemax(Int) ? 0 :
                   current_maximum - current_minimum

    angular_precision =
        (direction_maximum - direction_minimum) +
        (normal_maximum - normal_minimum) +
        current_span + 6 * precision(Float64) +
        _SOURCE_PHASE_PRODUCT_GUARD_BITS
    return max(
        _SOURCE_SCALING_FALLBACK_PRECISION,
        angular_precision,
        _source_directional_phase_precision(k, r_hat, loop.center),
    )
end

@noinline function _loop_farfield_exact(
    loop::LoopExcitation,
    r_hat::Vec3,
    k::Float64,
    ::Val{wide}=Val(false),
) where {wide}
    precision = max(_loop_farfield_precision(loop, r_hat, k),
                    wide ? Base.precision(BigFloat) : 0)
    return setprecision(BigFloat, precision) do
        direction = SVector{3,BigFloat}(
            ntuple(index -> BigFloat(r_hat[index]), 3))
        direction_norm = sqrt(sum(abs2, direction))
        normal = SVector{3,BigFloat}(
            ntuple(index -> BigFloat(loop.normal[index]), 3))
        radius = BigFloat(loop.radius)
        moment = Complex{BigFloat}(loop.current) * BigFloat(pi) *
                 radius * radius * normal
        wavenumber = BigFloat(k)
        unphased = (BigFloat(_ETA0) * wavenumber * wavenumber /
                    (4 * BigFloat(pi))) *
                   (cross(moment, direction) / direction_norm)
        phase_argument = wavenumber * sum(
            direction[index] * BigFloat(loop.center[index])
            for index in 1:3) / direction_norm
        phase = exp(Complex{BigFloat}(0, phase_argument))
        value = unphased * phase
        return wide ? value :
            _finite_source_vector(value, "LoopExcitation far field")
    end
end

function incident_farfield(loop::LoopExcitation, r_hat::Vec3, k::Real)
    # A small circular current loop with current I and radius a radiates
    # in the far field as an equivalent magnetic dipole with moment
    # m = I·π·a²·n̂ placed at the loop centre.
    rh, kf = _validated_incident_farfield_args(r_hat, k)
    _validate_incident_farfield_source(loop, kf)
    _loop_scaling_requires_fallback(loop) &&
        return _loop_farfield_exact(loop,r_hat,kf)
    m = _loop_equivalent_moment(loop)
    dip = DipoleExcitation(loop.center, m, loop.normal, :magnetic, loop.frequency)
    E_far = _dipole_farfield_unphased(dip, r_hat, kf)
    phase = _source_directional_phase(
        kf, r_hat, rh, loop.center, 1.0,
        "LoopExcitation far field")
    value = CVec3(E_far) * phase
    all(isfinite, value) ||
        return _loop_farfield_exact(loop, r_hat, kf)
    @inbounds for component in 1:3
        _source_product_requires_exact(
            E_far[component], phase, value[component]) &&
            return _loop_farfield_exact(loop, r_hat, kf)
    end
    return value
end

@noinline function _pattern_farfield_transform_exact(
    Ftheta::Number,
    Fphi::Number,
    etheta::Vec3,
    ephi::Vec3,
    phase_center::Vec3,
    r_hat::Vec3,
    k::Float64,
    ::Val{wide}=Val(false),
) where {wide}
    precision = max(
        _MULTI_SOURCE_EXACT_PRECISION,
        _source_directional_phase_precision(k, r_hat, phase_center),
        wide ? Base.precision(BigFloat) : 0,
    )
    return setprecision(BigFloat, precision) do
        direction = SVector{3,BigFloat}(
            ntuple(index -> BigFloat(r_hat[index]), 3))
        direction_norm = sqrt(sum(abs2, direction))
        phase_argument = BigFloat(k) * sum(
            direction[index] * BigFloat(phase_center[index])
            for index in 1:3) / direction_norm
        phase = exp(Complex{BigFloat}(0, phase_argument))
        theta_coefficient = Complex{BigFloat}(Ftheta)
        phi_coefficient = Complex{BigFloat}(Fphi)
        value = SVector{3,Complex{BigFloat}}(ntuple(
            index ->
                (theta_coefficient * BigFloat(etheta[index]) +
                 phi_coefficient * BigFloat(ephi[index])) * phase,
            3,
        ))
        return wide ? value :
            _finite_source_vector(value, "PatternFeedExcitation far field")
    end
end

function incident_farfield(pat::PatternFeedExcitation, r_hat::Vec3, k::Real)
    # `PatternFeedExcitation` is already a tabulated far-field:
    # E_inc(r·r̂) ~ (Fθ(θ,ϕ)·θ̂ + Fϕ(θ,ϕ)·ϕ̂) · exp(-ikR)/R
    # (with R = |r − phase_center|). At the far field, R ≈ r − r̂·pc,
    # so r·E·exp(+ikr) = E_far(r̂) · exp(+ik·r̂·phase_center).
    rh, kf = _validated_incident_farfield_args(r_hat, k)
    _validate_incident_farfield_source(pat, kf)

    θ = acos(clamp(rh[3], -1.0, 1.0))
    ϕ = atan(rh[2], rh[1])
    if ϕ < 0
        ϕ += 2π
    end
    _, eθ, eϕ = _spherical_basis(θ, ϕ)

    Fθ = _pattern_interp(pat, pat.Ftheta, θ, ϕ)
    Fϕ = _pattern_interp(pat, pat.Fphi, θ, ϕ)
    if pat.convention == :exp_minus_iwt
        Fθ = conj(Fθ)
        Fϕ = conj(Fϕ)
    end

    theta_field = Fθ * eθ
    phi_field = Fϕ * eϕ
    E_far = CVec3(theta_field + phi_field)
    _source_vector_sum_requires_exact(theta_field, phi_field, E_far) &&
        return _pattern_farfield_transform_exact(
            Fθ, Fϕ, eθ, eϕ, pat.phase_center, r_hat, kf)
    phase = _source_directional_phase(
        kf, r_hat, rh, pat.phase_center, 1.0,
        "PatternFeedExcitation far field")
    value = E_far * phase
    all(isfinite, value) ||
        return _pattern_farfield_transform_exact(
            Fθ, Fϕ, eθ, eϕ, pat.phase_center, r_hat, kf)
    @inbounds for component in 1:3
        _source_product_requires_exact(
            E_far[component], phase, value[component]) &&
            return _pattern_farfield_transform_exact(
                Fθ, Fϕ, eθ, eϕ, pat.phase_center, r_hat, kf)
    end
    return value
end

_multi_incident_farfield_wide(excitation::AbstractExcitation, r_hat::Vec3, k::Real) =
    incident_farfield(excitation, r_hat, k)

function _multi_incident_farfield_wide(dipole::DipoleExcitation, r_hat::Vec3, k::Real)
    _, kf = _validated_incident_farfield_args(r_hat, k)
    _validate_incident_farfield_source(dipole, kf)
    return _dipole_farfield_exact(dipole, r_hat, kf, Val(true))
end

function _multi_incident_farfield_wide(source::Union{LoopExcitation,MonopoleExcitation},
                                      r_hat::Vec3, k::Real)
    _, kf = _validated_incident_farfield_args(r_hat, k)
    _validate_incident_farfield_source(source, kf)
    return source isa LoopExcitation ?
        _loop_farfield_exact(source, r_hat, kf, Val(true)) :
        _monopole_farfield_exact(source, r_hat, kf, Val(true))
end

function _multi_incident_farfield_wide(pat::PatternFeedExcitation, r_hat::Vec3, k::Real)
    direction, kf = _validated_incident_farfield_args(r_hat, k)
    _validate_incident_farfield_source(pat, kf)
    theta = acos(clamp(direction[3], -1.0, 1.0))
    phi = mod(atan(direction[2], direction[1]), 2pi)
    _, etheta, ephi = _spherical_basis(theta, phi)
    ft = _pattern_interp_big(pat, pat.Ftheta, theta, phi)
    fp = _pattern_interp_big(pat, pat.Fphi, theta, phi)
    if pat.convention == :exp_minus_iwt
        ft, fp = conj(ft), conj(fp)
    end
    return _pattern_farfield_transform_exact(ft, fp, etheta, ephi,
        pat.phase_center, r_hat, kf, Val(true))
end

_multi_incident_farfield_wide(multi::MultiExcitation, r_hat::Vec3, k::Real) =
    _multi_incident_farfield_exact(multi, r_hat, k, Val(true))

@noinline function _multi_incident_farfield_exact(
        multi::MultiExcitation, r_hat::Vec3, k::Real,
        ::Val{wide}=Val(false)) where {wide}
    return setprecision(BigFloat, _MULTI_SOURCE_EXACT_PRECISION) do
        total = Complex{BigFloat}[
            zero(Complex{BigFloat}),
            zero(Complex{BigFloat}),
            zero(Complex{BigFloat}),
        ]
        budget = _MultiSourceExactBudget(_multi_exact_accumulator_bytes(3),
                                         _DEFAULT_MAX_MULTI_EXACT_BYTES)
        @inbounds for index in eachindex(multi.excitations, multi.weights)
            child = _multi_incident_farfield_wide(
                multi.excitations[index], r_hat, k)
            for component in 1:3
                _source_exact_add_product!(total,component,budget,
                    multi.weights[index],child[component])
            end
        end
        return wide ? total : _finite_source_vector(total, "MultiExcitation far field")
    end
end

function incident_farfield(multi::MultiExcitation, r_hat::Vec3, k::Real)
    _validated_incident_farfield_args(r_hat, k)
    _validate_excitation_model(multi)
    E = CVec3(0.0 + 0im, 0.0 + 0im, 0.0 + 0im)
    for (i, (exc, w)) in enumerate(zip(multi.excitations, multi.weights))
        child = (try
            incident_farfield(exc, r_hat, k)
        catch err
            if err isa OverflowError && _has_wide_incident_field(exc)
                return _multi_incident_farfield_exact(multi, r_hat, k)
            end
            rethrow()
        end)::CVec3
        _source_scaled_vector_requires_fallback(w, child) &&
            return _multi_incident_farfield_exact(multi, r_hat, k)
        contribution = w * child
        @inbounds for component in 1:3
            _source_product_requires_exact(
                w, child[component], contribution[component]) &&
                return _multi_incident_farfield_exact(multi, r_hat, k)
        end
        updated = E + contribution
        (all(isfinite, updated) &&
         !_source_vector_sum_requires_exact(E, contribution, updated)) ||
            return _multi_incident_farfield_exact(multi, r_hat, k)
        E = updated
    end
    return E
end
