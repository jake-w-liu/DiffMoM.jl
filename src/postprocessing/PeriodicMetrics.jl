# PeriodicMetrics.jl — Scattering metrics for periodic metasurfaces
#
# Computes reflection coefficients, Floquet mode efficiencies,
# and periodic RCS for metasurface unit cells.
#
# For a metasurface illuminated by a plane wave at angle (θ_inc, φ_inc),
# the reflected field is decomposed into Floquet harmonics (m,n) with
# propagation directions determined by grating equations:
#   kx_mn = kx_inc + 2πm/dx
#   ky_mn = ky_inc + 2πn/dy
#   kz_mn = sqrt(k² - kx_mn² - ky_mn²)  (propagating if real)
#
# Reflection coefficient normalization:
#   R_mn = -(η₀ k)/(2 κz_mn E₀) × (ê_mn · J̃_mn)
#   where J̃_mn = (1/A) ∫_cell J(r') exp(i κ_t·r') dS'
#   For a PEC sheet R₀₀ = -1 at every angle and for both polarizations, because
#   ê₀₀ is the mirror image of the incident polarization.

export floquet_modes, reflection_coefficients, reflection_coefficient_vectors
export reflected_power_fractions, transmission_coefficients, specular_rcs_objective
export transmission_coefficient_vectors
export power_balance
export FloquetMode

function _specular_objective_polarization(
        grid::SphGrid, polarization, direction::Vec3=Vec3(0.0, 0.0, 1.0))
    if polarization isa Symbol
        x, y, z = direction
        rho = hypot(x, y)
        cosφ, sinφ = iszero(rho) ? (1.0, 0.0) : (x / rho, y / rho)
        if polarization === :x
            return pol_copolar(grid, direction, Vec3(1.0, 0.0, 0.0))
        elseif polarization === :y
            return pol_copolar(grid, direction, Vec3(0.0, 1.0, 0.0))
        elseif polarization in (:theta, :tm)
            return pol_copolar(grid, direction, Vec3(z * cosφ, z * sinφ, -rho))
        elseif polarization in (:phi, :te)
            return pol_copolar(grid, direction, Vec3(-sinφ, cosφ, 0.0))
        else
            throw(ArgumentError(
                "Unsupported polarization=$polarization " *
                "(expected :x/:theta/:tm, :y/:phi/:te, or a (3, NΩ) polarization matrix)."
            ))
        end
    elseif polarization isa AbstractMatrix
        NΩ = length(grid.w)
        size(polarization) == (3, NΩ) ||
            throw(DimensionMismatch(
                "Custom polarization matrix must have size (3, $NΩ); got $(size(polarization))."
            ))
        converted = Matrix{ComplexF64}(polarization)
        all(isfinite, converted) ||
            throw(ArgumentError(
                "Custom polarization matrix must contain only finite values."
            ))
        return converted
    else
        throw(ArgumentError(
            "Unsupported polarization input of type $(typeof(polarization)). " *
            "Pass a supported Symbol or a (3, NΩ) polarization matrix."
        ))
    end
end

function _assert_coplanar_periodic_metrics_mesh(mesh::TriMesh; atol::Float64=1e-12)
    isfinite(atol) && atol >= 0.0 ||
        throw(ArgumentError(
            "periodic-metrics coplanarity tolerance must be finite and " *
            "nonnegative, got $atol"))
    zvals = @view mesh.xyz[3, :]
    zmin = minimum(zvals)
    zmax = maximum(zvals)
    spread = abs(zmax - zmin)
    if !_periodic_coordinate_within(zmax, zmin, atol)
        throw(ArgumentError(
            "reflection_coefficients requires a coplanar unit-cell mesh " *
            "with z spread <= $atol; got z spread=$spread. " *
            "Project the mesh vertices onto one z plane before computing " *
            "periodic reflection coefficients."
        ))
    end
end

"""
    FloquetMode

A single Floquet diffraction order (m, n).
"""
struct FloquetMode
    m::Int                      # x-order
    n::Int                      # y-order
    kx::Float64                 # kx of this mode
    ky::Float64                 # ky of this mode
    kz::ComplexF64              # kz (real = propagating, imaginary = evanescent)
    propagating::Bool           # true if kz is real (mode carries power)
    theta_r::Float64            # reflection angle theta (NaN if evanescent)
    phi_r::Float64              # reflection angle phi (NaN if evanescent)
end

function _validate_periodic_current_coefficients(rwg::RWGData,
                                                 I_coeffs::Vector{<:Number})
    length(I_coeffs) == rwg.nedges ||
        throw(DimensionMismatch(
            "I_coeffs length $(length(I_coeffs)) != rwg.nedges=$(rwg.nedges)"
        ))
    all(isfinite, I_coeffs) ||
        throw(ArgumentError("I_coeffs must contain only finite values"))
    return nothing
end

@inline function _validate_periodic_field_normalization(E0::Float64,
                                                        eta0::Float64)
    isfinite(E0) && !iszero(E0) ||
        throw(ArgumentError("E0 must be finite and nonzero, got $E0"))
    isfinite(eta0) && eta0 > 0.0 ||
        throw(ArgumentError("eta0 must be finite and positive, got $eta0"))
    return nothing
end

function _validate_periodic_polarization(pol::SVector{3,<:Real})
    all(isfinite, pol) ||
        throw(ArgumentError("pol components must be finite, got $pol"))
    any(x -> !iszero(x), pol) ||
        throw(ArgumentError("pol must be nonzero"))
    return nothing
end

function _validate_floquet_mode_orders(modes::Vector{FloquetMode})
    seen = Set{Tuple{Int,Int}}()
    for (i, mode) in enumerate(modes)
        order = (mode.m, mode.n)
        order in seen &&
            throw(ArgumentError(
                "modes contains duplicate Floquet order $order at index $i"
            ))
        push!(seen, order)
    end
    return nothing
end

@inline function _floquet_mode_flux_factor(mode::FloquetMode, k::Float64,
                                           index::Int)
    all(isfinite, (mode.kx, mode.ky, mode.kz)) ||
        throw(ArgumentError(
            "Floquet mode $index ($(mode.m), $(mode.n)) has non-finite wavevector components"
        ))

    kx_norm = mode.kx / k
    ky_norm = mode.ky / k
    kz_real_norm = real(mode.kz) / k
    kz_imag_norm = imag(mode.kz) / k
    all(isfinite, (kx_norm, ky_norm, kz_real_norm, kz_imag_norm)) ||
        throw(ArgumentError(
            "Floquet mode $index ($(mode.m), $(mode.n)) is not representable at k=$k"
        ))

    component_tol = 64eps(Float64)
    if mode.propagating
        kz_real_norm > 0.0 ||
            throw(ArgumentError(
                "propagating Floquet mode $index ($(mode.m), $(mode.n)) must have positive real kz"
            ))
        abs(kz_imag_norm) <= component_tol ||
            throw(ArgumentError(
                "propagating Floquet mode $index ($(mode.m), $(mode.n)) must have real kz"
            ))
        dispersion = kx_norm^2 + ky_norm^2 + kz_real_norm^2
        isfinite(dispersion) && isapprox(dispersion, 1.0; rtol=1e-10, atol=1e-12) ||
            throw(ArgumentError(
                "Floquet mode $index ($(mode.m), $(mode.n)) is inconsistent with k=$k"
            ))
        return kz_real_norm
    end

    abs(kz_real_norm) <= component_tol ||
        throw(ArgumentError(
            "evanescent Floquet mode $index ($(mode.m), $(mode.n)) must have imaginary kz"
        ))
    kz_imag_norm >= -component_tol ||
        throw(ArgumentError(
            "evanescent Floquet mode $index ($(mode.m), $(mode.n)) must use nonnegative imaginary kz"
        ))
    dispersion = kx_norm^2 + ky_norm^2 - kz_imag_norm^2
    isfinite(dispersion) && isapprox(dispersion, 1.0; rtol=1e-10, atol=1e-12) ||
        throw(ArgumentError(
            "Floquet mode $index ($(mode.m), $(mode.n)) is inconsistent with k=$k"
        ))
    return 0.0
end

@noinline function _periodic_scaled_intensity_exact(
    amplitudes,
    flux_factor::Float64,
    label::AbstractString,
)
    accumulator = _IEEEBilinearAccumulator(Float64)
    @inbounds for amplitude in amplitudes
        amplitude_real = Float64(real(amplitude))
        amplitude_imag = Float64(imag(amplitude))
        _ieee_bilinear_add_triple!(
            accumulator, flux_factor,
            amplitude_real, amplitude_real, 1)
        _ieee_bilinear_add_triple!(
            accumulator, flux_factor,
            amplitude_imag, amplitude_imag, 1)
    end
    return _ieee_bilinear_finish(accumulator, label)::Float64
end

@inline function _periodic_scaled_intensity(
    amplitudes,
    flux_factor::Float64,
    label::AbstractString,
)::Float64
    needs_fallback = _ieee_dense_extreme_factor(
        flux_factor, Float64) ||
        _ieee_bilinear_values_require_fallback(amplitudes, Float64)
    needs_fallback &&
        return _periodic_scaled_intensity_exact(
            amplitudes, flux_factor, label)

    intensity = 0.0
    correction = 0.0
    @inbounds for amplitude in amplitudes
        intensity, correction = _add_nonnegative_compensated(
            intensity, correction, abs2(amplitude))
    end
    intensity += correction
    (isfinite(intensity) && intensity >= 0.0) ||
        return _periodic_scaled_intensity_exact(
            amplitudes, flux_factor, label)
    power_factor = intensity * flux_factor
    isfinite(power_factor) ||
        return _periodic_scaled_intensity_exact(
            amplitudes, flux_factor, label)
    return power_factor
end

@noinline function _periodic_coefficient_power_sum_exact(
    modes::Vector{FloquetMode},
    coefficients::Vector{ComplexF64},
    k::Float64,
    label::AbstractString,
)
    accumulator = _IEEEBilinearAccumulator(Float64)
    @inbounds for (index, mode) in enumerate(modes)
        mode.propagating || continue
        flux_factor = _floquet_mode_flux_factor(mode, k, index)
        coefficient = coefficients[index]
        coefficient_real = real(coefficient)
        coefficient_imag = imag(coefficient)
        _ieee_bilinear_add_triple!(
            accumulator, flux_factor,
            coefficient_real, coefficient_real, 1)
        _ieee_bilinear_add_triple!(
            accumulator, flux_factor,
            coefficient_imag, coefficient_imag, 1)
    end
    return _ieee_bilinear_finish(accumulator, label)::Float64
end

function _periodic_coefficient_power_sum(
    modes::Vector{FloquetMode},
    coefficients::Vector{ComplexF64},
    k::Float64,
    label::AbstractString,
)
    needs_fallback = _ieee_bilinear_values_require_fallback(
        coefficients, Float64)
    power_sum = 0.0
    correction = 0.0
    @inbounds for (index, mode) in enumerate(modes)
        mode.propagating || continue
        flux_factor = _floquet_mode_flux_factor(mode, k, index)
        needs_fallback |= _ieee_dense_extreme_factor(
            flux_factor, Float64)
        needs_fallback && continue
        term = abs2(coefficients[index]) * flux_factor
        power_sum, correction = _add_nonnegative_compensated(
            power_sum, correction, term)
        (isfinite(power_sum) && isfinite(correction)) ||
            return _periodic_coefficient_power_sum_exact(
                modes, coefficients, k, label)
    end
    needs_fallback &&
        return _periodic_coefficient_power_sum_exact(
            modes, coefficients, k, label)
    power_sum += correction
    (isfinite(power_sum) && power_sum >= 0.0) ||
        return _periodic_coefficient_power_sum_exact(
            modes, coefficients, k, label)
    return power_sum
end

@noinline function _periodic_incident_power_base_exact(
    E0::Float64,
    area::Float64,
    eta0::Float64,
)
    accumulator = _IEEEBilinearAccumulator(Float64)
    _ieee_bilinear_add_triple!(accumulator, area, E0, E0, 1)
    return _ieee_bilinear_finish(
        accumulator, "incident-power normalization", 0.5, eta0)
end

@inline function _periodic_incident_power_base(
    E0::Float64,
    area::Float64,
    eta0::Float64,
)
    needs_fallback = _ieee_dense_extreme_factor(E0, Float64) ||
                     _ieee_dense_extreme_factor(area, Float64) ||
                     _ieee_dense_extreme_factor(eta0, Float64)
    needs_fallback &&
        return _periodic_incident_power_base_exact(E0, area, eta0)
    base = abs2(E0) * area / (2 * eta0)
    (!isfinite(base) || iszero(base)) &&
        return _periodic_incident_power_base_exact(E0, area, eta0)
    return base
end

@noinline function _periodic_finite_product_exact(
    first::Float64,
    second::Float64,
    label::AbstractString,
)
    return setprecision(BigFloat, 256) do
        converted = Float64(BigFloat(first) * BigFloat(second))
        isfinite(converted) ||
            throw(OverflowError("$label is outside the Float64 range"))
        return converted
    end
end

@inline function _periodic_finite_product(
    first::Float64,
    second::Float64,
    label::AbstractString,
)
    product = first * second
    needs_fallback = _ieee_dense_extreme_factor(first, Float64) ||
                     _ieee_dense_extreme_factor(second, Float64) ||
                     !isfinite(product) ||
                     (!iszero(first) && !iszero(second) && iszero(product))
    needs_fallback &&
        return _periodic_finite_product_exact(first, second, label)
    return product
end

@inline function _periodic_reflection_requires_fallback(
    current_coefficient,
    eta0::Float64,
    k::Float64,
    kz::Float64,
    E0::Float64,
)
    return _ieee_bilinear_values_require_fallback(
               current_coefficient, Float64) ||
           _ieee_dense_extreme_factor(eta0, Float64) ||
           _ieee_dense_extreme_factor(k, Float64) ||
           _ieee_dense_extreme_factor(kz, Float64) ||
           _ieee_dense_extreme_factor(E0, Float64)
end

@noinline function _periodic_scalar_reflection_exact(
    polarization,
    current_coefficient,
    eta0::Float64,
    k::Float64,
    kz::Float64,
    E0::Float64,
    mode::FloquetMode,
)
    return setprecision(BigFloat, _PROJECTED_POWER_FALLBACK_PRECISION) do
        projection_real = zero(BigFloat)
        projection_imag = zero(BigFloat)
        @inbounds for component in eachindex(polarization, current_coefficient)
            polarization_component = BigFloat(polarization[component])
            current_value = current_coefficient[component]
            projection_real +=
                polarization_component * BigFloat(real(current_value))
            projection_imag +=
                polarization_component * BigFloat(imag(current_value))
        end
        scale = -BigFloat(eta0) * BigFloat(k) /
                (2 * BigFloat(kz) * BigFloat(E0))
        coefficient = ComplexF64(Complex{BigFloat}(
            scale * projection_real, scale * projection_imag))
        isfinite(coefficient) ||
            throw(OverflowError(
                "reflection coefficient is outside the ComplexF64 range " *
                "for order ($(mode.m), $(mode.n))"))
        return coefficient
    end
end

@noinline function _periodic_vector_reflection_exact(
    khat,
    current_coefficient,
    eta0::Float64,
    k::Float64,
    kz::Float64,
    E0::Float64,
    mode::FloquetMode,
)
    return setprecision(BigFloat, _PROJECTED_POWER_FALLBACK_PRECISION) do
        longitudinal_real = zero(BigFloat)
        longitudinal_imag = zero(BigFloat)
        @inbounds for component in eachindex(khat, current_coefficient)
            direction_component = BigFloat(khat[component])
            current_value = current_coefficient[component]
            longitudinal_real +=
                direction_component * BigFloat(real(current_value))
            longitudinal_imag +=
                direction_component * BigFloat(imag(current_value))
        end
        scale = -BigFloat(eta0) * BigFloat(k) /
                (2 * BigFloat(kz) * BigFloat(E0))
        coefficient = SVector{3,ComplexF64}(ntuple(component -> begin
            direction_component = BigFloat(khat[component])
            current_value = current_coefficient[component]
            transverse_real = BigFloat(real(current_value)) -
                              direction_component * longitudinal_real
            transverse_imag = BigFloat(imag(current_value)) -
                              direction_component * longitudinal_imag
            ComplexF64(Complex{BigFloat}(
                scale * transverse_real, scale * transverse_imag))
        end, 3))
        all(isfinite, coefficient) ||
            throw(OverflowError(
                "vector reflection coefficient is outside the ComplexF64 " *
                "range for order ($(mode.m), $(mode.n))"))
        return coefficient
    end
end

@inline function _periodic_projection_checked(direction,
                                               current_coefficient)
    polarization = SVector{3,ComplexF64}(
        ComplexF64(direction[1]),
        ComplexF64(direction[2]),
        ComplexF64(direction[3]))
    current = SVector{3,ComplexF64}(
        ComplexF64(current_coefficient[1]),
        ComplexF64(current_coefficient[2]),
        ComplexF64(current_coefficient[3]))
    return _farfield_q_projection_checked(polarization, current)
end

@inline function _periodic_scalar_reflection_checked(
    polarization,
    current_coefficient,
    eta0::Float64,
    k::Float64,
    kz::Float64,
    E0::Float64,
    mode::FloquetMode,
)
    if _periodic_reflection_requires_fallback(
            current_coefficient, eta0, k, kz, E0)
        return _periodic_scalar_reflection_exact(
            polarization, current_coefficient,
            eta0, k, kz, E0, mode)
    end
    projection, projection_requires_exact =
        _periodic_projection_checked(polarization, current_coefficient)
    scale = -(eta0 * k) / (2 * kz * E0)
    coefficient = scale * projection
    if projection_requires_exact ||
       !isfinite(coefficient) ||
       _farfield_q_product_requires_exact(
           scale, projection, coefficient)
        return _periodic_scalar_reflection_exact(
            polarization, current_coefficient,
            eta0, k, kz, E0, mode)
    end
    return coefficient
end

@inline function _periodic_vector_reflection_checked(
    khat,
    current_coefficient,
    eta0::Float64,
    k::Float64,
    kz::Float64,
    E0::Float64,
    mode::FloquetMode,
)
    if _periodic_reflection_requires_fallback(
            current_coefficient, eta0, k, kz, E0)
        return _periodic_vector_reflection_exact(
            khat, current_coefficient, eta0, k, kz, E0, mode)
    end
    longitudinal, projection_requires_exact =
        _periodic_projection_checked(khat, current_coefficient)
    projection_requires_exact &&
        return _periodic_vector_reflection_exact(
            khat, current_coefficient, eta0, k, kz, E0, mode)

    transverse_values = MVector{3,ComplexF64}(undef)
    @inbounds for component in 1:3
        removed = khat[component] * longitudinal
        value = current_coefficient[component] - removed
        product_requires_exact = _farfield_q_product_requires_exact(
            khat[component], longitudinal, removed)
        if product_requires_exact ||
           (current_coefficient[component] != removed &&
            _scaled_sum_requires_exact(
                current_coefficient[component], -removed, value))
            projection_requires_exact = true
        end
        transverse_values[component] = value
    end
    projection_requires_exact &&
        return _periodic_vector_reflection_exact(
            khat, current_coefficient, eta0, k, kz, E0, mode)

    transverse = SVector{3,ComplexF64}(transverse_values)
    scale = -(eta0 * k) / (2 * kz * E0)
    coefficient = scale * transverse
    @inbounds for component in 1:3
        if !isfinite(coefficient[component]) ||
           _farfield_q_product_requires_exact(
               scale, transverse[component], coefficient[component])
            return _periodic_vector_reflection_exact(
                khat, current_coefficient, eta0, k, kz, E0, mode)
        end
    end
    return coefficient
end

function _validate_floquet_modes(modes::Vector{FloquetMode}, k::Float64)
    _validate_floquet_mode_orders(modes)
    for (i, mode) in enumerate(modes)
        _floquet_mode_flux_factor(mode, k, i)
    end
    return nothing
end

function _incident_floquet_mode_index(modes::Vector{FloquetMode},
                                      incident_order::Tuple{Int,Int})
    inc_idx = findfirst(
        mode -> mode.m == incident_order[1] && mode.n == incident_order[2],
        modes,
    )
    inc_idx === nothing &&
        throw(ArgumentError(
            "incident Floquet order $incident_order is not present in modes"
        ))
    modes[inc_idx].propagating ||
        throw(ArgumentError(
            "incident Floquet order $incident_order must be propagating"
        ))
    return inc_idx
end

# Unit polarization of the incident wave, which travels towards -z with the
# transverse wavevector (kx, ky): the part of `pol` across that direction.
function _incident_polarization(
        pol::SVector{3,<:Real}, kx::Float64, ky::Float64, kz::Float64, k::Float64)
    _validate_periodic_polarization(pol)
    # Only the polarization direction matters.  Scaling before projection keeps
    # valid very large and subnormal inputs away from overflow/underflow.
    pol_scale = max(abs(pol[1]), abs(pol[2]), abs(pol[3]))
    pol_scaled = SVector(
        Float64(pol[1] / pol_scale),
        Float64(pol[2] / pol_scale),
        Float64(pol[3] / pol_scale),
    )
    khat = SVector(kx / k, ky / k, -kz / k)
    transverse = pol_scaled - dot(pol_scaled, khat) * khat
    transverse_norm = norm(transverse)
    transverse_norm > 1e-12 ||
        throw(ArgumentError(
            "pol=$pol points along the direction of incidence $khat, so it " *
            "is no polarization of the incident wave"))
    return transverse / transverse_norm
end

_mirrored(vector) = SVector(vector[1], vector[2], -vector[3])

# Unit vector of the co-polar part of a mode that travels towards +z. A flat
# perfect conductor turns the incident polarization p into -(px, py, -pz), so
# the co-polar vector of the incident order is the mirror image of p. For the
# other orders it is the part of the mirror image across their direction. This
# part vanishes for an order that travels along the mirror image.
function _copolar_vector(
        polarization::SVector{3,Float64}, mode::FloquetMode, k::Float64)
    khat = SVector(mode.kx / k, mode.ky / k, real(mode.kz) / k)
    mirrored = _mirrored(polarization)
    transverse = mirrored - dot(mirrored, khat) * khat
    transverse_norm = norm(transverse)
    return transverse_norm < 1e-12 ? nothing : transverse / transverse_norm
end

const _FLOQUET_MODE_FALLBACK_PRECISION = 256
const _FLOQUET_CURRENT_FALLBACK_PRECISION =
    _IEEE_BILINEAR_FALLBACK_PRECISION
const _PERIODIC_POWER_BALANCE_FALLBACK_PRECISION = 256

@noinline function _periodic_power_residual_exact(
    incident::Float64,
    reflected::Float64,
    absorbed::Float64,
    transmitted::Float64,
)
    return setprecision(
        BigFloat, _PERIODIC_POWER_BALANCE_FALLBACK_PRECISION) do
        Float64(
            BigFloat(incident) - BigFloat(reflected) -
            BigFloat(absorbed) - BigFloat(transmitted))
    end
end

@inline function _periodic_power_residual(
    incident::Float64,
    reflected::Float64,
    absorbed::Float64,
    transmitted::Float64,
)
    after_reflection = incident - reflected
    after_absorption = after_reflection - absorbed
    residual = after_absorption - transmitted
    requires_exact =
        !isfinite(after_reflection) ||
        !isfinite(after_absorption) ||
        !isfinite(residual) ||
        _scaled_sum_requires_exact(
            incident, -reflected, after_reflection) ||
        _scaled_sum_requires_exact(
            after_reflection, -absorbed, after_absorption) ||
        _scaled_sum_requires_exact(
            after_absorption, -transmitted, residual)
    return requires_exact ?
        _periodic_power_residual_exact(
            incident, reflected, absorbed, transmitted) : residual
end
# A primitive Fourier term has five Float64 factors.  Their mantissa product
# needs at most 265 bits and their exponent sum spans -5370:4855.  Another
# 63 bits covers any Int-indexable reduction; 10_624 is the next whole-word
# boundary and leaves enough guard precision for the final Float64 division.
const _PERIODIC_CURRENT_PRODUCT_BASE_EXPONENT = -5 * 1074
const _PERIODIC_CURRENT_PRODUCT_ACCUMULATOR_BITS = 10_624
const _PERIODIC_CURRENT_PRODUCT_WORD_COUNT =
    cld(_PERIODIC_CURRENT_PRODUCT_ACCUMULATOR_BITS, 64) + 1
const _DEFAULT_MAX_PERIODIC_REFLECTION_WORK_BYTES = 512 * 1024 * 1024
const _DEFAULT_MAX_PERIODIC_FOURIER_TERMS = 200_000_000
const _DEFAULT_MAX_PERIODIC_EXACT_FOURIER_TERMS = 2_000_000

function _periodic_reflection_base_bytes(mode_count::Int)
    # Modes, Fourier coefficients, and the largest public reflection output
    # coexist at a wrapper boundary.  Charging the vector-valued output also
    # safely covers the scalar and grounded wrappers.
    total = BigInt(sizeof(FloquetMode) +
                   2 * sizeof(SVector{3,ComplexF64})) * mode_count
    total <= typemax(Int) ||
        throw(ArgumentError(
            "periodic reflection raw-workspace estimate overflows Int"))
    return Int(total)
end

function _preflight_periodic_reflection_base(
        N_orders::Int, max_work_bytes::Integer)
    order = _periodic_truncation_order("N_orders", N_orders)
    mode_count = _periodic_term_count(order)
    work_limit = _validated_resource_limit("max_work_bytes", max_work_bytes)
    _enforce_payload_limit(
        _periodic_reflection_base_bytes(mode_count), work_limit,
        "periodic reflection modes and outputs", "max_work_bytes")
    return mode_count, work_limit
end

function _periodic_reflection_work_bytes(
        Nt::Int, N::Int, Nq::Int, mode_count::Int)
    total = BigInt(_periodic_reflection_base_bytes(mode_count))
    # Per-triangle quadrature points and cached currents.  The pointer payload
    # of the three outer vectors is included alongside their element payloads.
    total += BigInt(3 * sizeof(Ptr{Cvoid}) +
                    2 * sizeof(Float64)) * Nt
    total += BigInt(sizeof(Vec3) + sizeof(SVector{3,ComplexF64}) +
                    2 * sizeof(SVector{3,Float64})) * Nt * Nq
    # Triangle-to-basis indices, current/error-bound workspaces, and the tiny
    # quadrature-rule arrays.
    total += BigInt(2 * sizeof(Int) +
                    sizeof(SVector{3,ComplexF64})) * N
    total += BigInt(sizeof(SVector{2,Float64}) + sizeof(Float64)) * Nq
    total += BigInt(6 * _PERIODIC_CURRENT_PRODUCT_WORD_COUNT *
                    sizeof(Int128))
    total <= typemax(Int) ||
        throw(ArgumentError(
            "periodic reflection raw-workspace estimate overflows Int"))
    return Int(total)
end

function _periodic_fourier_term_count(
        Nt::Int, N::Int, Nq::Int, propagating_count::Int;
        exact::Bool=false)
    count = if exact
        BigInt(propagating_count) *
        (BigInt(Nq) * (BigInt(Nt) + 2BigInt(N)) + 3BigInt(N))
    else
        BigInt(Nq) * (BigInt(propagating_count) * Nt + 2BigInt(N))
    end
    count <= typemax(Int) ||
        throw(ArgumentError(
            "periodic Fourier-term estimate overflows Int"))
    return Int(count)
end

function _enforce_periodic_fourier_term_limit(
        term_count::Int, max_terms::Integer, limit_name::AbstractString)
    limit = _validated_resource_limit(limit_name, max_terms)
    term_count <= limit ||
        throw(ArgumentError(
            "periodic current Fourier integration requires $term_count " *
            "terms, exceeding $limit_name=$limit"))
    return term_count
end

@inline function _periodic_phase_requires_fallback(
    mode::FloquetMode,
    point,
)
    return _source_phase_requires_fallback(
        1.0,
        Vec3(mode.kx, mode.ky, 0.0),
        Vec3(point[1], point[2], 0.0),
    )
end


@noinline function _periodic_phase_exact(
    mode::FloquetMode,
    point,
)
    return _source_phase_exact(
        1.0,
        Vec3(mode.kx, mode.ky, 0.0),
        Vec3(point[1], point[2], 0.0),
        1.0,
        "Floquet phase for order ($(mode.m), $(mode.n))",
    )
end


@inline function _periodic_phase(mode::FloquetMode, point)
    _periodic_phase_requires_fallback(mode, point) &&
        return _periodic_phase_exact(mode, point)
    argument = mode.kx * point[1] + mode.ky * point[2]
    isfinite(argument) || return _periodic_phase_exact(mode, point)
    return exp(im * argument)
end


function _periodic_fourier_requires_fallback(
    I_coeffs,
    A_cell::Float64,
    areas,
    modes,
    quad_pts,
    weights,
)
    _ieee_bilinear_values_require_fallback(I_coeffs, Float64) && return true
    _ieee_dense_extreme_factor(A_cell, Float64) && return true
    _ieee_bilinear_values_require_fallback(areas, Float64) && return true
    _ieee_bilinear_values_require_fallback(weights, Float64) && return true
    maximum_mode_x_exponent = typemin(Int)
    maximum_mode_y_exponent = typemin(Int)
    @inbounds for mode in modes
        mode.propagating || continue
        (_ieee_dense_extreme_factor(mode.kx, Float64) ||
         _ieee_dense_extreme_factor(mode.ky, Float64)) && return true
        !iszero(mode.kx) &&
            (maximum_mode_x_exponent = max(
                maximum_mode_x_exponent, exponent(abs(mode.kx))))
        !iszero(mode.ky) &&
            (maximum_mode_y_exponent = max(
                maximum_mode_y_exponent, exponent(abs(mode.ky))))
    end
    maximum_point_x_exponent = typemin(Int)
    maximum_point_y_exponent = typemin(Int)
    @inbounds for triangle_points in quad_pts
        for point in triangle_points
            _ieee_bilinear_values_require_fallback(point, Float64) &&
                return true
            !iszero(point[1]) &&
                (maximum_point_x_exponent = max(
                    maximum_point_x_exponent,
                    exponent(abs(point[1]))))
            !iszero(point[2]) &&
                (maximum_point_y_exponent = max(
                    maximum_point_y_exponent,
                    exponent(abs(point[2]))))
        end
    end
    # A finite phase term can still carry more absolute rounding error than
    # the unit-circle reduction can tolerate.  Use maxima by axis to classify
    # the whole Fourier job in O(number of modes + quadrature points), rather
    # than adding a second O(modes * points) preflight.
    maximum_mode_x_exponent != typemin(Int) &&
        maximum_point_x_exponent != typemin(Int) &&
        maximum_mode_x_exponent + maximum_point_x_exponent + 2 >
            _SOURCE_PHASE_FAST_TERM_EXPONENT && return true
    maximum_mode_y_exponent != typemin(Int) &&
        maximum_point_y_exponent != typemin(Int) &&
        maximum_mode_y_exponent + maximum_point_y_exponent + 2 >
            _SOURCE_PHASE_FAST_TERM_EXPONENT && return true
    return false
end


mutable struct _PeriodicCurrentProductAccumulator
    words::Vector{Int128}
    pending_terms::Int
end

function _PeriodicCurrentProductAccumulator()
    return _PeriodicCurrentProductAccumulator(
        zeros(Int128, _PERIODIC_CURRENT_PRODUCT_WORD_COUNT), 0)
end

function _periodic_current_product_normalize!(
    accumulator::_PeriodicCurrentProductAccumulator,
)
    words = accumulator.words
    word_base = Int128(1) << 64
    @inbounds for index in firstindex(words):(lastindex(words) - 1)
        carry = fld(words[index], word_base)
        words[index] -= carry * word_base
        words[index + 1] += carry
    end
    accumulator.pending_terms = 0
    return accumulator
end

@inline function _periodic_current_product_add!(
    accumulator::_PeriodicCurrentProductAccumulator,
    first::Float64,
    second::Float64,
    third::Float64,
    fourth::Float64,
    fifth::Float64,
    coefficient_sign::Int,
)
    (iszero(first) || iszero(second) || iszero(third) ||
     iszero(fourth) || iszero(fifth)) && return nothing

    first_mantissa, first_exponent =
        _ieee_signed_mantissa_exponent(first)
    second_mantissa, second_exponent =
        _ieee_signed_mantissa_exponent(second)
    third_mantissa, third_exponent =
        _ieee_signed_mantissa_exponent(third)
    fourth_mantissa, fourth_exponent =
        _ieee_signed_mantissa_exponent(fourth)
    fifth_mantissa, fifth_exponent =
        _ieee_signed_mantissa_exponent(fifth)

    negative = (first_mantissa < 0) ⊻ (second_mantissa < 0) ⊻
               (third_mantissa < 0) ⊻ (fourth_mantissa < 0) ⊻
               (fifth_mantissa < 0) ⊻ (coefficient_sign < 0)
    mantissas = (
        UInt64(abs(first_mantissa)),
        UInt64(abs(second_mantissa)),
        UInt64(abs(third_mantissa)),
        UInt64(abs(fourth_mantissa)),
        UInt64(abs(fifth_mantissa)),
    )
    limbs = MVector{5,UInt64}(1, 0, 0, 0, 0)
    limb_count = 1
    @inbounds for mantissa in mantissas
        carry = zero(UInt128)
        for index in 1:limb_count
            product = UInt128(limbs[index]) * UInt128(mantissa) + carry
            limbs[index] = UInt64(product & UInt128(typemax(UInt64)))
            carry = product >> 64
        end
        if !iszero(carry)
            limb_count += 1
            limb_count <= length(limbs) ||
                error("periodic exact-product limb invariant violated")
            limbs[limb_count] = UInt64(carry)
        end
    end

    bit_position = first_exponent + second_exponent + third_exponent +
                   fourth_exponent + fifth_exponent -
                   _PERIODIC_CURRENT_PRODUCT_BASE_EXPONENT
    bit_position >= 0 ||
        error("periodic exact-product exponent invariant violated")
    @inbounds for index in 1:limb_count
        _ieee_bilinear_add_limb!(
            accumulator.words, limbs[index],
            bit_position + 64 * (index - 1), negative)
    end
    accumulator.pending_terms += 1
    accumulator.pending_terms == (1 << 30) &&
        _periodic_current_product_normalize!(accumulator)
    return nothing
end

@inline function _periodic_current_complex_product_add!(
    real_accumulator::_PeriodicCurrentProductAccumulator,
    imag_accumulator::_PeriodicCurrentProductAccumulator,
    coefficient::ComplexF64,
    basis_value::Number,
    phase::ComplexF64,
    weight::Float64,
    area::Float64,
)
    coefficient_real = real(coefficient)
    coefficient_imag = imag(coefficient)
    basis_real = Float64(real(basis_value))
    basis_imag = Float64(imag(basis_value))
    phase_real = real(phase)
    phase_imag = imag(phase)

    _periodic_current_product_add!(
        real_accumulator, coefficient_real, basis_real, phase_real,
        weight, area, 1)
    _periodic_current_product_add!(
        real_accumulator, coefficient_imag, basis_imag, phase_real,
        weight, area, -1)
    _periodic_current_product_add!(
        real_accumulator, coefficient_real, basis_imag, phase_imag,
        weight, area, -1)
    _periodic_current_product_add!(
        real_accumulator, coefficient_imag, basis_real, phase_imag,
        weight, area, -1)

    _periodic_current_product_add!(
        imag_accumulator, coefficient_real, basis_real, phase_imag,
        weight, area, 1)
    _periodic_current_product_add!(
        imag_accumulator, coefficient_imag, basis_imag, phase_imag,
        weight, area, -1)
    _periodic_current_product_add!(
        imag_accumulator, coefficient_real, basis_imag, phase_real,
        weight, area, 1)
    _periodic_current_product_add!(
        imag_accumulator, coefficient_imag, basis_real, phase_real,
        weight, area, 1)
    return nothing
end

function _periodic_current_product_finish(
    accumulator::_PeriodicCurrentProductAccumulator,
    A_cell::Float64,
    mode::FloquetMode,
    component::Int,
    part::AbstractString,
)
    _periodic_current_product_normalize!(accumulator)
    words = accumulator.words
    integer_total = BigInt(words[end])
    @inbounds for index in (lastindex(words) - 1):-1:firstindex(words)
        integer_total = (integer_total << 64) + UInt64(words[index])
    end
    return setprecision(
        BigFloat, _PERIODIC_CURRENT_PRODUCT_ACCUMULATOR_BITS) do
        # The surface Jacobian contributes the exact factor two.
        exact_value = ldexp(
            BigFloat(integer_total),
            _PERIODIC_CURRENT_PRODUCT_BASE_EXPONENT + 1,
        ) / BigFloat(A_cell)
        converted = Float64(exact_value)
        isfinite(converted) ||
            throw(OverflowError(
                "Floquet current coefficient $part component $component " *
                "is outside the Float64 range for order " *
                "($(mode.m), $(mode.n))"))
        return converted
    end
end

function _periodic_fourier_phase_requires_bigfloat(modes, quad_pts)
    @inbounds for mode in modes
        mode.propagating || continue
        for triangle_points in quad_pts
            for point in triangle_points
                _periodic_phase_requires_fallback(mode, point) && return true
            end
        end
    end
    return false
end


@noinline function _floquet_current_fourier_coefficients_bigfloat(
    rwg::RWGData,
    I_coeffs,
    modes,
    A_cell::Float64,
    quad_pts,
    areas,
    tri_to_basis,
    weights,
)
    return setprecision(BigFloat, _FLOQUET_CURRENT_FALLBACK_PRECISION) do
        zero_vec = SVector{3,ComplexF64}(0.0, 0.0, 0.0)
        coefficients = fill(zero_vec, length(modes))
        @inbounds for (mode_index, mode) in enumerate(modes)
            mode.propagating || continue
            integral = zeros(Complex{BigFloat}, 3)
            for triangle in eachindex(quad_pts, areas, tri_to_basis)
                area = BigFloat(areas[triangle])
                for quadrature_index in eachindex(weights)
                    point = quad_pts[triangle][quadrature_index]
                    argument = BigFloat(mode.kx) * BigFloat(point[1]) +
                               BigFloat(mode.ky) * BigFloat(point[2])
                    phase = exp(Complex{BigFloat}(0, argument))
                    current = zeros(Complex{BigFloat}, 3)
                    for basis_index in tri_to_basis[triangle]
                        basis_value = eval_rwg(
                            rwg, basis_index, point, triangle)
                        coefficient = Complex{BigFloat}(
                            I_coeffs[basis_index])
                        for component in 1:3
                            current[component] += coefficient *
                                BigFloat(basis_value[component])
                        end
                    end
                    weight = BigFloat(weights[quadrature_index]) * 2area
                    for component in 1:3
                        integral[component] +=
                            current[component] * phase * weight
                    end
                end
            end
            converted = SVector{3,ComplexF64}(ntuple(component ->
                ComplexF64(integral[component] / BigFloat(A_cell)), 3))
            all(isfinite, converted) ||
                throw(OverflowError(
                    "Floquet current coefficient is outside the ComplexF64 " *
                    "range for order ($(mode.m), $(mode.n))"))
            coefficients[mode_index] = converted
        end
        return coefficients
    end
end


@noinline function _floquet_current_fourier_coefficients_exact(
    rwg::RWGData,
    I_coeffs,
    modes,
    A_cell::Float64,
    quad_pts,
    areas,
    tri_to_basis,
    weights,
)
    if !_ieee_bilinear_supported_eltype(eltype(I_coeffs), Float64) ||
       _periodic_fourier_phase_requires_bigfloat(modes, quad_pts)
        return _floquet_current_fourier_coefficients_bigfloat(
            rwg, I_coeffs, modes, A_cell, quad_pts,
            areas, tri_to_basis, weights)
    end

    zero_vec = SVector{3,ComplexF64}(0.0, 0.0, 0.0)
    coefficients = fill(zero_vec, length(modes))
    @inbounds for (mode_index, mode) in enumerate(modes)
        mode.propagating || continue
        real_accumulators = ntuple(
            _ -> _PeriodicCurrentProductAccumulator(), 3)
        imag_accumulators = ntuple(
            _ -> _PeriodicCurrentProductAccumulator(), 3)
        for triangle in eachindex(quad_pts, areas, tri_to_basis)
            area = areas[triangle]
            for quadrature_index in eachindex(weights)
                point = quad_pts[triangle][quadrature_index]
                phase = _periodic_phase(mode, point)
                weight = weights[quadrature_index]
                for basis_index in tri_to_basis[triangle]
                    coefficient = ComplexF64(I_coeffs[basis_index])
                    basis_value = eval_rwg(
                        rwg, basis_index, point, triangle)
                    for component in 1:3
                        _periodic_current_complex_product_add!(
                            real_accumulators[component],
                            imag_accumulators[component],
                            coefficient, basis_value[component], phase,
                            weight, area)
                    end
                end
            end
        end
        coefficients[mode_index] = SVector{3,ComplexF64}(ntuple(
            component -> ComplexF64(
                _periodic_current_product_finish(
                    real_accumulators[component], A_cell, mode,
                    component, "real"),
                _periodic_current_product_finish(
                    imag_accumulators[component], A_cell, mode,
                    component, "imaginary"),
            ),
            3,
        ))
    end
    return coefficients
end


# Warn if an order beyond `N_orders` propagates, because every sum over the orders then
# misses its power. The propagating orders fill an ellipse around the incident one, so
# if any of them is left out, one lies on the first ring outside.
function _warn_missing_orders(k::Float64, lattice::PeriodicLattice, N_orders::Int)
    propagates(m, n) =
        hypot(lattice.kx_bloch + 2π * m / lattice.dx,
              lattice.ky_bloch + 2π * n / lattice.dy) / k <
        1 - _PERIODIC_GRAZING_LIMIT^2 / 2
    ring = N_orders + 1
    any(i -> propagates(ring, i) || propagates(-ring, i) ||
             propagates(i, ring) || propagates(i, -ring), -ring:ring) || return nothing
    reach(bloch, period) = (k + abs(bloch)) * period / 2π
    needed = floor(Int, min(
        max(reach(lattice.kx_bloch, lattice.dx), reach(lattice.ky_bloch, lattice.dy)),
        _MAX_PERIODIC_TRUNCATION))
    # Once per setting, because optimizers repeat the call.
    @warn "N_orders=$N_orders leaves out Floquet orders that propagate, so sums over " *
          "the orders miss their power. N_orders=$needed includes all of them." maxlog=1 _id=
          Symbol(:missing_floquet_orders_, N_orders, :_, needed)
    return nothing
end

# Fourier coefficients of the current for every order. They refer to the phase of the
# incident wave in the plane of the metal, so all amplitudes hold at this plane and do
# not depend on its height.
function _floquet_current_fourier_coefficients(mesh::TriMesh, rwg::RWGData,
                                               I_coeffs::Vector{<:Number},
                                               k::Real, lattice::PeriodicLattice;
                                               options...)
    modes, J_tildes = _floquet_current_integrals(
        mesh, rwg, I_coeffs, k, lattice; options...)
    height = mesh.xyz[3, mesh.tri[1, 1]]
    iszero(height) && return modes, J_tildes
    kw = _validated_lattice_wavenumber(k, lattice)
    phase = _periodic_rwg_bloch_phase(_kz_inc(kw, lattice), height)
    return modes, [phase * J for J in J_tildes]
end

function _floquet_current_integrals(mesh::TriMesh, rwg::RWGData,
                                               I_coeffs::Vector{<:Number},
                                               k::Real, lattice::PeriodicLattice;
                                               quad_order::Int=3,
                                               N_orders::Int=3,
                                               max_work_bytes::Integer=
                                                   _DEFAULT_MAX_PERIODIC_REFLECTION_WORK_BYTES,
                                               max_fourier_terms::Integer=
                                                   _DEFAULT_MAX_PERIODIC_FOURIER_TERMS,
                                                   max_exact_fourier_terms::Integer=
                                                   _DEFAULT_MAX_PERIODIC_EXACT_FOURIER_TERMS)
    _validate_mesh_rwg_pair(mesh, rwg)
    kw = _validated_lattice_wavenumber(k, lattice)
    mode_count, work_limit = _preflight_periodic_reflection_base(
        N_orders, max_work_bytes)
    _validated_resource_limit("max_fourier_terms", max_fourier_terms)
    _validated_resource_limit(
        "max_exact_fourier_terms", max_exact_fourier_terms)
    _validate_periodic_current_coefficients(rwg, I_coeffs)
    _assert_coplanar_periodic_metrics_mesh(mesh)
    _assert_boundary_touching_periodic_mesh_requires_bloch(
        mesh, lattice, rwg; max_cache_bytes=work_limit)

    modes = floquet_modes(kw, lattice; N_orders=N_orders)
    _warn_missing_orders(kw, lattice, N_orders)
    A_cell = lattice.dx * lattice.dy
    isfinite(A_cell) && A_cell > 0.0 ||
        throw(ArgumentError(
            "periodic cell area must be finite and positive, got $A_cell"
        ))

    xi, wq = tri_quad_rule(quad_order)
    Nq = length(wq)
    Nt = ntriangles(mesh)
    N = rwg.nedges
    _enforce_payload_limit(
        _periodic_reflection_work_bytes(Nt, N, Nq, mode_count), work_limit,
        "periodic reflection output and workspace", "max_work_bytes")
    propagating_count = count(mode -> mode.propagating, modes)
    ordinary_terms = _periodic_fourier_term_count(
        Nt, N, Nq, propagating_count)
    _enforce_periodic_fourier_term_limit(
        ordinary_terms, max_fourier_terms, "max_fourier_terms")

    quad_pts = [tri_quad_points(mesh, t, xi) for t in 1:Nt]
    areas = [triangle_area(mesh, t) for t in 1:Nt]

    tri_to_basis = [Int[] for _ in 1:Nt]
    for n in 1:N
        push!(tri_to_basis[rwg.tplus[n]], n)
        push!(tri_to_basis[rwg.tminus[n]], n)
    end

    zero_vec = SVector{3,ComplexF64}(0.0 + 0im, 0.0 + 0im, 0.0 + 0im)
    if _periodic_fourier_requires_fallback(
            I_coeffs, A_cell, areas, modes, quad_pts, wq)
        exact_terms = _periodic_fourier_term_count(
            Nt, N, Nq, propagating_count; exact=true)
        _enforce_periodic_fourier_term_limit(
            exact_terms, max_exact_fourier_terms,
            "max_exact_fourier_terms")
        return modes, _floquet_current_fourier_coefficients_exact(
            rwg, I_coeffs, modes, A_cell, quad_pts,
            areas, tri_to_basis, wq)
    end

    J_tildes = fill(zero_vec, length(modes))

    # The surface current J(r_q) at each quadrature point is independent of the
    # Floquet mode, so precompute it once instead of recomputing inside every mode.
    J_at = [Vector{SVector{3,ComplexF64}}(undef, Nq) for _ in 1:Nt]
    J_real_bounds = [Vector{SVector{3,Float64}}(undef, Nq) for _ in 1:Nt]
    J_imag_bounds = [Vector{SVector{3,Float64}}(undef, Nq) for _ in 1:Nt]
    for t in 1:Nt
        for q in 1:Nq
            rq = quad_pts[t][q]
            J_rq = zero_vec
            real_bounds = zeros(MVector{3,Float64})
            imag_bounds = zeros(MVector{3,Float64})
            for n_idx in tri_to_basis[t]
                coefficient = ComplexF64(I_coeffs[n_idx])
                basis_value = eval_rwg(rwg, n_idx, rq, t)
                J_rq += coefficient * basis_value
                @inbounds for component in 1:3
                    coefficient_real = real(coefficient)
                    coefficient_imag = imag(coefficient)
                    basis_real = real(basis_value[component])
                    basis_imag = imag(basis_value[component])
                    real_bounds[component] +=
                        abs(coefficient_real * basis_real) +
                        abs(coefficient_imag * basis_imag)
                    imag_bounds[component] +=
                        abs(coefficient_real * basis_imag) +
                        abs(coefficient_imag * basis_real)
                end
            end
            all(isfinite, J_rq) ||
                throw(OverflowError(
                    "surface-current evaluation became non-finite on triangle $t, quadrature point $q"
                ))
            J_at[t][q] = J_rq
            J_real_bounds[t][q] = SVector{3,Float64}(real_bounds)
            J_imag_bounds[t][q] = SVector{3,Float64}(imag_bounds)
        end
    end

    # Each RWG has two triangle supports; expanding the complex current,
    # periodic basis, and phase needs at most eight scalar terms per support.
    reduction_term_count = try
        Base.checked_mul(16, Base.checked_mul(N, Nq))
    catch err
        err isa OverflowError || rethrow()
        typemax(Int)
    end

    for (mi, mode) in enumerate(modes)
        mode.propagating || continue

        integral = zero_vec
        integral_real_bounds = zeros(MVector{3,Float64})
        integral_imag_bounds = zeros(MVector{3,Float64})
        for t in 1:Nt
            At = areas[t]
            for q in 1:Nq
                rq = quad_pts[t][q]
                phase = _periodic_phase(mode, rq)
                surface_weight = wq[q] * (2 * At)
                integral += J_at[t][q] * phase * surface_weight
                phase_real = abs(real(phase))
                phase_imag = abs(imag(phase))
                weight_magnitude = abs(surface_weight)
                current_real_bounds = J_real_bounds[t][q]
                current_imag_bounds = J_imag_bounds[t][q]
                @inbounds for component in 1:3
                    integral_real_bounds[component] += weight_magnitude * (
                        phase_real * current_real_bounds[component] +
                        phase_imag * current_imag_bounds[component])
                    integral_imag_bounds[component] += weight_magnitude * (
                        phase_imag * current_real_bounds[component] +
                        phase_real * current_imag_bounds[component])
                end
                all(isfinite, integral) ||
                    throw(OverflowError(
                        "Floquet current integral became non-finite for order ($(mode.m), $(mode.n))"
                    ))
            end
        end

        bounds_overflow = !all(isfinite, integral_real_bounds) ||
                          !all(isfinite, integral_imag_bounds)
        coefficient_requires_exact = bounds_overflow
        @inbounds for component in 1:3
            coefficient_requires_exact |=
                _matrixfree_complex_reduction_requires_exact(
                    integral[component],
                    integral_real_bounds[component],
                    integral_imag_bounds[component],
                    reduction_term_count)
        end
        if coefficient_requires_exact
            exact_terms = _periodic_fourier_term_count(
                Nt, N, Nq, propagating_count; exact=true)
            bounds_overflow && _enforce_periodic_fourier_term_limit(
                exact_terms, max_exact_fourier_terms,
                "max_exact_fourier_terms")
            # A component that vanishes by symmetry cancels to rounding level.
            # Beyond the limit its double-precision value stays.
            exact_terms <= max_exact_fourier_terms &&
                return modes, _floquet_current_fourier_coefficients_exact(
                    rwg, I_coeffs, modes, A_cell, quad_pts,
                    areas, tri_to_basis, wq)
        end

        J_tildes[mi] = integral / A_cell
        all(isfinite, J_tildes[mi]) ||
            throw(OverflowError(
                "Floquet current coefficient became non-finite for order ($(mode.m), $(mode.n))"
            ))
    end

    return modes, J_tildes
end

@noinline function _floquet_transverse_component_exact(
    bloch_component::Float64,
    order::Int,
    period::Float64,
    axis::AbstractString,
)
    return setprecision(BigFloat, _FLOQUET_MODE_FALLBACK_PRECISION) do
        # Preserve the Float64 value of 2π used by the ordinary path while
        # avoiding an overflowing reciprocal-lattice intermediate.
        component = BigFloat(bloch_component) +
                    BigFloat(2π) * BigFloat(order) / BigFloat(period)
        converted = Float64(component)
        isfinite(converted) ||
            throw(OverflowError(
                "Floquet $axis wavevector is outside the Float64 range " *
                "for order $order and period $period"))
        return converted
    end
end


@inline function _floquet_transverse_component(
    bloch_component::Float64,
    order::Int,
    period::Float64,
    axis::AbstractString,
)
    iszero(order) && return bloch_component
    component = bloch_component + (2π * order) / period
    isfinite(component) && return component
    return _floquet_transverse_component_exact(
        bloch_component, order, period, axis)
end


@inline function _floquet_longitudinal_component(
    k::Float64,
    kx::Float64,
    ky::Float64,
)
    magnitude, propagating = _periodic_longitudinal_magnitude(
        k, kx, ky, "Floquet longitudinal wavevector")
    kz = propagating ?
         ComplexF64(magnitude, 0.0) :
         ComplexF64(0.0, magnitude)
    return kz, propagating
end

"""
    floquet_modes(k, lattice; N_orders=3)

Enumerate all Floquet modes (m, n) for the given lattice and classify
them as propagating or evanescent. A mode that travels along the array
(`|kz| < 1e-6 k`) counts as evanescent.

`k` must match `lattice.k`, and `N_orders` must be between zero and 499,
inclusive. This bounds the two-dimensional enumeration to at most one million
lattice terms. An order propagates only if `|m| <= (k + |kx_bloch|) dx / 2π` and
`|n| <= (k + |ky_bloch|) dy / 2π`.

Returns a vector of FloquetMode structs.
"""
function floquet_modes(k::Real, lattice::PeriodicLattice; N_orders::Int=3)
    kw = _validated_lattice_wavenumber(k, lattice)
    order = _periodic_truncation_order("N_orders", N_orders)
    modes = FloquetMode[]
    sizehint!(modes, _periodic_term_count(order))

    for m in -order:order
        for n in -order:order
            kx_mn = _floquet_transverse_component(
                lattice.kx_bloch, m, lattice.dx, "x")
            ky_mn = _floquet_transverse_component(
                lattice.ky_bloch, n, lattice.dy, "y")
            kz, propagating = _floquet_longitudinal_component(
                kw, kx_mn, ky_mn)
            # The matrix treats an order at grazing as evanescent.
            if propagating && _periodic_is_wood_anomaly(kz, kw)
                kz, propagating = im * kz, false
            end

            if propagating
                theta_r = acos(clamp(real(kz) / kw, 0.0, 1.0))
                phi_r = atan(ky_mn, kx_mn)
                push!(modes, FloquetMode(m, n, kx_mn, ky_mn, kz, true, theta_r, phi_r))
            else
                push!(modes, FloquetMode(m, n, kx_mn, ky_mn, kz, false, NaN, NaN))
            end
        end
    end

    return modes
end

"""
    reflection_coefficients(mesh, rwg, I_coeffs, k, lattice; kwargs...)

Compute properly normalized complex reflection coefficients for each
propagating Floquet mode.

The reflection coefficient for mode (m,n) is:
  R_mn = -(η₀ k)/(2 κz_mn E₀) × (ê_mn · J̃_mn)
where J̃_mn = (1/A) ∫_cell J(r') exp(i κ_t·r') dS' is the current
Fourier coefficient and E₀ is the incident field amplitude.

`pol` is the polarization of the incident wave, for example the one given to
`make_plane_wave`. Only its part across the direction of incidence counts. The
co-polar vector ê₀₀ is the mirror image (px, py, -pz) of this polarization p, so
R₀₀ is the reflection coefficient of the field along the sheet: R₀₀ = -1 for a
PEC sheet at every angle, and T₀₀ = 1 + R₀₀. For the other orders, ê_mn is the
part of the mirror image across their direction. `R_mn` is zero for an order
that travels along the mirror image. Use `reflection_coefficient_vectors` for the
complete field of each order and for power budgets.

All amplitudes hold at the plane of the metal, whatever its height `z`. Moving the
metal along this plane by (sx, sy) multiplies R_mn by exp(2πi (m sx/dx + n sy/dy)).
R₀₀ and the power of every order stay the same.

Orders beyond `N_orders` are left out. A warning appears if one of them propagates,
because its power is then missing in every power balance.

`max_work_bytes` bounds retained raw array payload. `max_fourier_terms` bounds
ordinary current-integration work, and `max_exact_fourier_terms` separately
bounds an exact retry. Beyond this limit, a component that cancels to rounding
level keeps its double-precision value and extreme scaling raises an error.

Returns (modes, R_coeffs) where R_coeffs[i] is the complex reflection
coefficient for modes[i].
"""
function reflection_coefficients(mesh::TriMesh, rwg::RWGData,
                                 I_coeffs::Vector{<:Number},
                                 k::Real, lattice::PeriodicLattice;
                                 quad_order::Int=3, N_orders::Int=3,
                                 E0::Real=1.0,
                                 pol::SVector{3,Float64}=SVector(1.0, 0.0, 0.0),
                                 eta0::Real=376.730313668,
                                 max_work_bytes::Integer=
                                     _DEFAULT_MAX_PERIODIC_REFLECTION_WORK_BYTES,
                                 max_fourier_terms::Integer=
                                     _DEFAULT_MAX_PERIODIC_FOURIER_TERMS,
                                 max_exact_fourier_terms::Integer=
                                     _DEFAULT_MAX_PERIODIC_EXACT_FOURIER_TERMS)
    E0, eta0 = map(_float64, (E0, eta0))
    kw = _validated_lattice_wavenumber(k, lattice)
    _validate_periodic_field_normalization(E0, eta0)
    _validate_periodic_polarization(pol)
    _preflight_periodic_reflection_base(N_orders, max_work_bytes)
    modes, J_tildes = _floquet_current_fourier_coefficients(
        mesh, rwg, I_coeffs, kw, lattice;
        quad_order=quad_order,
        N_orders=N_orders,
        max_work_bytes=max_work_bytes,
        max_fourier_terms=max_fourier_terms,
        max_exact_fourier_terms=max_exact_fourier_terms,
    )

    R_coeffs = zeros(ComplexF64, length(modes))
    pol_inc = _incident_polarization(
        pol, lattice.kx_bloch, lattice.ky_bloch, _kz_inc(kw, lattice), kw)

    for (mi, mode) in enumerate(modes)
        if !mode.propagating
            continue
        end

        pol_mode = _copolar_vector(pol_inc, mode, kw)
        if isnothing(pol_mode)
            continue
        end

        # Co-polar reflection coefficient:
        #   R_mn = -(η₀ k)/(2 κz_mn E₀) × (ê_mode · J̃_mn)
        # where ê_mode is transverse to this mode's propagation direction.
        kz_mn = real(mode.kz)
        R_coeffs[mi] = _periodic_scalar_reflection_checked(
            pol_mode, J_tildes[mi], eta0, kw, kz_mn, E0, mode)
    end

    return modes, R_coeffs
end

"""
    reflection_coefficient_vectors(mesh, rwg, I_coeffs, k, lattice; kwargs...)

Compute the full mode-transverse reflected electric-field amplitude vector for
each propagating Floquet order. Unlike `reflection_coefficients`, which reports
one scalar co-polar projection per order, this vector form retains both
orthogonal transverse polarizations and is therefore the correct quantity for
total reflected-power budgets.

Returns `(modes, R_vecs)`, where `R_vecs[i]` is a three-component complex vector
normalized by the incident field amplitude. The vectors hold at the plane of the
metal, and `N_orders` limits them, as in `reflection_coefficients`.

`max_work_bytes` bounds retained raw array payload. `max_fourier_terms` bounds
ordinary current-integration work, and `max_exact_fourier_terms` separately
bounds an exact retry. Beyond this limit, a component that cancels to rounding
level keeps its double-precision value and extreme scaling raises an error.
"""
function reflection_coefficient_vectors(mesh::TriMesh, rwg::RWGData,
                                        I_coeffs::Vector{<:Number},
                                        k::Real, lattice::PeriodicLattice;
                                        quad_order::Int=3, N_orders::Int=3,
                                        E0::Real=1.0,
                                        eta0::Real=376.730313668,
                                        max_work_bytes::Integer=
                                            _DEFAULT_MAX_PERIODIC_REFLECTION_WORK_BYTES,
                                        max_fourier_terms::Integer=
                                            _DEFAULT_MAX_PERIODIC_FOURIER_TERMS,
                                        max_exact_fourier_terms::Integer=
                                            _DEFAULT_MAX_PERIODIC_EXACT_FOURIER_TERMS)
    E0, eta0 = map(_float64, (E0, eta0))
    kw = _validated_lattice_wavenumber(k, lattice)
    _validate_periodic_field_normalization(E0, eta0)
    _preflight_periodic_reflection_base(N_orders, max_work_bytes)
    modes, J_tildes = _floquet_current_fourier_coefficients(
        mesh, rwg, I_coeffs, kw, lattice;
        quad_order=quad_order,
        N_orders=N_orders,
        max_work_bytes=max_work_bytes,
        max_fourier_terms=max_fourier_terms,
        max_exact_fourier_terms=max_exact_fourier_terms,
    )

    zero_vec = SVector{3,ComplexF64}(0.0 + 0im, 0.0 + 0im, 0.0 + 0im)
    R_vecs = fill(zero_vec, length(modes))

    for (mi, mode) in enumerate(modes)
        if !mode.propagating
            continue
        end

        kz_mn = real(mode.kz)
        khat = SVector(mode.kx / kw, mode.ky / kw, kz_mn / kw)
        R_vecs[mi] = _periodic_vector_reflection_checked(
            khat, J_tildes[mi], eta0, kw, kz_mn, E0, mode)
    end

    return modes, R_vecs
end

"""
    reflected_power_fractions(modes, R_vecs, k; incident_order=(0, 0))

Return the fraction of the incident power that each Floquet order reflects, from
the vectors of `reflection_coefficient_vectors`. The powers are those through the
plane of the array, so the fraction of order (m,n) is |R_mn|² kz_mn/kz_inc. The
total is `sum(p)`. It equals 1 at every angle for a lossless surface above a
ground plane.
"""
function reflected_power_fractions(modes::Vector{FloquetMode},
                                   R_vecs::Vector{SVector{3,ComplexF64}},
                                   k::Real;
                                   incident_order::Tuple{Int,Int}=(0, 0))
    length(modes) == length(R_vecs) ||
        throw(DimensionMismatch("modes length ($(length(modes))) != R_vecs length ($(length(R_vecs)))"))
    kw = _positive_periodic_parameter("k", k)
    _validate_floquet_modes(modes, kw)
    incident = _incident_floquet_mode_index(modes, incident_order)
    incident_flux = _floquet_mode_flux_factor(modes[incident], kw, incident)

    p = zeros(Float64, length(modes))
    for (i, mode) in enumerate(modes)
        all(isfinite, R_vecs[i]) ||
            throw(ArgumentError(
                "R_vecs[$i] for order ($(mode.m), $(mode.n)) must be finite"
            ))
        if mode.propagating
            flux_factor = _floquet_mode_flux_factor(mode, kw, i) / incident_flux
            p[i] = _periodic_scaled_intensity(
                R_vecs[i], flux_factor,
                "reflected power fraction for order ($(mode.m), $(mode.n))")
        end
    end
    return p
end

"""
    transmission_coefficients(modes, R_coeffs; incident_order=(0, 0))

Compute transmitted Floquet amplitudes from reflection amplitudes for a free-standing
electric-current sheet model in identical media above and below the sheet.

Exact thin-sheet relation (no branch selection):
- An infinitesimal electric surface current radiates a field whose tangential component is
  equal on both sides of the sheet, so the forward-scattered amplitude equals the
  backward-scattered (reflection) amplitude. Field continuity of the total tangential field
  then gives, for the incident order `(m,n) = incident_order`,
      T₀₀ = 1 + R₀₀
  (incident wave plus forward-scattered = 1 + R). This recovers the physical limits
  exactly: a PEC sheet `R = -1` ⇒ `T = 0`; a transparent sheet `R = 0` ⇒ `T = 1`.
  For a lossless (reactive) sheet it satisfies `|R₀₀|² + |T₀₀|² = 1` identically, so the
  power budget closes without any heuristic branch choice.
- Non-incident propagating orders are purely scattered; by the same forward/backward
  symmetry their transmitted amplitude equals the reflected amplitude (`T_mn = R_mn`).
"""
function transmission_coefficients(modes::Vector{FloquetMode},
                                   R_coeffs::Vector{ComplexF64};
                                   incident_order::Tuple{Int,Int}=(0, 0))
    length(modes) == length(R_coeffs) ||
        throw(DimensionMismatch("modes length ($(length(modes))) != R_coeffs length ($(length(R_coeffs)))"))
    _validate_floquet_mode_orders(modes)
    _incident_floquet_mode_index(modes, incident_order)
    all(isfinite, R_coeffs) ||
        throw(ArgumentError("R_coeffs must contain only finite values"))

    T_coeffs = similar(R_coeffs)
    m_inc, n_inc = incident_order
    for (i, mode) in enumerate(modes)
        if mode.m == m_inc && mode.n == n_inc
            # Exact incident-order transmission for a free-standing current sheet.
            T_coeffs[i] = 1 + R_coeffs[i]
        else
            # Non-incident orders: forward amplitude equals the reflected amplitude.
            T_coeffs[i] = R_coeffs[i]
        end
    end
    return T_coeffs
end

"""
    transmission_coefficient_vectors(modes, R_vecs, k;
                                     pol=SVector(1.0, 0.0, 0.0),
                                     incident_order=(0, 0))

Transmitted electric-field amplitude vector of each Floquet order behind a
free-standing sheet, from the vectors of `reflection_coefficient_vectors`. Like
those, it holds at the plane of the metal.

A sheet of electric current radiates mirror-symmetric fields, so the scattered
wave of an order behind the sheet is the mirror image `(Rx, Ry, -Rz)` of its
reflected wave. The incident order adds the incident wave, whose polarization is
`pol`, as in `reflection_coefficients`.
"""
function transmission_coefficient_vectors(
        modes::Vector{FloquetMode},
        R_vecs::Vector{SVector{3,ComplexF64}},
        k::Real;
        pol::SVector{3,Float64}=SVector(1.0, 0.0, 0.0),
        incident_order::Tuple{Int,Int}=(0, 0))
    length(modes) == length(R_vecs) ||
        throw(DimensionMismatch("modes length ($(length(modes))) != R_vecs length ($(length(R_vecs)))"))
    kw = _positive_periodic_parameter("k", k)
    _validate_floquet_modes(modes, kw)
    incident = modes[_incident_floquet_mode_index(modes, incident_order)]
    all(vector -> all(isfinite, vector), R_vecs) ||
        throw(ArgumentError("R_vecs must contain only finite values"))
    pol_inc = _incident_polarization(
        pol, incident.kx, incident.ky, real(incident.kz), kw)
    return [_mirrored(R_vecs[i]) + (modes[i] === incident) * pol_inc
            for i in eachindex(modes)]
end

const _PeriodicAmplitudes = Union{Vector{ComplexF64},Vector{SVector{3,ComplexF64}}}

_periodic_amplitudes_finite(amplitudes) = all(a -> all(isfinite, a), amplitudes)

function _periodic_coefficient_power_sum(
        modes::Vector{FloquetMode}, vectors::Vector{SVector{3,ComplexF64}},
        k::Float64, label::AbstractString)
    return sum(1:3) do component
        _periodic_coefficient_power_sum(
            modes, [vector[component] for vector in vectors], k, label)
    end
end

"""
    power_balance(I_coeffs, Z_pen, A_cell, k, modes, R;
                  eta0=376.730313668, E0=1.0,
                  transmission=:none, T_coeffs=nothing, incident_order=(0, 0),
                  pol=SVector(1.0, 0.0, 0.0))

Compute the power balance for a periodic metasurface unit cell.

`R` holds the reflected amplitudes of the orders in `modes`. Pass the vectors of
`reflection_coefficient_vectors` to count the complete power of each order. The
scalars of `reflection_coefficients` count its co-polar part only. The
cross-polarized power is then missing in `P_refl` and appears in `P_resid` or,
with `transmission=:closure`, in `P_trans`.

Returns a NamedTuple:
`(P_inc, P_refl, P_abs, P_trans, P_resid, refl_frac, abs_frac, trans_frac, resid_frac)`

- P_inc:   incident power through the unit cell = |E₀|² A kz_inc / (2η₀ k)
- P_refl:  reflected power = Σ_mn |R_mn|² (kz_mn/kz_inc) P_inc  [propagating modes]
- P_abs:   absorbed in the sheet = -½ Re(I† Z_pen I), with Z_pen from
           `assemble_Z_penalty` or `assemble_Z_impedance`
- P_trans: transmitted power (depends on `transmission` mode)
  - `:none`: 0 (legacy behavior)
  - `:closure`: `max(P_inc - P_refl - P_abs, 0)` (conservation-based estimate)
  - `:floquet`: Σ_mn |T_mn|² (kz_mn/kz_inc) P_inc using `T_coeffs` or inferred
    from `R` for a free-standing sheet. With vectors, this needs the
    polarization `pol` of the incident wave
- P_resid: residual power = P_inc - P_refl - P_abs - P_trans
- refl_frac: P_refl / P_inc
- abs_frac:  P_abs / P_inc
- trans_frac: P_trans / P_inc
- resid_frac: P_resid / P_inc
"""
function power_balance(I_coeffs::Vector{<:Number},
                       Z_pen::AbstractMatrix,
                       A_cell::Real,
                       k::Real,
                       modes::Vector{FloquetMode},
                       R_coeffs::_PeriodicAmplitudes;
                       eta0::Real=376.730313668,
                       E0::Real=1.0,
                       transmission::Symbol=:none,
                       T_coeffs::Union{Nothing,_PeriodicAmplitudes}=nothing,
                       incident_order::Tuple{Int,Int}=(0, 0),
                       pol::SVector{3,Float64}=SVector(1.0, 0.0, 0.0))
    eta0, E0 = map(_float64, (eta0, E0))
    transmission in (:none, :closure, :floquet) ||
        throw(ArgumentError(
            "Unknown transmission mode: $transmission (expected :none, :closure, or :floquet)"
        ))
    ncurrents = length(I_coeffs)
    size(Z_pen) == (ncurrents, ncurrents) ||
        throw(DimensionMismatch(
            "Z_pen has size $(size(Z_pen)), expected ($ncurrents, $ncurrents)"
        ))
    length(modes) == length(R_coeffs) ||
        throw(DimensionMismatch(
            "modes length ($(length(modes))) != R_coeffs length ($(length(R_coeffs)))"
        ))
    all(isfinite, I_coeffs) ||
        throw(ArgumentError("I_coeffs must contain only finite values"))
    all(isfinite, Z_pen) ||
        throw(ArgumentError("Z_pen must contain only finite values"))
    _periodic_amplitudes_finite(R_coeffs) ||
        throw(ArgumentError("R_coeffs must contain only finite values"))
    T_coeffs isa Union{Nothing,typeof(R_coeffs)} ||
        throw(ArgumentError(
            "T_coeffs and R_coeffs must both hold scalars or both hold vectors"))

    area = _positive_periodic_parameter("A_cell", A_cell)
    kw = _positive_periodic_parameter("k", k)
    _validate_periodic_field_normalization(E0, eta0)
    _validate_floquet_modes(modes, kw)
    inc_idx = _incident_floquet_mode_index(modes, incident_order)

    # Per-mode z-directed Poynting flux ∝ |coef|²·real(kz)/k. The incident power
    # crossing the cell is the z-flux of the incident order, which carries
    # cos(θ_inc) = real(kz_inc)/k. Normalizing the fractions by this (rather than
    # by the unprojected |E0|²A/2η) is required for energy conservation at oblique
    # incidence; at normal incidence kz_inc = k and nothing changes.
    base = _periodic_incident_power_base(E0, area, eta0)
    isfinite(base) && base > 0.0 ||
        throw(ArgumentError(
            "incident-power normalization is not representable for E0=$E0, A_cell=$area, eta0=$eta0"
        ))
    cos_inc = _floquet_mode_flux_factor(modes[inc_idx], kw, inc_idx)
    P_inc = _periodic_finite_product(
        base, cos_inc, "incident power")
    isfinite(P_inc) && P_inc > 0.0 ||
        throw(ArgumentError(
            "incident power is not representable for incident order $incident_order"
        ))

    # Reflected power from Floquet modes (z-directed flux)
    reflected_factor = _periodic_coefficient_power_sum(
        modes, R_coeffs, kw, "reflected power factor")
    P_refl = _periodic_finite_product(
        reflected_factor, base, "reflected power")

    # Power absorbed in the sheet impedance, which enters the matrix as -Z_s M
    P_abs = _finite_scaled_bilinear_component(
        I_coeffs, Z_pen, I_coeffs, Val(:real),
        -0.5, "absorbed power")
    isfinite(P_abs) ||
        throw(OverflowError("absorbed-power evaluation produced a non-finite value"))

    # Transmitted power
    P_trans = 0.0
    if transmission == :none
        P_trans = 0.0
    elseif transmission == :closure
        # Conservation-based transmission estimate from unaccounted non-absorbed power.
        P_trans = clamp(
            _periodic_power_residual(P_inc, P_refl, P_abs, 0.0),
            0.0,
            P_inc,
        )
    elseif transmission == :floquet
        Tc = if !isnothing(T_coeffs)
            T_coeffs
        elseif R_coeffs isa Vector{ComplexF64}
            transmission_coefficients(modes, R_coeffs; incident_order=incident_order)
        else
            transmission_coefficient_vectors(
                modes, R_coeffs, kw; pol=pol, incident_order=incident_order)
        end
        length(Tc) == length(modes) ||
            throw(DimensionMismatch("T_coeffs length ($(length(Tc))) != modes length ($(length(modes)))"))
        _periodic_amplitudes_finite(Tc) ||
            throw(ArgumentError("T_coeffs must contain only finite values"))

        transmitted_factor = _periodic_coefficient_power_sum(
            modes, Tc, kw, "transmitted power factor")
        P_trans = _periodic_finite_product(
            transmitted_factor, base, "transmitted power")
    end

    refl_frac = P_refl / P_inc
    abs_frac = P_abs / P_inc
    trans_frac = P_trans / P_inc
    P_resid = _periodic_power_residual(
        P_inc, P_refl, P_abs, P_trans)
    resid_frac = P_resid / P_inc
    all(isfinite, (refl_frac, abs_frac, trans_frac, P_resid, resid_frac)) ||
        throw(OverflowError("power-balance result contains non-finite values"))

    return (P_inc=P_inc, P_refl=P_refl, P_abs=P_abs, P_trans=P_trans, P_resid=P_resid,
            refl_frac=refl_frac, abs_frac=abs_frac, trans_frac=trans_frac, resid_frac=resid_frac)
end

"""
    specular_rcs_objective(mesh, rwg, grid, k, lattice;
                           quad_order=3, half_angle=π/18, polarization=:x)

Build a Q matrix targeting the specular reflection direction.

For normal incidence: specular = broadside (θ=0).
For oblique incidence: specular direction from Snell's law.

`half_angle` sets the cone half-angle (radians) around the specular direction.
`polarization` selects the field component that counts. The symbols name it at
the specular direction, and `pol_copolar` carries it to the rest of the cone:

- `:x`, `:y`: co-polar to an incident wave whose field is polarized along x or y
  (the part of that axis across the direction)
- `:theta`, `:tm`: the unit vector `θ̂`, in the plane of incidence
- `:phi`, `:te`: the unit vector `φ̂`, across the plane of incidence

At normal incidence `:theta` and `:tm` equal `:x`, and `:phi` and `:te` equal `:y`.

You may also pass a custom polarization matrix of size `(3, NΩ)`.

Returns Q ∈ C^{N×N} such that J = Re(I† Q I) measures cone-integrated
specular scattered power in the chosen polarization. A cone that holds no
direction of the grid is an error.
"""
function specular_rcs_objective(mesh::TriMesh, rwg::RWGData,
                                grid::SphGrid, k::Real,
                                lattice::PeriodicLattice;
                                quad_order::Int=3,
                                half_angle::Real=π/18,
                                polarization=:x)
    half_angle = _float64(half_angle)
    _validate_mesh_rwg_pair(mesh, rwg)
    kw = _validated_lattice_wavenumber(k, lattice)
    # Specular (0,0) reflected order keeps the incident transverse wavevector and
    # flips only kz, so r̂ = (kx_bloch, ky_bloch, +kz_inc)/k: θ_r = θ_inc and
    # φ_r = φ_inc = atan(ky_bloch, kx_bloch) (no +π — that would point at the
    # mirror azimuth and miss the specular lobe at oblique incidence).
    kz_inc = _kz_inc(kw, lattice)
    theta_spec = acos(clamp(kz_inc / kw, 0.0, 1.0))
    phi_spec = atan(lattice.ky_bloch, lattice.kx_bloch)

    # Build direction mask for specular cone
    spec_dir = Vec3(sin(theta_spec) * cos(phi_spec),
                    sin(theta_spec) * sin(phi_spec),
                    cos(theta_spec))
    mask = direction_mask(grid, spec_dir; half_angle=half_angle)

    pol = _specular_objective_polarization(grid, polarization, spec_dir)
    any(mask) || throw(ArgumentError(
        "the cone of $half_angle rad around the specular direction holds no " *
        "direction of the grid; use a finer grid or a larger half_angle"))
    # The directions outside the cone have no part in the objective.
    cone_grid = _grid_directions(grid, mask)
    G_mat = radiation_vectors(mesh, rwg, cone_grid, kw; quad_order=quad_order)
    return build_Q(G_mat, cone_grid, pol[:, mask])
end
