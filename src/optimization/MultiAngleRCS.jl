# MultiAngleRCS.jl — Multi-angle monostatic RCS minimization
#
# Minimizes total weighted backscatter RCS over multiple incidence angles
# using adjoint-based gradients and L-BFGS with box constraints.
#
# Supports any AbstractMatrix base operator (MLFMA, ACA, dense) via
# ImpedanceLoadedOperator for the composite system Z(θ) = Z_base + Z_imp(θ).
#
# Objective:  J(θ) = Σ_a w_a (I_a† Q_a I_a)
# Gradient:   g[p] = Σ_a w_a · 2 Re{ λ_a† M_p I_a }
#             where Z(θ)† λ_a = Q_a I_a

export AngleConfig, build_multiangle_configs, optimize_multiangle_rcs


"""
    AngleConfig

Configuration for one incidence angle in a multi-angle RCS optimization.
"""
struct AngleConfig
    k_vec::Vec3                     # Incidence wave vector (rad/m)
    pol::Vec3                       # Polarization (unit vector)
    v::Vector{ComplexF64}           # Pre-assembled excitation vector
    Q::AbstractMatrix{ComplexF64}    # Backscatter Q operator for this angle
    weight::Float64                 # Weight in composite objective
end

function _multiangle_config_work_bytes(
        mesh::TriMesh, rwg::RWGData, grid::SphGrid,
        angle_count::Int, matrix_free_Q::Bool,
        rcs_component::Symbol)
    basis_count = rwg.nedges
    direction_count = length(grid.w)
    triangle_count = ntriangles(mesh)
    _, quadrature_weights = tri_quad_rule(3)
    quadrature_count = length(quadrature_weights)

    bytes(::Type{T}, dimensions::Int...) where {T} =
        BigInt(sizeof(T)) * prod(BigInt(dimension) for dimension in dimensions)

    grid_bytes = bytes(Float64, 6, direction_count)
    radiation_bytes = bytes(ComplexF64, 3, direction_count, basis_count)
    radiation_bytes <= typemax(Int) ||
        throw(ArgumentError(
            "multi-angle configuration raw-work estimate overflows Int"))
    radiation_peak = grid_bytes + _radiation_vectors_work_bytes(
        triangle_count, quadrature_count, direction_count,
        Int(radiation_bytes))

    # Each angle has its own polarization matrices. Dense objectives need only
    # those of the current angle.
    polarization_count = rcs_component == :total ? 2 : 1
    polarization_bytes = bytes(ComplexF64, 3, direction_count)
    live_polarizations = polarization_count * (matrix_free_Q ? angle_count : 1)
    # The shared excitation cache keeps weights, mapped points, and areas.
    # Include the reference-coordinate rule that coexists while it is built.
    excitation_cache_peak =
        BigInt(sizeof(Ptr{Cvoid}) + sizeof(Float64)) * triangle_count +
        bytes(Vec3, triangle_count, quadrature_count) +
        BigInt(sizeof(SVector{2,Float64}) + sizeof(Float64)) *
            quadrature_count
    config_vector_bytes = bytes(AngleConfig, angle_count)
    vector_bytes = bytes(ComplexF64, basis_count)
    mask_bytes = bytes(
        UInt64, cld(direction_count, 8sizeof(UInt64)))

    shared_peak = grid_bytes + radiation_bytes +
                  live_polarizations * polarization_bytes +
                  excitation_cache_peak + config_vector_bytes
    loop_peak = if matrix_free_Q
        weight_bytes = bytes(Float64, direction_count)
        # Each primitive FarFieldQMatrix owns one product workspace and one
        # workspace for the field in every direction.
        primitive_operator_bytes =
            weight_bytes + mask_bytes + vector_bytes + polarization_bytes
        sum_operator_bytes = rcs_component == :total ?
            2vector_bytes : BigInt(0)
        per_config_bytes = vector_bytes +
            polarization_count * primitive_operator_bytes +
            sum_operator_bytes
        # direction_mask is copied into each primitive operator; the original
        # mask remains live until that angle has been installed in configs.
        shared_peak + angle_count * per_config_bytes + mask_bytes
    else
        matrix_bytes = bytes(ComplexF64, basis_count, basis_count)
        projection_bytes = bytes(
            ComplexF64, direction_count, basis_count)
        checked_mask_bytes = mask_bytes
        if rcs_component == :total
            # The two component matrices and their sum coexist during `+`.
            # During construction of the second component, its projection (or
            # checked mask) also coexists with the first component matrix.
            current_peak = max(
                2matrix_bytes + max(projection_bytes, checked_mask_bytes),
                3matrix_bytes)
            shared_peak + angle_count * vector_bytes +
                (angle_count - 1) * matrix_bytes + mask_bytes +
                current_peak
        else
            shared_peak + angle_count * (vector_bytes + matrix_bytes) +
                mask_bytes + max(projection_bytes, checked_mask_bytes)
        end
    end

    peak = max(radiation_peak, loop_peak)
    peak <= typemax(Int) ||
        throw(ArgumentError(
            "multi-angle configuration raw-work estimate overflows Int"))
    return Int(peak)
end

function _validate_multiangle_q(Q::AbstractMatrix{ComplexF64},
                                label::AbstractString)
    if Q isa FarFieldQMatrix
        size(Q.G_mat) == (3 * length(Q.weights), Q.N) ||
            throw(DimensionMismatch(
                "$label FarFieldQMatrix storage is inconsistent"))
        size(Q.pol) == (3, length(Q.weights)) ||
            throw(DimensionMismatch(
                "$label FarFieldQMatrix polarization storage is inconsistent"))
        Q.mask === nothing || length(Q.mask) == length(Q.weights) ||
            throw(DimensionMismatch(
                "$label FarFieldQMatrix mask storage is inconsistent"))
        (length(Q.work) == Q.N && length(Q.field) == size(Q.G_mat, 1)) ||
            throw(DimensionMismatch(
                "$label FarFieldQMatrix workspace is inconsistent"))
        all(isfinite, Q.G_mat) ||
            throw(ArgumentError("$label radiation vectors must be finite"))
        all(isfinite, Q.weights) ||
            throw(ArgumentError("$label quadrature weights must be finite"))
        all(isfinite, Q.pol) ||
            throw(ArgumentError("$label polarization vectors must be finite"))
    elseif Q isa SumQMatrix
        _validate_multiangle_q(Q.A, "$label first summand")
        _validate_multiangle_q(Q.B, "$label second summand")
    else
        _validate_known_matrix_entries(Q, label)
    end
    _validate_hermitian_objective_matrix(Q, label)
    return nothing
end

@inline function _multiangle_direction_and_magnitude(value::Vec3,
                                                       label::AbstractString)
    all(isfinite, value) ||
        throw(ArgumentError("$label components must be finite"))
    scale = maximum(abs, value)
    scale > 0.0 || throw(ArgumentError("$label must be nonzero"))
    scaled = value / scale
    scaled_norm = norm(scaled)
    isfinite(scaled_norm) && scaled_norm > 0.0 ||
        throw(ArgumentError("$label must have a finite, nonzero norm"))
    scale_fraction, scale_exponent = frexp(scale)
    norm_fraction, norm_exponent = frexp(scale_fraction * scaled_norm)
    return (
        direction=scaled / scaled_norm,
        fraction=norm_fraction,
        exponent=Base.checked_add(scale_exponent, norm_exponent),
    )
end

@inline function _multiangle_magnitudes_match(first, second)
    exponent_delta = first.exponent - second.exponent
    abs(exponent_delta) <= 1 || return false
    first_fraction = ldexp(first.fraction, exponent_delta)
    return isapprox(first_fraction, second.fraction; rtol=1e-10, atol=0.0)
end

function _validate_angle_config(config::AngleConfig, index::Int, N::Int)
    k_geometry = _multiangle_direction_and_magnitude(
        config.k_vec, "angle configuration $index k_vec")
    all(isfinite, config.pol) ||
        throw(ArgumentError(
            "angle configuration $index polarization components must be finite"))
    pol_scale = maximum(abs, config.pol)
    pol_scale > 0.0 ||
        throw(ArgumentError(
            "angle configuration $index polarization must be nonzero"))
    pol_scaled = config.pol / pol_scale
    pol_scaled_norm = norm(pol_scaled)
    pol_norm = pol_scale * pol_scaled_norm
    isfinite(pol_norm) &&
    isapprox(pol_norm, 1.0; rtol=1e-10, atol=1e-12) ||
        throw(ArgumentError(
            "angle configuration $index polarization must be a unit vector"))
    transverse_error =
        abs(dot(k_geometry.direction, pol_scaled / pol_scaled_norm))
    transverse_error <= 1e-10 ||
        throw(ArgumentError(
            "angle configuration $index polarization must be transverse to k_vec"))
    length(config.v) == N ||
        throw(DimensionMismatch(
            "angle configuration $index excitation length $(length(config.v)) != $N"))
    all(isfinite, config.v) ||
        throw(ArgumentError(
            "angle configuration $index excitation must contain only finite values"))
    size(config.Q) == (N, N) ||
        throw(DimensionMismatch(
            "angle configuration $index Q has size $(size(config.Q)), expected ($N, $N)"))
    _validate_multiangle_q(config.Q, "angle configuration $index Q")
    isfinite(config.weight) ||
        throw(ArgumentError(
            "angle configuration $index weight must be finite, got $(config.weight)"))
    return k_geometry
end

function _validate_multiangle_problem(
    Z_base::AbstractMatrix{ComplexF64},
    Mp::Vector{<:AbstractMatrix},
    configs::Vector{AngleConfig},
    theta0::Vector{Float64},
)
    N = size(Z_base, 1)
    N >= 1 ||
        throw(ArgumentError("multi-angle system must contain at least one unknown"))
    size(Z_base, 2) == N ||
        throw(DimensionMismatch(
            "Z_base must be square, got size $(size(Z_base))"))
    _validate_impedance_inputs(Mp, theta0, size(Z_base))
    _validate_known_matrix_entries(Z_base, "Z_base")
    @inbounds for p in eachindex(Mp)
        _validate_known_matrix_entries(Mp[p], "patch mass matrix")
    end

    first_k = _validate_angle_config(configs[1], 1, N)
    @inbounds for i in 2:length(configs)
        k_norm = _validate_angle_config(configs[i], i, N)
        _multiangle_magnitudes_match(k_norm, first_k) ||
            throw(ArgumentError(
                "angle configuration $i has a different |k_vec| from angle configuration 1"))
    end
    return N
end

function _multiangle_q_product_and_objective(
    Q::AbstractMatrix{ComplexF64},
    current::Vector{ComplexF64},
    label::AbstractString,
)
    product = Q isa Union{Matrix{ComplexF64},
                         SparseArrays.AbstractSparseMatrixCSC{ComplexF64}} ?
        _finite_matrix_vector_product(Q, current, label) :
        _assert_finite_linear_vector(
            Vector{ComplexF64}(Q * current), label)

    # The product routines above already certify the matrix application.
    # Reduce the resulting vector directly: inspecting an arbitrary matrix to
    # decide whether the scalar reduction is exceptional turns matrix-free Q
    # operators into an O(N²) operation (and may make each getindex expensive).
    objective = _finite_scaled_dot_component(
        current, product, Val(:real), 1.0, label)
    return product, objective
end

@noinline function _multiangle_linear_objective_bigfloat(
    J_angles::Vector{Float64},
    weights::Vector{Float64},
    exact_fallback_check=nothing,
)
    _run_exact_fallback_check(exact_fallback_check)
    return setprecision(
            BigFloat, _IEEE_DENSE_PRODUCT_FALLBACK_PRECISION) do
        total = zero(BigFloat)
        @inbounds for index in eachindex(J_angles, weights)
            total += BigFloat(weights[index]) * BigFloat(J_angles[index])
        end
        converted = Float64(total)
        isfinite(converted) ||
            throw(OverflowError(
                "linear multi-angle objective is outside the representable Float64 range"))
        return converted
    end
end

@noinline function _multiangle_smoothmax_objective_bigfloat(
    J_angles::Vector{Float64},
    weights::Vector{Float64},
    reference_objectives::Vector{Float64},
    smooth_beta::Float64,
    tiny::Float64,
    exact_fallback_check=nothing,
)
    _run_exact_fallback_check(exact_fallback_check)
    return setprecision(
            BigFloat, _IEEE_DENSE_PRODUCT_FALLBACK_PRECISION) do
        beta_big = BigFloat(smooth_beta)
        tiny_big = BigFloat(tiny)
        count = length(J_angles)
        z_values = Vector{BigFloat}(undef, count)
        shifts = Vector{BigFloat}(undef, count)
        zmax = BigFloat(-Inf)
        @inbounds for index in eachindex(z_values)
            objective_value = max(BigFloat(J_angles[index]), tiny_big)
            z_value = log(objective_value) -
                      log(BigFloat(reference_objectives[index]))
            z_values[index] = z_value
            zmax = max(zmax, z_value)
        end
        shiftmax = BigFloat(-Inf)
        @inbounds for index in eachindex(shifts)
            shift = beta_big * (z_values[index] - zmax) +
                    log(BigFloat(weights[index]))
            shifts[index] = shift
            shiftmax = max(shiftmax, shift)
        end
        denominator = zero(BigFloat)
        @inbounds for shift in shifts
            denominator += exp(shift - shiftmax)
        end
        value = Float64(
            zmax + (shiftmax + log(denominator)) / beta_big)
        isfinite(value) ||
            throw(OverflowError(
                "smoothmax_log multi-angle objective is outside the " *
                "representable Float64 range"))
        scales = Vector{Float64}(undef, count)
        @inbounds for index in eachindex(scales)
            if J_angles[index] <= 0.0
                scales[index] = 0.0
            else
                scale = exp(shifts[index] - shiftmax) /
                        (denominator * BigFloat(J_angles[index]))
                scales[index] = Float64(scale)
                isfinite(scales[index]) ||
                    throw(OverflowError(
                        "smoothmax_log derivative scale $index is outside " *
                        "the representable Float64 range"))
            end
        end
        return value, scales
    end
end

@noinline function _multiangle_sum_log_objective_bigfloat(
    J_angles::Vector{Float64},
    weights::Vector{Float64},
    reference_objectives::Vector{Float64},
    tiny::Float64,
    exact_fallback_check=nothing,
)
    _run_exact_fallback_check(exact_fallback_check)
    return setprecision(
            BigFloat, _IEEE_DENSE_PRODUCT_FALLBACK_PRECISION) do
        total = zero(BigFloat)
        scales = Vector{Float64}(undef, length(J_angles))
        @inbounds for index in eachindex(
            J_angles, weights, reference_objectives)
            objective_value = BigFloat(max(J_angles[index], tiny))
            reference_value = BigFloat(reference_objectives[index])
            total += BigFloat(weights[index]) *
                     (log(objective_value) - log(reference_value))
            if J_angles[index] <= 0.0
                scales[index] = 0.0
            else
                exact_scale = BigFloat(weights[index]) /
                              BigFloat(J_angles[index])
                scales[index] = Float64(exact_scale)
                (isfinite(scales[index]) &&
                 (!iszero(scales[index]) || iszero(exact_scale))) ||
                    throw(OverflowError(
                        "sum_log derivative scale $index is outside " *
                        "the representable Float64 range"))
            end
        end
        converted = Float64(total)
        isfinite(converted) ||
            throw(OverflowError(
                "sum_log multi-angle objective is outside the representable Float64 range"))
        return converted, scales
    end
end

@noinline function _multiangle_gradient_bigfloat(
    Mp::Vector{<:AbstractMatrix},
    I_all::Vector{Vector{ComplexF64}},
    lambda_all::Vector{Vector{ComplexF64}},
    objective_scales::Vector{Float64},
    reactive::Bool,
    exact_fallback_check=nothing,
)
    _run_exact_fallback_check(exact_fallback_check)
    parameter_count = length(Mp)
    # A weighted bilinear term has four Float64 factors. Keep the original
    # products until the complete angle reduction has been weighted/combined.
    return setprecision(
            BigFloat, _IEEE_SCALED_BILINEAR_FALLBACK_PRECISION) do
        gradient = Vector{Float64}(undef, parameter_count)
        component = reactive ? Val(:imag) : Val(:real)
        @inbounds for parameter in eachindex(gradient, Mp)
            total = zero(BigFloat)
            for angle in eachindex(I_all, lambda_all, objective_scales)
                scale = BigFloat(objective_scales[angle])
                iszero(scale) && continue
                bilinear = _accumulate_bilinear_component_bigfloat(
                    lambda_all[angle], Mp[parameter], I_all[angle], component)
                total += (reactive ? -2 : 2) * scale * bilinear
            end
            gradient[parameter] = Float64(total)
            isfinite(gradient[parameter]) ||
                throw(OverflowError(
                    "multi-angle objective gradient at parameter $parameter " *
                    "is outside the representable Float64 range"))
        end
        return gradient
    end
end

function _multiangle_gradient_requires_exact(Mp, currents, adjoints, scales)
    _ieee_bilinear_values_require_fallback(scales, Float64) && return true
    for values in currents
        _ieee_bilinear_values_require_fallback(values, Float64) && return true
    end
    for values in adjoints
        _ieee_bilinear_values_require_fallback(values, Float64) && return true
    end
    return any(matrix -> _ieee_bilinear_matrix_requires_fallback(matrix, Float64), Mp)
end

function _multiangle_gradient_add!(total::Vector{Float64}, scale::Float64,
                                  contribution::Vector{Float64})
    # The optimizer's line-search closure captures/reassigns its gradient.
    # Keep the elementwise reduction in a typed kernel to avoid boxing it.
    @inbounds for parameter in eachindex(total, contribution)
        term = scale * contribution[parameter]
        combined = total[parameter] + term
        (!isfinite(combined) ||
         _scaled_sum_requires_exact(total[parameter], term, combined)) && return false
        total[parameter] = combined
    end
    return true
end

@inline function _multiangle_log_ratio(value::Float64, reference::Float64)
    # Subtraction is exact for a factor-of-two interval. Retain the
    # difference when both logarithms round to the same Float64.
    if value <= 2reference && reference <= 2value
        return log1p((value - reference) / reference)
    end
    return log(value) - log(reference)
end

function _multiangle_objective_scales(J_angles::Vector{Float64},
                                      weights::Vector{Float64},
                                      objective::Symbol,
                                      reference_objectives::Vector{Float64},
                                      smooth_beta::Float64;
                                      exact_fallback_check=nothing)
    M = length(J_angles)
    M >= 1 ||
        throw(ArgumentError("multi-angle objective requires at least one angle"))
    length(weights) == M ||
        error("weights length $(length(weights)) does not match objective length $M")
    length(reference_objectives) == M ||
        error("reference_objectives length $(length(reference_objectives)) does not match objective length $M")
    @inbounds for i in 1:M
        isfinite(J_angles[i]) ||
            error("per-angle objective contains a non-finite value at index $i")
        isfinite(weights[i]) ||
            error("objective weight $i must be finite, got $(weights[i])")
        (isfinite(reference_objectives[i]) && reference_objectives[i] > 0.0) ||
            error(
                "reference objective $i must be finite and positive, got $(reference_objectives[i])")
    end

    # A positive floor keeps log objectives defined when numerical roundoff
    # produces a zero or slightly negative quadratic form. Use the least
    # positive Float64 so every positive representable objective keeps its own
    # logarithm and derivative.
    tiny = nextfloat(0.0)
    scales = Vector{Float64}(undef, M)

    if objective == :linear
        copyto!(scales, weights)
        value = dot(weights, J_angles)
        needs_fallback = !isfinite(value) ||
            _ieee_dot_component_requires_fallback(
                weights, J_angles, Val(:real), value, Float64)
        needs_fallback &&
            (value = _multiangle_linear_objective_bigfloat(
                J_angles, weights, exact_fallback_check))
        return value, scales
    elseif objective == :sum_log
        value = 0.0
        magnitude = 0.0
        @inbounds for i in 1:M
            wi = weights[i]
            wi >= 0.0 ||
                error("sum_log objective weight $i must be nonnegative, got $wi")
            Ji = max(J_angles[i], tiny)
            log_ratio = _multiangle_log_ratio(Ji, reference_objectives[i])
            term = wi * log_ratio
            value += term
            magnitude += abs(term)
            scales[i] = J_angles[i] <= 0.0 ? 0.0 : wi / Ji
        end
        needs_fallback = _ieee_product_component_is_suspicious(
                value, magnitude, _ieee_product_error_factor(Float64, 1, M)) ||
            _ieee_bilinear_values_require_fallback(weights, Float64) ||
            _ieee_bilinear_values_require_fallback(J_angles, Float64) ||
            _ieee_bilinear_values_require_fallback(
                reference_objectives, Float64) ||
            any(!isfinite, scales)
        needs_fallback || @inbounds for i in 1:M
            log_ratio = _multiangle_log_ratio(max(J_angles[i], tiny), reference_objectives[i])
            if _ieee_dense_extreme_factor(log_ratio, Float64)
                needs_fallback = true
                break
            end
        end
        needs_fallback &&
            ((value, scales) = _multiangle_sum_log_objective_bigfloat(
                J_angles, weights, reference_objectives, tiny,
                exact_fallback_check))
        all(isfinite, scales) ||
            error("sum_log derivative scales overflowed")
        return value, scales
    elseif objective == :smoothmax_log
        (isfinite(smooth_beta) && smooth_beta > 0.0) ||
            throw(ArgumentError(
                "smooth_beta must be finite and positive, got $smooth_beta"))

        # Stabilize around max(z), before multiplying by beta. This avoids the
        # `Inf - Inf` failure of the conventional beta*z log-sum-exp formula
        # for large but finite beta, while preserving weight ratios for ties.
        zmax = -Inf
        @inbounds for i in 1:M
            weights[i] > 0.0 ||
                error(
                    "smoothmax_log objective weight $i must be positive, got $(weights[i])")
            Ji = max(J_angles[i], tiny)
            zi = _multiangle_log_ratio(Ji, reference_objectives[i])
            zmax = max(zmax, zi)
        end

        shiftmax = -Inf
        @inbounds for i in 1:M
            Ji = max(J_angles[i], tiny)
            zi = _multiangle_log_ratio(Ji, reference_objectives[i])
            shift = smooth_beta * (zi - zmax) + log(weights[i])
            shiftmax = max(shiftmax, shift)
        end

        denom = 0.0
        @inbounds for i in 1:M
            Ji = max(J_angles[i], tiny)
            zi = _multiangle_log_ratio(Ji, reference_objectives[i])
            shift = smooth_beta * (zi - zmax) + log(weights[i])
            denom += exp(shift - shiftmax)
        end

        log_denom = log(denom)
        correction = shiftmax + log_denom
        value = zmax + correction / smooth_beta
        @inbounds for i in 1:M
            Ji = max(J_angles[i], tiny)
            zi = _multiangle_log_ratio(Ji, reference_objectives[i])
            shift = smooth_beta * (zi - zmax) + log(weights[i])
            scales[i] = J_angles[i] <= 0.0 ? 0.0 :
                exp(shift - shiftmax) / (denom * Ji)
        end
        needs_fallback =
            # A sharp maximum can amplify roundoff in the difference
            # between two log ratios into a different active angle.
            smooth_beta * eps(Float64) > sqrt(eps(Float64)) ||
            # A nearly unit denominator loses small positive terms. For
            # normalized weights the shift and log can also nearly cancel
            # before dividing by a small beta.
            (M > 1 && denom - 1 < sqrt(eps(Float64))) ||
            abs(correction) < sqrt(eps(Float64)) * (abs(shiftmax) + log_denom) ||
            _scaled_component_sum_requires_exact(zmax, correction / smooth_beta, value) ||
            _ieee_dense_extreme_factor(smooth_beta, Float64) ||
            any(value -> _ieee_dense_extreme_factor(value, Float64), weights) ||
            any(value -> _ieee_dense_extreme_factor(value, Float64), J_angles) ||
            any(value -> _ieee_dense_extreme_factor(value, Float64),
                reference_objectives) ||
            ((iszero(correction) || abs(correction) < floatmin(Float64)) &&
             (!iszero(shiftmax) || denom != 1.0))
        needs_fallback && return _multiangle_smoothmax_objective_bigfloat(
            J_angles, weights, reference_objectives, smooth_beta, tiny,
            exact_fallback_check)
        (isfinite(value) && all(isfinite, scales)) ||
            error("smoothmax_log objective or derivative scales overflowed")
        return value, scales
    else
        error("Unknown multi-angle objective: $objective (expected :linear, :sum_log, or :smoothmax_log)")
    end
end

@inline function _multiangle_objective_stagnated(
        current::Float64, previous::Float64)
    # Compare in a shared scale.  An absolute denominator floor makes every
    # representable objective below that floor appear unchanged, even after a
    # large relative improvement.
    iszero(previous) && return iszero(current)
    scale = max(abs(current), abs(previous))
    scaled_current = current / scale
    scaled_previous = previous / scale
    return abs(scaled_current - scaled_previous) <
           1e-3 * abs(scaled_previous)
end

# The references only add a constant to a logarithmic objective, so its size has
# no meaning. A change of every power by 0.1 % changes it by the values below.
function _multiangle_objective_stagnated(
        current::Float64, previous::Float64, objective::Symbol,
        weights::Vector{Float64})
    objective == :sum_log && return abs(current - previous) <
        sum(weight -> 1e-3 * weight, weights)
    objective == :smoothmax_log && return abs(current - previous) < 1e-3
    return _multiangle_objective_stagnated(current, previous)
end

function _default_transverse_pol(khat::Vec3)
    ref = abs(khat[1]) < 0.9 ? Vec3(1.0, 0.0, 0.0) : Vec3(0.0, 1.0, 0.0)
    p = ref - dot(ref, khat) * khat
    return p / norm(p)
end

function _transverse_unit_pol(khat::Vec3, pol::Vec3)
    pol_direction = _multiangle_direction_and_magnitude(
        pol, "incident polarization").direction
    p = pol_direction - dot(pol_direction, khat) * khat
    p_scale = maximum(abs, p)
    p_scale > 0.0 ||
        error("Incident polarization must have a nonzero transverse component.")
    p_scaled = p / p_scale
    scaled_norm = norm(p_scaled)
    transverse_norm = p_scale * scaled_norm
    (isfinite(transverse_norm) && transverse_norm > 1e-12) ||
        error("Incident polarization must have a nonzero transverse component.")
    return p_scaled / scaled_norm
end

# k̂ = (sinθ cosφ, sinθ sinφ, cosθ)
function _incidence_direction(angle::NamedTuple)
    θ = Float64(angle.theta_inc)
    φ = Float64(angle.phi_inc)
    return Vec3(sin(θ) * cos(φ), sin(θ) * sin(φ), cos(θ))
end

# The directions of the grid that lie in the backscatter cone of any angle. The
# others have no part in the objectives.
function _backscatter_grid(
        grid::SphGrid, angles::Vector{<:NamedTuple}, backscatter_cone::Float64)
    active = falses(length(grid.w))
    for (angle_index, angle) in enumerate(angles)
        mask = direction_mask(
            grid, -_incidence_direction(angle);
            half_angle=backscatter_cone * π / 180)
        any(mask) || throw(ArgumentError(
            "the backscatter cone of incidence angle $angle_index holds no " *
            "direction of the grid; use a finer grid or a backscatter_cone " *
            "above $backscatter_cone degrees"))
        active .|= mask
    end
    return SphGrid(grid.rhat[:, active], grid.theta[active],
                   grid.phi[active], grid.w[active])
end

"""
    build_multiangle_configs(mesh, rwg, k, angles;
                             grid, backscatter_cone=15.0,
                             matrix_free_Q=false, rcs_component=:copol,
                             max_work_bytes=Sys.free_memory())

Build `AngleConfig` entries for multi-angle monostatic RCS optimization.

# Arguments
- `mesh`, `rwg`: mesh and RWG basis data
- `k`: wavenumber (rad/m)
- `angles`: vector of named tuples, each with fields:
  - `theta_inc`: polar angle of incidence (radians, from +z)
  - `phi_inc`: azimuthal angle of incidence (radians, from +x)
  - `pol`: polarization unit vector (Vec3)
  - `weight`: weight in objective (default 1.0)
- `grid`: `SphGrid` for far-field evaluation (shared across all angles). Only its
  directions inside the backscatter cones take time and memory
- `backscatter_cone`: half-angle in degrees for backscatter mask (default 15°).
  The cone of every angle must hold at least one direction of the grid
- `matrix_free_Q`: if true, store a matrix-free far-field objective operator
- `rcs_component`: `:copol` for the field component along the incident
  polarization, `:crosspol` for the component across it, or `:total` for the sum
  of both. `pol_copolar` carries the two directions from the backscatter
  direction to the rest of the cone
- `max_work_bytes`: positive ceiling for simultaneously live raw array payload
  owned by this build, including shared radiation data, excitation quadrature,
  returned configurations, and dense-Q construction workspace

# Returns
Vector of `AngleConfig`, one per incidence angle.
"""
function build_multiangle_configs(mesh::TriMesh, rwg::RWGData, k::Float64,
                                   angles::Vector{<:NamedTuple};
                                   grid::SphGrid,
                                   backscatter_cone::Float64=15.0,
                                   matrix_free_Q::Bool=false,
                                   rcs_component::Symbol=:copol,
                                   max_work_bytes::Integer=
                                       _default_max_dense_payload_bytes())
    _validate_mesh_rwg_pair(mesh, rwg)
    (isfinite(k) && k > 0.0) ||
        throw(ArgumentError(
            "multi-angle wavenumber must be finite and positive, got $k"))
    isempty(angles) &&
        throw(ArgumentError(
            "build_multiangle_configs requires at least one incidence angle"))
    (isfinite(backscatter_cone) && 0.0 <= backscatter_cone <= 180.0) ||
        throw(ArgumentError(
            "backscatter_cone must be finite and lie in [0, 180] degrees, got $backscatter_cone"))
    rcs_component in (:copol, :crosspol, :total) ||
        throw(ArgumentError(
            "rcs_component must be :copol, :crosspol, or :total"))
    work_limit = _validated_resource_limit(
        "max_work_bytes", max_work_bytes)
    _validate_sph_grid(grid)

    for (i, ang) in enumerate(angles)
        hasproperty(ang, :theta_inc) ||
            throw(ArgumentError("incidence angle $i is missing theta_inc"))
        hasproperty(ang, :phi_inc) ||
            throw(ArgumentError("incidence angle $i is missing phi_inc"))
        θ_i = ang.theta_inc
        φ_i = ang.phi_inc
        θ_i isa Real && isfinite(θ_i) && 0.0 <= θ_i <= π ||
            throw(ArgumentError(
                "incidence angle $i theta_inc must be finite and lie in [0, π], got $θ_i"))
        φ_i isa Real && isfinite(φ_i) ||
            throw(ArgumentError(
                "incidence angle $i phi_inc must be finite, got $φ_i"))
        if hasproperty(ang, :pol)
            pol = try
                Vec3(ang.pol)
            catch err
                throw(ArgumentError(
                    "incidence angle $i pol must be convertible to Vec3: $(sprint(showerror, err))"))
            end
            all(isfinite, pol) ||
                throw(ArgumentError(
                    "incidence angle $i pol components must be finite"))
        end
        if hasproperty(ang, :weight)
            weight = ang.weight
            weight isa Real && isfinite(weight) ||
                throw(ArgumentError(
                    "incidence angle $i weight must be a finite real number, got $weight"))
        end
    end

    cone_grid = _backscatter_grid(grid, angles, backscatter_cone)
    required_work_bytes = _multiangle_config_work_bytes(
        mesh, rwg, cone_grid, length(angles), matrix_free_Q, rcs_component)
    _enforce_payload_limit(
        required_work_bytes, work_limit,
        "multi-angle configuration output and workspace", "max_work_bytes")

    eta0 = 376.730313668
    G_mat = radiation_vectors(
        mesh, rwg, cone_grid, k; eta0=eta0, max_output_bytes=work_limit,
        max_work_bytes=work_limit, max_terms=typemax(Int))

    configs = Vector{AngleConfig}(undef, length(angles))
    # Every angle uses the same mesh and quadrature order.  Retain one cache
    # across the batch instead of rebuilding all mapped triangle points for
    # each plane wave.
    quad_cache = ExcitationQuadCache(mesh)
    for (angle_index, ang) in enumerate(angles)
        khat = _incidence_direction(ang)
        k_vec = k * khat

        # Backscatter direction = -k̂
        bs_dir = -khat

        # Excitation
        pw_pol_raw =
            hasproperty(ang, :pol) ? Vec3(ang.pol) :
            _default_transverse_pol(khat)
        pw_pol = _transverse_unit_pol(khat, pw_pol_raw)
        E0 = 1.0
        v = assemble_excitation(
            mesh, rwg, PlaneWaveExcitation(k_vec, E0, pw_pol);
            quad_cache=quad_cache)

        # Q matrix targeting backscatter direction
        mask = direction_mask(
            cone_grid, bs_dir; half_angle=backscatter_cone * π / 180)

        # The total option matches bistatic_rcs, which sums both tangential
        # far-field components.
        component(vector) = (matrix_free_Q ? build_Q_operator : build_Q)(
            G_mat, cone_grid, pol_copolar(cone_grid, bs_dir, vector); mask=mask)
        Q = if rcs_component == :copol
            component(pw_pol)
        elseif rcs_component == :crosspol
            component(cross(bs_dir, pw_pol))
        elseif matrix_free_Q
            sum_q_matrix(component(pw_pol), component(cross(bs_dir, pw_pol)))
        else
            component(pw_pol) + component(cross(bs_dir, pw_pol))
        end

        w = hasproperty(ang, :weight) ? Float64(ang.weight) : 1.0

        configs[angle_index] = AngleConfig(k_vec, pw_pol, v, Q, w)
    end

    return configs
end

"""
    optimize_multiangle_rcs(Z_base, Mp, configs, theta0; kwargs...)

Minimize total weighted backscatter RCS over multiple incidence angles
using projected L-BFGS.

Supports any `AbstractMatrix{ComplexF64}` as base operator (MLFMA, ACA, dense).
Uses `ImpedanceLoadedOperator` internally to build Z(θ) = Z_base + Z_imp(θ).

# Arguments
- `Z_base`: base EFIE operator (MLFMAOperator, ACAOperator, or dense Matrix)
- `Mp`: vector of sparse patch mass matrices
- `configs`: vector of `AngleConfig` from `build_multiangle_configs`
- `theta0`: initial impedance parameter vector

# Keyword arguments
- `maxiter`, `m_lbfgs`: L-BFGS parameters
- `tol`: gradient norm that ends the run, chosen as in `optimize_lbfgs` by default
- `alpha0`: factor of the gradient in steps without curvature information,
  chosen as in `optimize_lbfgs` by default
- `reactive`: impedance mode (false=resistive, true=reactive)
- `lb`, `ub`: box constraints on θ
- `preconditioner`: fixed `AbstractPreconditionerData` for GMRES
- `preconditioner_builder`: optional function `theta -> preconditioner` for
  matrix-free optimization with design-dependent preconditioners
  (cached only for exactly unchanged `theta`)
- `trial_preconditioner_mode`: `:rebuild` rebuilds the design-dependent
  preconditioner for every line-search trial; `:current` reuses the current
  accepted-iterate preconditioner for exploratory trial solves; and
  `:current_then_rebuild` retries a failed current-preconditioner trial with a
  rebuilt trial preconditioner before rejecting the step
- `gmres_precond_side`: `:left` or `:right` preconditioner application side
- `fallback_to_steepest`: retry projected steepest descent after a failed
  L-BFGS line search before stopping
- `lbfgs_line_search_maxiter`, `steepest_line_search_maxiter`: maximum Armijo
  backtracking trials for L-BFGS and fallback steepest directions
- `gmres_tol`, `gmres_maxiter`, `gmres_memory`: GMRES parameters
- `check_gmres_true_residual`: verify true physical residuals for GMRES solves
- `gmres_true_residual_factor`: allowed true-residual multiple of `gmres_tol`
- `objective`: `:linear` for Σw_aJ_a, `:sum_log` for Σw_a log(J_a/J_ref,a),
  or `:smoothmax_log` for a smooth worst-angle normalized log objective
- `reference_objectives`: positive per-angle reference values for normalized
  objectives, such as values computed for a PEC reference
- `smooth_beta`: sharpness parameter for `:smoothmax_log`
- `max_workspace_bytes`: aggregate raw-payload ceiling for the dense
  optimizer's matrices, accepted/trial factors and pivots, per-angle fields,
  objective buffers, parameter work vectors, and conditional exact path
- `verbose`: print progress

# Returns
`(theta_opt, trace)` where trace records evaluated accepted states as
`(iter, J, gnorm, n_fwd, n_adj)`. The final record always represents
`theta_opt`; after the last permitted update, this can produce `maxiter + 1`
records. `gnorm` is the box-projected gradient norm. Every `AngleConfig.Q`
must be Hermitian.

The run ends when `gnorm` reaches `tol`, after `maxiter` steps, when no step
improves the objective, or when ten steps have changed the RCS by less than 0.1 %:
the value of the `:linear` objective, or the power ratio inside the logarithm of
the other two.
"""
function optimize_multiangle_rcs(Z_base::AbstractMatrix{ComplexF64},
                                  Mp::Vector{<:AbstractMatrix},
                                  configs::Vector{AngleConfig},
                                  theta0::Vector{Float64};
                                  maxiter::Int=100,
                                  tol::Union{Nothing,Float64}=nothing,
                                  m_lbfgs::Int=10,
                                  alpha0::Union{Nothing,Float64}=nothing,
                                  verbose::Bool=true,
                                  reactive::Bool=false,
                                  lb=nothing,
                                  ub=nothing,
                                  preconditioner::Union{Nothing, AbstractPreconditionerData}=nothing,
                                  preconditioner_builder=nothing,
                                  trial_preconditioner_mode::Symbol=:rebuild,
                                  gmres_precond_side::Symbol=:left,
                                  fallback_to_steepest::Bool=true,
                                  lbfgs_line_search_maxiter::Int=20,
                                  steepest_line_search_maxiter::Int=20,
                                  gmres_tol::Float64=1e-6,
                                  gmres_maxiter::Int=300,
                                  gmres_memory::Int=20,
                                  check_gmres_true_residual::Bool=true,
                                  gmres_true_residual_factor::Float64=100.0,
                                  objective::Symbol=:linear,
                                  reference_objectives::Union{Nothing, Vector{Float64}}=nothing,
                                  smooth_beta::Float64=8.0,
                                  max_workspace_bytes::Integer=
                                      _default_max_dense_payload_bytes())
    M = length(configs)    # number of angles
    P = length(theta0)     # number of design parameters
    M >= 1 ||
        throw(ArgumentError("optimize_multiangle_rcs requires at least one angle configuration"))
    P >= 1 ||
        throw(ArgumentError("optimize_multiangle_rcs requires at least one design parameter"))
    maxiter >= 0 ||
        throw(ArgumentError("maxiter must be nonnegative, got $maxiter"))
    evaluation_limit = _optimizer_evaluation_limit(maxiter)
    _validate_gradient_tolerance(tol)
    m_lbfgs >= 0 ||
        throw(ArgumentError("m_lbfgs must be nonnegative, got $m_lbfgs"))
    _validate_step_scale(alpha0)
    objective in (:linear, :sum_log, :smoothmax_log) ||
        throw(ArgumentError(
            "Unknown multi-angle objective: $objective (expected :linear, :sum_log, or :smoothmax_log)"))
    trial_preconditioner_mode in (:rebuild, :current, :current_then_rebuild) ||
        throw(ArgumentError(
            "trial_preconditioner_mode must be :rebuild, :current, or :current_then_rebuild"))
    lbfgs_line_search_maxiter > 0 ||
        throw(ArgumentError("lbfgs_line_search_maxiter must be positive"))
    steepest_line_search_maxiter > 0 ||
        throw(ArgumentError("steepest_line_search_maxiter must be positive"))
    _validate_optimizer_bounds(lb, ub, P)
    _validate_multiangle_problem(Z_base, Mp, configs, theta0)

    # Use dense LU when Z_base is a dense Matrix for exact solves;
    # fall back to GMRES for matrix-free operators (MLFMA, ACA)
    use_dense_lu = Z_base isa Matrix{ComplexF64}
    solver = use_dense_lu ? :direct : :gmres
    workspace_limit = _validated_resource_limit(
        "max_workspace_bytes", max_workspace_bytes)
    exact_workspace_bytes = 0
    if use_dense_lu
        system_size = size(Z_base, 1)
        twice_angle_count = _checked_optimizer_count(
            2, M, "multi-angle workspace")
        thrice_angle_count = _checked_optimizer_count(
            3, M, "multi-angle workspace")
        five_angle_count = _checked_optimizer_count(
            5, M, "multi-angle workspace")
        history_parameter_vectors, history_float_count =
            _optimizer_history_payload_counts(maxiter, m_lbfgs)
        iteration_parameter_vectors = _checked_optimizer_count_add(
            6, history_parameter_vectors, "multi-angle workspace")
        iteration_float_count = _checked_optimizer_count_add(
            five_angle_count, history_float_count,
            "multi-angle workspace")
        workspace_bytes = if iszero(evaluation_limit)
            _optimizer_raw_work_bytes(
                system_size,
                P;
                matrix_count=1,
                complex_vector_count=0,
                parameter_vector_count=3,
                additional_float_count=twice_angle_count,
                label="multi-angle setup workspace",
            )
        else
            _optimizer_raw_work_bytes(
                system_size,
                P;
                matrix_count=3,
                complex_vector_count=_checked_optimizer_count_add(
                    thrice_angle_count, 4, "multi-angle workspace"),
                parameter_vector_count=iteration_parameter_vectors,
                integer_vector_count=2,
                additional_float_count=iteration_float_count,
                label="multi-angle dense direct workspace",
            )
        end
        _enforce_payload_limit(
            workspace_bytes, workspace_limit,
            "multi-angle aggregate workspace", "max_workspace_bytes")
        if !iszero(evaluation_limit)
            exact_workspace_bytes = _optimizer_exact_direct_work_bytes(
                system_size,
                P;
                ieee_matrix_count=4,
                ieee_vector_count=_checked_optimizer_count_add(
                    thrice_angle_count, 5, "multi-angle workspace"),
                integer_vector_count=4,
                parameter_vector_count=iteration_parameter_vectors,
                additional_float_count=iteration_float_count,
                additional_exact_matrix_count=1,
                label="multi-angle exact direct workspace",
            )
        end
    end
    enforce_exact_workspace = () -> _enforce_payload_limit(
        exact_workspace_bytes,
        workspace_limit,
        "multi-angle exact direct workspace",
        "max_workspace_bytes",
    )
    exact_fallback_check = use_dense_lu ?
        enforce_exact_workspace : nothing
    if !use_dense_lu
        _validate_gmres_options(
            gmres_tol, gmres_maxiter, gmres_memory, gmres_precond_side)
        if check_gmres_true_residual
            (isfinite(gmres_true_residual_factor) &&
             gmres_true_residual_factor > 0.0) ||
                throw(ArgumentError(
                    "gmres_true_residual_factor must be finite and positive, got $gmres_true_residual_factor"))
        end
    end

    theta = copy(theta0)
    function project!(x)
        @inbounds for p in eachindex(x)
            lb === nothing ||
                (x[p] = max(x[p], _optimizer_bound_value(lb, p)))
            ub === nothing ||
                (x[p] = min(x[p], _optimizer_bound_value(ub, p)))
        end
        return x
    end
    project!(theta)

    weights = [cfg.weight for cfg in configs]
    refs = reference_objectives === nothing ? ones(Float64, M) : copy(reference_objectives)
    length(refs) == M ||
        throw(DimensionMismatch(
            "reference_objectives length $(length(refs)) must match angle count $M"))
    @inbounds for i in 1:M
        isfinite(refs[i]) && refs[i] > 0.0 ||
            throw(ArgumentError(
                "reference objective $i must be finite and positive, got $(refs[i])"))
        if objective == :sum_log
            weights[i] >= 0.0 ||
                throw(ArgumentError(
                    "sum_log objective weight $i must be nonnegative, got $(weights[i])"))
        elseif objective == :smoothmax_log
            weights[i] > 0.0 ||
                throw(ArgumentError(
                    "smoothmax_log objective weight $i must be positive, got $(weights[i])"))
        end
    end
    if objective == :smoothmax_log
        (isfinite(smooth_beta) && smooth_beta > 0.0) ||
            throw(ArgumentError(
                "smooth_beta must be finite and positive, got $smooth_beta"))
    end

    if verbose
        println("Multi-angle RCS optimization: $M angles, $P parameters, solver=$solver, objective=$objective")
        if !use_dense_lu && preconditioner_builder !== nothing
            println("  GMRES preconditioner rebuilt when theta changes")
            if trial_preconditioner_mode == :current
                println("  line-search trials reuse the current accepted-iterate preconditioner")
            elseif trial_preconditioner_mode == :current_then_rebuild
                println("  line-search trials try the current preconditioner, then rebuild on solve failure")
            end
        elseif !use_dense_lu && preconditioner !== nothing
            println("  GMRES preconditioned")
        end
    end

    cached_preconditioner_theta = Vector{Float64}(undef, 0)
    cached_preconditioner = Ref{Union{Nothing, AbstractPreconditionerData}}(nothing)

    function active_preconditioner(theta_current::Vector{Float64})
        if use_dense_lu || preconditioner_builder === nothing
            return preconditioner
        end
        if cached_preconditioner[] !== nothing &&
           length(cached_preconditioner_theta) == length(theta_current) &&
           cached_preconditioner_theta == theta_current
            return cached_preconditioner[]
        end
        P_current = preconditioner_builder(theta_current)
        P_current isa AbstractPreconditionerData ||
            error("preconditioner_builder must return an AbstractPreconditionerData")
        resize!(cached_preconditioner_theta, length(theta_current))
        copyto!(cached_preconditioner_theta, theta_current)
        cached_preconditioner[] = P_current
        return P_current
    end

    # L-BFGS history
    s_list = Vector{Vector{Float64}}()
    y_list = Vector{Vector{Float64}}()
    trace = Vector{NamedTuple{(:iter, :J, :gnorm, :n_fwd, :n_adj), Tuple{Int,Float64,Float64,Int,Int}}}()

    # Solve counters — track every forward and adjoint solve including line search
    n_fwd_solves = 0
    n_adj_solves = 0

    theta_old = copy(theta)
    g_old = zeros(P)

    # Pre-allocate Z buffer for in-place assembly (dense LU path)
    Z_buf = use_dense_lu ? Matrix{ComplexF64}(undef, size(Z_base)...) : Matrix{ComplexF64}(undef, 0, 0)

    for iter in 1:evaluation_limit
        # ── 1. Build system matrix Z(θ) ──────────────────────────
        if use_dense_lu
            assemble_full_Z!(Z_buf, Z_base, Mp, theta; reactive=reactive)
            Z_full = Z_buf
            Z_factor = _factor_dense_linear_system(
                Z_full, ComplexF64,
                "multi-angle direct factorization";
                exact_fallback_check=enforce_exact_workspace)
        else
            Z_full = ImpedanceLoadedOperator(Z_base, Mp, theta, reactive)
            Z_factor = nothing
        end
        P_iter = active_preconditioner(theta)

        # ── 2. Forward solves: I_a = Z(θ)⁻¹ v_a ────────────────
        I_all = Vector{Vector{ComplexF64}}(undef, M)
        for a in 1:M
            I_all[a] = if use_dense_lu
                _solve_factored_linear_system(
                    Z_factor, Z_full, configs[a].v,
                    "multi-angle direct forward solution";
                    exact_fallback_check=enforce_exact_workspace)
            else
                solve_forward(Z_full, configs[a].v;
                              solver=solver,
                              preconditioner=P_iter,
                              gmres_precond_side=gmres_precond_side,
                              gmres_tol=gmres_tol,
                              gmres_maxiter=gmres_maxiter,
                              gmres_memory=gmres_memory,
                              check_true_residual=check_gmres_true_residual,
                              true_residual_factor=gmres_true_residual_factor)
            end
            n_fwd_solves += 1
        end

        # ── 3. Objective and scalarization weights ───────────────
        QI_all = Vector{Vector{ComplexF64}}(undef, M)
        J_angles = zeros(Float64, M)
        for a in 1:M
            QI_all[a], J_angles[a] = _multiangle_q_product_and_objective(
                configs[a].Q, I_all[a], "multi-angle Q product")
        end
        J_val, objective_scales = _multiangle_objective_scales(
            J_angles, weights, objective, refs, smooth_beta;
            exact_fallback_check=exact_fallback_check)

        # ── 4. Adjoint solves: Z(θ)† λ_a = Q_a I_a ────────────
        lambda_all = Vector{Vector{ComplexF64}}(undef, M)
        for a in 1:M
            rhs_a = QI_all[a]
            lambda_all[a] = if use_dense_lu
                adjoint_Z = adjoint(Z_full)
                _solve_factored_linear_system(
                    adjoint(Z_factor), adjoint_Z,
                    rhs_a,
                    "multi-angle direct adjoint solution";
                    exact_fallback_check=enforce_exact_workspace)
            else
                solve_adjoint_rhs(Z_full, rhs_a;
                                  solver=solver,
                                  preconditioner=P_iter,
                                  gmres_precond_side=gmres_precond_side,
                                  gmres_tol=gmres_tol,
                                  gmres_maxiter=gmres_maxiter,
                                  gmres_memory=gmres_memory,
                                  check_true_residual=check_gmres_true_residual,
                                  true_residual_factor=gmres_true_residual_factor)
            end
            n_adj_solves += 1
        end

        # ── 5. Gradient: g[p] = Σ_a scalar_a · ∂J_a/∂θ_p ───────
        g = zeros(P)
        gradient_finite = !_multiangle_gradient_requires_exact(
            Mp, I_all, lambda_all, objective_scales)
        for a in 1:M
            gradient_finite || break
            g_a = gradient_impedance(Mp, I_all[a], lambda_all[a]; reactive=reactive)
            if _ieee_bilinear_values_require_fallback(g_a, Float64)
                gradient_finite = false
                break
            end
            gradient_finite = _multiangle_gradient_add!(g, objective_scales[a], g_a)
        end
        if !gradient_finite
            g = _multiangle_gradient_bigfloat(
                Mp, I_all, lambda_all, objective_scales, reactive,
                exact_fallback_check)
        end
        _assert_finite_optimizer_vector(g, "multi-angle objective gradient")
        gnorm = _optimizer_projected_gradient_norm(g, theta, lb, ub)
        isfinite(gnorm) ||
            error(
                "multi-angle projected gradient norm is non-finite at iteration $iter")

        push!(trace, (iter=iter, J=J_val, gnorm=gnorm, n_fwd=n_fwd_solves, n_adj=n_adj_solves))
        if verbose
            println("  iter=$iter  J=$(round(J_val, sigdigits=6))  |g|=$(round(gnorm, sigdigits=4))  solves(fwd=$n_fwd_solves, adj=$n_adj_solves)")
        end

        iter > maxiter && break

        if gnorm <= _optimizer_gradient_tolerance(tol, trace)
            verbose && println("Converged at iteration $iter (projected gradient <= tol)")
            break
        end

        # Stop when the objective-change criterion is met over ten iterations.
        if length(trace) >= 11
            J_10_ago = trace[end-10].J
            if _multiangle_objective_stagnated(
                    J_val, J_10_ago, objective, weights)
                verbose && println(
                    "Stopped at iteration $iter: the RCS changed by less " *
                    "than 0.1% over 10 iterations; inspect the trace or " *
                    "adjust the initialization and optimizer settings")
                break
            end
        end

        # ── 6. L-BFGS curvature pair update ─────────────────────
        if iter > 1
            s_k = theta - theta_old
            y_k = g - g_old
            if m_lbfgs > 0 &&
               _optimizer_curvature_pair_acceptable(s_k, y_k)
                push!(s_list, s_k)
                push!(y_list, y_k)
                if length(s_list) > m_lbfgs
                    popfirst!(s_list)
                    popfirst!(y_list)
                end
            end
        end

        # ── 7. Descent direction ─────────────────────────────────
        step_scale = _optimizer_step_scale(alpha0, g, theta, lb, ub)
        d = _optimizer_descent_direction!(
            s_list, y_list, g, theta, lb, ub, step_scale)

        # ── 8. Projected line search ─────────────────────────────
        alpha_ls = 1.0
        copyto!(theta_old, theta)
        copyto!(g_old, g)

        ls_success = false

        theta_trial = similar(theta)
        J_trial_angles = Vector{Float64}(undef, M)
        use_current_trial_preconditioner =
            trial_preconditioner_mode in (:current, :current_then_rebuild)
        function try_projected_line_search!(direction::Vector{Float64},
                                            label::String,
                                            max_line_search::Int)
            alpha_try = 1.0
            for ls in 1:max_line_search
                @. theta_trial = theta_old + alpha_try * direction
                project!(theta_trial)
                theta_trial == theta_old && break
                if !all(isfinite, theta_trial)
                    alpha_try *= 0.5
                    continue
                end
                projected_gd = _projected_directional_derivative(
                    g, theta_trial, theta_old)
                if !(isfinite(projected_gd) && projected_gd < 0.0)
                    alpha_try *= 0.5
                    continue
                end
                trial_valid = true
                J_trial = Inf
                trial_modes = if trial_preconditioner_mode == :current_then_rebuild
                    use_current_trial_preconditioner ? (:current, :rebuild) : (:rebuild,)
                else
                    (trial_preconditioner_mode,)
                end
                trial_error = nothing
                for trial_mode in trial_modes
                    try
                        if use_dense_lu
                            assemble_full_Z!(Z_buf, Z_base, Mp, theta_trial; reactive=reactive)
                            Z_trial = Z_buf
                            Z_trial_factor = _factor_dense_linear_system(
                                Z_trial,
                                ComplexF64,
                                "multi-angle trial direct factorization";
                                exact_fallback_check=
                                    enforce_exact_workspace,
                            )
                        else
                            Z_trial = ImpedanceLoadedOperator(Z_base, Mp, theta_trial, reactive)
                            Z_trial_factor = nothing
                        end
                        P_trial = trial_mode == :current ? P_iter :
                            active_preconditioner(theta_trial)

                        # Evaluate trial objective. A failed exploratory trial is
                        # not an accepted iterate. In adaptive mode, first
                        # distinguish stale-preconditioner failure from a bad step.
                        for a in 1:M
                            I_trial = if use_dense_lu
                                _solve_factored_linear_system(
                                    Z_trial_factor, Z_trial, configs[a].v,
                                    "multi-angle trial direct solution";
                                    exact_fallback_check=
                                        enforce_exact_workspace)
                            else
                                solve_forward(Z_trial, configs[a].v;
                                              solver=solver,
                                              preconditioner=P_trial,
                                              gmres_precond_side=gmres_precond_side,
                                              gmres_tol=gmres_tol,
                                              gmres_maxiter=gmres_maxiter,
                                              gmres_memory=gmres_memory,
                                              check_true_residual=check_gmres_true_residual,
                                              true_residual_factor=gmres_true_residual_factor)
                            end
                            n_fwd_solves += 1
                            _, J_trial_angles[a] =
                                _multiangle_q_product_and_objective(
                                    configs[a].Q, I_trial,
                                    "multi-angle trial Q product")
                        end
                        J_trial, _ = _multiangle_objective_scales(
                            J_trial_angles, weights, objective, refs,
                            smooth_beta;
                            exact_fallback_check=exact_fallback_check)
                        trial_valid = true
                        break
                    catch err
                        _recoverable_optimizer_trial_error(err) || rethrow()
                        trial_valid = false
                        trial_error = err
                        if trial_preconditioner_mode == :current_then_rebuild &&
                           trial_mode == :current
                            use_current_trial_preconditioner = false
                            verbose && println("$label trial $ls current-preconditioner solve failed at iteration $iter; retrying with rebuilt preconditioner ($err)")
                            continue
                        end
                    end
                end
                if !trial_valid
                    verbose && println("$label trial $ls failed at iteration $iter; reducing step ($trial_error)")
                end

                # Armijo condition
                if trial_valid &&
                   J_trial <= J_val + 1e-4 * projected_gd
                    theta .= theta_trial
                    return true
                end
                alpha_try *= 0.5
            end
            return false
        end

        ls_success = try_projected_line_search!(
            d, "Line-search", lbfgs_line_search_maxiter)
        if !ls_success && fallback_to_steepest && !isempty(s_list)
            empty!(s_list)
            empty!(y_list)
            copyto!(d, g)
            rmul!(d, -step_scale)
            verbose && println("L-BFGS line search failed at iteration $iter; retrying projected steepest descent")
            ls_success = try_projected_line_search!(
                d, "Steepest-descent line-search",
                steepest_line_search_maxiter)
        end

        if !ls_success
            theta .= theta_old
            empty!(s_list)
            empty!(y_list)
            verbose && println("Line search failed at iteration $iter; stopping without accepting trial step")
            break
        end
    end

    return theta, trace
end
