# DDA3D.jl -- 3D vector material scattering by discrete dipoles
#
# Convention: exp(+i omega t), matching the rest of the package.
# The scalar Green phase is exp(-i k R). The electric field from a normalized
# electric dipole q = p / eps0 is
#
#   E(r) = G_EE(r, r') q
#
# where G_EE is the free-space electric dipole dyadic without the 1/eps0 factor.

export clausius_mossotti_polarizability, dda_polarizabilities
export dda_operator_3d
export electric_dipole_dyadic_3d, assemble_dda_3d, solve_dda_3d
export planewave_dda_3d, induced_dipoles_dda_3d, total_field_dda_3d
export scattered_field_dda_3d, farfield_dda_3d

using MPFR_jll: libmpfr

const _CI3_DDA = @SMatrix [1.0 + 0im 0.0 + 0im 0.0 + 0im;
                           0.0 + 0im 1.0 + 0im 0.0 + 0im;
                           0.0 + 0im 0.0 + 0im 1.0 + 0im]
const _CMat3DDA = SMatrix{3,3,ComplexF64,9}
# A floatmax-scale sum can cancel to the smallest Float64 subnormal, spanning
# 2099 binary orders of magnitude. Keep a guard margin for products and sums.
const _DDA_ACCUMULATION_FALLBACK_PRECISION = 2304
# A component of αv + βy contains four products of Float64 components. Their
# exact binary terms can span bit positions -2148 through 2049, requiring at
# most 4198 significant bits after cancellation. Keep a guard margin while
# confining the allocation-heavy path to exceptional exponent ranges.
const _DDA_SCALED_OUTPUT_FALLBACK_PRECISION = 4352
const _DDA_SCALED_OUTPUT_SAFE_EXPONENT = 128
# The largest component of a factor decides whether a product can leave the
# Float64 range. A component that is only rounding noise beside the others needs
# no extended precision: its error is as small as that of the others.
const _DDA_SAFE_FACTOR_EXPONENT = 200
const _DDA_SAFE_MOMENT_EXPONENT = 500

@inline _dda_index(voxel::Int, comp::Int) = 3 * (voxel - 1) + comp

@inline _dda_voxel(linear_index::Int) = div(linear_index - 1, 3) + 1
@inline _dda_component(linear_index::Int) = mod(linear_index - 1, 3) + 1

@noinline function _dda_scaled_output_bigfloat_3d(
        value::ComplexF64,
        previous::ComplexF64,
        alpha_scale::Number,
        beta_scale::Number,
        overwrite::Bool,
        row::Int)
    return setprecision(
            BigFloat, _DDA_SCALED_OUTPUT_FALLBACK_PRECISION) do
        total = Complex{BigFloat}(alpha_scale) *
                Complex{BigFloat}(value)
        if !overwrite
            total += Complex{BigFloat}(beta_scale) *
                     Complex{BigFloat}(previous)
        end
        converted = ComplexF64(total)
        isfinite(converted) ||
            throw(OverflowError(
                "DDA-family scaled output is outside the representable " *
                "ComplexF64 range at row $row."))
        return converted
    end
end

@inline function _dda_scaled_factor_is_extreme_3d(value::Number)
    @inbounds for component in (real(value), imag(value))
        iszero(component) && continue
        converted = Float64(component)
        isfinite(converted) && !iszero(converted) || return true
        component_exponent = exponent(abs(converted))
        if component_exponent < -_DDA_SCALED_OUTPUT_SAFE_EXPONENT ||
           component_exponent > _DDA_SCALED_OUTPUT_SAFE_EXPONENT
            return true
        end
    end
    return false
end

@inline function _dda_scaled_output_requires_exact_3d(
        value::ComplexF64,
        previous::ComplexF64,
        alpha_scale::Number,
        beta_scale::Number,
        overwrite::Bool)
    alpha_extreme = !iszero(alpha_scale) && !iszero(value) &&
                    (_dda_scaled_factor_is_extreme_3d(alpha_scale) ||
                     _dda_scaled_factor_is_extreme_3d(value))
    alpha_extreme && return true
    overwrite && return false
    return !iszero(beta_scale) && !iszero(previous) &&
           (_dda_scaled_factor_is_extreme_3d(beta_scale) ||
            _dda_scaled_factor_is_extreme_3d(previous))
end

@inline function _dda_scaled_output_3d(
        value::ComplexF64,
        previous::ComplexF64,
        alpha_scale::Number,
        beta_scale::Number,
        overwrite::Bool,
        row::Int)
    _dda_scaled_output_requires_exact_3d(
        value, previous, alpha_scale, beta_scale, overwrite) &&
        return _dda_scaled_output_bigfloat_3d(
            value, previous, alpha_scale, beta_scale, overwrite, row)

    alpha_term = alpha_scale * value
    if overwrite
        converted = ComplexF64(alpha_term)
        return isfinite(converted) ? converted :
               _dda_scaled_output_bigfloat_3d(
                   value, previous, alpha_scale, beta_scale, true, row)
    end

    beta_term = beta_scale * previous
    combined = alpha_term + beta_term
    magnitude_sum =
        max(abs(real(alpha_term)), abs(imag(alpha_term))) +
        max(abs(real(beta_term)), abs(imag(beta_term)))
    converted = ComplexF64(combined)
    if isfinite(converted) && isfinite(magnitude_sum) &&
       !_scaled_sum_requires_exact(alpha_term, beta_term, combined)
        return converted
    end
    return _dda_scaled_output_bigfloat_3d(
        value, previous, alpha_scale, beta_scale, false, row)
end

@inline function _dda_scale_output_only_3d!(
        output::AbstractVector{ComplexF64}, beta_scale::Number)
    if iszero(beta_scale)
        fill!(output, zero(ComplexF64))
    elseif beta_scale != one(beta_scale)
        @inbounds for row in eachindex(output)
            output[row] = _dda_scaled_output_3d(
                zero(ComplexF64), output[row],
                zero(ComplexF64), beta_scale, false, row)
        end
    end
    return output
end

@inline function _finite_nonnegative_k0_3d(k0::Real)
    k = Float64(k0)
    isfinite(k) && k >= 0 ||
        throw(ArgumentError("k0 must be finite and nonnegative, got $k0."))
    return k
end

@inline function _finite_positive_k0_3d(k0::Real)
    k = Float64(k0)
    isfinite(k) && k > 0 ||
        throw(ArgumentError("k0 must be finite and positive, got $k0."))
    return k
end

@inline function _finite_positive_real_3d(value::Real, label::AbstractString)
    converted = Float64(value)
    isfinite(converted) && converted > 0 ||
        throw(ArgumentError(
            "$label must be finite and positive, got $value."))
    return converted
end

@inline function _read_field_component(x::AbstractVector, j::Int)
    return CVec3(x[_dda_index(j, 1)], x[_dda_index(j, 2)], x[_dda_index(j, 3)])
end

function _as_cvec3(v, label::AbstractString)
    length(v) == 3 || error("$label must have exactly three components.")
    out = CVec3(ComplexF64(v[1]), ComplexF64(v[2]), ComplexF64(v[3]))
    for c in out
        isfinite(real(c)) && isfinite(imag(c)) ||
            error("$label contains a non-finite component: $c.")
    end
    return out
end

@inline function _normalized_real_direction_dda_3d(
    value::Vec3,
    label::AbstractString,
)
    all(isfinite, value) ||
        throw(ArgumentError("$label components must be finite."))
    scale = max(abs(value[1]), abs(value[2]), abs(value[3]))
    scale > 0.0 ||
        throw(ArgumentError("$label must be nonzero."))
    scaled = value / scale
    scaled_norm = norm(scaled)
    isfinite(scaled_norm) && scaled_norm > 0.0 ||
        throw(ArgumentError("$label must have a finite, nonzero norm."))
    return scaled / scaled_norm
end

@inline function _normalized_complex_direction_dda_3d(
    value::CVec3,
    label::AbstractString,
)
    scale = 0.0
    @inbounds for component in value
        scale = max(scale, abs(real(component)), abs(imag(component)))
    end
    scale > 0.0 ||
        throw(ArgumentError("$label must be nonzero."))
    scaled = value / scale
    scaled_norm = norm(scaled)
    isfinite(scaled_norm) && scaled_norm > 0.0 ||
        throw(ArgumentError("$label must have a finite, nonzero norm."))
    return scaled / scaled_norm
end

@inline function _farfield_prefactor_dda_3d(k::Float64)
    prefactor = k * k / (4π)
    if isfinite(prefactor) && prefactor > 0.0
        return prefactor, 0.0, 0
    end

    k_fraction, k_exponent = frexp(k)
    fraction, exponent = frexp(k_fraction * k_fraction / (4π))
    return prefactor, fraction, 2k_exponent + exponent
end

@inline function _scale_farfield_component_dda_3d(
    value::ComplexF64,
    fraction::Float64,
    exponent::Int,
)
    real_fraction, real_exponent = frexp(real(value))
    imag_fraction, imag_exponent = frexp(imag(value))
    return ComplexF64(
        ldexp(real_fraction * fraction, real_exponent + exponent),
        ldexp(imag_fraction * fraction, imag_exponent + exponent),
    )
end

@inline function _scale_farfield_vector_dda_3d(
    value::CVec3,
    fraction::Float64,
    exponent::Int,
)
    return CVec3(
        _scale_farfield_component_dda_3d(value[1], fraction, exponent),
        _scale_farfield_component_dda_3d(value[2], fraction, exponent),
        _scale_farfield_component_dda_3d(value[3], fraction, exponent),
    )
end

function _copy_finite_complex_vector_3d(
    values,
    expected_length::Int,
    label::AbstractString,
)
    length(values) == expected_length ||
        throw(DimensionMismatch(
            "$label length ($(length(values))) must be $expected_length."))
    out = Vector{ComplexF64}(undef, expected_length)
    @inbounds for (j, value) in enumerate(values)
        converted = try
            ComplexF64(value)
        catch err
            err isa Union{InexactError,MethodError,OverflowError} || rethrow()
            throw(ArgumentError(
                "$label[$j] cannot be converted to ComplexF64."))
        end
        isfinite(converted) ||
            throw(ArgumentError(
                "$label[$j] must be finite, got $converted."))
        out[j] = converted
    end
    return out
end

function _flatten_fields_3d(fields::AbstractVector, n::Int, label::AbstractString)
    length(fields) == n || error("$label length ($(length(fields))) must match nvoxels ($n).")
    out = Vector{ComplexF64}(undef, 3n)
    for j in 1:n
        v = _as_cvec3(fields[j], "$label[$j]")
        out[_dda_index(j, 1)] = v[1]
        out[_dda_index(j, 2)] = v[2]
        out[_dda_index(j, 3)] = v[3]
    end
    return out
end

function _unflatten_fields_3d(x::AbstractVector{ComplexF64}, n::Int)
    length(x) == 3n || error("field vector length ($(length(x))) must be 3*nvoxels ($(3n)).")
    out = Vector{CVec3}(undef, n)
    for j in 1:n
        out[j] = CVec3(x[_dda_index(j, 1)], x[_dda_index(j, 2)], x[_dda_index(j, 3)])
    end
    return out
end

function _coerce_epsr_3d(eps_r, n::Int)
    if eps_r isa Number
        epsc = ComplexF64(eps_r)
        isfinite(epsc) ||
            throw(ArgumentError("eps_r must be finite, got $eps_r."))
        return fill(epsc, n)
    else
        return _copy_finite_complex_vector_3d(eps_r, n, "eps_r")
    end
end

function _as_cmat3(m, label::AbstractString)
    size(m) == (3, 3) || error("$label must be a 3x3 tensor.")
    vals = ntuple(i -> ComplexF64(m[i]), 9)
    M = _CMat3DDA(vals)
    for c in M
        isfinite(real(c)) && isfinite(imag(c)) ||
            error("$label contains a non-finite component: $c.")
    end
    return M
end

function _diag_tensor_from_tuple(t, label::AbstractString)
    length(t) == 3 || error("$label diagonal tensor tuple must have three entries.")
    vals = ComplexF64.(t)
    all(isfinite, vals) ||
        throw(ArgumentError("$label contains a non-finite component."))
    return _CMat3DDA((vals[1], 0, 0,
                      0, vals[2], 0,
                      0, 0, vals[3]))
end

# `material_epsr_3d` returns the diagonal of a tensor as a static vector, which is
# therefore never read as the values of three voxels.
_is_diag_tensor_tuple(x) =
    x isa Union{Tuple,SVector} && length(x) == 3 && all(v -> v isa Number, x)

function _coerce_epsr_material_3d(eps_r, n::Int)
    if eps_r isa Number
        return _coerce_epsr_3d(eps_r, n)
    elseif eps_r isa AbstractMatrix
        return fill(_as_cmat3(eps_r, "eps_r"), n)
    elseif _is_diag_tensor_tuple(eps_r)
        return fill(_diag_tensor_from_tuple(eps_r, "eps_r"), n)
    else
        length(eps_r) == n ||
            error("eps_r length ($(length(eps_r))) must match nvoxels ($n).")
        first_eps = eps_r[1]
        if first_eps isa Number
            return _coerce_epsr_3d(eps_r, n)
        elseif first_eps isa AbstractMatrix
            return [_as_cmat3(eps_r[j], "eps_r[$j]") for j in 1:n]
        elseif _is_diag_tensor_tuple(first_eps)
            return [_diag_tensor_from_tuple(eps_r[j], "eps_r[$j]") for j in 1:n]
        else
            error("Unsupported eps_r material specification: $(typeof(first_eps)).")
        end
    end
end

@inline _alpha_apply(alpha::Number, E::CVec3) = alpha * E
@inline _alpha_apply(alpha::_CMat3DDA, E::CVec3) = alpha * E
@inline _alpha_block(G, alpha::Number) = G * alpha
@inline _alpha_block(G, alpha::_CMat3DDA) = G * alpha

@inline function _alpha_basis_vector_3d(alpha::Number, column::Int)
    z = zero(ComplexF64)
    value = ComplexF64(alpha)
    return column == 1 ? CVec3(value, z, z) :
           column == 2 ? CVec3(z, value, z) : CVec3(z, z, value)
end

@inline function _alpha_basis_vector_3d(alpha::_CMat3DDA, column::Int)
    return CVec3(alpha[1, column], alpha[2, column], alpha[3, column])
end

# The fallback only receives binary64 inputs. Use more than four input
# significands for the small (at most 6x6) solves, while keeping this rare
# exponent-range recovery path bounded in time and memory.
const _POLARIZABILITY_FALLBACK_PRECISION = 256
const _POLARIZABILITY_SAFE_FACTOR_EXPONENT = 128

@inline function _polarizability_extreme_component_3d(value::Real)
    magnitude = abs(Float64(value))
    iszero(magnitude) && return false
    component_exponent = exponent(magnitude)
    return component_exponent < -_POLARIZABILITY_SAFE_FACTOR_EXPONENT ||
           component_exponent > _POLARIZABILITY_SAFE_FACTOR_EXPONENT
end

@inline function _radiative_correction_requires_bigfloat_3d(
        k::Float64, alpha::Number)
    iszero(k) && return false
    return _polarizability_extreme_component_3d(k) ||
           _polarizability_extreme_component_3d(real(alpha)) ||
           _polarizability_extreme_component_3d(imag(alpha))
end

@inline function _radiative_correction_requires_bigfloat_3d(
        k::Float64, alpha::AbstractArray)
    iszero(k) && return false
    _polarizability_extreme_component_3d(k) && return true
    @inbounds for value in alpha
        if _polarizability_extreme_component_3d(real(value)) ||
           _polarizability_extreme_component_3d(imag(value))
            return true
        end
    end
    return false
end

@noinline function _scaled_alpha_apply_bigfloat_3d(
        alpha::Number,
        field::SVector{N,ComplexF64},
        divisor::Float64,
        label::AbstractString,
        voxel::Int,::Val{convolution}=Val(false)) where {N,convolution}
    bits=convolution ? _DDA_SCALED_OUTPUT_FALLBACK_PRECISION : _POLARIZABILITY_FALLBACK_PRECISION
    value = setprecision(BigFloat,bits) do
        alpha_big = Complex{BigFloat}(alpha)
        divisor_big = BigFloat(divisor)
        SVector{N,ComplexF64}(ntuple(index -> _scaled_alpha_component_3d(
            alpha_big * Complex{BigFloat}(field[index]) / divisor_big,
            label,voxel,Val(convolution)), N))
    end
    all(isfinite, value) ||
        throw(OverflowError(
            "$label at voxel $voxel is outside the representable ComplexF64 range."))
    return value
end

@noinline function _scaled_alpha_apply_bigfloat_3d(
        alpha::SMatrix{N,N,ComplexF64,L},
        field::SVector{N,ComplexF64},
        divisor::Float64,
        label::AbstractString,
        voxel::Int,::Val{convolution}=Val(false)) where {N,L,convolution}
    bits=convolution ? _DDA_SCALED_OUTPUT_FALLBACK_PRECISION : _POLARIZABILITY_FALLBACK_PRECISION
    value = setprecision(BigFloat,bits) do
        divisor_big = BigFloat(divisor)
        entries = ntuple(row -> begin
            accumulator = zero(Complex{BigFloat})
            @inbounds for column in 1:N
                accumulator += Complex{BigFloat}(alpha[row, column]) *
                               Complex{BigFloat}(field[column])
            end
            _scaled_alpha_component_3d(accumulator/divisor_big,label,voxel,Val(convolution))
        end, N)
        SVector{N,ComplexF64}(entries)
    end
    all(isfinite, value) ||
        throw(OverflowError(
            "$label at voxel $voxel is outside the representable ComplexF64 range."))
    return value
end

@inline function _scaled_alpha_component_3d(value,label,voxel,::Val{convolution}) where {convolution}
    # A retained Fourier kernel can amplify a lost scaled source component.
    # In that case the direct operator keeps the complete interaction coupled.
    if convolution
        for part in (real(value),imag(value))
            !iszero(part) && abs(Float64(part))<floatmin(Float64) &&
                throw(OverflowError("$label requires a coupled direct interaction at voxel $voxel"))
        end
    end
    return ComplexF64(value)
end

@inline function _scaled_alpha_apply_3d(
        alpha::Number,
        field::SVector{N,ComplexF64},
        divisor::Float64,
        label::AbstractString,
        voxel::Int,::Val{convolution}=Val(false)) where {N,convolution}
    alpha_value = ComplexF64(alpha)
    scaled_alpha = alpha_value / divisor
    scale_lost = !iszero(alpha_value) && iszero(scaled_alpha)
    value = scaled_alpha * field
    if !scale_lost && all(isfinite, value) &&
       !_alpha_field_product_requires_exact_3d(
           scaled_alpha, field, value)
        return value
    end
    return _scaled_alpha_apply_bigfloat_3d(
        alpha_value, field, divisor, label, voxel,Val(convolution))
end

@inline function _scaled_alpha_apply_3d(
        alpha::SMatrix{N,N,ComplexF64,L},
        field::SVector{N,ComplexF64},
        divisor::Float64,
        label::AbstractString,
        voxel::Int,::Val{convolution}=Val(false)) where {N,L,convolution}
    scaled_alpha = alpha / divisor
    scale_lost = false
    @inbounds for index in eachindex(alpha)
        if !iszero(alpha[index]) && iszero(scaled_alpha[index])
            scale_lost = true
            break
        end
    end
    value = scaled_alpha * field
    if !scale_lost && all(isfinite, value) &&
       !_alpha_field_product_requires_exact_3d(
           scaled_alpha, field, value)
        return value
    end
    return _scaled_alpha_apply_bigfloat_3d(
        alpha, field, divisor, label, voxel,Val(convolution))
end

function _clausius_mossotti_bigfloat(
    epsc::ComplexF64,
    V::Float64,
    k::Float64,
    radiative_correction::Bool,
)
    return setprecision(BigFloat, _POLARIZABILITY_FALLBACK_PRECISION) do
        epsb = Complex{BigFloat}(BigFloat(real(epsc)), BigFloat(imag(epsc)))
        alpha = 3 * BigFloat(V) * (epsb - 1) / (epsb + 2)
        if radiative_correction
            denominator = 1 + Complex{BigFloat}(0, 1) * BigFloat(k)^3 * alpha /
                              (6 * BigFloat(pi))
            iszero(denominator) &&
                error("Radiatively corrected Clausius-Mossotti polarizability is singular.")
            alpha /= denominator
        end
        converted = ComplexF64(alpha)
        isfinite(converted) ||
            throw(OverflowError(
                "Clausius-Mossotti polarizability is outside the representable ComplexF64 range."))
        return converted
    end
end

function _validated_clausius_mossotti_inverse_bigfloat_3d(
        denominator::AbstractMatrix{Complex{BigFloat}},
        label::AbstractString)
    n = size(denominator, 1)
    scale = maximum(component -> max(
        abs(real(component)), abs(imag(component))), denominator)
    tolerance = BigFloat(100 * eps(Float64))
    scale > tolerance || error("$label is singular or too close to singular.")
    normalized = denominator / scale
    factorization = lu(normalized; check=false)
    issuccess(factorization) ||
        error("$label is singular or too close to singular.")
    inverse_normalized = inv(factorization)
    inverse_norm = maximum(row ->
        sum(column -> abs(inverse_normalized[row, column]), 1:n), 1:n)
    scale / inverse_norm > tolerance ||
        error("$label is singular or too close to singular.")
    return inverse_normalized / scale
end

@inline function _validated_clausius_mossotti_inverse_3d(
    denominator::SMatrix{N,N,ComplexF64,L},
    label::AbstractString,
) where {N,L}
    scale = 0.0
    @inbounds for component in denominator
        scale = max(scale, abs(real(component)), abs(imag(component)))
    end
    tolerance = 100 * eps(Float64)
    scale > tolerance || error("$label is singular or too close to singular.")

    normalized = denominator / scale
    factorization = lu(normalized; check=false)
    issuccess(factorization) || return nothing
    inverse_normalized = inv(factorization)
    all(isfinite, inverse_normalized) || return nothing

    inverse_norm = 0.0
    @inbounds for row in 1:N
        row_sum = 0.0
        for col in 1:N
            row_sum += abs(inverse_normalized[row, col])
        end
        inverse_norm = max(inverse_norm, row_sum)
    end
    scale / inverse_norm > tolerance ||
        error("$label is singular or too close to singular.")
    inverse_denominator = inverse_normalized / scale
    all(isfinite, inverse_denominator) || return nothing
    return inverse_denominator
end

function _clausius_mossotti_bigfloat(
    epsm::AbstractMatrix{ComplexF64},
    V::Float64,
    k::Float64,
    radiative_correction::Bool,
    label::AbstractString,
)
    return setprecision(BigFloat, _POLARIZABILITY_FALLBACK_PRECISION) do
        n = size(epsm, 1)
        epsb = Complex{BigFloat}.(epsm)
        identity_b = Matrix{Complex{BigFloat}}(I, n, n)
        denominator = epsb + 2 * identity_b
        inverse_denominator =
            _validated_clausius_mossotti_inverse_bigfloat_3d(
                denominator, "$label denominator")
        alpha = 3 * BigFloat(V) *
                ((epsb - identity_b) * inverse_denominator)
        if radiative_correction
            denominator = identity_b +
                          Complex{BigFloat}(0, 1) * BigFloat(k)^3 * alpha /
                          (6 * BigFloat(pi))
            alpha /= denominator
        end
        converted = ComplexF64.(alpha)
        all(isfinite, converted) ||
            throw(OverflowError(
                "$label is outside the representable ComplexF64 range."))
        return converted
    end
end

"""
    clausius_mossotti_polarizability(eps_r, volume; k0=0, radiative_correction=false)

Return normalized electric polarizability `alpha = p / (eps0 * E)` for an
isotropic voxel of relative permittivity `eps_r` and volume `volume`.

The default is the Clausius-Mossotti polarizability

    alpha0 = 3V * (eps_r - 1) / (eps_r + 2)

which gives the exact electrostatic polarizability of a sphere with the same
volume. It is the right polarizability of a cubic voxel;
[`dda_polarizabilities`](@ref) also treats voxels with unequal edges. If
`radiative_correction=true`, a leading-order radiation-reaction correction
consistent with the package's `exp(+i omega t)` convention is used.
"""
function clausius_mossotti_polarizability(eps_r::Number, volume::Real;
                                          k0::Real=0.0,
                                          radiative_correction::Bool=false)
    V = _finite_positive_real_3d(volume, "volume")
    k = _finite_nonnegative_k0_3d(k0)
    epsc = ComplexF64(eps_r)
    isfinite(epsc) ||
        throw(ArgumentError("eps_r must be finite, got $eps_r."))
    abs(epsc + 2) > 100 * eps(Float64) ||
        error("Clausius-Mossotti polarizability is singular for eps_r near -2.")
    # Apply the material ratio before the possibly large volume. This avoids
    # overflowing `3V` when the final polarizability is representable.
    alpha0 = V * (3 * ((epsc - 1) / (epsc + 2)))
    if isfinite(alpha0)
        if !radiative_correction
            return alpha0
        end
        _radiative_correction_requires_bigfloat_3d(k, alpha0) &&
            return _clausius_mossotti_bigfloat(
                epsc, V, k, radiative_correction)
        corrected = alpha0 / (1 + 1im * k^3 * alpha0 / (6π))
        isfinite(corrected) && return corrected
    end
    # This path is rare and retains representable results when exponent range,
    # rather than mathematical singularity, defeated binary64 intermediates.
    return _clausius_mossotti_bigfloat(epsc, V, k, radiative_correction)
end

function clausius_mossotti_polarizability(eps_r::AbstractMatrix, volume::Real;
                                          k0::Real=0.0,
                                          radiative_correction::Bool=false)
    V = _finite_positive_real_3d(volume, "volume")
    k = _finite_nonnegative_k0_3d(k0)
    epsm = _as_cmat3(eps_r, "eps_r")
    denom = epsm + 2 * _CI3_DDA
    inverse_denom = _validated_clausius_mossotti_inverse_3d(
        denom, "Tensor Clausius-Mossotti denominator eps_r + 2I")
    inverse_denom === nothing &&
        return _CMat3DDA(Tuple(_clausius_mossotti_bigfloat(
            epsm, V, k, radiative_correction,
            "Tensor Clausius-Mossotti polarizability")))
    alpha0 = V * (3 * ((epsm - _CI3_DDA) * inverse_denom))
    if all(isfinite, alpha0)
        if !radiative_correction
            return alpha0
        end
        _radiative_correction_requires_bigfloat_3d(k, alpha0) &&
            return _CMat3DDA(Tuple(_clausius_mossotti_bigfloat(
                epsm, V, k, radiative_correction,
                "Tensor Clausius-Mossotti polarizability")))
        corrected = alpha0 / (_CI3_DDA + 1im * k^3 * alpha0 / (6π))
        all(isfinite, corrected) && return corrected
    end
    converted = _clausius_mossotti_bigfloat(
        epsm, V, k, radiative_correction,
        "Tensor Clausius-Mossotti polarizability")
    return _CMat3DDA(Tuple(converted))
end

# Edges that differ by less than this belong to a cube.
const _CUBIC_VOXEL_TOLERANCE = 1e-9
const _MAX_VOXEL_EDGE_RATIO = 1000.0

"""
Factors `N` of `E_exc = E + N P/eps0` in a uniformly polarized lattice of point
dipoles, one per box cell with the given edges, from an Ewald sum. They add up
to one and are 1/3 for a cube.

If the dipoles of the cells `n` vary as `cos(2pi * dot(phase, n))`, their mean field
`E` vanishes, and the factors are those of `E_exc = N P/eps0`.
"""
function _lattice_depolarization_3d(edges::Vec3, phase::Vec3=zero(Vec3))
    cell = edges / cbrt(prod(edges))
    # Terms beyond exp(-pi*12) = 4e-17 do not count.
    direct, reciprocal = ceil.(Int, sqrt(12) ./ cell), ceil.(Int, sqrt(12) .* cell)
    total = zero(Vec3)
    @inbounds for i in -direct[1]:direct[1], j in -direct[2]:direct[2],
                  l in -direct[3]:direct[3]
        i == j == l == 0 && continue
        r = Vec3(i, j, l) .* cell
        r2 = sum(abs2, r)
        gaussian = 2 * exp(-pi * r2)
        screened = erfc(sqrt(pi * r2)) / (r2 * sqrt(r2))
        radial = screened + gaussian / r2
        total = total .+ cospi(2 * dot(phase, (i, j, l))) .*
                         ((3screened + gaussian * (3 / r2 + 2pi)) .* r.^2 ./ r2 .-
                          radial) ./ (4pi)
    end
    @inbounds for i in -reciprocal[1]:reciprocal[1], j in -reciprocal[2]:reciprocal[2],
                  l in -reciprocal[3]:reciprocal[3]
        g = (Vec3(i, j, l) + phase) ./ cell
        g2 = sum(abs2, g)
        iszero(g2) && continue
        total = total .- exp(-pi * g2) .* g.^2 ./ g2
    end
    return total .+ 1 / 3
end

"""
Depolarization factors of the voxels of `grid`, or `nothing` for cubes, whose
polarizability has the usual closed form.
"""
function _voxel_depolarization_3d(grid::VoxelGrid3D)
    edges = Vec3(grid.dx, grid.dy, grid.dz)
    ratio = maximum(edges) / minimum(edges)
    ratio <= 1 + _CUBIC_VOXEL_TOLERANCE && return nothing
    ratio <= _MAX_VOXEL_EDGE_RATIO || throw(ArgumentError(
        "voxel edges $(Tuple(edges)) differ by more than a factor of " *
        "$_MAX_VOXEL_EDGE_RATIO; use voxels with nearly equal edges."))
    return _lattice_depolarization_3d(edges)
end

# In a grid of box voxels, rows of dipoles that alternate in sign have a strong
# coupling. Unless losses damp them, such rows resonate from a moderate material
# constant on, although no smooth field looks like that.
_warn_voxel_shape_3d(::VoxelGrid3D, ::Nothing, materials) = nothing
function _warn_voxel_shape_3d(grid::VoxelGrid3D, depolarization::Vec3, materials)
    edges = Vec3(grid.dx, grid.dy, grid.dz)
    couplings = Vec3(ntuple(3) do axis
        phase = Vec3(ntuple(i -> i == axis ? 0.0 : 0.5, 3))
        _lattice_depolarization_3d(edges, phase)[axis] - depolarization[axis]
    end)
    resonates(constant, coupling) = real(constant) > 1 &&
        real(inv(constant - 1)) < coupling &&
        abs(imag(inv(constant - 1))) < 0.15coupling
    any(materials) do material
        scalar = material isa Number
        any(1:(scalar ? 3 : size(material, 1))) do i
            resonates(scalar ? material : material[i, i], couplings[mod1(i, 3)])
        end
    end || return nothing
    limit = round(1 + 1 / maximum(couplings); sigdigits=2)
    message = "Voxels with the edges $(Tuple(edges)) suit relative material " *
              "constants up to about $limit. Beyond, the result can change strongly " *
              "from one grid to the next; use voxels with nearly equal edges."
    @warn message maxlog=1 _id=Symbol(message)
    return nothing
end

"""
Polarizability `V chi (I + N chi)^-1` of a voxel with the diagonal
depolarization factors `N`, for a relative material tensor `I + chi`.
"""
function _box_voxel_polarizability_3d(
        material::SMatrix{S,S,ComplexF64,L}, volume::Real,
        depolarization::SVector{S,Float64}, k::Float64,
        radiative_correction::Bool) where {S,L}
    V = _finite_positive_real_3d(volume, "volume")
    identity = SMatrix{S,S,ComplexF64,L}(I)
    chi = material - identity
    denominator = identity + depolarization .* chi
    for i in 1:S
        real(chi[i, i]) > 0 && real(denominator[i, i]) <= 0 &&
            throw(ArgumentError(
                "voxels this elongated cannot represent the relative material " *
                "constant $(material[i, i]); use voxels with nearly equal edges."))
    end
    inverse = _validated_clausius_mossotti_inverse_3d(
        denominator, "Clausius-Mossotti denominator of a box voxel")
    inverse === nothing && error(
        "Clausius-Mossotti denominator of a box voxel is singular.")
    alpha = chi * inverse
    if radiative_correction
        alpha = alpha / (identity + (1im * (k * cbrt(V))^3 / (6pi)) * alpha)
    end
    alpha = V * alpha
    all(isfinite, alpha) || throw(OverflowError(
        "Clausius-Mossotti polarizability is outside the representable ComplexF64 range."))
    return alpha
end

_voxel_polarizability_3d(material, volume::Real, ::Nothing, k::Float64,
                         radiative_correction::Bool) =
    clausius_mossotti_polarizability(material, volume; k0=k, radiative_correction)

_voxel_polarizability_3d(material::Number, volume::Real, depolarization::Vec3,
                         k::Float64, radiative_correction::Bool) =
    _voxel_polarizability_3d(ComplexF64(material) * _CI3_DDA, volume,
                             depolarization, k, radiative_correction)

_voxel_polarizability_3d(material::AbstractMatrix, volume::Real,
                         depolarization::Vec3, k::Float64,
                         radiative_correction::Bool) =
    _box_voxel_polarizability_3d(_as_cmat3(material, "eps_r"), volume,
                                 depolarization, k, radiative_correction)

"""
    dda_polarizabilities(grid, k0, eps_r; radiative_correction=false)

Compute normalized electric polarizability for every voxel in `grid`.

Cubic voxels have the Clausius-Mossotti polarizability of
[`clausius_mossotti_polarizability`](@ref), which holds because the voxels
around a voxel of a cube grid add nothing to the field of a uniform
polarization `P` beyond `P/(3 eps0)`. In a grid of box voxels that field is
`N_i P_i/eps0` with three different factors from a lattice sum, and the
polarizability becomes `V (eps_r - 1)/(1 + N_i (eps_r - 1))` along axis `i`,
a tensor even for an isotropic material. Cubic voxels are more accurate.
Elongated voxels suit small `eps_r` only: a warning appears when the result can
change strongly with the grid, and an error when they cannot represent the material.
"""
function dda_polarizabilities(grid::VoxelGrid3D, k0::Real, eps_r;
                              radiative_correction::Bool=false)
    k = _finite_nonnegative_k0_3d(k0)
    epsv = _coerce_epsr_material_3d(eps_r, grid.nvoxels)
    return _dda_polarizabilities_from_coerced(
        grid, k, epsv, radiative_correction)
end

function _dda_polarizabilities_from_coerced(
    grid::VoxelGrid3D,
    k::Float64,
    epsv::AbstractVector,
    radiative_correction::Bool,
)
    length(epsv) == grid.nvoxels ||
        throw(DimensionMismatch(
            "eps_r length ($(length(epsv))) must match nvoxels ($(grid.nvoxels))."))
    return _dda_polarizabilities_from_depolarization(
        grid, k, epsv, radiative_correction, _voxel_depolarization_3d(grid))
end

function _dda_polarizabilities_from_depolarization(
        grid::VoxelGrid3D, k::Float64, epsv::AbstractVector,
        radiative_correction::Bool, depolarization)
    first_alpha = _voxel_polarizability_3d(
        epsv[1], grid.volumes[1], depolarization, k, radiative_correction)
    alpha = Vector{typeof(first_alpha)}(undef, grid.nvoxels)
    alpha[1] = first_alpha
    @inbounds for j in 2:grid.nvoxels
        alpha[j] = _voxel_polarizability_3d(
            epsv[j], grid.volumes[j], depolarization, k, radiative_correction)
    end
    _warn_voxel_shape_3d(grid, depolarization, epsv)
    return alpha
end

"""
    dda_operator_3d(grid, k0, eps_r; radiative_correction=false)

Construct the matrix-free DDA material operator. This is the memory-efficient
counterpart to `assemble_dda_3d`.
"""
function dda_operator_3d(grid::VoxelGrid3D, k0::Real, eps_r;
                         radiative_correction::Bool=false)
    k = _finite_positive_k0_3d(k0)
    epsv = _coerce_epsr_material_3d(eps_r, grid.nvoxels)
    alpha = _dda_polarizabilities_from_coerced(
        grid, k, epsv, radiative_correction)
    return DDAOperator3D(grid, k, epsv, alpha, radiative_correction)
end

@inline function _electric_dipole_geometry_3d(r::Vec3, rp::Vec3, k::Float64)
    all(isfinite, r) && all(isfinite, rp) ||
        throw(ArgumentError(
            "electric dipole observation and source points must be finite."))
    R_vec = r - rp
    R = hypot(R_vec[1], R_vec[2], R_vec[3])
    isfinite(R) ||
        throw(OverflowError(
            "electric dipole point separation is outside the representable Float64 range."))
    R > 0 ||
        error("electric_dipole_dyadic_3d requires distinct finite points.")
    Rhat = R_vec / R
    phase = k * R
    isfinite(phase) ||
        throw(OverflowError(
            "electric dipole phase k0*R is outside the representable Float64 range."))
    return R, Rhat, phase, cis(-phase) / (4π)
end

@inline function _electric_dipole_geometry_requires_exact_3d(
    r::Vec3,
    rp::Vec3,
    k::Float64,
)
    all(isfinite, r) && all(isfinite, rp) ||
        throw(ArgumentError(
            "electric dipole observation and source points must be finite."))
    displacement = r - rp
    distance = hypot(displacement[1], displacement[2], displacement[3])
    iszero(distance) &&
        error("electric_dipole_dyadic_3d requires distinct finite points.")
    !isfinite(distance) && return true

    # A finite Float64 phase can still be unrelated to the phase of the exact
    # supplied coordinates once its ulp is appreciable.  Extreme coordinates
    # also require exact subtraction before the distance is formed.
    @inbounds for component in 1:3
        (_source_scaling_extreme_value(r[component]) ||
         _source_scaling_extreme_value(rp[component])) && return true
    end
    _source_scaling_extreme_value(k) && return true
    phase = k * distance
    return !isfinite(phase) ||
           (!iszero(phase) && exponent(abs(phase)) > 32)
end

@inline _electric_dipole_exact_precision_3d(
    r::Vec3,
    rp::Vec3,
    k::Float64,
) = _source_radial_phase_precision(k, r, rp)

@inline _complex_component_scale_3d(value::ComplexF64) =
    max(abs(real(value)), abs(imag(value)))

@inline _alpha_scale_3d(alpha::Number) = _largest_component(ComplexF64(alpha))
@inline _alpha_scale_3d(alpha::SMatrix) = _largest_component(alpha)

@inline function _alpha_field_product_requires_exact_3d(
        alpha,
        field::SVector{N,ComplexF64},
        result::SVector{N,ComplexF64}) where {N}
    return !all(isfinite, result) ||
           _outside_safe_scale(
               _alpha_scale_3d(alpha), _DDA_SAFE_FACTOR_EXPONENT) ||
           _outside_safe_scale(
               _largest_component(field), _DDA_SAFE_FACTOR_EXPONENT)
end

@inline function _alpha_apply_bigfloat_vector_3d(
        alpha::Number,
        field::SVector{N,ComplexF64}) where {N}
    coefficient = Complex{BigFloat}(alpha)
    return SVector{N,Complex{BigFloat}}(ntuple(
        index -> coefficient * Complex{BigFloat}(field[index]), N))
end

@inline function _alpha_apply_bigfloat_vector_3d(
        alpha::SMatrix{N,N,ComplexF64,L},
        field::SVector{N,ComplexF64}) where {N,L}
    return SVector{N,Complex{BigFloat}}(ntuple(row -> begin
        accumulator = zero(Complex{BigFloat})
        @inbounds for column in 1:N
            accumulator += Complex{BigFloat}(alpha[row, column]) *
                           Complex{BigFloat}(field[column])
        end
        accumulator
    end, N))
end

@inline function _alpha_adjoint_apply_bigfloat_vector_3d(
        alpha::Number,
        field::SVector{N,Complex{BigFloat}}) where {N}
    coefficient = conj(Complex{BigFloat}(alpha))
    return SVector{N,Complex{BigFloat}}(ntuple(
        index -> coefficient * field[index], N))
end

@inline function _alpha_adjoint_apply_bigfloat_vector_3d(
        alpha::SMatrix{N,N,ComplexF64,L},
        field::SVector{N,Complex{BigFloat}}) where {N,L}
    return SVector{N,Complex{BigFloat}}(ntuple(row -> begin
        accumulator = zero(Complex{BigFloat})
        @inbounds for column in 1:N
            accumulator += conj(Complex{BigFloat}(alpha[column, row])) *
                           field[column]
        end
        accumulator
    end, N))
end

function _electric_dipole_value_bigfloat_3d(
        r::Vec3,
        rp::Vec3,
        k::Float64,
        q::SVector{3,Complex{BigFloat}})
    R_vec = SVector{3,BigFloat}(
        BigFloat(r[1]) - BigFloat(rp[1]),
        BigFloat(r[2]) - BigFloat(rp[2]),
        BigFloat(r[3]) - BigFloat(rp[3]),
    )
    R = sqrt(sum(abs2, R_vec))
    R > 0 || error(
        "electric_dipole_dyadic_3d requires distinct finite points.")
    direction_norm_squared = sum(abs2, R_vec)
    transverse_vector = cross(cross(R_vec, q), R_vec) /
                        direction_norm_squared
    near_vector = 2q - 3transverse_vector
    kb = BigFloat(k)
    expfac = exp(Complex{BigFloat}(0, -kb * R)) /
             (4 * BigFloat(pi))
    return expfac * (
        (kb^2 / R) * transverse_vector +
        (inv(R^3) + Complex{BigFloat}(0, 1) * kb / R^2) * near_vector)
end

function _electric_dipole_apply_bigfloat_3d(r::Vec3, rp::Vec3, k::Float64,
                                             q::CVec3)
    precision = _electric_dipole_exact_precision_3d(r, rp, k)
    return setprecision(BigFloat, precision) do
        qb = SVector{3,Complex{BigFloat}}(
            Complex{BigFloat}(q[1]),
            Complex{BigFloat}(q[2]),
            Complex{BigFloat}(q[3]),
        )
        value = _electric_dipole_value_bigfloat_3d(r, rp, k, qb)
        converted = CVec3(
            ComplexF64(value[1]),
            ComplexF64(value[2]),
            ComplexF64(value[3]),
        )
        all(isfinite, converted) ||
            throw(OverflowError(
                "electric dipole field is outside the representable ComplexF64 range."))
        return converted
    end
end

function _electric_dipole_alpha_apply_bigfloat_3d(
        r::Vec3,
        rp::Vec3,
        k::Float64,
        alpha,
        field::CVec3)
    precision = _electric_dipole_exact_precision_3d(r, rp, k)
    return setprecision(BigFloat, precision) do
        q = _alpha_apply_bigfloat_vector_3d(alpha, field)
        value = _electric_dipole_value_bigfloat_3d(r, rp, k, q)
        converted = CVec3(
            ComplexF64(value[1]),
            ComplexF64(value[2]),
            ComplexF64(value[3]),
        )
        all(isfinite, converted) ||
            throw(OverflowError(
                "DDA interaction field is outside the representable ComplexF64 range."))
        return converted
    end
end

@inline function _electric_dipole_alpha_apply_3d(
        r::Vec3,
        rp::Vec3,
        k::Float64,
        alpha,
        field::CVec3)
    q = _alpha_apply(alpha, field)
    if all(isfinite, q) &&
       !_alpha_field_product_requires_exact_3d(alpha, field, q)
        return _electric_dipole_apply_3d(r, rp, k, q)
    end
    return _electric_dipole_alpha_apply_bigfloat_3d(
        r, rp, k, alpha, field)
end

function _electric_dipole_alpha_adjoint_apply_bigfloat_3d(
        r::Vec3,
        rp::Vec3,
        k::Float64,
        alpha::_CMat3DDA,
        value::CVec3)
    precision = _electric_dipole_exact_precision_3d(r, rp, k)
    return setprecision(BigFloat, precision) do
        conjugated_value = SVector{3,Complex{BigFloat}}(ntuple(
            index -> conj(Complex{BigFloat}(value[index])), 3))
        green_conjugated = _electric_dipole_value_bigfloat_3d(
            r, rp, k, conjugated_value)
        green_adjoint = SVector{3,Complex{BigFloat}}(ntuple(
            index -> conj(green_conjugated[index]), 3))
        result = _alpha_adjoint_apply_bigfloat_vector_3d(
            alpha, green_adjoint)
        converted = CVec3(
            ComplexF64(result[1]),
            ComplexF64(result[2]),
            ComplexF64(result[3]),
        )
        all(isfinite, converted) ||
            throw(OverflowError(
                "adjoint DDA interaction is outside the representable ComplexF64 range."))
        return converted
    end
end

@inline function _electric_dipole_apply_with_geometry_3d(
    r::Vec3,
    rp::Vec3,
    k::Float64,
    q::CVec3,
    R::Float64,
    expfac::ComplexF64,
)
    all(isfinite, q) ||
        throw(ArgumentError("electric dipole moment must be finite."))
    q_scale = _largest_component(q)
    iszero(q_scale) && return zero(CVec3)
    _outside_safe_scale(q_scale, _DDA_SAFE_MOMENT_EXPONENT) &&
        return _electric_dipole_apply_bigfloat_3d(r, rp, k, q)

    # The double cross product keeps the transverse part accurate when the
    # moment is almost parallel to the line between the two points.
    direction = _source_power_of_two_scaled_direction(r - rp)
    transverse = _dipole_cross(_dipole_cross(direction, q), direction) /
                 sum(abs2, direction)
    value = expfac * (
        (k^2 / R) * transverse +
        (1 / R^3 + 1im * k / R^2) * (2q - 3transverse))
    return all(isfinite, value) ? value :
           _electric_dipole_apply_bigfloat_3d(r, rp, k, q)
end

@inline function _electric_dipole_alpha_block_3d(
    r::Vec3,
    rp::Vec3,
    k::Float64,
    alpha,
)
    if _electric_dipole_geometry_requires_exact_3d(r, rp, k)
        column1 = _electric_dipole_apply_bigfloat_3d(
            r, rp, k, _alpha_basis_vector_3d(alpha, 1))
        column2 = _electric_dipole_apply_bigfloat_3d(
            r, rp, k, _alpha_basis_vector_3d(alpha, 2))
        column3 = _electric_dipole_apply_bigfloat_3d(
            r, rp, k, _alpha_basis_vector_3d(alpha, 3))
        return _CMat3DDA((
            column1[1], column1[2], column1[3],
            column2[1], column2[2], column2[3],
            column3[1], column3[2], column3[3],
        ))
    end
    R, _, _, expfac = _electric_dipole_geometry_3d(r, rp, k)
    column1 = _electric_dipole_apply_with_geometry_3d(
        r, rp, k, _alpha_basis_vector_3d(alpha, 1), R, expfac)
    column2 = _electric_dipole_apply_with_geometry_3d(
        r, rp, k, _alpha_basis_vector_3d(alpha, 2), R, expfac)
    column3 = _electric_dipole_apply_with_geometry_3d(
        r, rp, k, _alpha_basis_vector_3d(alpha, 3), R, expfac)
    return _CMat3DDA((
        column1[1], column1[2], column1[3],
        column2[1], column2[2], column2[3],
        column3[1], column3[2], column3[3],
    ))
end

@inline function _electric_dipole_alpha_adjoint_apply_3d(
    r::Vec3,
    rp::Vec3,
    k::Float64,
    alpha::Number,
    value::CVec3,
)
    conjugated_value = CVec3(
        conj(value[1]), conj(value[2]), conj(value[3]))
    result = _electric_dipole_alpha_apply_3d(
        r, rp, k, alpha, conjugated_value)
    return CVec3(conj(result[1]), conj(result[2]), conj(result[3]))
end

@inline function _electric_dipole_alpha_adjoint_apply_3d(
    r::Vec3,
    rp::Vec3,
    k::Float64,
    alpha::_CMat3DDA,
    value::CVec3,
)
    try
        conjugated_value = CVec3(
            conj(value[1]), conj(value[2]), conj(value[3]))
        green_conjugated = _electric_dipole_apply_3d(
            r, rp, k, conjugated_value)
        green_adjoint = CVec3(
            conj(green_conjugated[1]),
            conj(green_conjugated[2]),
            conj(green_conjugated[3]),
        )
        alpha_adjoint = _CMat3DDA(adjoint(alpha))
        result = alpha_adjoint * green_adjoint
        if all(isfinite, result) &&
           !_alpha_field_product_requires_exact_3d(
               alpha_adjoint, green_adjoint, result)
            return result
        end
    catch err
        err isa OverflowError || rethrow()
    end
    return _electric_dipole_alpha_adjoint_apply_bigfloat_3d(
        r, rp, k, alpha, value)
end

"""
    electric_dipole_dyadic_3d(r, rp, k0)

Free-space electric dipole dyadic for the package convention `exp(+i omega t)`.
It maps normalized dipole moment `q = p / eps0` at `rp` to electric field at
`r`. The singular self term is not defined and must be handled by the chosen
polarizability model.
"""
function electric_dipole_dyadic_3d(r::Vec3, rp::Vec3, k0::Real)
    k = _finite_nonnegative_k0_3d(k0)
    return _electric_dipole_alpha_block_3d(r, rp, k, 1.0 + 0im)
end

@inline function _electric_dipole_apply_3d(r::Vec3, rp::Vec3, k::Float64, q::CVec3)
    _electric_dipole_geometry_requires_exact_3d(r, rp, k) &&
        return _electric_dipole_apply_bigfloat_3d(r, rp, k, q)
    R, _, _, expfac = _electric_dipole_geometry_3d(r, rp, k)
    return _electric_dipole_apply_with_geometry_3d(
        r, rp, k, q, R, expfac)
end

Base.size(A::DDAOperator3D) = (3 * A.grid.nvoxels, 3 * A.grid.nvoxels)
Base.eltype(::Type{<:DDAOperator3D}) = ComplexF64
Base.eltype(::DDAOperator3D) = ComplexF64

function Base.getindex(A::DDAOperator3D, row::Int, col::Int)
    1 <= row <= size(A, 1) || throw(BoundsError(A, (row, col)))
    1 <= col <= size(A, 2) || throw(BoundsError(A, (row, col)))
    i = _dda_voxel(row)
    j = _dda_voxel(col)
    a = _dda_component(row)
    b = _dda_component(col)
    if i == j
        return a == b ? 1.0 + 0im : 0.0 + 0im
    end
    iszero(A.alpha[j]) && return 0.0 + 0im
    block = _electric_dipole_alpha_block_3d(
        A.grid.centers[i], A.grid.centers[j], A.k0, A.alpha[j])
    return -block[a, b]
end

@noinline function _dda_operator_field_bigfloat_3d(
        A::DDAOperator3D,
        x::AbstractVector{ComplexF64},
        voxel::Int)
    return setprecision(
            BigFloat, _DDA_ACCUMULATION_FALLBACK_PRECISION) do
        total = SVector{3,Complex{BigFloat}}(ntuple(
            component -> Complex{BigFloat}(
                x[_dda_index(voxel, component)]), 3))
        observation = A.grid.centers[voxel]
        @inbounds for source_voxel in 1:A.grid.nvoxels
            source_voxel == voxel && continue
            alpha = A.alpha[source_voxel]
            iszero(alpha) && continue
            source_field = _read_field_component(x, source_voxel)
            dipole = _alpha_apply_bigfloat_vector_3d(
                alpha, source_field)
            total -= _electric_dipole_value_bigfloat_3d(
                observation,
                A.grid.centers[source_voxel],
                A.k0,
                dipole,
            )
        end
        converted = CVec3(
            ComplexF64(total[1]),
            ComplexF64(total[2]),
            ComplexF64(total[3]),
        )
        all(isfinite, converted) ||
            throw(OverflowError(
                "DDA operator output at voxel $voxel is outside the " *
                "representable ComplexF64 range."))
        return converted
    end
end

# The extended-range kernel owns fixed-precision MPFR values for one matvec.
# Reuse their significands instead of allocating immutable BigFloat products
# for every source/target pair. No workspace is shared with the operator.
const _DDAWideScratch = NTuple{46,BigFloat}
function _dda_wide_scratch()
    work = ntuple(_ -> BigFloat(0.; precision=_DDA_ACCUMULATION_FALLBACK_PRECISION), 46)
    pi_value = BigFloat(pi; precision=_DDA_ACCUMULATION_FALLBACK_PRECISION)
    ccall((:mpfr_mul_ui, libmpfr), Cint,
        (Ref{BigFloat}, Ref{BigFloat}, Culong, Cint), work[7], pi_value, 4, 0)
    work
end

@inline function _dda_wide_set!(out::BigFloat, value::Float64)
    ccall((:mpfr_set_d, libmpfr), Cint,
        (Ref{BigFloat}, Cdouble, Cint), out, value, 0)
    nothing
end
@inline function _dda_wide_add!(out::BigFloat, a::BigFloat, b::BigFloat)
    ccall((:mpfr_add, libmpfr), Cint,
        (Ref{BigFloat}, Ref{BigFloat}, Ref{BigFloat}, Cint), out, a, b, 0)
    nothing
end
@inline function _dda_wide_sub!(out::BigFloat, a::BigFloat, b::BigFloat)
    ccall((:mpfr_sub, libmpfr), Cint,
        (Ref{BigFloat}, Ref{BigFloat}, Ref{BigFloat}, Cint), out, a, b, 0)
    nothing
end
@inline function _dda_wide_mul!(out::BigFloat, a::BigFloat, b::BigFloat)
    ccall((:mpfr_mul, libmpfr), Cint,
        (Ref{BigFloat}, Ref{BigFloat}, Ref{BigFloat}, Cint), out, a, b, 0)
    nothing
end
@inline function _dda_wide_div!(out::BigFloat, a::BigFloat, b::BigFloat)
    ccall((:mpfr_div, libmpfr), Cint,
        (Ref{BigFloat}, Ref{BigFloat}, Ref{BigFloat}, Cint), out, a, b, 0)
    nothing
end
@inline function _dda_wide_scale!(out::BigFloat, value::BigFloat, scale::Int)
    ccall((:mpfr_mul_ui, libmpfr), Cint,
        (Ref{BigFloat}, Ref{BigFloat}, Culong, Cint), out, value, scale, 0)
    nothing
end

@inline function _dda_wide_complex_product!(out_re, out_im, ar, ai, br, bi, t1, t2)
    _dda_wide_mul!(t1, ar, br); _dda_wide_mul!(t2, ai, bi)
    _dda_wide_sub!(out_re, t1, t2)
    _dda_wide_mul!(t1, ar, bi); _dda_wide_mul!(t2, ai, br)
    _dda_wide_add!(out_im, t1, t2)
    nothing
end

function _dda_wide_moment!(s::_DDAWideScratch, alpha::Number, field::CVec3)
    _dda_wide_set!(s[31], Float64(real(alpha)))
    _dda_wide_set!(s[32], Float64(imag(alpha)))
    for axis in 1:3
        _dda_wide_set!(s[33], real(field[axis])); _dda_wide_set!(s[34], imag(field[axis]))
        _dda_wide_complex_product!(s[23+2axis], s[24+2axis],
            s[31], s[32], s[33], s[34], s[35], s[36])
    end
    nothing
end
function _dda_wide_moment!(s::_DDAWideScratch, alpha::_CMat3DDA, field::CVec3)
    for row in 1:3
        re, im = s[23+2row], s[24+2row]
        _dda_wide_set!(re, 0.); _dda_wide_set!(im, 0.)
        for column in 1:3
            _dda_wide_set!(s[31], real(alpha[row,column]))
            _dda_wide_set!(s[32], imag(alpha[row,column]))
            _dda_wide_set!(s[33], real(field[column])); _dda_wide_set!(s[34], imag(field[column]))
            _dda_wide_complex_product!(s[39], s[40],
                s[31], s[32], s[33], s[34], s[35], s[36])
            _dda_wide_add!(re, re, s[39]); _dda_wide_add!(im, im, s[40])
        end
    end
    nothing
end

function _dda_wide_geometry!(s::_DDAWideScratch, r::Vec3, rp::Vec3, k::Float64)
    _dda_wide_set!(s[4], 0.)
    for axis in 1:3
        _dda_wide_set!(s[31], r[axis]); _dda_wide_set!(s[32], rp[axis])
        _dda_wide_sub!(s[axis], s[31], s[32])
        _dda_wide_mul!(s[35], s[axis], s[axis])
        _dda_wide_add!(s[4], s[4], s[35])
    end
    ccall((:mpfr_sqrt, libmpfr), Cint,
        (Ref{BigFloat}, Ref{BigFloat}, Cint), s[5], s[4], 0)
    s[5] > 0 || error("electric_dipole_dyadic_3d requires distinct finite points.")
    _dda_wide_set!(s[6], k)
    _dda_wide_mul!(s[8], s[6], s[6]); _dda_wide_div!(s[8], s[8], s[5])
    # Preserve BigFloat's single-rounded integer powers before inversion.
    ccall((:mpfr_pow_ui, libmpfr), Cint,
        (Ref{BigFloat}, Ref{BigFloat}, Culong, Cint), s[38], s[5], 3, 0)
    ccall((:mpfr_ui_div, libmpfr), Cint,
        (Ref{BigFloat}, Culong, Ref{BigFloat}, Cint), s[9], 1, s[38], 0)
    _dda_wide_mul!(s[38], s[5], s[5]); _dda_wide_div!(s[10], s[6], s[38])
    _dda_wide_mul!(s[38], s[6], s[5])
    ccall((:mpfr_neg, libmpfr), Cint,
        (Ref{BigFloat}, Ref{BigFloat}, Cint), s[38], s[38], 0)
    ccall((:mpfr_sin_cos, libmpfr), Cint,
        (Ref{BigFloat}, Ref{BigFloat}, Ref{BigFloat}, Cint), s[12], s[11], s[38], 0)
    _dda_wide_div!(s[11], s[11], s[7]); _dda_wide_div!(s[12], s[12], s[7])
    nothing
end

function _dda_wide_interaction_component!(s::_DDAWideScratch, component::Int)
    second = component == 1 ? 2 : component == 2 ? 3 : 1
    third = component == 1 ? 3 : component == 2 ? 1 : 2
    qr, qi = s[23+2component], s[24+2component]
    # cross(cross(displacement, moment), displacement), in the same order
    # as the immutable component oracle; no longitudinal subtraction.
    for (part, qcomponent) in ((0, qr), (1, qi))
        _dda_wide_mul!(s[35], s[third], qcomponent)
        _dda_wide_mul!(s[36], s[component], s[23+2third+part])
        _dda_wide_sub!(s[13+part], s[35], s[36])
        _dda_wide_mul!(s[35], s[component], s[23+2second+part])
        _dda_wide_mul!(s[36], s[second], qcomponent)
        _dda_wide_sub!(s[15+part], s[35], s[36])
        _dda_wide_mul!(s[35], s[13+part], s[third])
        _dda_wide_mul!(s[36], s[15+part], s[second])
        _dda_wide_sub!(s[17+part], s[35], s[36])
        _dda_wide_div!(s[17+part], s[17+part], s[4])
        _dda_wide_scale!(s[35], qcomponent, 2)
        _dda_wide_scale!(s[36], s[17+part], 3)
        _dda_wide_sub!(s[19+part], s[35], s[36])
    end
    _dda_wide_complex_product!(s[21], s[22], s[9], s[10], s[19], s[20], s[35], s[36])
    _dda_wide_mul!(s[35], s[8], s[17]); _dda_wide_add!(s[21], s[35], s[21])
    _dda_wide_mul!(s[35], s[8], s[18]); _dda_wide_add!(s[22], s[35], s[22])
    _dda_wide_complex_product!(s[39], s[40], s[11], s[12], s[21], s[22], s[35], s[36])
    nothing
end

function _dda_operator_wide_3d!(s::_DDAWideScratch, A::DDAOperator3D,
        x::AbstractVector{ComplexF64}, voxel::Int)
    for component in 1:3
        value = x[_dda_index(voxel, component)]
        _dda_wide_set!(s[39+2component], real(value))
        _dda_wide_set!(s[40+2component], imag(value))
    end
    for source in 1:A.grid.nvoxels
        source == voxel && continue
        alpha = A.alpha[source]
        iszero(alpha) && continue
        _dda_wide_moment!(s, alpha, _read_field_component(x, source))
        _dda_wide_geometry!(s, A.grid.centers[voxel], A.grid.centers[source], A.k0)
        for component in 1:3
            _dda_wide_interaction_component!(s, component)
            _dda_wide_sub!(s[39+2component], s[39+2component], s[39])
            _dda_wide_sub!(s[40+2component], s[40+2component], s[40])
        end
    end
    converted = CVec3(ntuple(component -> ComplexF64(
        Float64(s[39+2component]), Float64(s[40+2component])), 3))
    all(isfinite, converted) || throw(OverflowError(
        "DDA operator output at voxel $voxel is outside the representable ComplexF64 range."))
    converted
end

@noinline function _dda_adjoint_operator_field_bigfloat_3d(
        A::DDAOperator3D,
        x::AbstractVector{ComplexF64},
        voxel::Int)
    return setprecision(
            BigFloat, _DDA_ACCUMULATION_FALLBACK_PRECISION) do
        total = SVector{3,Complex{BigFloat}}(ntuple(
            component -> Complex{BigFloat}(
                x[_dda_index(voxel, component)]), 3))
        alpha = A.alpha[voxel]
        if !iszero(alpha)
            observation = A.grid.centers[voxel]
            @inbounds for source_voxel in 1:A.grid.nvoxels
                source_voxel == voxel && continue
                source_field = _read_field_component(x, source_voxel)
                conjugated_field = SVector{3,Complex{BigFloat}}(ntuple(
                    component -> conj(Complex{BigFloat}(
                        source_field[component])), 3))
                conjugated_interaction =
                    _electric_dipole_value_bigfloat_3d(
                        observation,
                        A.grid.centers[source_voxel],
                        A.k0,
                        conjugated_field,
                    )
                adjoint_interaction =
                    SVector{3,Complex{BigFloat}}(ntuple(
                        component -> conj(
                            conjugated_interaction[component]), 3))
                total -= _alpha_adjoint_apply_bigfloat_vector_3d(
                    alpha, adjoint_interaction)
            end
        end
        converted = CVec3(
            ComplexF64(total[1]),
            ComplexF64(total[2]),
            ComplexF64(total[3]),
        )
        all(isfinite, converted) ||
            throw(OverflowError(
                "adjoint DDA operator output at voxel $voxel is outside " *
                "the representable ComplexF64 range."))
        return converted
    end
end

function LinearAlgebra.mul!(y::AbstractVector{ComplexF64},
                            A::DDAOperator3D,
                            x::AbstractVector{ComplexF64},
                            alpha_scale::Number,
                            beta_scale::Number)
    length(x) == size(A, 2) || throw(DimensionMismatch("x length must be $(size(A, 2))."))
    length(y) == size(A, 1) || throw(DimensionMismatch("y length must be $(size(A, 1))."))

    if iszero(alpha_scale)
        return _dda_scale_output_only_3d!(y, beta_scale)
    end

    xread = Base.mightalias(y, x) ? copy(x) : x
    overwrite = iszero(beta_scale)
    N = A.grid.nvoxels
    wide_scratch = nothing
    reuse_wide = rounding(BigFloat) == RoundNearest &&
        eltype(A.alpha) <: Union{Float64,ComplexF64,_CMat3DDA}
    # Output voxels are independent, but the matrix-free alloc budget
    # (test/test_mom3d.jl asserts < 1024 bytes) is tighter than the task-spawn
    # overhead of `Threads.@threads` (>= ~1.5 KB even for an empty loop), so
    # threading here would break it. `@inbounds` over the verified-safe indexing
    # (1 <= i,j <= N, components 1..3, xread/y length 3N) keeps the loop at zero
    # allocations while removing per-access bounds checks.
    @inbounds for i in 1:N
        Ei = _read_field_component(xread, i)
        ri = A.grid.centers[i]
        needs_fallback = false
        try
            for j in 1:N
                i == j && continue
                alphaj = A.alpha[j]
                iszero(alphaj) && continue
                Ei -= _electric_dipole_alpha_apply_3d(
                    ri, A.grid.centers[j], A.k0, alphaj,
                    _read_field_component(xread, j))
            end
        catch err
            err isa OverflowError || rethrow()
            needs_fallback = true
        end
        # Only a sum that leaves the Float64 range is repeated. A component that
        # vanishes by symmetry keeps its rounding error, which is as small as
        # that of the other components.
        if needs_fallback || !all(isfinite, Ei)
            if reuse_wide
                wide_scratch === nothing && (wide_scratch = _dda_wide_scratch())
                Ei = _dda_operator_wide_3d!(wide_scratch, A, xread, i)
            else
                Ei = _dda_operator_field_bigfloat_3d(A, xread, i)
            end
        end

        for a in 1:3
            idx = _dda_index(i, a)
            y[idx] = _dda_scaled_output_3d(
                Ei[a], y[idx], alpha_scale, beta_scale, overwrite, idx)
        end
    end
    return y
end

LinearAlgebra.mul!(y::AbstractVector{ComplexF64},
                   A::DDAOperator3D,
                   x::AbstractVector{ComplexF64}) =
    LinearAlgebra.mul!(y, A, x, one(ComplexF64), zero(ComplexF64))

Base.adjoint(A::DDAOperator3D) = DDAAdjointOperator3D(A)
Base.size(A::DDAAdjointOperator3D) = reverse(size(A.parent))
Base.eltype(::Type{<:DDAAdjointOperator3D}) = ComplexF64
Base.eltype(::DDAAdjointOperator3D) = ComplexF64
Base.getindex(A::DDAAdjointOperator3D, row::Int, col::Int) = conj(A.parent[col, row])

function LinearAlgebra.mul!(y::AbstractVector{ComplexF64},
                            Aadj::DDAAdjointOperator3D,
                            x::AbstractVector{ComplexF64},
                            alpha_scale::Number,
                            beta_scale::Number)
    A = Aadj.parent
    length(x) == size(Aadj, 2) || throw(DimensionMismatch("x length must be $(size(Aadj, 2))."))
    length(y) == size(Aadj, 1) || throw(DimensionMismatch("y length must be $(size(Aadj, 1))."))

    if iszero(alpha_scale)
        return _dda_scale_output_only_3d!(y, beta_scale)
    end

    xread = Base.mightalias(y, x) ? copy(x) : x
    overwrite = iszero(beta_scale)
    N = A.grid.nvoxels
    # Left serial for the same alloc-budget reason as the forward operator;
    # `@inbounds` is applied over the verified-safe indexing.
    @inbounds for i in 1:N
        Ei = _read_field_component(xread, i)
        alphai = A.alpha[i]
        if !iszero(alphai)
            ri = A.grid.centers[i]
            needs_fallback = false
            try
                for j in 1:N
                    i == j && continue
                    Ei -= _electric_dipole_alpha_adjoint_apply_3d(
                        ri, A.grid.centers[j], A.k0, alphai,
                        _read_field_component(xread, j))
                end
            catch err
                err isa OverflowError || rethrow()
                needs_fallback = true
            end
            if needs_fallback || !all(isfinite, Ei)
                Ei = _dda_adjoint_operator_field_bigfloat_3d(
                    A, xread, i)
            end
        end

        for a in 1:3
            idx = _dda_index(i, a)
            y[idx] = _dda_scaled_output_3d(
                Ei[a], y[idx], alpha_scale, beta_scale, overwrite, idx)
        end
    end
    return y
end

LinearAlgebra.mul!(y::AbstractVector{ComplexF64},
                   A::DDAAdjointOperator3D,
                   x::AbstractVector{ComplexF64}) =
    LinearAlgebra.mul!(y, A, x, one(ComplexF64), zero(ComplexF64))

function _dense_dda_system_size(grid::VoxelGrid3D)
    return try
        Base.Checked.checked_mul(3, grid.nvoxels)
    catch err
        err isa OverflowError || rethrow()
        throw(ArgumentError("DDA system dimension overflows Int"))
    end
end

function _validated_dense_dda_system_size(
        grid::VoxelGrid3D,
        max_output_bytes::Integer)
    system_size = _dense_dda_system_size(grid)
    matrix_bytes = _checked_array_payload_bytes(
        ComplexF64, system_size, system_size;
        label="dense DDA system matrix")
    _enforce_payload_limit(
        matrix_bytes, max_output_bytes,
        "dense DDA system matrix", "max_output_bytes")
    return system_size
end

function _direct_dda_solve_work_bytes(grid::VoxelGrid3D)
    system_size = _dense_dda_system_size(grid)
    # The flattened RHS/solution and their two returned CVec3 copies can all
    # coexist while the result is constructed. Material vectors are charged
    # at the supported full-tensor element size.
    field_payload = _checked_array_payload_bytes(
        ComplexF64, 4, system_size;
        label="direct DDA field buffers")
    material_payload = _checked_array_payload_bytes(
        _CMat3DDA, 2, grid.nvoxels;
        label="direct DDA material vectors")
    return _checked_dense_lu_work_bytes(
        ComplexF64,
        system_size,
        2,
        field_payload,
        material_payload;
        label="direct DDA solve",
        integer_vector_count=3,
    )
end

function _exact_direct_dda_solve_work_bytes(grid::VoxelGrid3D)
    system_size = _dense_dda_system_size(grid)
    material_payload = _checked_array_payload_bytes(
        _CMat3DDA, 2, grid.nvoxels;
        label="exact direct DDA material vectors")
    return _checked_exact_dense_solve_work_bytes(
        ComplexF64,
        system_size,
        3,
        7,
        8,
        material_payload;
        label="exact direct DDA solve",
    )
end

"""
    assemble_dda_3d(grid, k0, eps_r;
                    radiative_correction=false,
                    max_output_bytes=Sys.free_memory())

Assemble the dense coupled-dipole system

    E_i - sum_{j != i} G_EE(r_i, r_j) alpha_j E_j = E_inc_i

for isotropic complex relative permittivity `eps_r`.

Returns `(A, alpha, epsv)`, where `A` is a `3N x 3N` dense matrix.
"""
function assemble_dda_3d(
        grid::VoxelGrid3D, k0::Real, eps_r;
        radiative_correction::Bool=false,
        max_output_bytes::Integer=_default_max_dense_payload_bytes())
    k = _finite_positive_k0_3d(k0)
    N = grid.nvoxels
    system_size = _validated_dense_dda_system_size(
        grid, max_output_bytes)
    epsv = _coerce_epsr_material_3d(eps_r, N)
    alpha = _dda_polarizabilities_from_coerced(
        grid, k, epsv, radiative_correction)

    A = Matrix{ComplexF64}(I, system_size, system_size)
    # Each source voxel j writes a disjoint block of columns, so the assembly is
    # threaded over j when worker threads exist.
    if Threads.nthreads() > 1
        Threads.@threads for j in 1:N
            _dda_fill_block_column!(A, grid, alpha, k, j, N)
        end
    else
        for j in 1:N
            _dda_fill_block_column!(A, grid, alpha, k, j, N)
        end
    end

    return A, alpha, epsv
end

# Fill the 3 columns owned by source voxel j. Each j writes disjoint columns,
# so this is safe to run concurrently across j.
@inline function _dda_fill_block_column!(A::Matrix{ComplexF64}, grid::VoxelGrid3D,
                                         alpha, k::Float64, j::Int, N::Int)
    @inbounds begin
        alphaj = alpha[j]
        iszero(alphaj) && return nothing
        rj = grid.centers[j]
        for i in 1:N
            i == j && continue
            block = _electric_dipole_alpha_block_3d(
                grid.centers[i], rj, k, alphaj)
            for c in 1:3
                col = _dda_index(j, c)
                for a in 1:3
                    A[_dda_index(i, a), col] -= block[a, c]
                end
            end
        end
    end
    return nothing
end

"""
    planewave_dda_3d(grid, k_vec, E0, pol)

Evaluate a transverse plane wave at voxel centers:

    E_inc(r) = pol * E0 * exp(-i k_vec dot r)
"""
function planewave_dda_3d(grid::VoxelGrid3D, k_vec::Vec3, E0, pol)
    khat = _normalized_real_direction_dda_3d(k_vec, "k_vec")
    polv = _as_cvec3(pol, "pol")
    polhat = _normalized_complex_direction_dda_3d(polv, "pol")
    transverse_error = abs(dot(khat, polhat))
    transverse_error <= 1e-10 ||
        error("Plane-wave polarization must be transverse to k_vec; normalized dot=$transverse_error.")

    amp = ComplexF64(E0)
    isfinite(amp) ||
        throw(ArgumentError("E0 must be finite, got $E0."))
    amplitude_requires_exact =
        _source_scaled_vector_requires_fallback(amp, polv)
    field_amplitude = amplitude_requires_exact ? zero(CVec3) : polv * amp
    if !amplitude_requires_exact && !all(isfinite, field_amplitude)
        amplitude_requires_exact = true
    end
    Einc = Vector{CVec3}(undef, grid.nvoxels)
    for j in 1:grid.nvoxels
        center = grid.centers[j]
        needs_exact = amplitude_requires_exact ||
                      _source_phase_requires_fallback(1.0, k_vec, center)
        field = if needs_exact
            _source_scaled_phase_vector_exact(
                amp, polv, 1.0, k_vec, center, -1.0,
                "DDA plane-wave field")
        else
            phase = _source_phase(
                1.0, k_vec, center, -1.0,
                "DDA plane-wave phase")
            ordinary = field_amplitude * phase
            all(isfinite, ordinary) ? ordinary :
                _source_scaled_phase_vector_exact(
                    amp, polv, 1.0, k_vec, center, -1.0,
                    "DDA plane-wave field")
        end
        Einc[j] = field
    end
    return Einc
end

"""
    solve_dda_3d(grid, k0, eps_r, E_inc; radiative_correction=false)

Solve the 3D vector material scattering problem for the electric fields that
excite the voxels. [`total_field_dda_3d`](@ref) converts the result to the field
inside the material.

For `solver=:direct`, `max_matrix_bytes` bounds the combined raw payload of
the retained dense system, LU factors and pivots, worst-case material vectors,
and simultaneous flattened/returned field buffers.
The limit is rechecked against the larger bounded exact-factor workspace only
when ordinary and equilibrated IEEE factorization cannot verify the solve.

`solver=:gmres` and `solver=:fft_gmres` iterate without a stored matrix. Their
results are the same, but the second one sums the fields of the voxels by FFT
([`fft_dda_operator_3d`](@ref)) and is the choice for more than a few hundred
voxels.
"""
function solve_dda_3d(grid::VoxelGrid3D, k0::Real, eps_r, E_inc::AbstractVector;
                      radiative_correction::Bool=false,
                      solver::Symbol=:direct,
                      max_matrix_bytes::Integer=
                          _default_max_dense_payload_bytes(),
                      tol::Real=1e-8,
                      maxiter::Int=200,
                      memory::Int=20,
                      verbose::Bool=false,
                      check_gmres_convergence::Bool=true)
    tol = _float64(tol)
    solver in (:direct, :gmres, :fft_gmres) ||
        throw(ArgumentError(
            "Unsupported DDA solver: $solver " *
            "(expected :direct, :gmres, or :fft_gmres)."))
    solver == :direct && _enforce_payload_limit(
        _direct_dda_solve_work_bytes(grid),
        max_matrix_bytes,
        "direct DDA retained output and factorization",
        "max_matrix_bytes",
    )
    exact_work_bytes = solver == :direct ?
        _exact_direct_dda_solve_work_bytes(grid) : 0
    enforce_exact_work = () -> _enforce_payload_limit(
        exact_work_bytes,
        max_matrix_bytes,
        "exact direct DDA factorization and solve workspace",
        "max_matrix_bytes",
    )
    rhs = _flatten_fields_3d(E_inc, grid.nvoxels, "E_inc")

    if solver == :direct
        A, alpha, epsv = assemble_dda_3d(
            grid, k0, eps_r;
            radiative_correction=radiative_correction,
            max_output_bytes=max_matrix_bytes,
        )
        fac = _factor_dense_linear_system(
            A, ComplexF64, "direct DDA factorization";
            exact_fallback_check=enforce_exact_work)
        E_exc_flat = _solve_factored_linear_system(
            fac, A, rhs, "direct DDA solution";
            exact_fallback_check=enforce_exact_work)
        E_exc = _unflatten_fields_3d(E_exc_flat, grid.nvoxels)
        verified_factor = _ConditioningFactorization(fac, A)
        return DDAResult3D(E_exc, _unflatten_fields_3d(rhs, grid.nvoxels),
                           epsv, alpha, A, verified_factor, :direct, nothing,
                           grid, Float64(k0), radiative_correction)
    else
        operator = solver == :fft_gmres ? fft_dda_operator_3d : dda_operator_3d
        A = operator(
            grid, k0, eps_r;
            radiative_correction=radiative_correction,
        )
        E_exc_flat, stats = solve_gmres(
            A, rhs;
            memory=memory,
            tol=tol,
            maxiter=maxiter,
            verbose=verbose,
            check_gmres_convergence=check_gmres_convergence,
            check_true_residual=check_gmres_convergence,
        )
        E_exc = _unflatten_fields_3d(E_exc_flat, grid.nvoxels)
        return DDAResult3D(E_exc, _unflatten_fields_3d(rhs, grid.nvoxels),
                           A.eps_r, A.alpha, A, nothing, solver, stats,
                           grid, Float64(k0), radiative_correction)
    end
end

@inline _finite_dda_result_material_3d(value::Number) = isfinite(value)
@inline _finite_dda_result_material_3d(value::_CMat3DDA) =
    all(isfinite, value)
@inline _finite_dda_result_material_3d(::Any) = false

function _validate_dda_result_3d(
        res::DDAResult3D; require_system::Bool=false)
    N = res.grid.nvoxels
    length(res.grid.centers) == N ||
        throw(DimensionMismatch(
            "DDAResult3D grid has $(length(res.grid.centers)) centers, " *
            "expected $N."))
    length(res.grid.volumes) == N ||
        throw(DimensionMismatch(
            "DDAResult3D grid has $(length(res.grid.volumes)) volumes, " *
            "expected $N."))
    length(res.E_exc) == N ||
        throw(DimensionMismatch(
            "DDAResult3D E_exc length $(length(res.E_exc)) != $N."))
    length(res.E_inc) == N ||
        throw(DimensionMismatch(
            "DDAResult3D E_inc length $(length(res.E_inc)) != $N."))
    length(res.eps_r) == N ||
        throw(DimensionMismatch(
            "DDAResult3D eps_r length $(length(res.eps_r)) != $N."))
    length(res.alpha) == N ||
        throw(DimensionMismatch(
            "DDAResult3D alpha length $(length(res.alpha)) != $N."))
    _finite_positive_k0_3d(res.k0)

    @inbounds for j in 1:N
        center = res.grid.centers[j]
        all(isfinite, center) ||
            throw(ArgumentError(
                "DDAResult3D grid center $j must be finite, got $center."))
        volume = res.grid.volumes[j]
        isfinite(volume) && volume > 0.0 ||
            throw(ArgumentError(
                "DDAResult3D grid volume $j must be finite and positive, " *
                "got $volume."))
        all(isfinite, res.E_exc[j]) ||
            throw(ArgumentError(
                "DDAResult3D E_exc[$j] must be finite."))
        all(isfinite, res.E_inc[j]) ||
            throw(ArgumentError(
                "DDAResult3D E_inc[$j] must be finite."))
        _finite_dda_result_material_3d(res.eps_r[j]) ||
            throw(ArgumentError(
                "DDAResult3D eps_r[$j] must be a finite scalar or 3x3 " *
                "material tensor."))
        _finite_dda_result_material_3d(res.alpha[j]) ||
            throw(ArgumentError(
                "DDAResult3D alpha[$j] must be a finite scalar or 3x3 " *
                "polarizability tensor."))
    end

    if require_system
        system_size = try
            Base.checked_mul(3, N)
        catch err
            err isa OverflowError || rethrow()
            throw(ArgumentError(
                "DDAResult3D system dimension overflows Int."))
        end
        size(res.A) == (system_size, system_size) ||
            throw(DimensionMismatch(
                "DDAResult3D A has size $(size(res.A)), expected " *
                "($system_size, $system_size)."))
        _validate_known_matrix_entries(res.A, "DDAResult3D A")
    end
    return N
end

function _preflight_dda_field_output_3d(
        count::Int, output_count::Int,
        max_output_bytes::Integer, label::AbstractString)
    output_bytes = _checked_array_payload_bytes(
        CVec3, output_count, count; label=label)
    _enforce_payload_limit(
        output_bytes, max_output_bytes, label, "max_output_bytes")
    return nothing
end

"""
    induced_dipoles_dda_3d(result)

Return normalized induced electric dipoles `q_j = p_j / eps0 = alpha_j E_j`.
"""
function induced_dipoles_dda_3d(res::DDAResult3D)
    N = _validate_dda_result_3d(res)
    q = Vector{CVec3}(undef, N)
    for j in 1:N
        q[j] = _scaled_alpha_apply_3d(
            res.alpha[j], res.E_exc[j], 1.0,
            "DDA induced dipole", j)
    end
    return q
end

# Factors s of the field that a voxel loses to its own dipole: E = E_exc - s .* q.
function _voxel_own_field_factors_3d(
        grid::VoxelGrid3D, k0::Float64, radiative_correction::Bool)
    depolarization = something(_voxel_depolarization_3d(grid), Vec3(1/3, 1/3, 1/3))
    return CVec3(depolarization / grid.volumes[1]) .+
           (radiative_correction ? 1im * k0^3 / (6pi) : 0)
end

"""
    total_field_dda_3d(result)

Electric field inside the material at every voxel, as a `Vector{CVec3}`.

The solver works with the field that excites each voxel, `result.E_exc`. The
polarization of the voxel itself reduces it: for a cubic voxel the field inside
is `3/(eps_r + 2) * E_exc`. Use this field for maps of the internal field and for
absorbed power. A voxel of volume `V` absorbs `-k0*V*imag(eps_r)*norm(E)^2` times
the power density of an incident plane wave of unit amplitude.
"""
function total_field_dda_3d(res::DDAResult3D)
    dipoles = induced_dipoles_dda_3d(res)
    factors = _voxel_own_field_factors_3d(res.grid, res.k0, res.radiative_correction)
    return [_checked_total_field_3d(E - factors .* q, j)
            for (j, (E, q)) in enumerate(zip(res.E_exc, dipoles))]
end

function _checked_total_field_3d(field::CVec3, voxel::Int)
    all(isfinite, field) || throw(OverflowError(
        "field inside voxel $voxel is outside the representable ComplexF64 range."))
    return field
end

@noinline function _scattered_field_sum_bigfloat_dda_3d(
        res::DDAResult3D,
        observation::Vec3)
    bits=_DDA_ACCUMULATION_FALLBACK_PRECISION
    for center in res.grid.centers
        bits=max(bits,_source_radial_phase_precision(res.k0,observation,center))
    end
    return setprecision(BigFloat,bits) do
        total = zeros(Complex{BigFloat},3)
        budget=_MultiSourceExactBudget(_multi_exact_accumulator_bytes(3),_default_max_dense_payload_bytes())
        @inbounds for j in 1:res.grid.nvoxels
            iszero(res.alpha[j]) && continue
            dipole = _alpha_apply_bigfloat_vector_3d(
                res.alpha[j], res.E_exc[j])
            contribution = _electric_dipole_value_bigfloat_3d(
                observation, res.grid.centers[j], res.k0, dipole)
            for component in 1:3
                _source_exact_add_product!(total,component,budget,contribution[component])
            end
        end
        converted = CVec3(
            ComplexF64(total[1]),
            ComplexF64(total[2]),
            ComplexF64(total[3]),
        )
        all(isfinite, converted) ||
            throw(OverflowError(
                "DDA scattered field is outside the representable ComplexF64 range."))
        return converted
    end
end

function _scattered_field_sum_dda_3d(
        res::DDAResult3D,
        observation::Vec3)
    total = zero(CVec3)
    try
        @inbounds for j in 1:res.grid.nvoxels
            iszero(res.alpha[j]) && continue
            contribution = _electric_dipole_alpha_apply_3d(
                observation, res.grid.centers[j], res.k0,
                res.alpha[j], res.E_exc[j])
            total += contribution
        end
    catch err
        err isa OverflowError || rethrow()
        return _scattered_field_sum_bigfloat_dda_3d(res, observation)
    end
    return all(isfinite, total) ? total :
           _scattered_field_sum_bigfloat_dda_3d(res, observation)
end

@inline function _validate_dda_observation_points_3d(
        observations::AbstractVector{Vec3}, label::AbstractString)
    @inbounds for index in eachindex(observations)
        point = observations[index]
        all(isfinite, point) ||
            throw(ArgumentError(
                "$label observation point $index must be finite, got $point."))
    end
    return nothing
end

"""
    scattered_field_dda_3d(
        result, r_obs; max_output_bytes=Sys.free_memory())

Compute scattered electric field at observation points by summing the radiated
field of all induced dipoles. Observation points must not coincide with voxel
centers. `max_output_bytes` caps the raw payload of the returned vector before
result or observation validation.
"""
function scattered_field_dda_3d(
        res::DDAResult3D, r_obs::AbstractVector{Vec3};
        max_output_bytes::Integer=_default_max_dense_payload_bytes())
    _preflight_dda_field_output_3d(
        length(r_obs), 1, max_output_bytes,
        "DDA scattered-field output")
    _validate_dda_result_3d(res)
    _validate_dda_observation_points_3d(
        r_obs, "scattered_field_dda_3d")
    out = Vector{CVec3}(undef, length(r_obs))
    @inbounds for m in eachindex(r_obs)
        out[m] = _scattered_field_sum_dda_3d(res, r_obs[m])
    end
    return out
end

function _farfield_alpha_contribution_bigfloat_dda_3d(
        alpha,
        field::CVec3,
        k::Float64,
        supplied_direction::Vec3,
        center::Vec3)
    precision = max(
        _MULTI_SOURCE_EXACT_PRECISION,
        _source_directional_phase_precision(
            k, supplied_direction, center),
    )
    return setprecision(BigFloat, precision) do
        q = _alpha_apply_bigfloat_vector_3d(alpha, field)
        direction = SVector{3,BigFloat}(
            BigFloat(supplied_direction[1]),
            BigFloat(supplied_direction[2]),
            BigFloat(supplied_direction[3]),
        )
        direction_norm_squared = sum(abs2, direction)
        projected = cross(cross(direction, q), direction) /
                    direction_norm_squared
        phase_argument = BigFloat(k) * sum(
            direction[index] * BigFloat(center[index])
            for index in 1:3) / sqrt(direction_norm_squared)
        phase = exp(Complex{BigFloat}(0, phase_argument))
        prefactor = BigFloat(k)^2 / (4 * BigFloat(pi))
        value = phase * prefactor * projected
        converted = CVec3(
            ComplexF64(value[1]),
            ComplexF64(value[2]),
            ComplexF64(value[3]),
        )
        all(isfinite, converted) ||
            throw(OverflowError(
                "DDA far-field contribution is outside the representable ComplexF64 range."))
        return converted
    end
end

@inline function _farfield_alpha_contribution_dda_3d(
        alpha,
        field::CVec3,
        k::Float64,
        supplied_direction::Vec3,
        normalized_direction::Vec3,
        projection_direction::Vec3,
        center::Vec3,
        projection_norm_squared::Float64)
    q = _alpha_apply(alpha, field)
    if all(isfinite, q) &&
       !_alpha_field_product_requires_exact_3d(alpha, field, q)
        phase = _source_phase(
            k, normalized_direction, center, 1.0,
            "DDA far-field phase")
        projected = _dipole_cross(
            _dipole_cross(projection_direction, q),
            projection_direction) / projection_norm_squared
        contribution = phase * projected
        prefactor, scale_fraction, scale_exponent =
            _farfield_prefactor_dda_3d(k)
        value = iszero(scale_fraction) ?
                prefactor * contribution :
                _scale_farfield_vector_dda_3d(
                    contribution, scale_fraction, scale_exponent)
        all(isfinite, value) && return value
    end
    return _farfield_alpha_contribution_bigfloat_dda_3d(
        alpha, field, k, supplied_direction, center)
end

@inline function _dda_farfield_phase_requires_exact(
        res::DDAResult3D,
        supplied_direction::Vec3,
        normalized_direction::Vec3)
    _source_direction_span_requires_fallback(supplied_direction) &&
        return true
    @inbounds for center in res.grid.centers
        _source_phase_requires_fallback(
            res.k0, normalized_direction, center) && return true
    end
    return false
end

@inline function _directional_farfield_precision_3d(
        k::Float64,
        centers::Vector{Vec3},
        supplied_direction::Vec3,
        base_precision::Int)
    precision = _source_direction_span_requires_fallback(
        supplied_direction) ?
        max(base_precision, _MULTI_SOURCE_EXACT_PRECISION) :
        base_precision
    @inbounds for center in centers
        precision = max(
            precision,
            _source_directional_phase_precision(
                k, supplied_direction, center),
        )
    end
    return precision
end

@noinline function _farfield_sum_bigfloat_dda_3d(
        res::DDAResult3D,
        supplied_direction::Vec3)
    precision = _directional_farfield_precision_3d(
        res.k0, res.grid.centers, supplied_direction,
        _DDA_ACCUMULATION_FALLBACK_PRECISION)
    return setprecision(BigFloat, precision) do
        direction = SVector{3,BigFloat}(
            BigFloat(supplied_direction[1]),
            BigFloat(supplied_direction[2]),
            BigFloat(supplied_direction[3]),
        )
        direction_norm_squared = sum(abs2, direction)
        direction_norm = sqrt(direction_norm_squared)
        prefactor = BigFloat(res.k0)^2 / (4 * BigFloat(pi))
        total = zeros(Complex{BigFloat},3)
        budget=_MultiSourceExactBudget(_multi_exact_accumulator_bytes(3),_default_max_dense_payload_bytes())
        @inbounds for j in 1:res.grid.nvoxels
            iszero(res.alpha[j]) && continue
            q = _alpha_apply_bigfloat_vector_3d(
                res.alpha[j], res.E_exc[j])
            projected = cross(cross(direction, q), direction) /
                        direction_norm_squared
            phase_argument = BigFloat(res.k0) * sum(
                direction[index] *
                BigFloat(res.grid.centers[j][index])
                for index in 1:3) / direction_norm
            phase=exp(Complex{BigFloat}(0,phase_argument))
            for component in 1:3
                _source_exact_add_product!(total,component,budget,phase,prefactor,projected[component])
            end
        end
        converted = CVec3(
            ComplexF64(total[1]),
            ComplexF64(total[2]),
            ComplexF64(total[3]),
        )
        all(isfinite, converted) ||
            throw(OverflowError(
                "DDA far-field amplitude is outside the representable ComplexF64 range."))
        return converted
    end
end

function _farfield_sum_dda_3d(
        res::DDAResult3D,
        supplied_direction::Vec3,
        normalized_direction::Vec3)
    _dda_farfield_phase_requires_exact(
        res, supplied_direction, normalized_direction) &&
        return _farfield_sum_bigfloat_dda_3d(
            res, supplied_direction)
    projection_direction = _source_power_of_two_scaled_direction(
        supplied_direction)
    projection_norm_squared = sum(abs2, projection_direction)
    total = zero(CVec3)
    try
        @inbounds for j in 1:res.grid.nvoxels
            iszero(res.alpha[j]) && continue
            contribution = _farfield_alpha_contribution_dda_3d(
                res.alpha[j], res.E_exc[j], res.k0,
                supplied_direction, normalized_direction,
                projection_direction, res.grid.centers[j],
                projection_norm_squared)
            total += contribution
        end
    catch err
        err isa OverflowError || rethrow()
        return _farfield_sum_bigfloat_dda_3d(
            res, supplied_direction)
    end
    return all(isfinite, total) ? total :
           _farfield_sum_bigfloat_dda_3d(res, supplied_direction)
end

"""
    farfield_dda_3d(result, rhat; max_output_bytes=Sys.free_memory())

Return the far-field amplitude `F(rhat)` such that

    E_scat(r) ~= exp(-i k r) / r * F(rhat)

for unit observation direction `rhat`. The output-size keyword applies only to
the vector-of-directions overload.
"""
function farfield_dda_3d(res::DDAResult3D, rhat::Vec3)
    _validate_dda_result_3d(res)
    n = _normalized_real_direction_dda_3d(rhat, "rhat")
    return _farfield_sum_dda_3d(res, rhat, n)
end

function farfield_dda_3d(
        res::DDAResult3D, rhat::AbstractVector{Vec3};
        max_output_bytes::Integer=_default_max_dense_payload_bytes())
    _preflight_dda_field_output_3d(
        length(rhat), 1, max_output_bytes,
        "DDA far-field output")
    _validate_dda_result_3d(res)
    output = Vector{CVec3}(undef, length(rhat))
    @inbounds for index in eachindex(rhat)
        direction = rhat[index]
        normalized = _normalized_real_direction_dda_3d(direction, "rhat")
        output[index] = _farfield_sum_dda_3d(
            res, direction, normalized)
    end
    return output
end
