# CompositeOperator.jl — Impedance-loaded operator for matrix-free optimization
#
# Wraps any AbstractMatrix base operator (MLFMA, ACA, dense) with impedance
# perturbation:  Z(θ) = Z_base - Σ_p θ_p M_p   (resistive)
#            or  Z(θ) = Z_base - Σ_p (iθ_p) M_p (reactive)
#
# This enables GMRES-based optimization with fast operators without forming
# the full dense matrix.

export ImpedanceLoadedOperator, ImpedanceLoadedAdjointOperator

# A primitive real term in α(Z_base - Σ θₚMₚ)x can contain four finite
# Float64 factors. Their exact binary terms can span more than 8,300 bit
# positions. The allocation-heavy path is reserved for exceptional exponent
# ranges; ordinary products use the reusable ComplexF64 workspaces below.
const _COMPOSITE_PRODUCT_FALLBACK_PRECISION = 8704
const _COMPOSITE_SCALED_OUTPUT_FALLBACK_PRECISION = 4352

"""
    ImpedanceLoadedOperator(Z_base, Mp, theta)
    ImpedanceLoadedOperator(Z_base, Mp, theta, reactive)

Matrix-free operator representing Z(θ) = Z_base + Z_imp(θ) where
Z_imp = -Σ_p coeff_p * M_p.

Supports `mul!`, `adjoint`, and `size` for use with Krylov.jl GMRES.

# Arguments
- `Z_base`: any `AbstractMatrix{ComplexF64}` (MLFMAOperator, ACAOperator, dense Matrix)
- `Mp`: vector of sparse patch mass matrices
- `theta`: current impedance parameter vector
- `reactive`: positional `Bool` flag (defaults to `false` in the 3-argument form);
  if `true`, Z_imp = -Σ (iθ_p) M_p; otherwise Z_imp = -Σ θ_p M_p
"""
struct ImpedanceLoadedOperator{T<:AbstractMatrix{ComplexF64},
                                S<:AbstractMatrix} <: AbstractMatrix{ComplexF64}
    Z_base::T
    Mp::Vector{S}
    theta::Vector{Float64}
    reactive::Bool
    work_total::Vector{ComplexF64}
    work_term::Vector{ComplexF64}
    work_lock::ReentrantLock
    function ImpedanceLoadedOperator{T,S}(
        Z_base::T,
        Mp::Vector{S},
        theta::Vector{Float64},
        reactive::Bool,
    ) where {T<:AbstractMatrix{ComplexF64},S<:AbstractMatrix}
        _validate_impedance_inputs(Mp, theta, size(Z_base))
        row_count = size(Z_base, 1)
        return new{T,S}(
            Z_base, Mp, theta, reactive,
            zeros(ComplexF64, row_count),
            zeros(ComplexF64, row_count),
            ReentrantLock())
    end
end

function ImpedanceLoadedOperator(
    Z_base::T,
    Mp::Vector{S},
    theta::Vector{Float64},
    reactive::Bool,
) where {T<:AbstractMatrix{ComplexF64},S<:AbstractMatrix}
    return ImpedanceLoadedOperator{T,S}(Z_base, Mp, theta, reactive)
end

function ImpedanceLoadedOperator(Z_base::AbstractMatrix{ComplexF64},
                                  Mp::Vector{<:AbstractMatrix},
                                  theta::Vector{Float64})
    return ImpedanceLoadedOperator(Z_base, Mp, theta, false)
end

"""
    ImpedanceLoadedAdjointOperator

Conjugate transpose of an [`ImpedanceLoadedOperator`](@ref), returned by
`adjoint(A)`. It shares the data of its parent and supports `mul!`.
"""
struct ImpedanceLoadedAdjointOperator{T<:AbstractMatrix{ComplexF64},
                                       S<:AbstractMatrix} <: AbstractMatrix{ComplexF64}
    parent::ImpedanceLoadedOperator{T,S}
end

@inline function _composite_extreme_component(value::Real)
    iszero(value) && return false
    magnitude = abs(Float64(value))
    return !isfinite(magnitude) || magnitude < 2.0^-128 || magnitude >= 2.0^129
end
@inline _composite_extreme_factor(value::Number) =
    _composite_extreme_component(real(value)) || _composite_extreme_component(imag(value))
_composite_stored_values(::AbstractMatrix) = nothing
_composite_stored_values(matrix::StridedMatrix) = matrix
_composite_stored_values(matrix::SparseArrays.AbstractSparseMatrixCSC) = nonzeros(matrix)
_composite_stored_values(matrix::LocalMassMatrix) = matrix.vals
_composite_stored_values(matrix::Diagonal) = matrix.diag
_composite_stored_values(matrix::Union{LinearAlgebra.Adjoint,LinearAlgebra.Transpose,
                                     LinearAlgebra.Symmetric,LinearAlgebra.Hermitian}) =
    _composite_stored_values(parent(matrix))

# The input and the parameters stay below 2^400 in an ordinary product. Overflow
# then shows in the result, and underflow matters only if almost nothing is left
# of the whole result. The matrices are borrowed and mutable, so they are
# inspected at that moment and not when the operator is built.
const _COMPOSITE_SAFE_EXPONENT = 400

function _composite_has_extreme_matrix(A::ImpedanceLoadedOperator)
    values = _composite_stored_values(A.Z_base)
    # An arbitrary matrix-free base retains its own product safeguards.
    values === nothing || !_outside_safe_scale(
        _largest_component(values), _COMPOSITE_SAFE_EXPONENT) || return true
    @inbounds for patch in eachindex(A.theta)
        iszero(A.theta[patch]) && continue
        values = _composite_stored_values(A.Mp[patch])
        values === nothing && (values = A.Mp[patch])
        _outside_safe_scale(
            _largest_component(values), _COMPOSITE_SAFE_EXPONENT) && return true
    end
    return false
end

# ─── AbstractMatrix interface ──────────────────────────────────────

Base.size(A::ImpedanceLoadedOperator) = size(A.Z_base)
Base.size(A::ImpedanceLoadedOperator, d::Int) = size(A.Z_base, d)
Base.eltype(::ImpedanceLoadedOperator) = ComplexF64

Base.size(A::ImpedanceLoadedAdjointOperator) = size(A.parent)
Base.size(A::ImpedanceLoadedAdjointOperator, d::Int) = size(A.parent, d)
Base.eltype(::ImpedanceLoadedAdjointOperator) = ComplexF64

Base.adjoint(A::ImpedanceLoadedOperator) = ImpedanceLoadedAdjointOperator(A)
Base.adjoint(A::ImpedanceLoadedAdjointOperator) = A.parent

@inline function _composite_patch_factor(
        A::ImpedanceLoadedOperator,
        patch::Int,
        ::Val{ADJOINT}) where {ADJOINT}
    theta = A.theta[patch]
    if A.reactive
        return ComplexF64(0.0, ADJOINT ? theta : -theta)
    end
    return ComplexF64(-theta, 0.0)
end

@inline _composite_base_entry(
    A::ImpedanceLoadedOperator, row::Int, column::Int, ::Val{false}) =
    A.Z_base[row, column]

@inline _composite_base_entry(
    A::ImpedanceLoadedOperator, row::Int, column::Int, ::Val{true}) =
    conj(A.Z_base[column, row])

@inline _composite_mass_entry(
    A::ImpedanceLoadedOperator,
    patch::Int,
    row::Int,
    column::Int,
    ::Val{false}) = A.Mp[patch][row, column]

@inline _composite_mass_entry(
    A::ImpedanceLoadedOperator,
    patch::Int,
    row::Int,
    column::Int,
    ::Val{true}) = conj(A.Mp[patch][column, row])

@noinline function _composite_entry_bigfloat(
        A::ImpedanceLoadedOperator,
        row::Int,
        column::Int,
        adjoint_mode::Val{ADJOINT}) where {ADJOINT}
    return setprecision(
            BigFloat, _COMPOSITE_PRODUCT_FALLBACK_PRECISION) do
        total = Complex{BigFloat}(
            _composite_base_entry(A, row, column, adjoint_mode))
        @inbounds for patch in eachindex(A.theta)
            iszero(A.theta[patch]) && continue
            total +=
                Complex{BigFloat}(
                    _composite_patch_factor(A, patch, adjoint_mode)) *
                Complex{BigFloat}(
                    _composite_mass_entry(
                        A, patch, row, column, adjoint_mode))
        end
        converted = ComplexF64(total)
        isfinite(converted) ||
            throw(OverflowError(
                "ImpedanceLoadedOperator entry is outside the " *
                "representable ComplexF64 range at index " *
                "($row, $column)."))
        return converted
    end
end

function _composite_entry(
        A::ImpedanceLoadedOperator,
        row::Int,
        column::Int,
        adjoint_mode::Val{ADJOINT}) where {ADJOINT}
    length(A.Mp) == length(A.theta) ||
        throw(DimensionMismatch(
            "Mp length $(length(A.Mp)) must match " *
            "theta length $(length(A.theta))"))
    _validate_impedance_coefficients(A.theta)

    total = ComplexF64(
        _composite_base_entry(A, row, column, adjoint_mode))
    _composite_extreme_factor(total) &&
        return _composite_entry_bigfloat(A, row, column, adjoint_mode)
    @inbounds for patch in eachindex(A.theta)
        iszero(A.theta[patch]) && continue
        mass_entry = _composite_mass_entry(A, patch, row, column, adjoint_mode)
        (_composite_extreme_factor(A.theta[patch]) ||
         _composite_extreme_factor(mass_entry)) &&
            return _composite_entry_bigfloat(A, row, column, adjoint_mode)
        contribution =
            _composite_patch_factor(A, patch, adjoint_mode) *
            _composite_mass_entry(
                A, patch, row, column, adjoint_mode)
        combined = total + contribution
        real_magnitude = abs(real(total)) + abs(real(contribution))
        imag_magnitude = abs(imag(total)) + abs(imag(contribution))
        if !isfinite(combined) ||
           !isfinite(real_magnitude) ||
           !isfinite(imag_magnitude) ||
           _scaled_sum_requires_exact(total, contribution, combined)
            return _composite_entry_bigfloat(
                A, row, column, adjoint_mode)
        end
        total = combined
    end
    return total
end

Base.getindex(A::ImpedanceLoadedOperator, row::Int, column::Int) =
    _composite_entry(A, row, column, Val(false))

Base.getindex(A::ImpedanceLoadedAdjointOperator, row::Int, column::Int) =
    _composite_entry(A.parent, row, column, Val(true))

@noinline function _composite_scaled_output_bigfloat(
        value::ComplexF64,
        previous::ComplexF64,
        alpha_scale::Number,
        beta_scale::Number,
        overwrite::Bool,
        row::Int)
    return setprecision(
            BigFloat, _COMPOSITE_SCALED_OUTPUT_FALLBACK_PRECISION) do
        total = Complex{BigFloat}(alpha_scale) *
                Complex{BigFloat}(value)
        if !overwrite
            total += Complex{BigFloat}(beta_scale) *
                     Complex{BigFloat}(previous)
        end
        converted = ComplexF64(total)
        isfinite(converted) ||
            throw(OverflowError(
                "ImpedanceLoadedOperator scaled output is outside the " *
                "representable ComplexF64 range at row $row."))
        return converted
    end
end

@inline function _composite_scaled_output(
        value::ComplexF64,
        previous::ComplexF64,
        alpha_scale::Number,
        beta_scale::Number,
        overwrite::Bool,
        row::Int)
    if _composite_extreme_factor(value) || _composite_extreme_factor(alpha_scale) ||
       (!overwrite && (_composite_extreme_factor(previous) ||
                       _composite_extreme_factor(beta_scale)))
        return _composite_scaled_output_bigfloat(
            value, previous, alpha_scale, beta_scale, overwrite, row)
    end
    alpha_term = alpha_scale * value
    if overwrite
        converted = ComplexF64(alpha_term)
        return isfinite(converted) ? converted :
               _composite_scaled_output_bigfloat(
                   value, previous, alpha_scale, beta_scale, true, row)
    end

    beta_term = beta_scale * previous
    combined = alpha_term + beta_term
    real_magnitude = abs(real(alpha_term)) + abs(real(beta_term))
    imag_magnitude = abs(imag(alpha_term)) + abs(imag(beta_term))
    converted = ComplexF64(combined)
    if isfinite(converted) &&
       isfinite(real_magnitude) &&
       isfinite(imag_magnitude) &&
       !_scaled_sum_requires_exact(alpha_term, beta_term, combined)
        return converted
    end
    return _composite_scaled_output_bigfloat(
        value, previous, alpha_scale, beta_scale, false, row)
end

# total += factor * M * x (or M' * x). The two stored types touch only the rows
# of their patch, so many small patches cost no more than their entries.
function _composite_add_patch!(
        total::Vector{ComplexF64},
        work::Vector{ComplexF64},
        matrix::LocalMassMatrix,
        factor::ComplexF64,
        input::AbstractVector{ComplexF64},
        ::Val{ADJOINT}) where {ADJOINT}
    targets, sources = ADJOINT ? (matrix.cols, matrix.rows) :
                       (matrix.rows, matrix.cols)
    @inbounds for position in eachindex(matrix.vals)
        value = ADJOINT ? conj(matrix.vals[position]) : matrix.vals[position]
        total[targets[position]] +=
            factor * (value * input[sources[position]])
    end
    return nothing
end

function _composite_add_patch!(
        total::Vector{ComplexF64},
        work::Vector{ComplexF64},
        matrix::SparseArrays.AbstractSparseMatrixCSC,
        factor::ComplexF64,
        input::AbstractVector{ComplexF64},
        ::Val{ADJOINT}) where {ADJOINT}
    rows = rowvals(matrix)
    values = nonzeros(matrix)
    @inbounds for column in axes(matrix, 2), position in nzrange(matrix, column)
        if ADJOINT
            total[column] +=
                factor * (conj(values[position]) * input[rows[position]])
        else
            total[rows[position]] += factor * (values[position] * input[column])
        end
    end
    return nothing
end

function _composite_add_patch!(
        total::Vector{ComplexF64},
        work::Vector{ComplexF64},
        matrix::AbstractMatrix,
        factor::ComplexF64,
        input::AbstractVector{ComplexF64},
        ::Val{ADJOINT}) where {ADJOINT}
    mul!(work, ADJOINT ? adjoint(matrix) : matrix, input)
    @inbounds for row in eachindex(total)
        total[row] += factor * work[row]
    end
    return nothing
end

function _composite_unscaled_product!(
        A::ImpedanceLoadedOperator,
        input::AbstractVector{ComplexF64},
        adjoint_mode::Val{ADJOINT}) where {ADJOINT}
    largest_input = _largest_component(input)
    (_outside_safe_scale(largest_input, _COMPOSITE_SAFE_EXPONENT) ||
     _outside_safe_scale(
         _largest_component(A.theta), _COMPOSITE_SAFE_EXPONENT)) &&
        return false
    try
        mul!(A.work_total, ADJOINT ? adjoint(A.Z_base) : A.Z_base, input)
        @inbounds for patch in eachindex(A.theta)
            iszero(A.theta[patch]) && continue
            _composite_add_patch!(
                A.work_total, A.work_term, A.Mp[patch],
                ComplexF64(_composite_patch_factor(A, patch, adjoint_mode)),
                input, adjoint_mode)
        end
    catch error
        error isa OverflowError || rethrow()
        return false
    end
    all(isfinite, A.work_total) || return false
    return iszero(largest_input) ||
           _largest_component(A.work_total) >= _TINY_RESULT ||
           !_composite_has_extreme_matrix(A)
end

@noinline function _composite_scaled_product_bigfloat!(
        output::Vector{ComplexF64},
        A::ImpedanceLoadedOperator,
        input::AbstractVector{ComplexF64},
        previous::AbstractVector{ComplexF64},
        alpha_scale::Number,
        beta_scale::Number,
        overwrite::Bool,
        adjoint_mode::Val{ADJOINT}) where {ADJOINT}
    return setprecision(
            BigFloat, _COMPOSITE_PRODUCT_FALLBACK_PRECISION) do
        alpha_big = Complex{BigFloat}(alpha_scale)
        beta_big = overwrite ? zero(Complex{BigFloat}) :
                   Complex{BigFloat}(beta_scale)
        @inbounds for row in eachindex(output)
            product = zero(Complex{BigFloat})
            for column in axes(A, 2)
                product +=
                    Complex{BigFloat}(
                        _composite_base_entry(
                            A, row, column, adjoint_mode)) *
                    Complex{BigFloat}(input[column])
            end
            for patch in eachindex(A.theta)
                iszero(A.theta[patch]) && continue
                patch_product = zero(Complex{BigFloat})
                for column in axes(A, 2)
                    patch_product +=
                        Complex{BigFloat}(
                            _composite_mass_entry(
                                A, patch, row, column,
                                adjoint_mode)) *
                        Complex{BigFloat}(input[column])
                end
                product +=
                    Complex{BigFloat}(
                        _composite_patch_factor(
                            A, patch, adjoint_mode)) *
                    patch_product
            end

            total = alpha_big * product
            if !overwrite
                total += beta_big * Complex{BigFloat}(previous[row])
            end
            converted = ComplexF64(total)
            isfinite(converted) ||
                throw(OverflowError(
                    "ImpedanceLoadedOperator scaled product is outside " *
                    "the representable ComplexF64 range at row $row."))
            output[row] = converted
        end
        return output
    end
end

function _composite_mul!(
        y::AbstractVector{ComplexF64},
        A::ImpedanceLoadedOperator,
        x::AbstractVector{ComplexF64},
        alpha_scale::Number,
        beta_scale::Number,
        adjoint_mode::Val{ADJOINT}) where {ADJOINT}
    N = size(A, 1)
    length(x) == N ||
        throw(DimensionMismatch("x length $(length(x)) != $N"))
    length(y) == N ||
        throw(DimensionMismatch("y length $(length(y)) != $N"))
    length(A.Mp) == length(A.theta) ||
        throw(DimensionMismatch(
            "Mp length $(length(A.Mp)) must match " *
            "theta length $(length(A.theta))"))
    if iszero(alpha_scale)
        if iszero(beta_scale)
            fill!(y, zero(ComplexF64))
        elseif beta_scale != one(beta_scale)
            lock(A.work_lock)
            try
                @inbounds for row in eachindex(y)
                    A.work_term[row] = _composite_scaled_output(
                        zero(ComplexF64), y[row], alpha_scale,
                        beta_scale, false, row)
                end
                copyto!(y, A.work_term)
            finally
                unlock(A.work_lock)
            end
        end
        return y
    end
    _validate_impedance_coefficients(A.theta)

    input_read = Base.mightalias(y, x) ? copy(x) : x
    overwrite = iszero(beta_scale)
    lock(A.work_lock)
    try
        if _composite_unscaled_product!(A, input_read, adjoint_mode)
            @inbounds for row in eachindex(A.work_total)
                A.work_term[row] = _composite_scaled_output(
                    A.work_total[row], y[row],
                    alpha_scale, beta_scale, overwrite, row)
            end
        else
            _composite_scaled_product_bigfloat!(
                A.work_term, A, input_read, y,
                alpha_scale, beta_scale, overwrite, adjoint_mode)
        end
        copyto!(y, A.work_term)
    finally
        unlock(A.work_lock)
    end
    return y
end

# ─── Forward matvec: y = Z(θ) * x ─────────────────────────────────

function LinearAlgebra.mul!(y::AbstractVector{ComplexF64},
                            A::ImpedanceLoadedOperator,
                            x::AbstractVector{ComplexF64},
                            alpha_scale::Number,
                            beta_scale::Number)
    return _composite_mul!(
        y, A, x, alpha_scale, beta_scale, Val(false))
end

LinearAlgebra.mul!(y::AbstractVector{ComplexF64},
                   A::ImpedanceLoadedOperator,
                   x::AbstractVector{ComplexF64}) =
    LinearAlgebra.mul!(y, A, x, one(ComplexF64), zero(ComplexF64))

function Base.:*(A::ImpedanceLoadedOperator, x::AbstractVector)
    y = zeros(ComplexF64, size(A, 1))
    mul!(y, A, _complex_vector_input(x))
    return y
end

# ─── Adjoint matvec: y = Z(θ)' * x ────────────────────────────────

function LinearAlgebra.mul!(y::AbstractVector{ComplexF64},
                            A::ImpedanceLoadedAdjointOperator,
                            x::AbstractVector{ComplexF64},
                            alpha_scale::Number,
                            beta_scale::Number)
    return _composite_mul!(
        y, A.parent, x, alpha_scale, beta_scale, Val(true))
end

LinearAlgebra.mul!(y::AbstractVector{ComplexF64},
                   A::ImpedanceLoadedAdjointOperator,
                   x::AbstractVector{ComplexF64}) =
    LinearAlgebra.mul!(y, A, x, one(ComplexF64), zero(ComplexF64))

function Base.:*(A::ImpedanceLoadedAdjointOperator, x::AbstractVector)
    y = zeros(ComplexF64, size(A, 1))
    mul!(y, A, _complex_vector_input(x))
    return y
end
