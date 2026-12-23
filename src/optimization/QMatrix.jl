# QMatrix.jl — Build the Q matrix for the quadratic far-field objective
#
# Q_mn = Σ_q w_q (p†·g_m)* (p†·g_n)
# J(θ) = I† Q I  (radiated power in selected direction/polarization)

export FarFieldQMatrix, SumQMatrix, build_Q, build_Q_operator, apply_Q
export pol_linear_x, pol_linear_y, pol_copolar, cap_mask, direction_mask

function _validate_hermitian_objective_matrix(
        Q::AbstractMatrix,
        label::AbstractString)
    valid = if eltype(Q) <: _ComplexInteger
        size(Q,1) == size(Q,2) && all(
            big(Q[i,j]) == conj(big(Q[j,i])) for j in axes(Q,2) for i in 1:j)
    else
        LinearAlgebra.ishermitian(Q)
    end
    valid ||
        throw(ArgumentError(
            "$label must be Hermitian because adjoint gradients use Q*I " *
            "as the derivative of Re(I' * Q * I). Symmetrize the matrix " *
            "or rebuild it with build_Q."))
    return nothing
end

# A term of G'WGx has five operator factors and one input factor. While the
# largest component of every array stays inside these limits, no sum overflows and
# whatever underflows is far below the last digit of the largest result. Small
# entries next to ordinary ones, such as rounding noise, are harmless.
const _FARFIELD_Q_SAFE_FACTOR_EXPONENT = 64
const _FARFIELD_Q_SAFE_INPUT_EXPONENT = 400

_farfield_q_has_extreme_operator_factor(
        G_mat::Matrix{ComplexF64},
        weights::Vector{Float64},
        pol::Matrix{ComplexF64}) =
    _outside_safe_scale(
        _largest_component(G_mat), _FARFIELD_Q_SAFE_FACTOR_EXPONENT) ||
    _outside_safe_scale(
        _largest_component(weights), _FARFIELD_Q_SAFE_FACTOR_EXPONENT) ||
    _outside_safe_scale(
        _largest_component(pol), _FARFIELD_Q_SAFE_FACTOR_EXPONENT)

"""
    FarFieldQMatrix

Matrix-free representation of the Hermitian far-field objective matrix
`Q = G' W G`. It stores the radiation-vector matrix and applies `Q*x`
without forming the dense `N x N` matrix.

The reusable workspaces belong to the operator and must not overlap each
other or the input/output vectors. External input and output may alias.
"""
struct FarFieldQMatrix <: AbstractMatrix{ComplexF64}
    G_mat::Matrix{ComplexF64}
    weights::Vector{Float64}
    pol::Matrix{ComplexF64}
    mask::Union{Nothing,BitVector}
    N::Int
    work::Vector{ComplexF64}
    field::Vector{ComplexF64}
    work_lock::ReentrantLock
    extreme_operator_factor::Bool
    function FarFieldQMatrix(G_mat,weights,pol,mask,N,work,field,
            work_lock,extreme_operator_factor)
        # Preserve the default constructor's field conversions before checking
        # ownership: conversion may create disjoint copies of borrowed inputs.
        operator = new(G_mat,weights,pol,mask,N,work,field,
                       work_lock,extreme_operator_factor)
        _q_validate_owned_graph(operator)
        return operator
    end
end

FarFieldQMatrix(G_mat::Matrix{ComplexF64},
                weights::Vector{Float64},
                pol::Matrix{ComplexF64},
                mask::Union{Nothing,BitVector},
                N::Int) =
    FarFieldQMatrix(
        G_mat, weights, pol, mask, N,
        zeros(ComplexF64, N), zeros(ComplexF64, 3length(weights)),
        ReentrantLock(),
        _farfield_q_has_extreme_operator_factor(
            G_mat, weights, pol))

FarFieldQMatrix(G_mat::Matrix{ComplexF64},
                weights::Vector{Float64},
                pol::Matrix{ComplexF64},
                mask::Union{Nothing,BitVector},
                N::Int,
                work::Vector{ComplexF64},
                work_lock::ReentrantLock) =
    FarFieldQMatrix(
        G_mat, weights, pol, mask, N, work,
        zeros(ComplexF64, 3length(weights)), work_lock,
        _farfield_q_has_extreme_operator_factor(
            G_mat, weights, pol))

# A primitive real term in G'WGx contains up to six finite Float64 factors.
# Their exact product needs at most 12588 bits; the number of addressable
# quadrature/input terms adds fewer than 70 bits. Keep the remainder as guard
# precision in the exceptional path.
const _FARFIELD_Q_FALLBACK_PRECISION = 12800
const _FARFIELD_Q_SCALED_OUTPUT_FALLBACK_PRECISION = 4352

@inline function _farfield_q_product_underflowed(
        left::Number,
        right::Number,
        product::ComplexF64)
    product_scale = max(abs(real(product)), abs(imag(product)))
    product_scale >= floatmin(Float64) && return false
    return !iszero(product_scale) ||
           (!iszero(left) && !iszero(right))
end

@inline function _farfield_q_product_requires_exact(
        left::Number,
        right::Number,
        product::ComplexF64)
    _farfield_q_product_underflowed(left, right, product) && return true
    left_value = ComplexF64(left)
    right_value = ComplexF64(right)
    real_magnitude =
        abs(real(left_value) * real(right_value)) +
        abs(imag(left_value) * imag(right_value))
    imag_magnitude =
        abs(real(left_value) * imag(right_value)) +
        abs(imag(left_value) * real(right_value))
    return _matrixfree_complex_reduction_requires_exact(
        product, real_magnitude, imag_magnitude, 2)
end

@inline function _farfield_q_projection_checked(
        polarization::SVector{3,ComplexF64},
        radiation::SVector{3,ComplexF64})
    total = zero(ComplexF64)
    @inbounds for component in 1:3
        left = conj(polarization[component])
        right = radiation[component]
        term = left * right
        _farfield_q_product_requires_exact(left, right, term) &&
            return total, true
        next_total = total + term
        (!isfinite(next_total) ||
         _scaled_sum_requires_exact(total, term, next_total)) &&
            return next_total, true
        total = next_total
    end
    return total, false
end

@inline function _farfield_q_projection_bigfloat(
        Q::FarFieldQMatrix,
        q::Int,
        column::Int)
    offset = 3 * (q - 1)
    total = zero(Complex{BigFloat})
    @inbounds for component in 1:3
        total += conj(Complex{BigFloat}(Q.pol[component, q])) *
                 Complex{BigFloat}(Q.G_mat[offset + component, column])
    end
    return total
end

@noinline function _farfield_q_product_bigfloat!(
        result::Vector{ComplexF64},
        Q::FarFieldQMatrix,
        input::AbstractVector{ComplexF64},
        alpha_scale::Number=one(ComplexF64),
        beta_scale::Number=zero(ComplexF64),
        previous::Union{Nothing,AbstractVector{ComplexF64}}=nothing)
    bits = previous === nothing ? _FARFIELD_Q_FALLBACK_PRECISION :
           _farfield_q_scaled_product_precision(
               Q, input, alpha_scale, beta_scale, previous)
    return setprecision(BigFloat, bits) do
        alpha_big = Complex{BigFloat}(alpha_scale)
        beta_big = Complex{BigFloat}(beta_scale)
        quadrature_count = length(Q.weights)
        if Q.N <= quadrature_count
            totals = fill(zero(Complex{BigFloat}), Q.N)
            @inbounds for q in 1:quadrature_count
                Q.mask !== nothing && !Q.mask[q] && continue
                projected_input = zero(Complex{BigFloat})
                for n in 1:Q.N
                    projected_input +=
                        _farfield_q_projection_bigfloat(Q, q, n) *
                        Complex{BigFloat}(input[n])
                end
                weight = BigFloat(Q.weights[q])
                for m in 1:Q.N
                    totals[m] += weight *
                        conj(_farfield_q_projection_bigfloat(Q, q, m)) *
                        projected_input
                end
            end
            @inbounds for m in 1:Q.N
                total = totals[m]
                if previous !== nothing
                    total = alpha_big * total
                    iszero(beta_scale) ||
                        (total += beta_big * Complex{BigFloat}(previous[m]))
                end
                converted = ComplexF64(total)
                isfinite(converted) ||
                    throw(OverflowError(
                        "FarFieldQMatrix product is outside the " *
                        "representable ComplexF64 range at row $m."))
                result[m] = converted
            end
        else
            projected_inputs = fill(
                zero(Complex{BigFloat}), quadrature_count)
            @inbounds for q in 1:quadrature_count
                Q.mask !== nothing && !Q.mask[q] && continue
                for n in 1:Q.N
                    projected_inputs[q] +=
                        _farfield_q_projection_bigfloat(Q, q, n) *
                        Complex{BigFloat}(input[n])
                end
            end
            @inbounds for m in 1:Q.N
                total = zero(Complex{BigFloat})
                for q in 1:quadrature_count
                    Q.mask !== nothing && !Q.mask[q] && continue
                    total += BigFloat(Q.weights[q]) *
                        conj(_farfield_q_projection_bigfloat(Q, q, m)) *
                        projected_inputs[q]
                end
                if previous !== nothing
                    total = alpha_big * total
                    iszero(beta_scale) ||
                        (total += beta_big * Complex{BigFloat}(previous[m]))
                end
                converted = ComplexF64(total)
                isfinite(converted) ||
                    throw(OverflowError(
                        "FarFieldQMatrix product is outside the " *
                        "representable ComplexF64 range at row $m."))
                result[m] = converted
            end
        end
        return result
    end
end

function _farfield_q_product_checked!(
        result::Vector{ComplexF64},
        Q::FarFieldQMatrix,
        input::AbstractVector{ComplexF64},
        defer_exact::Val{DEFER}=Val(false)) where {DEFER}
    fill!(result, zero(ComplexF64))
    quadrature_count = length(Q.weights)
    @inbounds for q in 1:quadrature_count
        Q.mask !== nothing && !Q.mask[q] && continue
        offset = 3 * (q - 1)
        polarization = SVector{3,ComplexF64}(
            Q.pol[1, q], Q.pol[2, q], Q.pol[3, q])
        projected_input = zero(ComplexF64)
        for n in 1:Q.N
            radiation = SVector{3,ComplexF64}(
                Q.G_mat[offset + 1, n],
                Q.G_mat[offset + 2, n],
                Q.G_mat[offset + 3, n])
            projection, projection_requires_exact =
                _farfield_q_projection_checked(
                    polarization, radiation)
            projection_requires_exact &&
                return DEFER ? false : _farfield_q_product_bigfloat!(result, Q, input)
            term = projection * input[n]
            _farfield_q_product_requires_exact(
                projection, input[n], term) &&
                return DEFER ? false : _farfield_q_product_bigfloat!(result, Q, input)
            next_projected_input = projected_input + term
            (!isfinite(next_projected_input) ||
             _scaled_sum_requires_exact(
                 projected_input, term, next_projected_input)) &&
                return DEFER ? false : _farfield_q_product_bigfloat!(result, Q, input)
            projected_input = next_projected_input
        end
        isfinite(projected_input) ||
            return DEFER ? false : _farfield_q_product_bigfloat!(result, Q, input)

        weight = Q.weights[q]
        for m in 1:Q.N
            radiation = SVector{3,ComplexF64}(
                Q.G_mat[offset + 1, m],
                Q.G_mat[offset + 2, m],
                Q.G_mat[offset + 3, m])
            projection, projection_requires_exact =
                _farfield_q_projection_checked(
                    polarization, radiation)
            projection_requires_exact &&
                return DEFER ? false : _farfield_q_product_bigfloat!(result, Q, input)
            weighted_projection = weight * conj(projection)
            _farfield_q_product_requires_exact(
                weight, conj(projection), weighted_projection) &&
                return DEFER ? false : _farfield_q_product_bigfloat!(result, Q, input)
            contribution = weighted_projection * projected_input
            _farfield_q_product_requires_exact(
                weighted_projection, projected_input, contribution) &&
                return DEFER ? false : _farfield_q_product_bigfloat!(result, Q, input)
            next_result = result[m] + contribution
            (!isfinite(next_result) ||
             _scaled_sum_requires_exact(
                 result[m], contribution, next_result)) &&
                return DEFER ? false : _farfield_q_product_bigfloat!(result, Q, input)
            result[m] = next_result
        end
    end
    all(isfinite, result) ||
        return DEFER ? false : _farfield_q_product_bigfloat!(result, Q, input)
    return result
end

# The next group of neighbouring active directions behind `last`.
_next_active_directions(::Nothing, last::Int, count::Int) = last+1:count
function _next_active_directions(mask::BitVector, last::Int, count::Int)
    first = findnext(mask, last + 1)
    first === nothing && return count+1:count
    stop = findnext(!, mask, first)
    return first:(stop === nothing ? count : stop - 1)
end

# Q*x in two matrix products: the field of x in every active direction, then its
# weighted co-polar part projected back. The error is that of any Float64 sum, so
# a row that vanishes by symmetry holds rounding noise. The checked kernel is only
# for numbers that could overflow or underflow.
function _farfield_q_product!(
        result::Vector{ComplexF64},
        Q::FarFieldQMatrix,
        input::AbstractVector{ComplexF64},
        defer_exact::Val=Val(false))
    largest_input = _largest_component(input)
    if Q.extreme_operator_factor ||
       _outside_safe_scale(largest_input, _FARFIELD_Q_SAFE_INPUT_EXPONENT)
        return _farfield_q_product_checked!(result, Q, input, defer_exact)
    end

    fill!(result, zero(ComplexF64))
    largest_field = 0.0
    largest_weighted = 0.0
    direction_count = length(Q.weights)
    directions = _next_active_directions(Q.mask, 0, direction_count)
    while !isempty(directions)
        rows = 3first(directions)-2:3last(directions)
        radiation = view(Q.G_mat, rows, :)
        field = view(Q.field, rows)
        mul!(field, radiation, input)
        largest_field = max(largest_field, _largest_component(field))
        @inbounds for (index, q) in enumerate(directions)
            offset = 3 * (index - 1)
            polarization = SVector{3,ComplexF64}(
                Q.pol[1, q], Q.pol[2, q], Q.pol[3, q])
            amplitude = Q.weights[q] * dot(polarization, SVector{3,ComplexF64}(
                field[offset + 1], field[offset + 2], field[offset + 3]))
            for component in 1:3
                field[offset + component] = polarization[component] * amplitude
            end
        end
        largest_weighted = max(largest_weighted, _largest_component(field))
        mul!(result, adjoint(radiation), field, true, true)
        directions = _next_active_directions(
            Q.mask, last(directions), direction_count)
    end
    smallest = min(
        largest_field, largest_weighted, _largest_component(result))

    # The arrays may have changed since the operator was built. Overflow shows in
    # the result, and underflow leaves almost nothing of one of the three stages.
    underflowed = smallest < _TINY_RESULT && !iszero(largest_input) &&
        _farfield_q_has_extreme_operator_factor(Q.G_mat, Q.weights, Q.pol)
    if underflowed || !all(isfinite, result)
        return _farfield_q_product_checked!(result, Q, input, defer_exact)
    end
    return result
end

# Float64/ComplexF64 scales are the ordinary BLAS path. Wider significands
# must keep their owned bits even when the caller's BigFloat precision is low.
function _farfield_q_scale_requires_exact(scale::Number)
    for component in (real(scale), imag(scale))
        component isa Union{Bool,Base.IEEEFloat} && continue
        if component isa Integer
            abs(widen(component)) <= 9007199254740992 && continue
        end
        # An owned wide value can still be exactly an ordinary IEEE scale.
        # Equality compares the stored value; it does not round it under the
        # caller's current BigFloat precision.
        component isa Union{BigFloat,Integer} && isfinite(component) &&
            Float64(component) == component && continue
        return true
    end
    return false
end

function _farfield_q_scaled_product_precision(Q, input, alpha, beta, previous)
    ranges = (_local_mass_dyadic_span((alpha,)),
              _local_mass_dyadic_span(Q.weights),
              _local_mass_dyadic_span(Q.pol),
              _local_mass_dyadic_span(Q.G_mat),
              _local_mass_dyadic_span(input),
              _local_mass_dyadic_span((beta,)),
              _local_mass_dyadic_span(iszero(beta) ? () : previous))
    bits = if any(isnothing, ranges)
        # Non-dyadic Number inputs retain a finite approximation budget.
        15360
    else
        # alpha*w*conj(pol*G)*(pol*G)*x has seven primitive factors.
        lower = min(BigInt(ranges[1][1]) + ranges[2][1] + 2ranges[3][1] +
                    2ranges[4][1] + ranges[5][1],
                    BigInt(ranges[6][1]) + ranges[7][1])
        upper = max(BigInt(ranges[1][2]) + ranges[2][2] + 2ranges[3][2] +
                    2ranges[4][2] + ranges[5][2] + 7,
                    BigInt(ranges[6][2]) + ranges[7][2] + 2)
        # Nine projection-component pairs, at most64 real terms per complex
        # product, for every quadrature/input pair; beta*y adds two terms.
        terms = 576BigInt(Q.N) * length(Q.weights) + 2
        _local_mass_dyadic_precision(upper, lower, terms)
    end
    # The factorized kernel retains min(N,NΩ) complex wide values. Include
    # their MPFR significands and a bounded allowance for live scalar terms.
    scalar_payload = BigInt(sizeof(BigFloat)) + 8cld(BigInt(bits), 64)
    payload = _checked_payload_sum(
        "FarFieldQMatrix exact scaled product workspace",
        (32 + 2BigInt(min(Q.N, length(Q.weights)))) * scalar_payload)
    _enforce_payload_limit(payload, _default_max_dense_payload_bytes(),
        "FarFieldQMatrix exact scaled product workspace", "available_memory_bytes")
    return bits
end

function _q_validate_external_workspace(
        result, input, first, second, check_input,
        second_length=length(result))
    (length(first) == length(result) && length(second) == second_length) ||
        throw(DimensionMismatch("Q product workspaces have the wrong lengths"))
    (Base.mightalias(first, second) ||
     Base.mightalias(result, first) || Base.mightalias(result, second) ||
     (check_input &&
      (Base.mightalias(input, first) || Base.mightalias(input, second)))) &&
        throw(ArgumentError(
            "Q product input/output must not overlap the operator's workspaces"))
    return nothing
end
_q_validate_workspace_tree(::AbstractMatrix, result, input, check_input) = nothing
_q_validate_workspace_tree(Q::FarFieldQMatrix, result, input, check_input) =
    _q_validate_external_workspace(
        result,input,Q.work,Q.field,check_input,size(Q.G_mat,1))

@noinline function _farfield_q_scaled_output_bigfloat(
        value::ComplexF64,
        previous::ComplexF64,
        alpha_scale::Number,
        beta_scale::Number,
        overwrite::Bool,
        row::Int)
    bits = max(_FARFIELD_Q_SCALED_OUTPUT_FALLBACK_PRECISION,
        _local_mass_dyadic_scaled_sum_precision(
            (alpha_scale, beta_scale), (value, previous), 2))
    return setprecision(BigFloat, bits) do
        total = Complex{BigFloat}(alpha_scale) *
                Complex{BigFloat}(value)
        if !overwrite
            total += Complex{BigFloat}(beta_scale) *
                     Complex{BigFloat}(previous)
        end
        converted = ComplexF64(total)
        isfinite(converted) ||
            throw(OverflowError(
                "FarFieldQMatrix scaled output is outside the " *
                "representable ComplexF64 range at row $row."))
        return converted
    end
end

@inline function _farfield_q_scaled_output(
        value::ComplexF64,
        previous::ComplexF64,
        alpha_scale::Number,
        beta_scale::Number,
        overwrite::Bool,
        row::Int)
    needs_fallback =
        _farfield_q_scale_requires_exact(alpha_scale) ||
        _ieee_dense_extreme_factor(value, Float64) ||
        _ieee_dense_extreme_factor(alpha_scale, Float64) ||
        (!overwrite &&
         (_farfield_q_scale_requires_exact(beta_scale) ||
          _ieee_dense_extreme_factor(previous, Float64) ||
          _ieee_dense_extreme_factor(beta_scale, Float64)))
    if !needs_fallback
        alpha_term = alpha_scale * value
        beta_term = overwrite ? zero(alpha_term) : beta_scale * previous
        combined = alpha_term + beta_term
        converted = ComplexF64(combined)
        isfinite(converted) &&
            (overwrite || !_scaled_sum_requires_exact(
                alpha_term, beta_term, combined)) &&
            return converted
    end
    return _farfield_q_scaled_output_bigfloat(
        value, previous, alpha_scale, beta_scale, overwrite, row)
end

const _SUM_Q_SCALED_OUTPUT_FALLBACK_PRECISION = 4352

"""
    SumQMatrix(A, B)

Sum of two objective matrices of the same size. The product with a vector applies
one matrix after the other, so the sum itself is not formed.
[`build_multiangle_configs`](@ref) uses it for the total RCS with
`matrix_free_Q=true`.
"""
struct SumQMatrix{A<:AbstractMatrix{ComplexF64},B<:AbstractMatrix{ComplexF64}} <: AbstractMatrix{ComplexF64}
    A::A
    B::B
    work_a::Vector{ComplexF64}
    work_b::Vector{ComplexF64}
    work_lock::ReentrantLock
    function SumQMatrix{A,B}(first,second,work_a,work_b,work_lock) where {
            A<:AbstractMatrix{ComplexF64},B<:AbstractMatrix{ComplexF64}}
        operator = new{A,B}(first,second,work_a,work_b,work_lock)
        _q_validate_owned_graph(operator)
        return operator
    end
end
SumQMatrix(first::A,second::B,work_a::Vector{ComplexF64},
        work_b::Vector{ComplexF64},work_lock::ReentrantLock) where {
        A<:AbstractMatrix{ComplexF64},B<:AbstractMatrix{ComplexF64}} =
    SumQMatrix{A,B}(first,second,work_a,work_b,work_lock)

# Every owned write buffer must be disjoint from all known read storage and
# every other owned write buffer in the graph. Check this once: these types'
# array references are immutable, while ordinary coefficient values may mutate.
# Deduplicate shared Q nodes so SumQMatrix(child,child) remains valid.
function _q_collect_owned_storage!(reads,writes,seen,Q::FarFieldQMatrix)
    haskey(seen,Q) && return
    seen[Q] = nothing
    append!(reads,(Q.G_mat,Q.weights,Q.pol))
    Q.mask === nothing || push!(reads,Q.mask)
    append!(writes,(Q.work,Q.field))
end
function _q_collect_owned_storage!(reads,writes,seen,Q::SumQMatrix)
    haskey(seen,Q) && return
    seen[Q] = nothing
    append!(writes,(Q.work_a,Q.work_b))
    _q_collect_owned_storage!(reads,writes,seen,Q.A)
    _q_collect_owned_storage!(reads,writes,seen,Q.B)
end
_q_collect_owned_storage!(reads,writes,seen,Q::StridedMatrix) = push!(reads,Q)
function _q_collect_owned_storage!(reads,writes,seen,Q::SparseArrays.AbstractSparseMatrixCSC)
    append!(reads,(Q.colptr,Q.rowval,nonzeros(Q)))
end
_q_collect_owned_storage!(reads,writes,seen,Q::Diagonal) = push!(reads,Q.diag)
_q_collect_owned_storage!(reads,writes,seen,Q::Union{LinearAlgebra.Adjoint,
        LinearAlgebra.Transpose,LinearAlgebra.Symmetric,LinearAlgebra.Hermitian}) =
    _q_collect_owned_storage!(reads,writes,seen,parent(Q))
# Base.mightalias exposes storage for other array views/wrappers without
# enumerating entries. Unknown matrix-free children own hidden-cache contracts.
_q_collect_owned_storage!(reads,writes,seen,Q::AbstractMatrix) = push!(reads,Q)
function _q_validate_owned_graph(Q)
    reads,writes = Any[],Any[]
    _q_collect_owned_storage!(reads,writes,IdDict{Any,Nothing}(),Q)
    for (index,work) in enumerate(writes)
        for coefficients in reads
            Base.mightalias(work,coefficients) && throw(ArgumentError(
                "Q operator workspace must not overlap retained coefficient storage"))
        end
        for previous in 1:index-1
            Base.mightalias(work,writes[previous]) && throw(ArgumentError(
                "Q operator workspaces must be mutually disjoint"))
        end
    end
    return nothing
end
function _q_validate_workspace_tree(Q::SumQMatrix, result, input, check_input)
    _q_validate_external_workspace(result,input,Q.work_a,Q.work_b,check_input)
    _q_validate_workspace_tree(Q.A,result,input,check_input)
    _q_validate_workspace_tree(Q.B,result,input,check_input)
    return nothing
end

function SumQMatrix{A,B}(matrix_a::A, matrix_b::B) where {
        A<:AbstractMatrix{ComplexF64},B<:AbstractMatrix{ComplexF64}}
    size(matrix_a) == size(matrix_b) ||
        throw(DimensionMismatch(
            "summed Q matrices must have the same size"))
    row_count = size(matrix_a, 1)
    return SumQMatrix{A,B}(
        matrix_a, matrix_b,
        zeros(ComplexF64, row_count),
        zeros(ComplexF64, row_count),
        ReentrantLock())
end

SumQMatrix(matrix_a::A, matrix_b::B) where {
        A<:AbstractMatrix{ComplexF64},B<:AbstractMatrix{ComplexF64}} =
    SumQMatrix{A,B}(matrix_a, matrix_b)

function sum_q_matrix(A::AbstractMatrix{ComplexF64}, B::AbstractMatrix{ComplexF64})
    return SumQMatrix(A, B)
end

Base.size(Q::SumQMatrix) = size(Q.A)
Base.eltype(::SumQMatrix) = ComplexF64
LinearAlgebra.ishermitian(Q::SumQMatrix) =
    LinearAlgebra.ishermitian(Q.A) && LinearAlgebra.ishermitian(Q.B)

function Base.getindex(Q::SumQMatrix, row::Int, column::Int)
    combined = Q.A[row, column] + Q.B[row, column]
    isfinite(combined) ||
        throw(OverflowError(
            "SumQMatrix entry is outside the representable " *
            "ComplexF64 range at index ($row, $column)."))
    return combined
end

@noinline function _sum_q_scaled_product_bigfloat!(
        output::Vector{ComplexF64},
        Q::SumQMatrix,
        input::AbstractVector{ComplexF64},
        previous::AbstractVector{ComplexF64},
        alpha_scale::Number,
        beta_scale::Number,
        overwrite::Bool)
    bits = _sum_q_scaled_product_precision(
        Q, input, alpha_scale, beta_scale, previous)
    return setprecision(BigFloat, bits) do
        alpha_big = Complex{BigFloat}(alpha_scale)
        beta_big = overwrite ? zero(Complex{BigFloat}) :
                   Complex{BigFloat}(beta_scale)
        @inbounds for row in eachindex(output)
            product = _q_wide_product_row(Q, row, input)
            total = alpha_big * product
            if !overwrite
                total += beta_big * Complex{BigFloat}(previous[row])
            end
            converted = ComplexF64(total)
            isfinite(converted) ||
                throw(OverflowError(
                    "SumQMatrix scaled product is outside the " *
                    "representable ComplexF64 range at row $row."))
            output[row] = converted
        end
        return output
    end
end

@noinline function _sum_q_scaled_output_bigfloat(
        value::ComplexF64,
        previous::ComplexF64,
        alpha_scale::Number,
        beta_scale::Number,
        overwrite::Bool,
        row::Int)
    bits = max(_SUM_Q_SCALED_OUTPUT_FALLBACK_PRECISION,
        _local_mass_dyadic_scaled_sum_precision(
            (alpha_scale, beta_scale), (value, previous), 2))
    return setprecision(BigFloat, bits) do
        total = Complex{BigFloat}(alpha_scale) *
                Complex{BigFloat}(value)
        if !overwrite
            total += Complex{BigFloat}(beta_scale) *
                     Complex{BigFloat}(previous)
        end
        converted = ComplexF64(total)
        isfinite(converted) ||
            throw(OverflowError(
                "SumQMatrix scaled output is outside the " *
                "representable ComplexF64 range at row $row."))
        return converted
    end
end

@inline function _sum_q_scaled_output(
        value::ComplexF64,
        previous::ComplexF64,
        alpha_scale::Number,
        beta_scale::Number,
        overwrite::Bool,
        row::Int)
    needs_fallback =
        _farfield_q_scale_requires_exact(alpha_scale) ||
        _ieee_dense_extreme_factor(value, Float64) ||
        _ieee_dense_extreme_factor(alpha_scale, Float64) ||
        (!overwrite &&
         (_farfield_q_scale_requires_exact(beta_scale) ||
          _ieee_dense_extreme_factor(previous, Float64) ||
          _ieee_dense_extreme_factor(beta_scale, Float64)))
    needs_fallback && return _sum_q_scaled_output_bigfloat(
        value, previous, alpha_scale, beta_scale, overwrite, row)
    alpha_term = alpha_scale * value
    if overwrite
        converted = ComplexF64(alpha_term)
        return isfinite(converted) ? converted :
               _sum_q_scaled_output_bigfloat(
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
    return _sum_q_scaled_output_bigfloat(
        value, previous, alpha_scale, beta_scale, false, row)
end

function _sum_q_child_products!(
        Q::SumQMatrix,
        input::AbstractVector{ComplexF64})
    try
        mul!(Q.work_a, Q.A, input)
        mul!(Q.work_b, Q.B, input)
    catch error
        error isa OverflowError || rethrow()
        return false
    end
    return all(isfinite, Q.work_a) && all(isfinite, Q.work_b)
end

@inline _sum_q_matrix_has_extreme_factor(matrix::Matrix{ComplexF64}) =
    _outside_safe_scale(
        _largest_component(matrix), _FARFIELD_Q_SAFE_INPUT_EXPONENT)

@inline _sum_q_matrix_has_extreme_factor(
        matrix::SparseArrays.AbstractSparseMatrixCSC{ComplexF64}) =
    _outside_safe_scale(
        _largest_component(nonzeros(matrix)), _FARFIELD_Q_SAFE_INPUT_EXPONENT)

# Its product notices by itself when the arrays have changed.
@inline _sum_q_matrix_has_extreme_factor(matrix::FarFieldQMatrix) =
    matrix.extreme_operator_factor

@inline function _sum_q_matrix_has_extreme_factor(matrix::SumQMatrix)
    return _sum_q_matrix_has_extreme_factor(matrix.A) ||
           _sum_q_matrix_has_extreme_factor(matrix.B)
end

# Generic matrices may be matrix-free: enumerating their entries here changes
# an O(N) `mul!` into O(N^2) work (and an entry can itself be expensive).
# Storage-backed matrix types and DiffMoM's structured types have specialized
# methods above.  For an unknown matrix, inspect the computed child product and
# fail over only if that product exposes an exceptional result.
@inline _sum_q_matrix_has_extreme_factor(::AbstractMatrix) = false

@inline _sum_q_exact_entries_supported(::Matrix{ComplexF64}) = true
@inline _sum_q_exact_entries_supported(
    ::SparseArrays.AbstractSparseMatrixCSC{ComplexF64}) = true
@inline _sum_q_exact_entries_supported(::FarFieldQMatrix) = true
@inline _sum_q_exact_entries_supported(Q::SumQMatrix) =
    _sum_q_exact_entries_supported(Q.A) &&
    _sum_q_exact_entries_supported(Q.B)
@inline _sum_q_exact_entries_supported(::AbstractMatrix) = false

# Bounds for the original primitive terms in a row product, before child
# operators or caller scales can narrow them. The final field counts live
# recursive levels for the scalar-workspace preflight.
function _q_product_dyadic_bounds(Q::Union{Matrix{ComplexF64},
        SparseArrays.AbstractSparseMatrixCSC{ComplexF64}}, input)
    values = Q isa SparseArrays.AbstractSparseMatrixCSC ? nonzeros(Q) : Q
    matrix_range = _local_mass_dyadic_span(values)
    input_range = _local_mass_dyadic_span(input)
    (matrix_range === nothing || input_range === nothing) && return nothing
    return (BigInt(matrix_range[1])+input_range[1],
            BigInt(matrix_range[2])+input_range[2]+2,
            2BigInt(length(input)), 1)
end
function _q_product_dyadic_bounds(Q::FarFieldQMatrix, input)
    ranges = (_local_mass_dyadic_span(Q.weights),
              _local_mass_dyadic_span(Q.pol),
              _local_mass_dyadic_span(Q.G_mat),
              _local_mass_dyadic_span(input))
    any(isnothing, ranges) && return nothing
    return (BigInt(ranges[1][1])+2ranges[2][1]+2ranges[3][1]+ranges[4][1],
            BigInt(ranges[1][2])+2ranges[2][2]+2ranges[3][2]+ranges[4][2]+6,
            288BigInt(Q.N)*length(Q.weights), 1)
end
function _q_product_dyadic_bounds(Q::SumQMatrix, input)
    first = _q_product_dyadic_bounds(Q.A, input)
    second = _q_product_dyadic_bounds(Q.B, input)
    (first === nothing || second === nothing) && return nothing
    return (min(first[1],second[1]), max(first[2],second[2]),
            first[3]+second[3], max(first[4],second[4])+1)
end
_q_product_depth(::AbstractMatrix) = 1
_q_product_depth(Q::SumQMatrix) = max(_q_product_depth(Q.A),_q_product_depth(Q.B))+1

function _sum_q_scaled_product_precision(Q, input, alpha, beta, previous)
    product = _q_product_dyadic_bounds(Q,input)
    scale = _local_mass_dyadic_span((alpha,))
    prior = _local_mass_dyadic_span(iszero(beta) ? () : previous)
    prior_scale = _local_mass_dyadic_span((beta,))
    bits = if any(isnothing,(product,scale,prior,prior_scale))
        15360
    else
        lower = min(product[1]+scale[1], BigInt(prior[1])+prior_scale[1])
        upper = max(product[2]+scale[2]+1, BigInt(prior[2])+prior_scale[2]+2)
        _local_mass_dyadic_precision(upper,lower,2product[3]+2)
    end
    depth = product === nothing ? _q_product_depth(Q) : product[4]
    payload = _checked_payload_sum("SumQMatrix exact scaled product workspace",
        32BigInt(depth+1)*(sizeof(BigFloat)+8cld(BigInt(bits),64)))
    _enforce_payload_limit(payload,_default_max_dense_payload_bytes(),
        "SumQMatrix exact scaled product workspace","available_memory_bytes")
    return bits
end

function _q_wide_product_row(Q::Union{Matrix{ComplexF64},
        SparseArrays.AbstractSparseMatrixCSC{ComplexF64}}, row, input)
    total = zero(Complex{BigFloat})
    @inbounds for column in axes(Q,2)
        total += Complex{BigFloat}(Q[row,column])*Complex{BigFloat}(input[column])
    end
    return total
end
function _q_wide_product_row(Q::FarFieldQMatrix, row, input)
    total = zero(Complex{BigFloat})
    @inbounds for q in eachindex(Q.weights)
        Q.mask !== nothing && !Q.mask[q] && continue
        projected = zero(Complex{BigFloat})
        for column in axes(Q,2)
            projected += _farfield_q_projection_bigfloat(Q,q,column)*
                         Complex{BigFloat}(input[column])
        end
        total += BigFloat(Q.weights[q])*
                 conj(_farfield_q_projection_bigfloat(Q,q,row))*projected
    end
    return total
end
_q_wide_product_row(Q::SumQMatrix, row, input) =
    _q_wide_product_row(Q.A,row,input)+_q_wide_product_row(Q.B,row,input)

@inline function _sum_q_requires_exact_product(
        Q::SumQMatrix, input::AbstractVector{ComplexF64})
    return _outside_safe_scale(
               _largest_component(input), _FARFIELD_Q_SAFE_INPUT_EXPONENT) ||
           _sum_q_matrix_has_extreme_factor(Q.A) ||
           _sum_q_matrix_has_extreme_factor(Q.B)
end

function LinearAlgebra.mul!(result::AbstractVector{ComplexF64},
                            Q::SumQMatrix,
                            x::AbstractVector{ComplexF64})
    return LinearAlgebra.mul!(
        result, Q, x, one(ComplexF64), zero(ComplexF64))
end

function LinearAlgebra.mul!(result::AbstractVector{ComplexF64},
                            Q::SumQMatrix,
                            x::AbstractVector{ComplexF64},
                            alpha_scale::Number,
                            beta_scale::Number)
    length(result) == size(Q, 1) || throw(DimensionMismatch("result length $(length(result)) != $(size(Q, 1))"))
    length(x) == size(Q, 2) || throw(DimensionMismatch("input length $(length(x)) != $(size(Q, 2))"))
    _q_validate_workspace_tree(Q,result,x,!iszero(alpha_scale))
    if iszero(alpha_scale)
        if iszero(beta_scale)
            fill!(result, zero(ComplexF64))
        elseif beta_scale != one(beta_scale)
            lock(Q.work_lock)
            try
                @inbounds for row in eachindex(result)
                    Q.work_b[row] = _sum_q_scaled_output(
                        zero(ComplexF64), result[row], alpha_scale,
                        beta_scale, false, row)
                end
                copyto!(result, Q.work_b)
            finally
                unlock(Q.work_lock)
            end
        end
        return result
    end
    xread = Base.mightalias(result, x) ? copy(x) : x
    overwrite = iszero(beta_scale)
    lock(Q.work_lock)
    try
        exact_entries_supported = _sum_q_exact_entries_supported(Q.A) &&
                                  _sum_q_exact_entries_supported(Q.B)
        wide_scales = _farfield_q_scale_requires_exact(alpha_scale) ||
                      (!overwrite && _farfield_q_scale_requires_exact(beta_scale))
        fallback_required = (exact_entries_supported && wide_scales) ||
                            _sum_q_requires_exact_product(Q, xread) ||
                            !_sum_q_child_products!(Q, xread)
        if !fallback_required
            Q.work_a .+= Q.work_b
            fallback_required = !all(isfinite, Q.work_a)
        end
        if fallback_required
            exact_entries_supported ||
                throw(OverflowError(
                    "SumQMatrix cannot certify an exceptional product for " *
                    "a generic matrix-free child without exact-entry support"))
            _sum_q_scaled_product_bigfloat!(
                Q.work_b, Q, xread, result,
                alpha_scale, beta_scale, overwrite)
        else
            @inbounds for row in eachindex(Q.work_a)
                Q.work_b[row] = _sum_q_scaled_output(
                    Q.work_a[row], result[row], alpha_scale,
                    beta_scale, overwrite, row)
            end
        end
        copyto!(result, Q.work_b)
    finally
        unlock(Q.work_lock)
    end
    return result
end

Base.size(Q::FarFieldQMatrix) = (Q.N, Q.N)
Base.eltype(::FarFieldQMatrix) = ComplexF64
LinearAlgebra.ishermitian(::FarFieldQMatrix) = true

@noinline function _farfield_q_entry_bigfloat_arrays(
        G_mat::Matrix{ComplexF64},
        weights::Vector{Float64},
        pol::Matrix{ComplexF64},
        mask,
        m::Int,
        n::Int)
    return setprecision(BigFloat, _FARFIELD_Q_FALLBACK_PRECISION) do
        total = zero(Complex{BigFloat})
        @inbounds for q in eachindex(weights)
            mask !== nothing && !mask[q] && continue
            offset = 3 * (q - 1)
            projection_m = zero(Complex{BigFloat})
            projection_n = zero(Complex{BigFloat})
            for component in 1:3
                polarization = conj(Complex{BigFloat}(pol[component, q]))
                projection_m += polarization *
                    Complex{BigFloat}(G_mat[offset + component, m])
                projection_n += polarization *
                    Complex{BigFloat}(G_mat[offset + component, n])
            end
            total += BigFloat(weights[q]) *
                conj(projection_m) * projection_n
        end
        converted = ComplexF64(total)
        isfinite(converted) ||
            throw(OverflowError(
                "FarFieldQMatrix entry is outside the representable " *
                "ComplexF64 range at index ($m, $n)."))
        return converted
    end
end

@noinline function _farfield_q_entry_bigfloat(
        Q::FarFieldQMatrix,
        m::Int,
        n::Int)
    return _farfield_q_entry_bigfloat_arrays(
        Q.G_mat, Q.weights, Q.pol, Q.mask, m, n)
end

function _validate_q_inputs(G_mat::Matrix{ComplexF64}, grid::SphGrid,
                            pol::Matrix{ComplexF64}, mask)
    NΩ = _validate_sph_grid(grid)
    size(G_mat, 1) == 3 * NΩ ||
        throw(DimensionMismatch(
            "G_mat has $(size(G_mat, 1)) rows, expected $(3 * NΩ)"))
    size(pol) == (3, NΩ) ||
        throw(DimensionMismatch(
            "pol has size $(size(pol)), expected (3, $NΩ)"))
    all(isfinite, G_mat) ||
        throw(ArgumentError("G_mat must contain only finite values"))
    all(isfinite, pol) ||
        throw(ArgumentError("pol must contain only finite values"))
    if mask !== nothing
        mask isa AbstractVector{Bool} ||
            throw(ArgumentError("mask must be a boolean vector"))
        length(mask) == NΩ ||
            throw(DimensionMismatch(
                "mask length $(length(mask)) != $NΩ"))
    end
    return NΩ, size(G_mat, 2)
end

function Base.getindex(Q::FarFieldQMatrix, m::Int, n::Int)
    1 <= m <= Q.N || throw(BoundsError(Q, (m, n)))
    1 <= n <= Q.N || throw(BoundsError(Q, (m, n)))
    total = zero(ComplexF64)
    largest_weight = largest_polarization = 0.0
    largest_m = largest_n = 0.0
    @inbounds for q in eachindex(Q.weights)
        Q.mask !== nothing && !Q.mask[q] && continue
        offset = 3 * (q - 1)
        weight = Q.weights[q]
        polarization = SVector{3,ComplexF64}(
            Q.pol[1, q], Q.pol[2, q], Q.pol[3, q])
        radiation_m = SVector{3,ComplexF64}(
            Q.G_mat[offset + 1, m],
            Q.G_mat[offset + 2, m],
            Q.G_mat[offset + 3, m])
        radiation_n = SVector{3,ComplexF64}(
            Q.G_mat[offset + 1, n],
            Q.G_mat[offset + 2, n],
            Q.G_mat[offset + 3, n])
        total += weight * (dot(radiation_m, polarization) *
                           dot(polarization, radiation_n))
        largest_weight = _larger(largest_weight, abs(weight))
        largest_polarization = _larger(
            largest_polarization, _largest_component(polarization))
        largest_m = _larger(largest_m, _largest_component(radiation_m))
        largest_n = _larger(largest_n, _largest_component(radiation_n))
    end
    extreme = false
    for largest in (largest_weight, largest_polarization, largest_m, largest_n)
        extreme |= _outside_safe_scale(
            largest, _FARFIELD_Q_SAFE_FACTOR_EXPONENT)
    end
    return extreme || !isfinite(total) ?
           _farfield_q_entry_bigfloat(Q, m, n) : total
end

function LinearAlgebra.mul!(result::AbstractVector{ComplexF64},
                            Q::FarFieldQMatrix,
                            I_coeffs::AbstractVector{ComplexF64})
    return LinearAlgebra.mul!(
        result, Q, I_coeffs, one(ComplexF64), zero(ComplexF64))
end

function LinearAlgebra.mul!(result::AbstractVector{ComplexF64},
                            Q::FarFieldQMatrix,
                            I_coeffs::AbstractVector{ComplexF64},
                            alpha_scale::Number,
                            beta_scale::Number)
    length(result) == Q.N || throw(DimensionMismatch("result length $(length(result)) != $(Q.N)"))
    length(I_coeffs) == Q.N || throw(DimensionMismatch("input length $(length(I_coeffs)) != $(Q.N)"))
    _q_validate_workspace_tree(Q,result,I_coeffs,!iszero(alpha_scale))
    if iszero(alpha_scale)
        if iszero(beta_scale)
            fill!(result, zero(ComplexF64))
        elseif beta_scale != one(beta_scale)
            lock(Q.work_lock)
            try
                @inbounds for m in eachindex(result)
                    Q.work[m] = _farfield_q_scaled_output(
                        zero(ComplexF64), result[m], alpha_scale,
                        beta_scale, false, m)
                end
                copyto!(result, Q.work)
            finally
                unlock(Q.work_lock)
            end
        end
        return result
    end
    input_read = Base.mightalias(result, I_coeffs) ? copy(I_coeffs) : I_coeffs
    overwrite = iszero(beta_scale)
    lock(Q.work_lock)
    try
        # Products outside the Float64 range join alpha and beta in one wide
        # reduction, because Q*x alone may overflow or round to zero.
        if _farfield_q_scale_requires_exact(alpha_scale) ||
           (!overwrite && _farfield_q_scale_requires_exact(beta_scale)) ||
           _farfield_q_product!(Q.work, Q, input_read, Val(true)) === false
            _farfield_q_product_bigfloat!(
                Q.work, Q, input_read, alpha_scale, beta_scale, result)
        else
            @inbounds for m in eachindex(result)
                Q.work[m] = _farfield_q_scaled_output(
                    Q.work[m], result[m], alpha_scale,
                    beta_scale, overwrite, m)
            end
        end
        # A failure above leaves the output of the caller untouched.
        copyto!(result, Q.work)
    finally
        unlock(Q.work_lock)
    end
    return result
end

@noinline function _build_q_checked(
        G_mat::Matrix{ComplexF64},
        weights::Vector{Float64},
        pol::Matrix{ComplexF64},
        mask,
        N::Int)
    mask_copy = mask === nothing ? nothing : BitVector(mask)
    operator = FarFieldQMatrix(
        G_mat, weights, pol, mask_copy, N,
        ComplexF64[], ComplexF64[], ReentrantLock(), true)
    result = zeros(ComplexF64, N, N)
    @inbounds for column in 1:N
        for row in 1:column
            value = operator[row, column]
            result[row, column] = value
            result[column, row] = conj(value)
        end
    end
    return result
end

"""
    build_Q(G_mat, grid, pol;
            mask=nothing,
            max_work_bytes=Sys.free_memory())

Build the Hermitian PSD matrix Q from radiation vectors and polarization.

  G_mat: (3*NΩ, N) radiation vector matrix
  grid:  SphGrid with quadrature weights
  pol:   (3, NΩ) complex polarization vectors (unit, transverse to r̂)
  mask:  optional BitVector of length NΩ selecting target directions

Returns Q ∈ C^{N×N}, Hermitian positive semidefinite.
"""
function build_Q(
        G_mat::Matrix{ComplexF64}, grid::SphGrid,
        pol::Matrix{ComplexF64};
        mask=nothing,
        max_work_bytes::Integer=_default_max_dense_payload_bytes())
    NΩ, N = _validate_q_inputs(G_mat, grid, pol, mask)
    active_count = mask === nothing ? NΩ : count(mask)
    matrix_bytes = _checked_array_payload_bytes(
        ComplexF64, N, N; label="build_Q output matrix")
    checked_products = _farfield_q_has_extreme_operator_factor(
        G_mat, grid.w, pol)
    # The checked path copies the mask, the ordinary path stores the projections.
    workspace_bytes = if !checked_products
        _checked_array_payload_bytes(
            ComplexF64, active_count, N; label="build_Q projection workspace")
    elseif mask !== nothing
        _checked_array_payload_bytes(
            UInt64, cld(NΩ, 8sizeof(UInt64));
            label="build_Q checked mask workspace")
    else
        0
    end
    work_bytes = try
        Base.Checked.checked_add(matrix_bytes, workspace_bytes)
    catch err
        err isa OverflowError || rethrow()
        throw(ArgumentError("build_Q raw-work estimate overflows Int"))
    end
    _enforce_payload_limit(
        work_bytes, max_work_bytes,
        "build_Q dense output and workspace", "max_work_bytes")
    checked_products && return _build_q_checked(
        G_mat, grid.w, pol, mask, N)

    # Q = Y'Y with the projections Y_qn = sqrt(w_q) p_q'g_n.
    weight_roots = sqrt.(grid.w)
    projections = Matrix{ComplexF64}(undef, active_count, N)
    @inbounds for n in 1:N
        row = 0
        for q in 1:NΩ
            mask !== nothing && !mask[q] && continue
            row += 1
            offset = 3 * (q - 1)
            projections[row, n] = weight_roots[q] * (
                conj(pol[1, q]) * G_mat[offset + 1, n] +
                conj(pol[2, q]) * G_mat[offset + 2, n] +
                conj(pol[3, q]) * G_mat[offset + 3, n])
        end
    end
    return projections' * projections
end

"""
    build_Q_operator(G_mat, grid, pol; mask=nothing)

Build a matrix-free far-field objective operator with the same action as
`build_Q(G_mat, grid, pol; mask)`, but without forming the dense matrix.
"""
function build_Q_operator(G_mat::Matrix{ComplexF64}, grid::SphGrid,
                          pol::Matrix{ComplexF64}; mask=nothing)
    _, N = _validate_q_inputs(G_mat, grid, pol, mask)
    mask_copy = mask === nothing ? nothing : BitVector(mask)
    return FarFieldQMatrix(G_mat, copy(grid.w), pol, mask_copy, N)
end

"""
    apply_Q(G_mat, grid, pol, I_coeffs; mask=nothing)

Apply Q*I without forming Q explicitly.
Returns Q*I ∈ C^N.
"""
function apply_Q(G_mat::Matrix{ComplexF64}, grid::SphGrid,
                 pol::Matrix{ComplexF64}, I_coeffs::Vector{ComplexF64};
                 mask=nothing)
    NΩ, N = _validate_q_inputs(G_mat, grid, pol, mask)
    length(I_coeffs) == N ||
        throw(DimensionMismatch(
            "I_coeffs length $(length(I_coeffs)) != $N"))
    all(isfinite, I_coeffs) ||
        throw(ArgumentError(
            "I_coeffs must contain only finite values"))

    result = zeros(ComplexF64, N)
    operator = FarFieldQMatrix(
        G_mat, grid.w, pol,
        mask === nothing ? nothing : BitVector(mask), N,
        result, zeros(ComplexF64, 3NΩ), ReentrantLock(),
        _farfield_q_has_extreme_operator_factor(G_mat, grid.w, pol))
    return _farfield_q_product!(result, operator, I_coeffs)
end

"""
    pol_copolar(grid, direction, polarization)

Co-polar far-field vectors of a beam around `direction`. `polarization` is the
field vector at the centre of the beam, and only its part across `direction`
counts. It may be complex, for example for circular polarization. A rotation
along the great circle from `direction` carries it to every direction of the grid
(Ludwig's third definition). The result is regular everywhere except opposite to
`direction`.

For the cross-polar component, pass `cross(direction, polarization)`. Returns a
`(3, NΩ)` complex matrix of unit vectors.

# Example: x-polarized beam along z
```julia
pol = pol_copolar(grid, Vec3(0, 0, 1), Vec3(1, 0, 0))
```
"""
function pol_copolar(grid::SphGrid, direction::Vec3,
                     polarization::SVector{3,<:Number})
    NΩ = _validate_sph_grid(grid)
    all(isfinite, direction) && !all(iszero, direction) ||
        throw(ArgumentError("direction must be finite and nonzero, got $direction"))
    all(isfinite, polarization) && !all(iszero, polarization) ||
        throw(ArgumentError(
            "polarization must be finite and nonzero, got $polarization"))
    d = direction / maximum(abs, direction)
    d /= norm(d)
    p = SVector{3,ComplexF64}(
        polarization / maximum(x -> max(abs(real(x)), abs(imag(x))), polarization))
    p -= dot(d, p) * d
    norm(p) > 1e-12 ||
        throw(ArgumentError(
            "polarization $polarization points along the direction $direction"))
    p /= norm(p)

    pol = Matrix{ComplexF64}(undef, 3, NΩ)
    @inbounds for q in 1:NΩ
        r = Vec3(grid.rhat[1, q], grid.rhat[2, q], grid.rhat[3, q])
        r /= norm(r)
        total = d + r
        # Opposite to `direction` every rotation ends at another vector.
        value = dot(total, total) < 1e-24 ? p :
            p - (2 * dot(r, p) / dot(total, total)) * total
        pol[1, q], pol[2, q], pol[3, q] = value
    end
    return pol
end

"""
    pol_linear_x(grid)

Unit vectors `θ̂` of all directions of the grid. In the xz plane, `θ̂` is the
direction of an x-polarized far field. Close to the z axis, `θ̂` turns with the
azimuth angle, so a cone around the axis collects half of the power of any linear
polarization. Use `pol_copolar` for such beams.
Returns (3, NΩ) complex matrix.
"""
function pol_linear_x(grid::SphGrid)
    NΩ = _validate_sph_grid(grid)
    pol = zeros(ComplexF64, 3, NΩ)
    for q in 1:NΩ
        θ = grid.theta[q]
        φ = grid.phi[q]
        # θ̂ unit vector
        theta_hat = Vec3(cos(θ) * cos(φ), cos(θ) * sin(φ), -sin(θ))
        pol[:, q] = theta_hat
    end
    return pol
end

"""
    pol_linear_y(grid)

Unit vectors `φ̂` of all directions of the grid. In the xz plane, `φ̂` is the
direction of a y-polarized far field and of the TE (s) polarization of waves
that are incident in this plane. Close to the z axis, use `pol_copolar`.
Returns `(3, NΩ)` complex matrix.
"""
function pol_linear_y(grid::SphGrid)
    NΩ = _validate_sph_grid(grid)
    pol = zeros(ComplexF64, 3, NΩ)
    for q in 1:NΩ
        φ = grid.phi[q]
        phi_hat = Vec3(-sin(φ), cos(φ), 0.0)
        pol[:, q] = phi_hat
    end
    return pol
end

"""
    cap_mask(grid; theta_max=π/18)

Create a mask selecting directions within a cone of half-angle θ_max
around the z-axis (broadside).
"""
function cap_mask(grid::SphGrid; theta_max=π/18)
    NΩ = _validate_sph_grid(grid)
    isfinite(theta_max) && 0 <= theta_max <= π ||
        throw(ArgumentError(
            "theta_max must be finite and lie in [0, π], got $theta_max"))
    mask = BitVector(undef, NΩ)
    @inbounds for q in 1:NΩ
        mask[q] = grid.theta[q] <= theta_max
    end
    return mask
end

"""
    direction_mask(grid, direction; half_angle=π/18)

Create a mask selecting directions within a cone of `half_angle` (radians)
around an arbitrary `direction` vector. Both the requested direction and each
stored grid direction are normalized before the angular comparison. Generalizes
`cap_mask` to any direction.

# Example: backscatter mask for a wave that comes from +z
```julia
mask = direction_mask(grid, Vec3(0,0,1); half_angle=10*π/180)
```
"""
function direction_mask(grid::SphGrid, direction::Vec3; half_angle::Real=π/18)
    NΩ = _validate_sph_grid(grid)
    isfinite(half_angle) && 0 <= half_angle <= π ||
        throw(ArgumentError(
            "half_angle must be finite and lie in [0, π], got $half_angle"))
    all(isfinite, direction) ||
        throw(ArgumentError("direction components must be finite"))
    direction_scale = maximum(abs, direction)
    direction_scale > 0 ||
        throw(ArgumentError("direction must have a nonzero norm"))
    scaled_direction = direction / direction_scale
    scaled_norm = norm(scaled_direction)
    isfinite(scaled_norm) && scaled_norm > 0 ||
        throw(ArgumentError("direction must have a finite, nonzero norm"))
    d = scaled_direction / scaled_norm
    threshold = cos(promote(half_angle, 1.0)[1])
    mask = BitVector(undef, NΩ)
    @inbounds for q in 1:NΩ
        x = grid.rhat[1, q]
        y = grid.rhat[2, q]
        z = grid.rhat[3, q]
        inverse_norm = inv(hypot(x, y, z))
        cosine = clamp(
            (x * d[1] + y * d[2] + z * d[3]) * inverse_norm,
            -1.0,
            1.0,
        )
        if abs(cosine - threshold) <= 8eps(Float64)
            # Cosines round to ±1 for narrow cones. Use the half-angle
            # formula near the boundary and normalize both vectors alike,
            # so a stored direction always lies in its own zero-width cone.
            r = Vec3(x, y, z) / max(abs(x), abs(y), abs(z))
            unit = r / norm(r)
            delta = unit - d
            total = unit + d
            angle = 2atan(hypot(delta...), hypot(total...))
            mask[q] = angle <= half_angle
        else
            mask[q] = cosine >= threshold
        end
    end
    return mask
end

# The grid of the directions that a mask selects.
_grid_directions(grid::SphGrid, mask::BitVector) = SphGrid(
    grid.rhat[:, mask], grid.theta[mask], grid.phi[mask], grid.w[mask])
