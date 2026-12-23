# IterativeSolve.jl — GMRES iterative solver via Krylov.jl
#
# Provides iterative solve alternatives to the dense direct factorization
# in Solve.jl, with support for near-field sparse preconditioning.

export solve_gmres, solve_gmres_adjoint, GMRESConvergenceError

"""
    GMRESConvergenceError(message)

Thrown when GMRES stops before it reaches the requested tolerance, or when the
residual of its solution in the original system is too large. The optimizers
treat a trial step that ends with this error as failed and shorten the step.
"""
struct GMRESConvergenceError <: Exception
    message::String
end

Base.showerror(io::IO, err::GMRESConvergenceError) =
    print(io, "GMRESConvergenceError: ", err.message)

const _DEFAULT_MAX_GMRES_WORKSPACE_BYTES = 512 * 1024 * 1024
# A flagged complex matrix-vector term performs several 4352-bit operations.
# Bound that exceptional work independently of the ordinary Krylov workspace.
const _DEFAULT_MAX_TRUE_RESIDUAL_EXACT_TERMS = 2_000_000

function _gmres_workspace_bytes(problem_size::Int, memory::Int)
    effective_memory = min(problem_size, memory)
    # Krylov.GmresSolver stores x, w, `effective_memory` Arnoldi vectors,
    # three length-memory scalar arrays, and packed upper-triangular R.
    # Δx, p, and q are zero-length for the unpreconditioned constructor and
    # are allocated lazily when the corresponding option requires them, so
    # reserve three additional problem-size vectors conservatively.
    total = BigInt(sizeof(ComplexF64)) * (
        BigInt(effective_memory + 5) * problem_size +
        2BigInt(effective_memory) +
        (BigInt(effective_memory) * (effective_memory + 1)) ÷ 2
    )
    total += BigInt(sizeof(Float64)) * effective_memory
    total <= typemax(Int) ||
        throw(ArgumentError("GMRES workspace estimate overflows Int"))
    return Int(total)
end

function _preflight_gmres_workspace(
        problem_size::Int, memory::Int, max_workspace_bytes::Integer)
    return _enforce_payload_limit(
        _gmres_workspace_bytes(problem_size, memory),
        max_workspace_bytes,
        "GMRES Krylov workspace", "max_workspace_bytes")
end

@inline function _as_complex_rhs(rhs::AbstractVector{<:Number})
    if rhs isa Vector{ComplexF64}
        return rhs
    end
    return _check_complex_rhs_range(Vector{ComplexF64}(rhs), rhs)
end

const _LosslessComplexF64Input = Union{Base.IEEEFloat,Complex{<:Base.IEEEFloat}}
const _ResidualIEEE = Union{Float32,Float64,ComplexF32,ComplexF64}

function _check_complex_rhs_range(converted, rhs)
    if !(eltype(rhs) <: _LosslessComplexF64Input)
        for (z, original) in zip(converted, rhs)
            (!isfinite(z) ||
             (iszero(real(z)) && !iszero(real(original))) ||
             (iszero(imag(z)) && !iszero(imag(original)))) &&
                throw(ArgumentError("RHS component is outside the representable ComplexF64 range"))
        end
    end
    return converted
end

# Last residual of GMRES relative to the first, which is that of the solution zero
@inline function _gmres_final_residual(stats)
    return hasproperty(stats, :residuals) && !isempty(stats.residuals) ?
           stats.residuals[end] / stats.residuals[begin] : NaN
end

function _assert_gmres_converged(stats, label::AbstractString; tol::Float64, maxiter::Int)
    solved = hasproperty(stats, :solved) ? Bool(stats.solved) : false
    inconsistent = hasproperty(stats, :inconsistent) ?
                   Bool(stats.inconsistent) : false
    solved && !inconsistent && return stats
    niter = hasproperty(stats, :niter) ? stats.niter : missing
    status = hasproperty(stats, :status) ? stats.status : "unknown"
    resid = _gmres_final_residual(stats)
    throw(GMRESConvergenceError(
        "$label GMRES did not converge consistently: niter=$niter, " *
        "status=$status, solved=$solved, inconsistent=$inconsistent, " *
        "relative_residual=$resid, tol=$tol, maxiter=$maxiter"))
end

@inline function _validate_gmres_options(tol::Float64, maxiter::Int,
                                         memory::Int, precond_side::Symbol)
    # The zero vector already has the relative residual 1.
    0.0 < tol < 1.0 ||
        throw(ArgumentError("GMRES tol must be positive and below 1, got $tol"))
    maxiter >= 1 ||
        throw(ArgumentError("GMRES maxiter must be at least 1, got $maxiter"))
    memory >= 1 ||
        throw(ArgumentError("GMRES memory must be at least 1, got $memory"))
    precond_side in (:left, :right) ||
        throw(ArgumentError("Invalid precond_side: $precond_side (expected :left or :right)"))
    return nothing
end

function _gmres_max_component_exponent(values)
    # The binary exponent is monotone on nonzero magnitudes. Evaluate it
    # once after finding the largest real or imaginary component.
    peak = 0.0
    @inbounds for value in values
        peak = max(peak, abs(Float64(real(value))), abs(Float64(imag(value))))
    end
    isfinite(peak) ||
        throw(ArgumentError("GMRES requires finite components in the ComplexF64 range"))
    return iszero(peak) ? typemin(Int) : exponent(peak)
end

const _GMRESSparseTriangle = Union{
    Hermitian{<:Number,<:SparseArrays.AbstractSparseMatrixCSC},
    LinearAlgebra.Symmetric{<:Number,<:SparseArrays.AbstractSparseMatrixCSC}}

@inline function _gmres_triangle_entry(A::_GMRESSparseTriangle, j, k)
    storage = parent(A)
    i = rowvals(storage)[k]
    value = nonzeros(storage)[k]
    (A.uplo == 'U' ? i > j : i < j) && return zero(value)
    return A isa Hermitian && i == j ? real(value) : value
end

@inline function _gmres_known_operator_values(A::AbstractMatrix)
    if (A isa Adjoint || A isa Transpose) && parent(A) isa AbstractMatrix
        return _gmres_known_operator_values(parent(A))
    elseif _gmres_is_stored_dense(A)
        return A
    elseif A isa SparseArrays.AbstractSparseMatrixCSC
        return nonzeros(A)
    elseif A isa _GMRESSparseTriangle
        return (_gmres_triangle_entry(A, j, k)
                for j in axes(A, 2) for k in nzrange(parent(A), j))
    elseif A isa Diagonal
        return A.diag
    elseif _gmres_is_stored_band(A)
        return (A[i,j] for i in axes(A,1) for j in _gmres_row_columns(A,i))
    elseif A isa LocalMassMatrix
        return A.vals
    end
    return nothing
end

@inline function _gmres_scale_component(
        component::Float64,
        shift::Int,
        label::AbstractString)
    scaled = ldexp(component, shift)
    isfinite(scaled) ||
        throw(OverflowError(
            "$label scaling produced a non-finite component."))
    !iszero(component) && iszero(scaled) &&
        throw(ArgumentError(
            "$label spans too much exponent range for lossless " *
            "power-of-two GMRES scaling."))
    return scaled
end

@inline function _gmres_scale_value(
        value::Number,
        shift::Int,
        label::AbstractString)
    converted = ComplexF64(value)
    return ComplexF64(
        _gmres_scale_component(real(converted), shift, label),
        _gmres_scale_component(imag(converted), shift, label),
    )
end

function _gmres_scaled_operator(
        A::AbstractMatrix,
        shift::Int,
        label::AbstractString)
    if _gmres_is_stored_band(A)
        n = size(A,1)
        d = [_gmres_scale_value(A[i,i], shift, label) for i in 1:n]
        _gmres_stored_leaf(A) isa Diagonal && return Diagonal(d)
        dl = [_gmres_scale_value(A[i+1,i], shift, label) for i in 1:n-1]
        du = [_gmres_scale_value(A[i,i+1], shift, label) for i in 1:n-1]
        return LinearAlgebra.Tridiagonal(dl, d, du)
    end
    scaled = Matrix{ComplexF64}(undef, size(A))
    @inbounds for index in eachindex(A)
        scaled[index] = _gmres_scale_value(A[index], shift, label)
    end
    return scaled
end

_gmres_scaled_operator(A::Adjoint, shift::Int, label::AbstractString) =
    adjoint(_gmres_scaled_operator(parent(A), shift, label))

_gmres_scaled_operator(A::Transpose, shift::Int, label::AbstractString) =
    transpose(_gmres_scaled_operator(parent(A), shift, label))

function _gmres_scaled_operator(A::Diagonal, shift::Int, label::AbstractString)
    return Diagonal([_gmres_scale_value(v, shift, label) for v in A.diag])
end

function _gmres_scaled_operator(A::LocalMassMatrix, shift::Int, label::AbstractString)
    # The canonical column order already has sorted rows and no duplicates.
    # Write the scaled CSC directly, with one set of storage arrays.
    pointers = zeros(Int, A.n + 1)
    pointers[1] = 1
    rows = A.rows[A.col_order]
    values = Vector{ComplexF64}(undef, length(rows))
    for (k, j) in enumerate(A.col_order)
        pointers[A.cols[j] + 1] += 1
        values[k] = _gmres_scale_value(A.vals[j], shift, label)
    end
    cumsum!(pointers, pointers)
    return SparseMatrixCSC(A.n, A.n, pointers, rows, values)
end

function _gmres_scaled_operator(
        A::SparseArrays.AbstractSparseMatrixCSC,
        shift::Int,
        label::AbstractString)
    scaled = SparseMatrixCSC{ComplexF64,Int}(A)
    @inbounds for index in eachindex(nonzeros(scaled))
        nonzeros(scaled)[index] =
            _gmres_scale_value(nonzeros(scaled)[index], shift, label)
    end
    return scaled
end

function _gmres_scaled_operator(A::_GMRESSparseTriangle, shift::Int, label::AbstractString)
    scaled = SparseMatrixCSC{ComplexF64,Int}(parent(A))
    for j in axes(scaled, 2), k in nzrange(scaled, j)
        nonzeros(scaled)[k] = _gmres_scale_value(_gmres_triangle_entry(A, j, k), shift, label)
    end
    triangle = A.uplo == 'U' ? :U : :L
    return A isa Hermitian ? Hermitian(scaled, triangle) : LinearAlgebra.Symmetric(scaled, triangle)
end

# Krylov compares both the Arnoldi norm and the triangular pivot
# against eps(Float64)^(3/4) in absolute units. Leave headroom for
# vectors that nearly lie in the current Krylov subspace.
_gmres_extreme_exponent(exponent::Int) =
    exponent != typemin(Int) && (exponent < -16 || exponent > 128)

function _gmres_scaled_problem(
        A::AbstractMatrix,
        rhs::Vector{ComplexF64},
        label::AbstractString,
        max_workspace_bytes::Int,
        krylov_workspace_bytes::Int;
        promote_adjoint::Bool=false)
    operator_values = _gmres_known_operator_values(A)
    # A nested sparse wrapper can contain implicit unit entries or mask
    # extreme values in its inactive triangle. Scale its logical CSC form.
    if operator_values === nothing && _gmres_is_stored_sparse(A)
        storage = _true_residual_sparse_storage_bytes(A)
        peak = _true_residual_sparse_materialization_copies(A) * storage
        peak + krylov_workspace_bytes <= max_workspace_bytes ||
            throw(ArgumentError("$label sparse wrapper exceeds max_workspace_bytes"))
        return _gmres_scaled_problem(
            sparse(A), rhs, label, max_workspace_bytes - Int(storage), krylov_workspace_bytes;
            promote_adjoint)
    end
    operator_exponent = operator_values === nothing ?
                        typemin(Int) :
                        _gmres_max_component_exponent(operator_values)
    rhs_exponent = _gmres_max_component_exponent(rhs)
    operator_extreme = _gmres_extreme_exponent(operator_exponent)
    rhs_extreme = any(
        value -> _ieee_dense_extreme_factor(value, Float64), rhs)
    copy_for_adjoint = promote_adjoint && operator_values !== nothing
    (operator_extreme || rhs_extreme || copy_for_adjoint) ||
        return A, rhs, 0, operator_exponent

    operator_shift = operator_exponent == typemin(Int) ?
                     0 : -operator_exponent
    solution_shift = rhs_exponent == typemin(Int) ?
                     0 : operator_shift + rhs_exponent
    rhs_shift = rhs_exponent == typemin(Int) ?
                operator_shift : -rhs_exponent

    extra_bytes = BigInt(0)
    if !iszero(operator_shift) || copy_for_adjoint
        leaf = _gmres_stored_leaf(A)
        if leaf isa StridedMatrix
            extra_bytes += BigInt(sizeof(ComplexF64)) * length(A)
        elseif leaf isa Diagonal
            extra_bytes += BigInt(sizeof(ComplexF64)) * length(leaf.diag)
        elseif leaf isa _GMRESBand
            extra_bytes += BigInt(sizeof(ComplexF64)) * (3BigInt(size(A,1)) - 2)
        elseif leaf isa SparseArrays.AbstractSparseMatrixCSC || leaf isa LocalMassMatrix
            # Stored nonzeros are copied into a ComplexF64 sparse matrix; CSC
            # column pointers and row indices are retained alongside them.
            entries = leaf isa LocalMassMatrix ? length(leaf.vals) : nnz(leaf)
            extra_bytes += BigInt(sizeof(ComplexF64) + sizeof(Int)) * entries
            extra_bytes += BigInt(sizeof(Int)) * (size(A, 2) + 1)
        end
    end
    !iszero(rhs_shift) &&
        (extra_bytes += BigInt(sizeof(ComplexF64)) * length(rhs))
    total_bytes = BigInt(krylov_workspace_bytes) + extra_bytes
    total_bytes <= max_workspace_bytes ||
        throw(ArgumentError(
            "$label Krylov and scaling workspaces require $total_bytes raw " *
            "bytes, exceeding max_workspace_bytes=$max_workspace_bytes"))

    # Unknown matrix-free operators have a zero operator shift. Their RHS
    # can still be normalized by a change of variables.
    scaled_A = iszero(operator_shift) && !copy_for_adjoint ? A :
        _gmres_scaled_operator(A, operator_shift, "$label operator")

    scaled_rhs = if iszero(rhs_shift)
        rhs
    else
        result = similar(rhs)
        @inbounds for index in eachindex(rhs)
            result[index] = _gmres_scale_value(
                rhs[index], rhs_shift, "$label RHS")
        end
        result
    end
    return scaled_A, scaled_rhs, solution_shift, operator_exponent + operator_shift
end

# An inverse built in the original units can drive a well-conditioned
# scaled operator below Krylov's absolute breakdown threshold. Choose one
# power of two from the first application and keep it fixed for the entire
# solve, including restarts and right-preconditioned solution recovery.
mutable struct _EquilibratedGMRESInverse{P}
    op::P
    operator_exponent::Int
    shift::Union{Nothing,Int}
end

Base.size(P::_EquilibratedGMRESInverse) = size(P.op)
Base.eltype(P::_EquilibratedGMRESInverse) = eltype(P.op)

function LinearAlgebra.mul!(y::AbstractVector, P::_EquilibratedGMRESInverse,
                            x::AbstractVector)
    if P.op.P isa DiagonalPreconditionerData
        data = P.op.P
        _validate_preconditioner_application_lengths(data, y, x)
        if P.shift === nothing
            exponent = _gmres_max_component_exponent(data.dinv)
            gain = exponent == typemin(Int) ? 0 : exponent + P.operator_exponent
            P.shift = -16 <= gain <= 128 ? 0 : -gain
        end
        shift = P.shift::Int
        iszero(shift) && return mul!(y, P.op, x)
        # Scale the known inverse diagonal before its first multiplication.
        # The product can overflow even with a normalized RHS.
        for i in eachindex(y, x, data.dinv)
            d = _gmres_scale_value(data.dinv[i], shift, "GMRES diagonal")
            y[i] = (P.op isa NearFieldAdjointOperator ? conj(d) : d) * x[i]
        end
        return y
    end
    source = P.shift === nothing ? _gmres_max_component_exponent(x) : 0
    mul!(y, P.op, x)
    if P.shift === nothing
        target = _gmres_max_component_exponent(y)
        gain = min(source, target) == typemin(Int) ? 0 :
               target - source + P.operator_exponent
        P.shift = -16 <= gain <= 128 ? 0 : -gain
    end
    shift = P.shift::Int
    if !iszero(shift)
        for i in eachindex(y)
            y[i] = _gmres_scale_value(y[i], shift, "GMRES preconditioner")
        end
    end
    return y
end

@inline _gmres_inverse(op, operator_exponent) = operator_exponent == typemin(Int) ?
    op : _EquilibratedGMRESInverse(op, operator_exponent, nothing)

# An operator that supplies only its product gets its power of two from the first
# product. The entries of a moment matrix grow with the square of the length unit,
# but the breakdown thresholds of Krylov.jl are absolute.
mutable struct _EquilibratedGMRESOperator{T,A} <: AbstractMatrix{T}
    op::A
    shift::Union{Nothing,Int}
end
_EquilibratedGMRESOperator(A::AbstractMatrix{T}) where {T} =
    _EquilibratedGMRESOperator{T,typeof(A)}(A, nothing)

Base.size(A::_EquilibratedGMRESOperator) = size(A.op)

function LinearAlgebra.mul!(y::AbstractVector, A::_EquilibratedGMRESOperator,
                            x::AbstractVector)
    mul!(y, A.op, x)
    if A.shift === nothing
        source = _gmres_max_component_exponent(x)
        target = _gmres_max_component_exponent(y)
        gain = min(source, target) == typemin(Int) ? 0 : target - source
        A.shift = -16 <= gain <= 128 ? 0 : -gain
    end
    shift = A.shift::Int
    if !iszero(shift)
        for i in eachindex(y)
            y[i] = _gmres_scale_value(y[i], shift, "GMRES operator")
        end
    end
    return y
end

# Without a preconditioner nothing else brings the product to ordinary magnitudes.
_gmres_operator(A, operator_exponent) = operator_exponent == typemin(Int) ?
    _EquilibratedGMRESOperator(A) : A
_gmres_operator_shift(A) = A isa _EquilibratedGMRESOperator ? something(A.shift, 0) : 0

function _gmres_recover_solution!(
        solution::Vector{ComplexF64},
        shift::Int,
        label::AbstractString)
    iszero(shift) && return solution
    @inbounds for index in eachindex(solution)
        value = solution[index]
        real_value = ldexp(real(value), shift)
        imag_value = ldexp(imag(value), shift)
        converted = ComplexF64(real_value, imag_value)
        isfinite(converted) ||
            throw(OverflowError(
                "$label solution is outside the representable " *
                "ComplexF64 range at index $index."))
        solution[index] = converted
    end
    return solution
end

@inline function _gmres_stored_leaf(A::AbstractMatrix)
    current = A
    while current isa Adjoint || current isa Transpose ||
          current isa LinearAlgebra.AbstractTriangular ||
          current isa Hermitian || current isa LinearAlgebra.Symmetric
        current = parent(current)
    end
    return current
end

@inline function _gmres_is_stored_dense(A::AbstractMatrix)
    return _gmres_stored_leaf(A) isa StridedMatrix
end

const _GMRESBand = Union{Diagonal,LinearAlgebra.Bidiagonal,
                         LinearAlgebra.Tridiagonal,SymTridiagonal}
@inline _gmres_is_stored_band(A) = _gmres_stored_leaf(A) isa _GMRESBand

@inline function _gmres_row_columns(A, row)
    leaf = _gmres_stored_leaf(A)
    leaf isa Diagonal && return row:row
    leaf isa _GMRESBand || return axes(A, 2)
    lo = max(1, row-1)
    hi = min(size(A,2), row+1)
    if A isa LinearAlgebra.Bidiagonal
        return A.uplo == 'U' ? (row:hi) : (lo:row)
    end
    return lo:hi
end

@inline function _gmres_is_stored_sparse(A::AbstractMatrix)
    return _gmres_stored_leaf(A) isa
           SparseArrays.AbstractSparseMatrixCSC
end

@inline function _gmres_is_stored_local_mass(A::AbstractMatrix)
    return A isa LocalMassMatrix ||
           ((A isa Adjoint || A isa Transpose) &&
            parent(A) isa LocalMassMatrix)
end

@inline function _true_residual_sparse_storage_bytes(A::AbstractMatrix)
    sparse_matrix = _gmres_stored_leaf(A)
    structured_wrapper = false
    implicit_diagonal = false
    current = A
    while current !== sparse_matrix
        structured_wrapper |= current isa Hermitian ||
                              current isa LinearAlgebra.Symmetric
        implicit_diagonal |= current isa LinearAlgebra.UnitUpperTriangular ||
                             current isa LinearAlgebra.UnitLowerTriangular
        current = parent(current)
    end
    stored_entries = if structured_wrapper
        2 * BigInt(nnz(sparse_matrix))
    else
        BigInt(nnz(sparse_matrix))
    end
    implicit_diagonal && (stored_entries += size(A, 1))
    return BigInt(sizeof(eltype(sparse_matrix)) + sizeof(Int)) *
           stored_entries +
           BigInt(sizeof(Int)) * (size(A, 2) + 1)
end

@inline function _true_residual_sparse_materialization_copies(
        A::AbstractMatrix)
    A isa SparseArrays.AbstractSparseMatrixCSC && return 0
    depth = 0
    current = A
    while current isa Adjoint || current isa Transpose ||
          current isa LinearAlgebra.AbstractTriangular ||
          current isa Hermitian || current isa LinearAlgebra.Symmetric
        depth += 1
        current = parent(current)
    end
    current isa SparseArrays.AbstractSparseMatrixCSC || return 0
    # Recursive sparse materialization can retain one completed inner CSC while
    # allocating the outer CSC. Deeper intermediates do not add another live
    # layer, so two full logical copies are the conservative nested peak.
    return depth == 1 ? 1 : 2
end

function _true_residual_workspace_bytes(
        A::AbstractMatrix,
    output_length::Int;
    include_sparse_transpose::Bool=false)
    length_big = BigInt(output_length)
    array_bytes = BigInt(sizeof(ComplexF64)) * length_big
    array_bytes += 2 * cld(length_big, 64) * sizeof(UInt64)
    if _gmres_is_stored_dense(A) || _gmres_is_stored_band(A)
        # Error bounds of the rows and the errors of a compensated residual.
        array_bytes += 4 * BigInt(sizeof(Float64)) * length_big
    elseif _gmres_is_stored_sparse(A) || _gmres_is_stored_local_mass(A)
        array_bytes += 4 * BigInt(sizeof(Float64)) * length_big
    end
    materialization_peak = BigInt(0)
    retained_sparse_output = BigInt(0)
    if _gmres_is_stored_sparse(A) &&
       !(A isa SparseArrays.AbstractSparseMatrixCSC)
        sparse_storage = _true_residual_sparse_storage_bytes(A)
        materialization_peak =
            _true_residual_sparse_materialization_copies(A) * sparse_storage
        retained_sparse_output = sparse_storage
    end
    transpose_bytes = BigInt(0)
    if include_sparse_transpose
        _gmres_is_stored_sparse(A) ||
            error("internal sparse true-residual workspace request used a non-sparse matrix")
        transpose_bytes = _true_residual_sparse_storage_bytes(A)
    end
    retained_phase = array_bytes + retained_sparse_output + transpose_bytes
    total = max(materialization_peak, retained_phase)
    total <= typemax(Int) ||
        throw(ArgumentError(
            "true-residual workspace estimate overflows Int"))
    return Int(total)
end

@inline _residual_narrows(::_LosslessComplexF64Input) = false
@inline _residual_narrows(value) = value != ComplexF64(value)

@inline _residual_factor_needs_exact(value) =
    _ieee_dense_extreme_factor(value, Float64) || _residual_narrows(value)

function _true_residual_dense_fallback_rows(
        A::AbstractMatrix,
        x::AbstractVector,
        product::Vector{ComplexF64})
    # Certify each stored row independently so one ill-conditioned reduction
    # does not move the full residual calculation to BigFloat.
    fallback_rows = falses(length(product))
    exact_rows = falses(length(product))
    real_error_bounds = zeros(Float64, length(product))
    imag_error_bounds = zeros(Float64, length(product))
    error_factor = _ieee_product_error_factor(
        Float64, 2, _gmres_is_stored_band(A) ? min(3,size(A,2)) : size(A, 2))
    @inbounds for row in axes(A, 1)
        real_magnitude = 0.0
        imag_magnitude = 0.0
        has_extreme_factor = false
        columns = _gmres_row_columns(A, row)
        for column in columns
            matrix_value = A[row, column]
            vector_value = x[column]
            if !iszero(matrix_value) && !iszero(vector_value)
                has_extreme_factor |=
                    _residual_factor_needs_exact(matrix_value) ||
                    _residual_factor_needs_exact(vector_value)
            end
            matrix_real = Float64(real(matrix_value))
            matrix_imag = Float64(imag(matrix_value))
            vector_real = Float64(real(vector_value))
            vector_imag = Float64(imag(vector_value))
            real_magnitude += abs(matrix_real * vector_real) +
                              abs(matrix_imag * vector_imag)
            imag_magnitude += abs(matrix_real * vector_imag) +
                              abs(matrix_imag * vector_real)
        end
        result_value = product[row]
        real_error_bounds[row] = error_factor * real_magnitude
        imag_error_bounds[row] = error_factor * imag_magnitude
        sequential_real, sequential_imag,
        real_operations_were_exact, imag_operations_were_exact =
            _ieee_dense_row_exact_reduction(
                A, x, row, Float64, true, Val(true), columns)
        exact_rows[row] = !has_extreme_factor &&
                          real_operations_were_exact &&
                          imag_operations_were_exact &&
                          real(result_value) == sequential_real &&
                          imag(result_value) == sequential_imag
        real_is_suspicious = _ieee_product_component_is_suspicious(
            real(result_value), real_magnitude, error_factor)
        imag_is_suspicious = _ieee_product_component_is_suspicious(
            imag(result_value), imag_magnitude, error_factor)
        fallback_rows[row] = has_extreme_factor ||
                             ((real_is_suspicious || imag_is_suspicious) &&
                              !exact_rows[row])
    end
    return (
        fallback=fallback_rows,
        exact=exact_rows,
        real_error=real_error_bounds,
        imag_error=imag_error_bounds,
    )
end

function _true_residual_sparse_fallback_rows(
        A::SparseArrays.AbstractSparseMatrixCSC,
        x::AbstractVector,
        product::Vector{ComplexF64})
    fallback_rows = falses(length(product))
    exact_rows = trues(length(product))
    real_magnitudes = zeros(Float64, length(product))
    imag_magnitudes = zeros(Float64, length(product))
    sequential_real = zeros(Float64, length(product))
    sequential_imag = zeros(Float64, length(product))
    rows = rowvals(A)
    values = nonzeros(A)
    @inbounds for column in axes(A, 2)
        vector_value = x[column]
        vector_real = Float64(real(vector_value))
        vector_imag = Float64(imag(vector_value))
        for position in nzrange(A, column)
            row = rows[position]
            matrix_value = values[position]
            if !iszero(matrix_value) && !iszero(vector_value)
                fallback_rows[row] |=
                    _residual_factor_needs_exact(matrix_value) ||
                    _residual_factor_needs_exact(vector_value)
            end
            matrix_real = Float64(real(matrix_value))
            matrix_imag = Float64(imag(matrix_value))
            real_magnitudes[row] += abs(matrix_real * vector_real) +
                                    abs(matrix_imag * vector_imag)
            imag_magnitudes[row] += abs(matrix_real * vector_imag) +
                                    abs(matrix_imag * vector_real)
            sequential_real[row], first_real_exact =
                _ieee_add_product_with_exactness(
                    sequential_real[row], matrix_real, vector_real, 1.0)
            sequential_real[row], second_real_exact =
                _ieee_add_product_with_exactness(
                    sequential_real[row], matrix_imag, vector_imag, -1.0)
            sequential_imag[row], first_imag_exact =
                _ieee_add_product_with_exactness(
                    sequential_imag[row], matrix_real, vector_imag, 1.0)
            sequential_imag[row], second_imag_exact =
                _ieee_add_product_with_exactness(
                    sequential_imag[row], matrix_imag, vector_real, 1.0)
            exact_rows[row] &= first_real_exact && second_real_exact &&
                               first_imag_exact && second_imag_exact
        end
    end
    error_factor = _ieee_product_error_factor(
        Float64, 2, size(A, 2))
    real_error_bounds = real_magnitudes
    imag_error_bounds = imag_magnitudes
    @inbounds for row in eachindex(product)
        exact_rows[row] &= !fallback_rows[row] &&
                           real(product[row]) == sequential_real[row] &&
                           imag(product[row]) == sequential_imag[row]
        product_is_suspicious =
            _ieee_product_component_is_suspicious(
                real(product[row]), real_error_bounds[row], error_factor) ||
            _ieee_product_component_is_suspicious(
                imag(product[row]), imag_error_bounds[row], error_factor)
        real_error_bounds[row] *= error_factor
        imag_error_bounds[row] *= error_factor
        fallback_rows[row] |= product_is_suspicious && !exact_rows[row]
    end
    return (
        fallback=fallback_rows,
        exact=exact_rows,
        real_error=real_error_bounds,
        imag_error=imag_error_bounds,
    )
end

function _true_residual_local_mass_fallback_rows(
        A::AbstractMatrix,
        x::AbstractVector,
        product::Vector{ComplexF64})
    matrix = (A isa Adjoint || A isa Transpose) ? parent(A) : A
    matrix isa LocalMassMatrix ||
        error("internal LocalMassMatrix residual analysis received $(typeof(A))")
    wrapped = A isa Adjoint || A isa Transpose
    conjugate_values = A isa Adjoint
    fallback_rows = falses(length(product))
    exact_rows = trues(length(product))
    A isa Transpose && fill!(exact_rows, false)
    real_magnitudes = zeros(Float64, length(product))
    imag_magnitudes = zeros(Float64, length(product))
    sequential_real = zeros(Float64, length(product))
    sequential_imag = zeros(Float64, length(product))
    @inbounds for position in eachindex(matrix.vals)
        row = wrapped ? matrix.cols[position] : matrix.rows[position]
        column = wrapped ? matrix.rows[position] : matrix.cols[position]
        stored_value = matrix.vals[position]
        matrix_value = conjugate_values ? conj(stored_value) : stored_value
        vector_value = x[column]
        if !iszero(matrix_value) && !iszero(vector_value)
            fallback_rows[row] |=
                _residual_factor_needs_exact(matrix_value) ||
                _residual_factor_needs_exact(vector_value)
        end
        matrix_real = Float64(real(matrix_value))
        matrix_imag = Float64(imag(matrix_value))
        vector_real = Float64(real(vector_value))
        vector_imag = Float64(imag(vector_value))
        real_magnitudes[row] += abs(matrix_real * vector_real) +
                                abs(matrix_imag * vector_imag)
        imag_magnitudes[row] += abs(matrix_real * vector_imag) +
                                abs(matrix_imag * vector_real)
        sequential_real[row], first_real_exact =
            _ieee_add_product_with_exactness(
                sequential_real[row], matrix_real, vector_real, 1.0)
        sequential_real[row], second_real_exact =
            _ieee_add_product_with_exactness(
                sequential_real[row], matrix_imag, vector_imag, -1.0)
        sequential_imag[row], first_imag_exact =
            _ieee_add_product_with_exactness(
                sequential_imag[row], matrix_real, vector_imag, 1.0)
        sequential_imag[row], second_imag_exact =
            _ieee_add_product_with_exactness(
                sequential_imag[row], matrix_imag, vector_real, 1.0)
        exact_rows[row] &= first_real_exact && second_real_exact &&
                           first_imag_exact && second_imag_exact
    end
    error_factor = _ieee_product_error_factor(
        Float64, 2, size(matrix, 2))
    real_error_bounds = real_magnitudes
    imag_error_bounds = imag_magnitudes
    @inbounds for row in eachindex(product)
        exact_rows[row] &= !fallback_rows[row] &&
                           real(product[row]) == sequential_real[row] &&
                           imag(product[row]) == sequential_imag[row]
        product_is_suspicious =
            _ieee_product_component_is_suspicious(
                real(product[row]), real_error_bounds[row], error_factor) ||
            _ieee_product_component_is_suspicious(
                imag(product[row]), imag_error_bounds[row], error_factor)
        real_error_bounds[row] *= error_factor
        imag_error_bounds[row] *= error_factor
        fallback_rows[row] |= product_is_suspicious && !exact_rows[row]
    end
    return (
        fallback=fallback_rows,
        exact=exact_rows,
        real_error=real_error_bounds,
        imag_error=imag_error_bounds,
    )
end

function _true_residual_fallback_rows(
        A::AbstractMatrix,
        x::AbstractVector,
        product::Vector{ComplexF64})
    if _gmres_is_stored_dense(A) || _gmres_is_stored_band(A)
        return _true_residual_dense_fallback_rows(A, x, product)
    elseif A isa SparseArrays.AbstractSparseMatrixCSC
        return _true_residual_sparse_fallback_rows(A, x, product)
    elseif _gmres_is_stored_local_mass(A)
        return _true_residual_local_mass_fallback_rows(A, x, product)
    end
    return nothing
end

@inline function _true_residual_component_addition_is_exact(
        first::Float64,
        second::Float64,
        combined::Float64)
    (isfinite(first) && isfinite(second) && isfinite(combined)) || return false
    virtual_second = combined - first
    virtual_first = combined - virtual_second
    error = (first - virtual_first) + (second - virtual_second)
    return iszero(error)
end

@inline function _true_residual_difference_is_exact(
        product::ComplexF64,
        rhs::ComplexF64,
        difference::ComplexF64)
    return _true_residual_component_addition_is_exact(
               real(product), -real(rhs), real(difference)) &&
           _true_residual_component_addition_is_exact(
               imag(product), -imag(rhs), imag(difference))
end

@inline function _true_residual_difference_requires_exact(
        product::ComplexF64,
        rhs::ComplexF64,
        difference::ComplexF64,
        real_product_error::Float64,
        imag_product_error::Float64)
    isfinite(difference) || return true
    real_scale = abs(real(product)) + abs(real(rhs))
    imag_scale = abs(imag(product)) + abs(imag(rhs))
    real_bound = real_product_error +
                 _SCALED_SUM_CANCELLATION_FACTOR * real_scale
    imag_bound = imag_product_error +
                 _SCALED_SUM_CANCELLATION_FACTOR * imag_scale
    return !isfinite(real_bound) || !isfinite(imag_bound) ||
           (!iszero(real_bound) &&
            abs(real(difference)) <= real_bound) ||
           (!iszero(imag_bound) &&
            abs(imag(difference)) <= imag_bound)
end

@inline function _true_residual_lassq_component(
        scale::Float64,
        sumsq::Float64,
        component::Float64)
    magnitude = abs(component)
    iszero(magnitude) && return scale, sumsq
    if scale < magnitude
        ratio = scale / magnitude
        return magnitude, 1.0 + sumsq * ratio^2
    end
    ratio = magnitude / scale
    return scale, sumsq + ratio^2
end

function _true_residual_scaled_sumsq(
        values::AbstractVector,
        selected_rows::Union{Nothing,BitVector}=nothing;
        selected::Bool=true)
    scale = 0.0
    sumsq = 1.0
    @inbounds for index in eachindex(values)
        if selected_rows === nothing || selected_rows[index] == selected
            value = ComplexF64(values[index])
            scale, sumsq = _true_residual_lassq_component(
                scale, sumsq, real(value))
            scale, sumsq = _true_residual_lassq_component(
                scale, sumsq, imag(value))
        end
    end
    return scale, iszero(scale) ? 0.0 : sumsq
end

@inline function _true_residual_bigfloat_sumsq(
        scale::Float64,
        sumsq::Float64)
    iszero(scale) && return zero(BigFloat)
    return BigFloat(scale)^2 * BigFloat(sumsq)
end

# Each lossy RHS entry already belongs to an exact row. Include that
# same entry at its original precision in the normalizing norm.
function _true_residual_rhs_squared(rhs::AbstractVector, fallback_rows::BitVector)
    if eltype(rhs) <: _LosslessComplexF64Input
        return _true_residual_bigfloat_sumsq(_true_residual_scaled_sumsq(rhs)...)
    end
    total = _true_residual_bigfloat_sumsq(
        _true_residual_scaled_sumsq(rhs, fallback_rows; selected=false)...)
    @inbounds for i in eachindex(rhs, fallback_rows)
        fallback_rows[i] && (total += abs2(Complex{BigFloat}(rhs[i])))
    end
    return total
end

function _true_residual_exact_term_count(
        A::AbstractMatrix,
        fallback_rows::BitVector)
    if _gmres_is_stored_band(A)
        return sum(row -> fallback_rows[row] ? length(_gmres_row_columns(A, row)) : 0,
                   axes(A,1); init=BigInt(0))
    elseif _gmres_is_stored_dense(A)
        return BigInt(count(fallback_rows)) * size(A, 2)
    elseif A isa SparseArrays.AbstractSparseMatrixCSC
        # Each position contributes at most one. A Vector's length fits
        # in Int. Preserve unbounded counting for custom CSC storage.
        stored = nonzeros(A)
        count_terms = stored isa Vector ? 0 : BigInt(0)
        rows = rowvals(A)
        @inbounds for position in eachindex(stored)
            fallback_rows[rows[position]] && (count_terms += 1)
        end
        return BigInt(count_terms)
    elseif _gmres_is_stored_local_mass(A)
        matrix = (A isa Adjoint || A isa Transpose) ? parent(A) : A
        wrapped = A isa Adjoint || A isa Transpose
        count_terms = 0
        @inbounds for position in eachindex(matrix.vals)
            row = wrapped ? matrix.cols[position] : matrix.rows[position]
            fallback_rows[row] && (count_terms += 1)
        end
        return BigInt(count_terms)
    end
    error("internal exact true-residual count received $(typeof(A))")
end

function _enforce_true_residual_exact_work(
        exact_terms::Integer,
        exact_rows::Integer,
        label::AbstractString;
        max_true_residual_exact_terms::Integer=_DEFAULT_MAX_TRUE_RESIDUAL_EXACT_TERMS)
    limit = _validated_nonnegative_resource_limit(
        "max_true_residual_exact_terms", max_true_residual_exact_terms)
    exact_terms >= 0 && exact_rows >= 0 ||
        error("internal exact true-residual work counts must be nonnegative")
    exact_work = BigInt(exact_terms) + exact_rows
    exact_work <= limit ||
        throw(ArgumentError(
            "$label exact true-residual work requires $exact_work terms, " *
            "exceeding the limit of " *
            "$limit (max_true_residual_exact_terms)"))
    return Int(exact_work)
end

function _preflight_true_residual_exact_work(
        A::AbstractMatrix,
        fallback_rows::BitVector,
        label::AbstractString;
        max_true_residual_exact_terms::Integer=_DEFAULT_MAX_TRUE_RESIDUAL_EXACT_TERMS)
    exact_terms = _true_residual_exact_term_count(A, fallback_rows)
    return _enforce_true_residual_exact_work(
        exact_terms, count(fallback_rows), label;
        max_true_residual_exact_terms=max_true_residual_exact_terms)
end

@noinline function _mixed_local_mass_true_residual_ratio_bigfloat(
        A::AbstractMatrix,
        x::AbstractVector,
        rhs::AbstractVector,
        residual::Vector{ComplexF64},
        fallback_rows::BitVector)
    matrix = (A isa Adjoint || A isa Transpose) ? parent(A) : A
    matrix isa LocalMassMatrix ||
        error("internal LocalMassMatrix exact residual received $(typeof(A))")
    wrapped = A isa Adjoint || A isa Transpose
    conjugate_values = A isa Adjoint
    order = wrapped ? matrix.col_order : eachindex(matrix.vals)
    residual_scale, residual_sumsq = _true_residual_scaled_sumsq(
        residual, fallback_rows; selected=false)
    return setprecision(BigFloat, _IEEE_DENSE_PRODUCT_FALLBACK_PRECISION) do
        residual_squared = _true_residual_bigfloat_sumsq(
            residual_scale, residual_sumsq)
        rhs_squared = _true_residual_rhs_squared(rhs, fallback_rows)
        position = firstindex(order)
        @inbounds for row in axes(A, 1)
            if fallback_rows[row]
                total = zero(Complex{BigFloat})
                while position <= lastindex(order)
                    entry = order[position]
                    target_row = wrapped ?
                                 matrix.cols[entry] : matrix.rows[entry]
                    target_row == row || break
                    source_column = wrapped ?
                                    matrix.rows[entry] : matrix.cols[entry]
                    stored_value = matrix.vals[entry]
                    matrix_value = conjugate_values ?
                                   conj(stored_value) : stored_value
                    total += Complex{BigFloat}(matrix_value) *
                             Complex{BigFloat}(x[source_column])
                    position += 1
                end
                residual_squared += abs2(
                    total - Complex{BigFloat}(rhs[row]))
            else
                while position <= lastindex(order)
                    entry = order[position]
                    target_row = wrapped ?
                                 matrix.cols[entry] : matrix.rows[entry]
                    target_row == row || break
                    position += 1
                end
            end
        end
        if iszero(rhs_squared)
            return iszero(residual_squared) ? 0.0 : Inf
        end
        return Float64(sqrt(residual_squared / rhs_squared))
    end
end

function _true_residual_component_bits(values)
    lowest, highest = typemax(Int), typemin(Int)
    for value in values
        for component in (real(value), imag(value))
            isfinite(component) || return nothing
            iszero(component) && continue
            component_exponent = exponent(abs(Float64(component)))
            # A Float64 component is an integer multiple of 2^(e-52);
            # subnormals cannot have a bit below 2^-1074.
            lowest = min(lowest, max(component_exponent - 52, -1074))
            highest = max(highest, component_exponent + 1)
        end
    end
    return (lowest=lowest, highest=highest)
end

function _true_residual_dot_precision(A, row, x_bits, rhs_value)
    a_bits = _true_residual_component_bits(view(A, row, :))
    b_bits = _true_residual_component_bits((rhs_value,))
    (a_bits === nothing || b_bits === nothing || x_bits === nothing) &&
        return _IEEE_DENSE_PRODUCT_FALLBACK_PRECISION
    lower, upper = b_bits.lowest, b_bits.highest
    if a_bits.highest != typemin(Int) && x_bits.highest != typemin(Int)
        lower = min(lower, a_bits.lowest + x_bits.lowest)
        # Each complex component has at most 2N real products. Their sum
        # requires this many carry bits; one further bit covers subtraction.
        upper = max(upper, a_bits.highest + x_bits.highest +
                           ndigits(size(A, 2); base=2) + 1)
    end
    upper == typemin(Int) && return 256
    return min(_IEEE_DENSE_PRODUCT_FALLBACK_PRECISION,
               max(256, upper - lower + 17))
end

@noinline function _mixed_true_residual_ratio_bigfloat(
        A::AbstractMatrix,
        x::AbstractVector,
        rhs::AbstractVector,
        residual::Vector{ComplexF64},
        fallback_rows::BitVector)
    _gmres_is_stored_local_mass(A) &&
        return _mixed_local_mass_true_residual_ratio_bigfloat(
            A, x, rhs, residual, fallback_rows)
    residual_scale, residual_sumsq = _true_residual_scaled_sumsq(
        residual, fallback_rows; selected=false)
    ieee_types = Union{Float32,Float64,ComplexF32,ComplexF64}
    adaptive = A isa Union{StridedMatrix,Adjoint{<:Any,<:StridedMatrix}} &&
               eltype(A) <: ieee_types && eltype(x) <: ieee_types &&
               eltype(rhs) <: ieee_types
    x_bits = adaptive ? _true_residual_component_bits(x) : nothing
    # Cache only when it fits the same existing workspace ceiling. The
    # 4352-bit storage allowance conservatively bounds these 64-bit operands.
    cache_bytes = BigInt(length(x)) *
        (2 * _DIRECT_BIGFLOAT_BYTES_PER_REAL + sizeof(Complex{BigFloat}))
    remaining = _DEFAULT_MAX_GMRES_WORKSPACE_BYTES -
                _true_residual_workspace_bytes(A, length(rhs))
    expansion_inputs = adaptive && remaining >= 2 * _RESIDUAL_EXPANSION_SLOTS * sizeof(Float64) &&
        !any(value -> _ieee_dense_extreme_factor(value, Float64), x) &&
        !any(value -> _ieee_dense_extreme_factor(value, Float64), rhs)
    # FMA and FastTwoSum retain product/addition errors in a short expansion.
    # Its components need not occupy full mantissas, so exponent span does not
    # bound the count by span/53. Saturation uses the MPFR row path below.
    real_parts = expansion_inputs ? Vector{Float64}(undef, _RESIDUAL_EXPANSION_SLOTS) : Float64[]
    imag_parts = expansion_inputs ? Vector{Float64}(undef, _RESIDUAL_EXPANSION_SLOTS) : Float64[]
    reuse = adaptive && rounding(BigFloat) === RoundNearest
    cached_x = adaptive && !reuse && !expansion_inputs && cache_bytes <= remaining ?
               [_true_residual_exact_ieee(value) for value in x] : nothing
    return setprecision(BigFloat, _IEEE_DENSE_PRODUCT_FALLBACK_PRECISION) do
        residual_squared = _true_residual_bigfloat_sumsq(
            residual_scale, residual_sumsq)
        rhs_squared = _true_residual_rhs_squared(rhs, fallback_rows)
        work = nothing
        @inbounds for row in axes(A, 1)
            if fallback_rows[row]
                row_in_band = expansion_inputs &&
                    !any(value -> _ieee_dense_extreme_factor(value, Float64), view(A, row, :))
                row_residual = row_in_band ?
                    _true_residual_expansion_row(
                        A, row, x, rhs[row], real_parts, imag_parts) : nothing
                if row_residual === nothing && reuse
                    # The common short-expansion path needs no MPFR scratch.
                    # Allocate once on the first wide or saturated row.
                    work === nothing && (work = _residual_row_workspace())
                    residual_squared += _dense_row_abs2!(work, A, row, x, rhs[row])
                    continue
                elseif row_residual === nothing
                    row_residual = if adaptive
                        bits = _true_residual_dot_precision(A, row, x_bits, rhs[row])
                        setprecision(BigFloat, bits) do
                            _true_residual_ieee_row_bigfloat(A, row, x, rhs[row], cached_x)
                        end
                    else
                        total = zero(Complex{BigFloat})
                        for column in _gmres_row_columns(A, row)
                            total += Complex{BigFloat}(A[row, column]) *
                                     Complex{BigFloat}(x[column])
                        end
                        total - Complex{BigFloat}(rhs[row])
                    end
                end
                # Keep the original outer precision for norm accumulation.
                residual_squared += abs2(row_residual)
            end
        end
        if iszero(rhs_squared)
            return iszero(residual_squared) ? 0.0 : Inf
        end
        return Float64(sqrt(residual_squared / rhs_squared))
    end
end

# A product of two IEEE components needs at most 106 significand
# bits. The 4352-bit accumulator covers the full exponent span and all
# Int-indexable sums, including subtraction of the right-hand side.
@inline function _residual_set_double!(out::BigFloat, value::Float64)
    ccall((:mpfr_set_d, libmpfr), Cint,
          (Ref{BigFloat}, Cdouble, Cint), out, value, 0)
    return nothing
end

@inline function _residual_add_product!(
        acc::BigFloat, tmp::BigFloat, first::Float64, second::Float64)
    _residual_set_double!(tmp, first)
    ccall((:mpfr_mul_d, libmpfr), Cint,
          (Ref{BigFloat}, Ref{BigFloat}, Cdouble, Cint), tmp, tmp, second, 0)
    ccall((:mpfr_add, libmpfr), Cint,
          (Ref{BigFloat}, Ref{BigFloat}, Ref{BigFloat}, Cint), acc, acc, tmp, 0)
    return nothing
end

_residual_row_workspace() =
    (BigFloat(0.0), BigFloat(0.0), BigFloat(0.0; precision=128))

@inline function _residual_row_start!(work::NTuple{3,BigFloat}, rhs::_ResidualIEEE)
    _residual_set_double!(work[1], -Float64(real(rhs)))
    _residual_set_double!(work[2], -Float64(imag(rhs)))
end

@inline function _residual_row_accumulate!(work::NTuple{3,BigFloat}, a, b)
    re, im, tmp = work
    ar, ai = Float64(real(a)), Float64(imag(a))
    br, bi = Float64(real(b)), Float64(imag(b))
    _residual_add_product!(re, tmp, ar, br)
    _residual_add_product!(re, tmp, -ai, bi)
    _residual_add_product!(im, tmp, ar, bi)
    _residual_add_product!(im, tmp, ai, br)
end

function _dense_row_abs2!(work::NTuple{3,BigFloat}, A, row, x, rhs::_ResidualIEEE)
    _residual_row_start!(work, rhs)
    @inbounds for column in axes(A, 2)
        _residual_row_accumulate!(work, A[row, column], x[column])
    end
    return abs2(Complex{BigFloat}(work[1], work[2]))
end

function _sparse_row_abs2!(
        work::NTuple{3,BigFloat}, values::Vector{<:_ResidualIEEE},
        columns, positions, x::Vector{<:_ResidualIEEE}, rhs::_ResidualIEEE)
    _residual_row_start!(work, rhs)
    for position in positions
        _residual_row_accumulate!(work, values[position], x[columns[position]])
    end
    return abs2(Complex{BigFloat}(work[1], work[2]))
end

@noinline function _mixed_true_residual_ratio_bigfloat(
        A::SparseArrays.AbstractSparseMatrixCSC,
        x::AbstractVector,
        rhs::AbstractVector,
        residual::Vector{ComplexF64},
        fallback_rows::BitVector)
    # CSC is column-oriented. A bounded transpose lets the exceptional path
    # revisit only flagged rows without retaining one BigFloat sum per row.
    row_matrix = copy(transpose(A))
    columns = rowvals(row_matrix)
    values = nonzeros(row_matrix)
    residual_scale, residual_sumsq = _true_residual_scaled_sumsq(
        residual, fallback_rows; selected=false)
    return setprecision(BigFloat, _IEEE_DENSE_PRODUCT_FALLBACK_PRECISION) do
        residual_squared = _true_residual_bigfloat_sumsq(
            residual_scale, residual_sumsq)
        rhs_squared = _true_residual_rhs_squared(rhs, fallback_rows)
        reuse = eltype(A) <: _ResidualIEEE && values isa Vector{<:_ResidualIEEE} &&
                x isa Vector{<:_ResidualIEEE} && rhs isa Vector{<:_ResidualIEEE} &&
                rounding(BigFloat) === RoundNearest
        # Only these fresh, call-local objects are mutated. The squared norm
        # is still rounded and accumulated at the original outer precision.
        work = reuse ? _residual_row_workspace() : nothing
        @inbounds for row in axes(A, 1)
            if fallback_rows[row]
                if work !== nothing
                    residual_squared += _sparse_row_abs2!(
                        work, values, columns, nzrange(row_matrix, row), x, rhs[row])
                    continue
                end
                total = zero(Complex{BigFloat})
                for position in nzrange(row_matrix, row)
                    total += Complex{BigFloat}(values[position]) *
                             Complex{BigFloat}(x[columns[position]])
                end
                residual_squared += abs2(
                    total - Complex{BigFloat}(rhs[row]))
            end
        end
        if iszero(rhs_squared)
            return iszero(residual_squared) ? 0.0 : Inf
        end
        return Float64(sqrt(residual_squared / rhs_squared))
    end
end

# An opaque operator supplies only its product. When the physical RHS
# narrows, subtract in wide arithmetic before rounding the final ratio.
function _operator_true_residual_ratio_bigfloat(product, rhs)
    return setprecision(BigFloat, _IEEE_DENSE_PRODUCT_FALLBACK_PRECISION) do
        residual_squared = zero(BigFloat)
        rhs_squared = zero(BigFloat)
        for i in eachindex(product, rhs)
            original = Complex{BigFloat}(rhs[i])
            residual_squared += abs2(Complex{BigFloat}(product[i]) - original)
            rhs_squared += abs2(original)
        end
        return Float64(sqrt(residual_squared / rhs_squared))
    end
end

# `total + first*second` and the sum of all rounding errors made so far.
@inline function _residual_add_compensated(total, errors, first, second)
    product = first * second
    next_total = total + product
    shift = next_total - total
    lost = (total - (next_total - shift)) + (product - shift)
    return next_total, errors + (lost + fma(first, second, -product))
end

const _CompensatedResidualMatrix = Union{
    StridedMatrix{<:_ResidualIEEE},
    Adjoint{<:_ResidualIEEE,<:StridedMatrix},
    Transpose{<:_ResidualIEEE,<:StridedMatrix}}

# A*x - rhs with the rounding errors of about twice the working precision
# (T. Ogita, S. M. Rump and S. Oishi, SIAM J. Sci. Comput. 26, 1955, 2005).
function _compensated_residual!(
        residual::Vector{ComplexF64}, A::_CompensatedResidualMatrix,
        x::AbstractVector{<:_ResidualIEEE}, rhs::Vector{ComplexF64})
    residual .= .-rhs
    errors = zeros(ComplexF64, length(rhs))
    @inline function add!(row, column)
        @inbounds begin
            ar, ai = Float64.(reim(A[row, column]))
            xr, xi = Float64.(reim(x[column]))
            sr, si = reim(residual[row])
            er, ei = reim(errors[row])
            sr, er = _residual_add_compensated(sr, er, ar, xr)
            sr, er = _residual_add_compensated(sr, er, -ai, xi)
            si, ei = _residual_add_compensated(si, ei, ar, xi)
            si, ei = _residual_add_compensated(si, ei, ai, xr)
            residual[row] = complex(sr, si)
            errors[row] = complex(er, ei)
        end
        return nothing
    end
    if A isa StridedMatrix
        for column in axes(A, 2)
            @simd for row in axes(A, 1)
                add!(row, column)
            end
        end
    else
        for row in axes(A, 1), column in axes(A, 2)
            add!(row, column)
        end
    end
    residual .+= errors
    return residual
end

# The computed relative residual if its rounding errors, bounded by `error_norm`,
# cannot change on which side of `limit` it lies. Otherwise `nothing`.
function _certain_true_residual_ratio(residual, rhs, error_norm::Float64, limit::Float64)
    rhs_norm, residual_norm = norm(rhs), norm(residual)
    0.0 < rhs_norm < Inf && isfinite(residual_norm) || return nothing
    largest = limit * rhs_norm
    # The norms and the subtraction are rounded as well.
    margin = error_norm + length(rhs) * floatmin(Float64) +
             4eps(Float64) * length(rhs) * (residual_norm + largest)
    return abs(residual_norm - largest) > margin ? residual_norm / rhs_norm : nothing
end

# Rows whose sum cancels to the level of its rounding errors are evaluated exactly.
# In a good solution that is every row, which is too much work for a decision or a
# report. With `decide_at`, a ratio that certainly lies on one side of this limit is
# returned as computed; `Inf` stands for a report without a limit.
function _true_residual_ratio(
        A::AbstractMatrix,
        x::AbstractVector,
        rhs::Vector{ComplexF64},
        label::AbstractString;
        original_rhs=rhs,
        decide_at::Union{Nothing,Float64}=nothing,
        max_true_residual_exact_terms::Integer=_DEFAULT_MAX_TRUE_RESIDUAL_EXACT_TERMS)
    exact_term_limit = _validated_nonnegative_resource_limit(
        "max_true_residual_exact_terms", max_true_residual_exact_terms)
    base_workspace_bytes = _true_residual_workspace_bytes(A, length(rhs))
    _enforce_payload_limit(
        base_workspace_bytes,
        _DEFAULT_MAX_GMRES_WORKSPACE_BYTES,
        "$label true-residual workspace",
        "true-residual workspace limit",
    )
    residual_operator = if _gmres_is_stored_sparse(A) &&
                           !(A isa SparseArrays.AbstractSparseMatrixCSC)
        sparse(A)
    else
        A
    end
    residual = Vector{ComplexF64}(undef, length(rhs))
    mul!(residual, residual_operator, x)
    analysis = decide_at == Inf && all(isfinite, residual) ? nothing :
               _true_residual_fallback_rows(residual_operator, x, residual)
    if analysis === nothing && original_rhs !== rhs && any(_residual_narrows, original_rhs)
        _enforce_true_residual_exact_work(0, length(rhs), label;
            max_true_residual_exact_terms=exact_term_limit)
        return _operator_true_residual_ratio_bigfloat(residual, original_rhs)
    end
    halved = false
    @inbounds for index in eachindex(residual, rhs)
        product = residual[index]
        difference = halved ? 0.5product - 0.5rhs[index] : product - rhs[index]
        if analysis === nothing
            if !isfinite(difference)
                isfinite(product) ||
                    error("$label true residual is non-finite at index $index.")
                # Oppositely signed finite operands can overflow subtraction.
                # Scale every residual component by the same power of two.
                for j in 1:index-1
                    residual[j] *= 0.5
                end
                halved = true
                difference = 0.5product - 0.5rhs[index]
            end
        else
            fallback_rows = analysis.fallback
            fallback_rows[index] |=
                original_rhs !== rhs && _residual_narrows(original_rhs[index])
            if !fallback_rows[index] &&
               _true_residual_difference_requires_exact(
                   product,
                   rhs[index],
                   difference,
                   analysis.real_error[index],
                   analysis.imag_error[index],
               )
                fallback_rows[index] =
                    !(analysis.exact[index] &&
                      _true_residual_difference_is_exact(
                          product, rhs[index], difference))
            end
        end
        residual[index] = difference
    end
    if analysis !== nothing && any(analysis.fallback)
        if original_rhs === rhs && decide_at !== nothing
            error_norm = hypot(norm(analysis.real_error), norm(analysis.imag_error))
            ratio = _certain_true_residual_ratio(residual, rhs, error_norm, decide_at)
            if ratio === nothing && residual_operator isa _CompensatedResidualMatrix &&
               eltype(x) <: _ResidualIEEE
                _compensated_residual!(residual, residual_operator, x, rhs)
                error_norm *= _ieee_product_error_factor(Float64, 2, size(A, 2))
                ratio = _certain_true_residual_ratio(residual, rhs, error_norm, decide_at)
            end
            ratio === nothing || return ratio
        end
        _preflight_true_residual_exact_work(
            residual_operator, analysis.fallback, label;
            max_true_residual_exact_terms=exact_term_limit)
        if residual_operator isa SparseArrays.AbstractSparseMatrixCSC
            exact_workspace_bytes = _true_residual_workspace_bytes(
                A, length(rhs); include_sparse_transpose=true)
            _enforce_payload_limit(
                exact_workspace_bytes,
                _DEFAULT_MAX_GMRES_WORKSPACE_BYTES,
                "$label sparse true-residual workspace",
                "true-residual workspace limit",
            )
        end
        return _mixed_true_residual_ratio_bigfloat(
            residual_operator, x, original_rhs, residual, analysis.fallback)
    end
    rhs_norm = norm(rhs)
    residual_norm = norm(residual)
    if iszero(rhs_norm)
        return iszero(residual_norm) ? 0.0 : Inf
    end
    # Each norm can overflow or lose precision in the subnormal range
    # even when the ratio is ordinary. Keep scales separate in that case.
    if halved || !isfinite(rhs_norm) || !isfinite(residual_norm) ||
       issubnormal(rhs_norm) || issubnormal(residual_norm)
        rscale, rssq = _true_residual_scaled_sumsq(residual)
        bscale, bssq = _true_residual_scaled_sumsq(rhs)
        return setprecision(BigFloat, 256) do
            ratio = sqrt(_true_residual_bigfloat_sumsq(rscale, rssq) /
                         _true_residual_bigfloat_sumsq(bscale, bssq))
            Float64(halved ? 2ratio : ratio)
        end
    end
    return residual_norm / rhs_norm
end

function _validated_true_residual_limit(
        tol::Float64,
        factor::Float64)
    (isfinite(factor) && factor > 0.0) ||
        throw(ArgumentError(
            "true residual factor must be finite and positive, got $factor"))
    limit = factor * tol
    isfinite(limit) ||
        throw(ArgumentError(
            "true residual limit must be finite, got factor*tol=$limit"))
    return limit
end

function _assert_true_residual(A::AbstractMatrix, x::AbstractVector, rhs::AbstractVector,
                               label::AbstractString;
                               original_rhs=rhs,
                               tol::Float64,
                               factor::Float64=100.0,
                               max_true_residual_exact_terms::Integer=_DEFAULT_MAX_TRUE_RESIDUAL_EXACT_TERMS)
    limit = _validated_true_residual_limit(tol, factor)
    rhs_c = _as_complex_rhs(rhs)
    source = eltype(original_rhs) <: _LosslessComplexF64Input ?
             rhs_c : original_rhs
    relres = _true_residual_ratio(A, x, rhs_c, label; original_rhs=source,
        decide_at=limit,
        max_true_residual_exact_terms=max_true_residual_exact_terms)
    isfinite(relres) && relres <= limit && return relres
    throw(GMRESConvergenceError(
        "$label GMRES true residual too large: relative_residual=$relres, " *
        "limit=$limit, tol=$tol, factor=$factor"))
end

"""
    solve_gmres(Z, rhs; preconditioner=nothing, precond_side=:left, tol=1e-8,
                maxiter=200, memory=20, max_workspace_bytes=536_870_912,
                verbose=false,
                check_gmres_convergence=true, check_true_residual=true,
                true_residual_factor=100.0)

Solve Z x = rhs using GMRES from Krylov.jl.

If `preconditioner` is an `AbstractPreconditionerData`, it is applied via:
- `precond_side=:left` (default): left preconditioner M in Krylov.gmres
- `precond_side=:right`: right preconditioner N in Krylov.gmres

GMRES is restarted after `memory` inner iterations, so the preflighted Krylov
basis size remains an actual workspace bound rather than an allocation hint.

Returns `(x, stats)` where `stats` is the Krylov.jl convergence info. Divide
`stats.residuals` by its first element for the relative residual of each iteration.
By default, an unconverged, non-finite, or excessive true-residual result throws.
Set both checks to `false` only when intentionally inspecting a partial iterate
and its `stats`.
`max_workspace_bytes` bounds the raw payload of the Krylov basis, solver
vectors, and Hessenberg/rotation storage before Krylov allocates them.
Exact arithmetic is used only where rounding errors decide whether the residual
passes. `max_true_residual_exact_terms`, by default 2,000,000 terms per residual
evaluation, bounds these matrix products plus one RHS term per affected row.
Raising this work budget does not relax accuracy checks.
"""
function solve_gmres(Z::AbstractMatrix{<:Number}, rhs::AbstractVector{<:Number};
                     preconditioner::Union{Nothing, AbstractPreconditionerData}=nothing,
                     precond_side::Symbol=:left,
                     tol::Real=1e-8,
                     maxiter::Int=200,
                     memory::Int=20,
                     max_workspace_bytes::Integer=
                         _DEFAULT_MAX_GMRES_WORKSPACE_BYTES,
                     verbose::Bool=false,
                     check_gmres_convergence::Bool=true,
                     check_true_residual::Bool=true,
                     true_residual_factor::Real=100.0,
                     max_true_residual_exact_terms::Integer=_DEFAULT_MAX_TRUE_RESIDUAL_EXACT_TERMS)
    tol, true_residual_factor = map(_float64, (tol, true_residual_factor))
    exact_term_limit = _validated_nonnegative_resource_limit(
        "max_true_residual_exact_terms", max_true_residual_exact_terms)
    _validate_gmres_options(tol, maxiter, memory, precond_side)
    check_true_residual &&
        _validated_true_residual_limit(tol, true_residual_factor)
    _validate_linear_system_inputs(Z, rhs, "forward GMRES")
    workspace_limit = _validated_resource_limit(
        "max_workspace_bytes", max_workspace_bytes)
    krylov_workspace_bytes = _preflight_gmres_workspace(
        size(Z, 1), memory, workspace_limit)
    rhs_c = _as_complex_rhs(rhs)
    scaled_Z, scaled_rhs, solution_shift, operator_exponent =
        _gmres_scaled_problem(
            Z, rhs_c, "forward GMRES",
            workspace_limit, krylov_workspace_bytes)

    if preconditioner === nothing
        operator = _gmres_operator(scaled_Z, operator_exponent)
        x, stats = Krylov.gmres(operator, scaled_rhs;
                                 memory=memory,
                                 restart=true,
                                 rtol=tol, atol=0.0,
                                 itmax=maxiter, history=true,
                                 verbose=(verbose ? 1 : 0))
        solution_shift += _gmres_operator_shift(operator)
    elseif precond_side == :right
        N_op = _gmres_inverse(NearFieldOperator(preconditioner), operator_exponent)
        x, stats = Krylov.gmres(scaled_Z, scaled_rhs;
                                 N=N_op,
                                 memory=memory,
                                 restart=true,
                                 rtol=tol, atol=0.0,
                                 itmax=maxiter, history=true,
                                 verbose=(verbose ? 1 : 0))
    elseif precond_side == :left
        M = _gmres_inverse(NearFieldOperator(preconditioner), operator_exponent)
        x, stats = Krylov.gmres(scaled_Z, scaled_rhs;
                                 M=M,
                                 memory=memory,
                                 restart=true,
                                 rtol=tol, atol=0.0,
                                 itmax=maxiter, history=true,
                                 verbose=(verbose ? 1 : 0))
    end
    _gmres_recover_solution!(x, solution_shift, "forward GMRES")
    _assert_finite_linear_vector(x, "forward GMRES solution")
    check_gmres_convergence &&
        _assert_gmres_converged(
            stats, "forward"; tol=tol, maxiter=maxiter)
    check_true_residual &&
        _assert_true_residual(
            Z, x, rhs_c, "forward"; original_rhs=rhs,
            tol=tol, factor=true_residual_factor,
            max_true_residual_exact_terms=exact_term_limit)
    return x, stats
end

# Conjugation can wrap in the component type before multiplication.
# Check the conjugate equation Zᵀ conj(x) = conj(b) directly on the
# original integer entries, including bits omitted by the Krylov copy.
function _assert_integer_adjoint_residual(Z, x, rhs, rhs_c; kwargs...)
    source = eltype(rhs) <: _LosslessComplexF64Input ? rhs_c : rhs
    conjugate_rhs = eltype(source) <: _ComplexInteger ? conj.(big.(source)) : conj.(source)
    return _assert_true_residual(
        transpose(Z), conj.(x), conjugate_rhs, "adjoint"; kwargs...)
end

"""
    solve_gmres_adjoint(Z, rhs; preconditioner=nothing, precond_side=:left,
                        tol=1e-8, maxiter=200, memory=20,
                        max_workspace_bytes=536_870_912, verbose=false,
                        check_gmres_convergence=true, check_true_residual=true,
                        true_residual_factor=100.0)

Solve Z† x = rhs using GMRES, with the adjoint preconditioner Z_nf⁻ᴴ.

The adjoint solve uses the same restarted `memory` workspace contract as the
forward solve and the same `max_true_residual_exact_terms` work budget.

This is used for the adjoint linear system in sensitivity analysis:
  Z†(θ) λ = ∂Φ/∂I*

Returns `(x, stats)`. By default, an unconverged, non-finite, or excessive
true-residual result throws. Set both checks to `false` only when intentionally
inspecting a partial iterate and its `stats`.
"""
function solve_gmres_adjoint(Z::AbstractMatrix{<:Number}, rhs::AbstractVector{<:Number};
                              preconditioner::Union{Nothing, AbstractPreconditionerData}=nothing,
                              precond_side::Symbol=:left,
                              tol::Real=1e-8,
                              maxiter::Int=200,
                              memory::Int=20,
                              max_workspace_bytes::Integer=
                                  _DEFAULT_MAX_GMRES_WORKSPACE_BYTES,
                              verbose::Bool=false,
                              check_gmres_convergence::Bool=true,
                              check_true_residual::Bool=true,
                              true_residual_factor::Real=100.0,
                              max_true_residual_exact_terms::Integer=_DEFAULT_MAX_TRUE_RESIDUAL_EXACT_TERMS)
    tol, true_residual_factor = map(_float64, (tol, true_residual_factor))
    exact_term_limit = _validated_nonnegative_resource_limit(
        "max_true_residual_exact_terms", max_true_residual_exact_terms)
    _validate_gmres_options(tol, maxiter, memory, precond_side)
    check_true_residual &&
        _validated_true_residual_limit(tol, true_residual_factor)
    _validate_linear_system_inputs(Z, rhs, "adjoint GMRES")
    workspace_limit = _validated_resource_limit(
        "max_workspace_bytes", max_workspace_bytes)
    krylov_workspace_bytes = _preflight_gmres_workspace(
        size(Z, 1), memory, workspace_limit)
    rhs_c = _as_complex_rhs(rhs)
    scaled_Z, scaled_rhs, solution_shift, operator_exponent =
        _gmres_scaled_problem(
            Z, rhs_c, "adjoint GMRES",
            workspace_limit, krylov_workspace_bytes;
            promote_adjoint=eltype(Z) <: _ComplexInteger)

    if preconditioner === nothing
        operator = _gmres_operator(adjoint(scaled_Z), operator_exponent)
        x, stats = Krylov.gmres(operator, scaled_rhs;
                                 memory=memory,
                                 restart=true,
                                 rtol=tol, atol=0.0,
                                 itmax=maxiter, history=true,
                                 verbose=(verbose ? 1 : 0))
        solution_shift += _gmres_operator_shift(operator)
    elseif precond_side == :right
        N_adj = _gmres_inverse(NearFieldAdjointOperator(preconditioner), operator_exponent)
        x, stats = Krylov.gmres(adjoint(scaled_Z), scaled_rhs;
                                 N=N_adj,
                                 memory=memory,
                                 restart=true,
                                 rtol=tol, atol=0.0,
                                 itmax=maxiter, history=true,
                                 verbose=(verbose ? 1 : 0))
    elseif precond_side == :left
        M_adj = _gmres_inverse(NearFieldAdjointOperator(preconditioner), operator_exponent)
        x, stats = Krylov.gmres(adjoint(scaled_Z), scaled_rhs;
                                 M=M_adj,
                                 memory=memory,
                                 restart=true,
                                 rtol=tol, atol=0.0,
                                 itmax=maxiter, history=true,
                                 verbose=(verbose ? 1 : 0))
    end
    _gmres_recover_solution!(x, solution_shift, "adjoint GMRES")
    _assert_finite_linear_vector(x, "adjoint GMRES solution")
    check_gmres_convergence &&
        _assert_gmres_converged(
            stats, "adjoint"; tol=tol, maxiter=maxiter)
    if check_true_residual
        options = (;tol, factor=true_residual_factor,
                   max_true_residual_exact_terms=exact_term_limit)
        if eltype(Z) <: _ComplexInteger
            _assert_integer_adjoint_residual(Z, x, rhs, rhs_c; options...)
        else
            _assert_true_residual(
                adjoint(Z), x, rhs_c, "adjoint"; original_rhs=rhs, options...)
        end
    end
    return x, stats
end
