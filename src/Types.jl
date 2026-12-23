# Types.jl — Core data structures for DiffMoM

export Vec3, CVec3, TriMesh, RWGData, LocalMassMatrix, PatchPartition, SphGrid, ScatteringResult
export nvertices, ntriangles

const Vec3 = SVector{3,Float64}
const CVec3 = SVector{3,ComplexF64}

# Compatibility bound for captured older private implementations. Active
# routines query the process's OS-reported available memory at each default
# invocation. Explicit caller budgets retain their original validation and
# operation-owned raw-array accounting; this is not a memory reservation.
const _DEFAULT_MAX_DENSE_PAYLOAD_BYTES = typemax(Int)

# Darwin's Julia-bundled libuv counts only currently free pages. The
# current libuv availability calculation also counts inactive and
# purgeable pages; speculative pages are already included in free_count.
# https://github.com/libuv/libuv/blob/v1.x/src/unix/darwin.c
# The public Mach layout and flavor come from Apple's headers:
# https://github.com/apple-oss-distributions/xnu/blob/main/osfmk/mach/vm_statistics.h
# https://github.com/apple-oss-distributions/xnu/blob/main/osfmk/mach/host_info.h
struct _PlanarDarwinVMStatistics
    free_count::Cuint
    active_count::Cuint
    inactive_count::Cuint
    wire_count::Cuint
    zero_fill_count::Cuint
    reactivations::Cuint
    pageins::Cuint
    pageouts::Cuint
    faults::Cuint
    cow_faults::Cuint
    lookups::Cuint
    hits::Cuint
    purgeable_count::Cuint
    purges::Cuint
    speculative_count::Cuint
end
const _PLANAR_DARWIN_HOST_VM_INFO=Cint(2) # Apple's HOST_VM_INFO ABI constant.
@inline function _planar_darwin_reclaimable_bytes(stats::_PlanarDarwinVMStatistics,page_size::Integer)
    page_size>0 || throw(ArgumentError("Darwin page size must be positive"))
    pages=UInt128(stats.free_count)+UInt128(stats.inactive_count)+UInt128(stats.purgeable_count)
    return Base.Checked.checked_mul(pages,UInt128(page_size))
end
@inline _planar_darwin_zero_statistics()=_PlanarDarwinVMStatistics(
    ntuple(_->zero(Cuint),Val(fieldcount(_PlanarDarwinVMStatistics)))...)
function _planar_darwin_available_memory()
    stats=Ref(_planar_darwin_zero_statistics())
    expected=Cuint(sizeof(_PlanarDarwinVMStatistics)÷sizeof(Cint));count=Ref(expected)
    host=ccall(:mach_host_self,Cuint,())
    try
        result=ccall(:host_statistics,Cint,(Cuint,Cint,Ref{_PlanarDarwinVMStatistics},Ref{Cuint}),
            host,_PLANAR_DARWIN_HOST_VM_INFO,stats,count)
        result==0 && count[]==expected || return Sys.free_memory()
        page_size=ccall(:getpagesize,Cint,())
        page_size>0 || return Sys.free_memory()
        return UInt64(min(_planar_darwin_reclaimable_bytes(stats[],page_size),UInt128(Sys.total_memory())))
    finally
        # Release the send right returned by mach_host_self.
        task=unsafe_load(cglobal(:mach_task_self_,Cuint))
        ccall(:mach_port_deallocate,Cint,(Cuint,Cuint),task,host)
    end
end
@inline _planar_os_available_memory()=Sys.isapple() ? _planar_darwin_available_memory() : Sys.free_memory()

@inline function _default_max_dense_payload_bytes(available::Integer=_planar_os_available_memory())
    available > 0 || throw(ArgumentError(
        "available memory is unknown or exhausted; provide an explicit byte budget"))
    return Int(min(available, typemax(Int)))
end

function _checked_payload_sum(label::AbstractString, payloads::Vararg{Integer,N}) where {N}
    all(value -> value >= 0, payloads) ||
        throw(ArgumentError("$label payloads must be nonnegative"))
    # Accepted sums fit Int. Check each term against the remaining capacity
    # before converting or adding it, including unsigned and BigInt inputs.
    total = 0
    for value in payloads
        value <= typemax(Int) - total ||
            throw(ArgumentError("$label workspace estimate overflows Int"))
        total += Int(value)
    end
    return total
end

# Visit every entry; sampled hashes cannot detect every changed coefficient.
# Operator-specific methods exclude mutable numerical scratch.
function _content_fingerprint(value, seed::UInt)
    if isbitstype(typeof(value)) || value isa Union{Number,AbstractString}
        return hash(value, seed)
    end
    result = hash(typeof(value), seed)
    for index in 1:fieldcount(typeof(value))
        result = _content_fingerprint(getfield(value, index), result)
    end
    return result
end

function _content_fingerprint(values::AbstractArray, seed::UInt)
    result = hash(size(values), seed)
    for value in values
        result = _content_fingerprint(value, result)
    end
    return result
end

function _content_fingerprint(values::AbstractDict, seed::UInt)
    result = hash(length(values), seed)
    for (key, value) in values
        result = _content_fingerprint((key, value), result)
    end
    return result
end

function _content_fingerprint(matrix::SparseMatrixCSC, seed::UInt)
    return _content_fingerprint(
        (size(matrix), matrix.colptr, rowvals(matrix), nonzeros(matrix)), seed)
end

function _content_fingerprint(
        matrix::Union{LinearAlgebra.LowerTriangular,LinearAlgebra.UpperTriangular},
        seed::UInt)
    return _content_fingerprint(parent(matrix), hash(typeof(matrix), seed))
end

# Correctly rounded conversion of a positive Rational{BigInt} to Float64,
# including subnormal and halfway cases (round-to-nearest, ties to even).
function _rational_to_float64_rounded(sign::Int, n::BigInt, d::BigInt)
    iszero(n) && return sign * zero(Float64)
    exponent_guess = ndigits(n; base=2) - ndigits(d; base=2)
    undershot = exponent_guess >= 0 ? n < d << exponent_guess :
                (n << -exponent_guess) < d
    undershot && (exponent_guess -= 1)
    if exponent_guess >= -1022
        shift = 52 - exponent_guess
        scaled_num = shift >= 0 ? n << shift : n
        scaled_den = shift >= 0 ? d : d << -shift
        mantissa, remainder = divrem(scaled_num, scaled_den)
        doubled = remainder << 1
        if doubled > scaled_den || (doubled == scaled_den && isodd(mantissa))
            mantissa += 1
        end
        if mantissa == BigInt(1) << 53
            mantissa >>= 1
            exponent_guess += 1
        end
        exponent_guess > 1023 && return sign * Inf
        return sign * ldexp(Float64(mantissa), exponent_guess - 52)
    end
    scaled_num = n << 1074
    mantissa, remainder = divrem(scaled_num, d)
    doubled = remainder << 1
    if doubled > d || (doubled == d && isodd(mantissa))
        mantissa += 1
    end
    return sign * ldexp(Float64(mantissa), -1074)
end

@noinline function _interval_spacing_bigfloat(
        lower::Float64, upper::Float64, count::Int,
        label::AbstractString)
    # The exact difference of two Float64 values is a dyadic rational
    # num / 2^1074, so the quotient is the rational num / (2^1074 * count).
    # Round that rational to Float64 exactly instead of approximating with a
    # fixed-precision BigFloat division.
    numerator = try
        Rational{BigInt}(upper) - Rational{BigInt}(lower)
    catch err
        err isa InexactError || rethrow()
        throw(ArgumentError(
            "$label spacing is outside the positive finite Float64 range"))
    end
    sign = xor(signbit(numerator.num), signbit(count)) ? -1 : 1
    denominator = abs(numerator.den * BigInt(count))
    spacing = if iszero(denominator)
        numerator.num == 0 ? sign * zero(Float64) : sign * Inf
    else
        _rational_to_float64_rounded(
            sign, abs(numerator.num), denominator)
    end
    isfinite(spacing) && spacing > 0.0 ||
        throw(ArgumentError(
            "$label spacing is outside the positive finite Float64 range"))
    return spacing
end

@inline function _interval_spacing(
        lower::Float64, upper::Float64, count::Int,
        label::AbstractString)
    span = upper - lower
    spacing = span / count
    if isfinite(spacing) && spacing > floatmin(Float64) &&
       abs(span) < 0.5 * floatmax(Float64)
        return spacing
    end
    return _interval_spacing_bigfloat(lower, upper, count, label)
end

# Arguments accept every real number, and the solvers calculate in double precision.
_float64(x::Real) = Float64(x)
_float64(x::AbstractVector{<:Real}) = convert(Vector{Float64}, x)
_float64(::Nothing) = nothing

# Text of a file or of one of its lines, without a byte-order mark. Other programs write
# signs such as ° and µ in Latin-1, where every byte is a character.
function _file_text(text::String)
    isvalid(text) || return String(map(Char, codeunits(text)))
    return startswith(text, '\ufeff') ? String(chop(text; head=1, tail=0)) : text
end

# An integer of a file. `parse` ends in an OverflowError if it has too many digits.
function _file_integer(text::AbstractString)
    value = tryparse(Int, text)
    value === nothing && throw(ArgumentError("invalid integer $(repr(first(text, 40)))"))
    return value
end

function _validated_resource_limit(
        name::AbstractString, value::Integer)
    limit = try
        Int(value)
    catch err
        err isa InexactError || rethrow()
        throw(ArgumentError("$name is outside the Int range"))
    end
    limit > 0 ||
        throw(ArgumentError("$name must be positive, got $value"))
    return limit
end

function _validated_nonnegative_resource_limit(
        name::AbstractString, value::Integer)
    limit = try
        Int(value)
    catch err
        err isa InexactError || rethrow()
        throw(ArgumentError("$name is outside the Int range"))
    end
    limit >= 0 ||
        throw(ArgumentError("$name must be nonnegative, got $value"))
    return limit
end

function _checked_array_payload_bytes(
        ::Type{T}, dimensions::Integer...;
        label::AbstractString="array") where {T}
    entries = 1
    try
        for dimension in dimensions
            dimension >= 0 ||
                throw(ArgumentError(
                    "$label dimensions must be nonnegative, got $dimensions"))
            entries = Base.Checked.checked_mul(entries, Int(dimension))
        end
        return Base.Checked.checked_mul(entries, sizeof(T))
    catch err
        err isa OverflowError || err isa InexactError || rethrow()
        throw(ArgumentError("$label raw-payload estimate overflows Int"))
    end
end

function _enforce_payload_limit(
        payload_bytes::Int,
        max_bytes::Integer,
        label::AbstractString,
        limit_name::AbstractString)
    limit = _validated_resource_limit(limit_name, max_bytes)
    payload_bytes <= limit ||
        throw(ArgumentError(
            "$label requires $payload_bytes raw bytes, exceeding " *
            "$limit_name=$limit"))
    return payload_bytes
end

function _checked_dense_lu_work_bytes(
        ::Type{T},
        system_size::Int,
        retained_matrix_count::Int,
        additional_payloads::Integer...;
        label::AbstractString,
        integer_vector_count::Int=1) where {T}
    system_size >= 0 ||
        throw(ArgumentError("$label system size must be nonnegative"))
    retained_matrix_count >= 1 ||
        throw(ArgumentError(
            "$label retained matrix count must be positive"))
    integer_vector_count >= 1 ||
        throw(ArgumentError(
            "$label integer vector count must be positive"))
    matrix_bytes = _checked_array_payload_bytes(
        T, system_size, system_size; label="$label matrix")
    total = BigInt(retained_matrix_count) * matrix_bytes
    total += BigInt(integer_vector_count) * sizeof(Int) * system_size
    for payload in additional_payloads
        payload >= 0 ||
            throw(ArgumentError(
                "$label additional payloads must be nonnegative"))
        total += payload
    end
    total <= typemax(Int) ||
        throw(ArgumentError("$label raw-payload estimate overflows Int"))
    return Int(total)
end

@inline _complex_vector_input(x::AbstractVector{ComplexF64}) = x
@inline _complex_vector_input(x::AbstractVector) = Vector{ComplexF64}(x)

const _SCALED_SUM_CANCELLATION_FACTOR = 8eps(Float64)

@inline function _scaled_component_sum_requires_exact(
        first::Number, second::Number, combined::Number)
    magnitude = abs(Float64(first)) + abs(Float64(second))
    isfinite(magnitude) || return true
    iszero(magnitude) && return false
    return abs(Float64(combined)) <=
           _SCALED_SUM_CANCELLATION_FACTOR * magnitude
end

@inline function _scaled_sum_requires_exact(
        first::Number, second::Number, combined::Number)
    return _scaled_component_sum_requires_exact(
               real(first), real(second), real(combined)) ||
           _scaled_component_sum_requires_exact(
               imag(first), imag(second), imag(combined))
end

"""
Triangle mesh: vertices and triangle connectivity.
"""
struct TriMesh
    xyz::Matrix{Float64}        # (3, Nv) vertex coordinates
    tri::Matrix{Int}            # (3, Nt) 1-based vertex indices per triangle
end

"""
    nvertices(mesh)

Number of vertices of a triangle mesh.
"""
nvertices(m::TriMesh) = size(m.xyz, 2)
"""
    ntriangles(mesh)

Number of triangles of a triangle mesh.
"""
ntriangles(m::TriMesh) = size(m.tri, 2)

"""
RWG basis function data.

`T` is the coefficient type used to weight each side of a basis function.
For standard RWG, `T=Float64` with unit side coefficients.
For Bloch-periodic paired edges, `T=ComplexF64` allows phase factors on one side.
"""
struct RWGData{T<:Number}
    mesh::TriMesh
    nedges::Int
    tplus::Vector{Int}          # T+ triangle index
    tminus::Vector{Int}         # T- triangle index
    evert::Matrix{Int}          # (2, nedges) edge vertex indices
    vplus_opp::Vector{Int}      # opposite vertex in T+
    vminus_opp::Vector{Int}     # opposite vertex in T-
    len::Vector{Float64}        # edge length
    area_plus::Vector{Float64}  # area of T+
    area_minus::Vector{Float64} # area of T-
    coeff_plus::Vector{T}       # multiplicative factor on T+ side
    coeff_minus::Vector{T}      # multiplicative factor on T- side
    has_periodic_bloch::Bool    # true when built with periodic Bloch constraints
end

@inline function _validate_mesh_rwg_pair(mesh::TriMesh, rwg::RWGData)
    mesh === rwg.mesh ||
        throw(ArgumentError(
            "RWG data must be built from the supplied mesh object."))
    return nothing
end

"""
Compact sparse matrix for local RWG mass blocks.

Stores only triplet entries `(rows[k], cols[k], vals[k])` of an `n x n`
matrix. Duplicate triplets are allowed and are summed by `getindex`, `mul!`,
and dense accumulation helpers. This avoids the `O(n)` column-pointer storage
cost of one `SparseMatrixCSC` per triangle/patch while preserving an
`AbstractMatrix` interface for existing code.
"""
struct LocalMassMatrix{T<:Number} <: AbstractMatrix{T}
    n::Int
    rows::Vector{Int}
    cols::Vector{Int}
    vals::Vector{T}
    col_order::Vector{Int}
    function LocalMassMatrix{T}(n::Int,
                                rows::Vector{Int},
                                cols::Vector{Int},
                                vals::Vector{T}) where {T<:Number}
        n >= 0 ||
            throw(ArgumentError("LocalMassMatrix size must be nonnegative, got $n"))
        length(rows) == length(cols) == length(vals) ||
            throw(DimensionMismatch("LocalMassMatrix triplet arrays must have equal lengths."))
        @inbounds for k in eachindex(rows)
            1 <= rows[k] <= n ||
                throw(ArgumentError("LocalMassMatrix row index $(rows[k]) at triplet $k is outside 1:$n"))
            1 <= cols[k] <= n ||
                throw(ArgumentError("LocalMassMatrix column index $(cols[k]) at triplet $k is outside 1:$n"))
            isfinite(vals[k]) ||
                throw(ArgumentError(
                    "LocalMassMatrix value at triplet $k must be finite, got $(vals[k])"))
        end
        canonical_rows, canonical_cols, canonical_vals, col_order =
            _canonical_local_mass_triplets(rows, cols, vals)
        return new{T}(
            n, canonical_rows, canonical_cols, canonical_vals, col_order)
    end
end

LocalMassMatrix(n::Int, rows::Vector{Int}, cols::Vector{Int}, vals::Vector{T}) where {T<:Number} =
    LocalMassMatrix{T}(n, rows, cols, vals)

Base.size(M::LocalMassMatrix) = (M.n, M.n)
Base.eltype(::Type{LocalMassMatrix{T}}) where {T<:Number} = T
Base.eltype(::LocalMassMatrix{T}) where {T<:Number} = T

# Each component of α * M[k] * x contains at most four real triple products.
# Three finite Float64 coefficients need at most 6295 bits, and summing every
# addressable triplet adds fewer than 64 bits. The remaining precision is a
# guard margin for the exceptional accumulation path. This bound is derived
# for Float64 inputs; dyadic inputs of wider span use the derived precision
# from _local_mass_dyadic_span instead, and nondyadic Number inputs keep this
# constant as a documented approximation budget (the sum of non-dyadic
# inputs is not exactly representable at any finite precision).
const _LOCAL_MASS_FALLBACK_PRECISION = 6656

# Binary exponent bounds [low, high] of a set of real/complex components on
# the dyadic lattice: every nonzero component c satisfies |c| < 2^(high+1)
# and is an integer multiple of 2^low. Returns nothing when any component is
# nonfinite, nondyadic, or of unsupported Number type. Only binary formats
# (IEEEFloat, BigFloat) and integers have the required binary-exponent
# semantics; other AbstractFloat subtypes (e.g. decimal) and Rational or
# Irrational values route to nothing.
function _local_mass_dyadic_span(values)
    lower = 0
    upper = 0
    for value in values, component in (real(value), imag(value))
        iszero(component) && continue
        if component isa Union{Base.IEEEFloat, BigFloat}
            isfinite(component) || return nothing
            high = exponent(component)
            low = widen(high) - precision(component) + 1
        elseif component isa Integer
            high = ndigits(abs(BigInt(component)); base=2) - 1
            low = 0
        else
            return nothing
        end
        lower = min(lower, low)
        upper = max(upper, high)
    end
    return lower, upper
end

# Precision sufficient for an exact BigFloat accumulation of `terms` real
# primitive terms, each of magnitude < 2^upper and an integer multiple of
# 2^lower. Every intermediate partial sum then stays exactly representable,
# so the final conversion to T is correctly rounded. terms must be >= 1.
# The derived bit budget is also bounded by available memory: every fallback
# body holds only a handful of full-precision values live at once (a scalar
# accumulator plus transient term products), and MPFR aborts the process on
# allocation failure, so spans that would require unallocatable precision are
# rejected up front with a catchable ArgumentError.
function _local_mass_dyadic_precision(upper::Integer, lower::Integer,
        terms::Integer)
    terms >= 1 || throw(ArgumentError(
        "LocalMassMatrix dyadic precision requires at least one term"))
    bits = BigInt(upper) - BigInt(lower) +
           ndigits(BigInt(terms) - 1; base=2)
    bits <= typemax(Int) || throw(ArgumentError(
        "LocalMassMatrix dyadic precision exceeds the addressable range"))
    budget = fld(BigInt(Sys.free_memory()) * 8, 32)
    bits <= max(budget, 65536) || throw(ArgumentError(
        "LocalMassMatrix dyadic precision requires $bits MPFR bits per " *
        "value, exceeding the safe budget of $budget bits"))
    return max(precision(Float64), Int(bits))
end

# Precision for y = alpha * M * x + beta * y. The triple products contribute
# four real terms per complex entry and the double product two.
function _local_mass_dyadic_mul_precision(M, x, alpha, beta, y)
    ranges = (_local_mass_dyadic_span((alpha,)),
              _local_mass_dyadic_span(M.vals),
              _local_mass_dyadic_span(x),
              _local_mass_dyadic_span((beta,)),
              _local_mass_dyadic_span(iszero(beta) ? () : y))
    any(isnothing, ranges) && return _LOCAL_MASS_FALLBACK_PRECISION
    lower = min(BigInt(ranges[1][1]) + ranges[2][1] + ranges[3][1],
                BigInt(ranges[4][1]) + ranges[5][1])
    upper = max(BigInt(ranges[1][2]) + ranges[2][2] + ranges[3][2] + 3,
                BigInt(ranges[4][2]) + ranges[5][2] + 2)
    return _local_mass_dyadic_precision(upper, lower, 4 * length(M.vals) + 2)
end

# Precision for a sum of `count` stored values (no scaling factors).
function _local_mass_dyadic_sum_precision(values, count::Integer)
    range = _local_mass_dyadic_span(values)
    range === nothing && return _LOCAL_MASS_FALLBACK_PRECISION
    return _local_mass_dyadic_precision(range[2] + 1, range[1],
        max(Int64(count), 2))
end

# Precision for a * v products summed over `count` complex entries.
function _local_mass_dyadic_scaled_sum_precision(scale_values, factor_values,
        count::Integer)
    ranges = (_local_mass_dyadic_span(scale_values),
              _local_mass_dyadic_span(factor_values))
    any(isnothing, ranges) && return _LOCAL_MASS_FALLBACK_PRECISION
    upper = BigInt(ranges[1][2]) + ranges[2][2] + 2
    lower = BigInt(ranges[1][1]) + ranges[2][1]
    return _local_mass_dyadic_precision(upper, lower, 2 * count)
end

# Precision for Y += alpha * A accumulations: prior Y entries add one term
# per component on top of the two real terms of each complex product.
function _local_mass_dyadic_scaled_add_precision(
        prior_values, scale_values, factor_values, count::Integer)
    ranges = (_local_mass_dyadic_span(prior_values),
              _local_mass_dyadic_span(scale_values),
              _local_mass_dyadic_span(factor_values))
    any(isnothing, ranges) && return _LOCAL_MASS_FALLBACK_PRECISION
    lower = min(BigInt(ranges[1][1]),
                BigInt(ranges[2][1]) + ranges[3][1])
    upper = max(BigInt(ranges[1][2]) + 1,
                BigInt(ranges[2][2]) + ranges[3][2] + 2)
    return _local_mass_dyadic_precision(upper, lower, 2 * count + 1)
end

# Precision for output = base + sum_i scales[i] * matrices[i]: each complex
# scale * value product contributes two real terms per component and the
# optional base contributes one. value_iterables yields each matrix's stored
# values in turn.
function _local_mass_dyadic_multi_sum_precision(
        base, scales, value_iterables, count::Integer)
    scale_range = _local_mass_dyadic_span(scales)
    value_range = _local_mass_dyadic_span(
        (v for values in value_iterables for v in values))
    (scale_range === nothing || value_range === nothing) &&
        return _LOCAL_MASS_FALLBACK_PRECISION
    lower = BigInt(scale_range[1]) + value_range[1]
    upper = BigInt(scale_range[2]) + value_range[2] + 2
    if base !== nothing
        base_range = _local_mass_dyadic_span(base)
        base_range === nothing && return _LOCAL_MASS_FALLBACK_PRECISION
        lower = min(lower, BigInt(base_range[1]))
        upper = max(upper, BigInt(base_range[2]) + 1)
    end
    return _local_mass_dyadic_precision(upper, lower, 2 * count + 1)
end

@inline _local_mass_real_type(::Type{Complex{T}}) where {T<:AbstractFloat} = T
@inline _local_mass_real_type(::Type{T}) where {T<:AbstractFloat} = T
@inline _local_mass_real_type(::Type) = Float64

@inline function _local_mass_finite(value::Number)
    return isfinite(real(value)) && isfinite(imag(value))
end

@inline function _local_mass_component_magnitudes(value::Number)
    return abs(Float64(real(value))), abs(Float64(imag(value)))
end

@inline _local_mass_ieee_real_type(::Type{Float64}) = Float64
@inline _local_mass_ieee_real_type(::Type{ComplexF64}) = Float64
@inline _local_mass_ieee_real_type(::Type{Float32}) = Float32
@inline _local_mass_ieee_real_type(::Type{ComplexF32}) = Float32
@inline _local_mass_ieee_real_type(::Type) = nothing

# Within these component-exponent bands, every staged two- or three-factor
# product in a LocalMassMatrix operation remains safely inside the IEEE range,
# including the fewer than 64 reduction bits available to an Int-indexed
# container.  Exceptional factors use the exact BigFloat accumulator so that
# a rounded-away component can still contribute to a representable result.
@inline _local_mass_safe_factor_exponent(::Type{Float64}) = 128
@inline _local_mass_safe_factor_exponent(::Type{Float32}) = 16

@inline function _local_mass_extreme_component(
        component::Real,
        ::Type{R}) where {R<:Union{Float32,Float64}}
    magnitude = abs(R(component))
    isfinite(magnitude) || return true
    iszero(magnitude) && return false
    bound = _local_mass_safe_factor_exponent(R)
    component_exponent = exponent(magnitude)
    return component_exponent < -bound || component_exponent > bound
end

@inline function _local_mass_extreme_factor(
        value::Number,
        ::Type{R}) where {R<:Union{Float32,Float64}}
    return _local_mass_extreme_component(real(value), R) ||
           _local_mass_extreme_component(imag(value), R)
end

@inline function _local_mass_product_component_bounds(
        first::Number,
        second::Number)
    first_real = abs(Float64(real(first)))
    first_imag = abs(Float64(imag(first)))
    second_real = abs(Float64(real(second)))
    second_imag = abs(Float64(imag(second)))
    return (
        first_real * second_real + first_imag * second_imag,
        first_real * second_imag + first_imag * second_real,
    )
end

@inline function _local_mass_product_component_bounds(
        first::Number,
        second::Number,
        third::Number)
    product_real, product_imag =
        _local_mass_product_component_bounds(first, second)
    third_real = abs(Float64(real(third)))
    third_imag = abs(Float64(imag(third)))
    return (
        product_real * third_real + product_imag * third_imag,
        product_real * third_imag + product_imag * third_real,
    )
end

@inline function _local_mass_reduction_requires_exact(
        value::Number,
        real_magnitude::Float64,
        imag_magnitude::Float64,
        primitive_count::Int,
        ::Type{R}) where {R<:Union{Float32,Float64}}
    error_factor = min(
        1.0,
        16 * Float64(eps(R)) * Float64(max(primitive_count, 1)),
    )
    return (!iszero(real_magnitude) &&
            abs(Float64(real(value))) <=
            error_factor * real_magnitude) ||
           (!iszero(imag_magnitude) &&
            abs(Float64(imag(value))) <=
            error_factor * imag_magnitude)
end

@inline function _local_mass_add_primitive_count(
        count::Int,
        increment::Int)
    return count > typemax(Int) - increment ?
           typemax(Int) : count + increment
end

function _local_mass_sum_group(
        vals::Vector{T}, order::Vector{Int}, first::Int, last::Int) where {T}
    first == last && return vals[order[first]]
    total = zero(T)
    real_magnitude = 0.0
    imag_magnitude = 0.0
    requires_exact = false
    @inbounds for position in first:last
        value = vals[order[position]]
        total += value
        real_scale, imag_scale = _local_mass_component_magnitudes(value)
        real_magnitude += real_scale
        imag_magnitude += imag_scale
        requires_exact |= !_local_mass_finite(total) ||
                          !isfinite(real_magnitude) ||
                          !isfinite(imag_magnitude)
    end

    real_type = _local_mass_real_type(T)
    if real_type <: Union{Float16,Float32,Float64}
        factor = 4 * eps(real_type) * (last - first + 1)
        requires_exact |=
            (!iszero(real_magnitude) &&
             abs(Float64(real(total))) <= factor * real_magnitude) ||
            (!iszero(imag_magnitude) &&
             abs(Float64(imag(total))) <= factor * imag_magnitude)
    end
    requires_exact || return total

    return setprecision(BigFloat, _local_mass_dyadic_sum_precision(
            (vals[order[p]] for p in first:last), last - first + 1)) do
        exact = zero(Complex{BigFloat})
        @inbounds for position in first:last
            exact += Complex{BigFloat}(vals[order[position]])
        end
        return _local_mass_convert_bigfloat(
            T, exact, "LocalMassMatrix duplicate entry", first)
    end
end

function _canonical_local_mass_triplets(
        rows::Vector{Int}, cols::Vector{Int}, vals::Vector{T}) where {T}
    isempty(vals) && return rows, cols, vals, Int[]
    order = sortperm(eachindex(vals); by=index -> (rows[index], cols[index]))
    canonical_rows = Int[]
    canonical_cols = Int[]
    canonical_vals = T[]
    sizehint!(canonical_rows, length(vals))
    sizehint!(canonical_cols, length(vals))
    sizehint!(canonical_vals, length(vals))

    position = firstindex(order)
    @inbounds while position <= lastindex(order)
        first = position
        index = order[position]
        row = rows[index]
        col = cols[index]
        position += 1
        while position <= lastindex(order)
            candidate = order[position]
            rows[candidate] == row && cols[candidate] == col || break
            position += 1
        end
        push!(canonical_rows, row)
        push!(canonical_cols, col)
        push!(canonical_vals,
              _local_mass_sum_group(vals, order, first, position - 1))
    end
    col_order = sortperm(eachindex(canonical_vals); by=index ->
        (canonical_cols[index], canonical_rows[index]))
    return canonical_rows, canonical_cols, canonical_vals, col_order
end

@inline function _local_mass_convert_bigfloat(
        ::Type{T},
        value::Complex{BigFloat},
        label::AbstractString,
        index) where {T}
    converted = if T <: Real
        iszero(imag(value)) || throw(InexactError(:mul!, T, value))
        convert(T, real(value))
    else
        convert(T, value)
    end
    _local_mass_finite(converted) ||
        throw(OverflowError(
            "$label is outside the representable $T range at index $index"))
    return converted
end

@noinline function _checked_number_product_bigfloat(
        ::Type{T},
        first::Number,
        second::Number,
        label::AbstractString,
        index) where {T<:Number}
    return setprecision(BigFloat, _local_mass_dyadic_scaled_sum_precision(
            (first,), (second,), 1)) do
        value = Complex{BigFloat}(first) * Complex{BigFloat}(second)
        return _local_mass_convert_bigfloat(T, value, label, index)
    end
end

@inline function _checked_number_product(
        ::Type{T},
        first::Number,
        second::Number,
        label::AbstractString,
        index) where {T<:Number}
    product = convert(T, first * second)
    real_type = _local_mass_ieee_real_type(T)
    needs_exact = !_local_mass_finite(product) ||
                  (!iszero(first) && !iszero(second) && iszero(product))
    if !needs_exact && real_type !== nothing &&
       !iszero(first) && !iszero(second)
        needs_exact = _local_mass_extreme_factor(first, real_type) ||
                      _local_mass_extreme_factor(second, real_type)
        real_magnitude, imag_magnitude =
            _local_mass_product_component_bounds(first, second)
        needs_exact |= !isfinite(real_magnitude) ||
                       !isfinite(imag_magnitude) ||
                       _local_mass_reduction_requires_exact(
                           product, real_magnitude, imag_magnitude,
                           2, real_type)
    end
    return needs_exact ?
           _checked_number_product_bigfloat(
               T, first, second, label, index) : product
end

function Base.getindex(M::LocalMassMatrix{T}, i::Int, j::Int) where {T<:Number}
    (1 <= i <= M.n && 1 <= j <= M.n) || throw(BoundsError(M, (i, j)))
    @inbounds for k in eachindex(M.vals)
        M.rows[k] == i && M.cols[k] == j && return M.vals[k]
    end
    return zero(T)
end

@noinline function _scale_local_mass_bigfloat(
        a::Number,
        M::LocalMassMatrix,
        ::Type{T}) where {T}
    return setprecision(BigFloat, _local_mass_dyadic_scaled_sum_precision(
            (a,), M.vals, length(M.vals))) do
        rows = Int[]
        cols = Int[]
        vals = T[]
        scale = Complex{BigFloat}(a)
        order = sortperm(eachindex(M.vals); by=k -> (M.rows[k], M.cols[k]))
        position = firstindex(order)
        @inbounds while position <= lastindex(order)
            k = order[position]
            row = M.rows[k]
            col = M.cols[k]
            total = zero(Complex{BigFloat})
            while position <= lastindex(order)
                j = order[position]
                M.rows[j] == row && M.cols[j] == col || break
                total += scale * Complex{BigFloat}(M.vals[j])
                position += 1
            end
            converted = _local_mass_convert_bigfloat(
                T, total, "scaled LocalMassMatrix entry", (row, col))
            push!(rows, row)
            push!(cols, col)
            push!(vals, converted)
        end
        return LocalMassMatrix(M.n, rows, cols, vals)
    end
end

function Base.:*(a::Number, M::LocalMassMatrix)
    result_type = Base.promote_op(*, typeof(a), eltype(M))
    if _local_mass_finite(a)
        real_type = _local_mass_ieee_real_type(result_type)
        scale_is_extreme = real_type !== nothing &&
                           _local_mass_extreme_factor(a, real_type)
        @inbounds for value in M.vals
            scaled = a * value
            needs_exact =
                !_local_mass_finite(scaled) ||
                (!iszero(a) && !iszero(value) &&
                 (iszero(scaled) ||
                  (real_type !== nothing &&
                   (scale_is_extreme ||
                    _local_mass_extreme_factor(value, real_type)))))
            if !needs_exact && real_type !== nothing
                real_magnitude, imag_magnitude =
                    _local_mass_product_component_bounds(a, value)
                needs_exact =
                    !isfinite(real_magnitude) ||
                    !isfinite(imag_magnitude) ||
                    _local_mass_reduction_requires_exact(
                        scaled, real_magnitude, imag_magnitude,
                        2, real_type)
            end
            if needs_exact
                return _scale_local_mass_bigfloat(a, M, result_type)
            end
        end
    end
    vals = [a * v for v in M.vals]
    return LocalMassMatrix(M.n, copy(M.rows), copy(M.cols), vals)
end

Base.:*(M::LocalMassMatrix, a::Number) = a * M
Base.:-(M::LocalMassMatrix) = -one(eltype(M)) * M

function Base.Array{T,2}(M::LocalMassMatrix) where {T}
    A = zeros(T, M.n, M.n)
    @inbounds for k in eachindex(M.vals)
        A[M.rows[k], M.cols[k]] = T(M.vals[k])
    end
    return A
end

Base.Array(M::LocalMassMatrix{T}) where {T<:Number} = Array{T,2}(M)
Base.Matrix(M::LocalMassMatrix{T}) where {T<:Number} = Array{T,2}(M)

function SparseArrays.sparse(M::LocalMassMatrix)
    return sparse(M.rows, M.cols, M.vals, M.n, M.n)
end

function _local_mass_mul_needs_bigfloat_ordered(
        y::AbstractVector,
        M::LocalMassMatrix,
        x::AbstractVector,
        alpha::Number,
        beta::Number,
        order,
        ::Val{ADJOINT},
        ::Type{R}) where {ADJOINT,R<:Union{Float32,Float64}}
    alpha_is_extreme = _local_mass_extreme_factor(alpha, R)
    beta_is_extreme = _local_mass_extreme_factor(beta, R)
    output_type = eltype(y)
    position = firstindex(order)
    final_position = lastindex(order)

    @inbounds for row in 1:M.n
        previous = zero(output_type)
        previous_is_extreme = false
        if !iszero(beta)
            previous = y[row]
            _local_mass_finite(previous) || return false
            previous_is_extreme =
                !iszero(previous) &&
                _local_mass_extreme_factor(previous, R)
        end
        total = zero(output_type)
        real_magnitude = 0.0
        imag_magnitude = 0.0
        primitive_count = 0
        if beta == one(beta)
            total = previous
            real_magnitude, imag_magnitude =
                _local_mass_component_magnitudes(previous)
            primitive_count = 1
        elseif !iszero(beta)
            (beta_is_extreme || previous_is_extreme) && return true
            scaled_previous = beta * previous
            if !_local_mass_finite(scaled_previous) ||
               (!iszero(previous) && iszero(scaled_previous))
                return true
            end
            total = convert(output_type, scaled_previous)
            (!_local_mass_finite(total) ||
             (!iszero(scaled_previous) && iszero(total))) && return true
            real_magnitude, imag_magnitude =
                _local_mass_product_component_bounds(beta, previous)
            primitive_count = 2
        end

        has_contribution = false
        while position <= final_position
            k = order[position]
            target_index = ADJOINT ? M.cols[k] : M.rows[k]
            target_index == row || break
            has_contribution = true
            source_index = ADJOINT ? M.rows[k] : M.cols[k]
            matrix_value = ADJOINT ? conj(M.vals[k]) : M.vals[k]
            source_value = x[source_index]
            _local_mass_finite(source_value) || return false
            if !iszero(matrix_value) && !iszero(source_value) &&
               (alpha_is_extreme ||
                _local_mass_extreme_factor(matrix_value, R) ||
                _local_mass_extreme_factor(source_value, R))
                return true
            end
            contribution = alpha * matrix_value * source_value
            if !_local_mass_finite(contribution) ||
               (!iszero(alpha) && !iszero(matrix_value) &&
                !iszero(source_value) && iszero(contribution))
                return true
            end
            contribution_real, contribution_imag =
                _local_mass_product_component_bounds(
                    alpha, matrix_value, source_value)
            real_magnitude += contribution_real
            imag_magnitude += contribution_imag
            primitive_count = _local_mass_add_primitive_count(
                primitive_count, 4)
            next_total = convert(output_type, total + contribution)
            (!_local_mass_finite(next_total) ||
             !isfinite(real_magnitude) ||
             !isfinite(imag_magnitude)) && return true
            total = next_total
            position += 1
        end

        if has_contribution && beta == one(beta) && previous_is_extreme
            return true
        end
        _local_mass_reduction_requires_exact(
            total, real_magnitude, imag_magnitude,
            primitive_count, R) && return true
    end
    return false
end

function _local_mass_mul_needs_bigfloat_non_ieee(
        y::AbstractVector,
        M::LocalMassMatrix,
        x::AbstractVector,
        alpha::Number,
        beta::Number,
        adjoint_operator::Bool)
    if !iszero(beta) && beta != one(beta)
        @inbounds for previous in y
            _local_mass_finite(previous) || return false
            scaled_previous = beta * previous
            if !_local_mass_finite(scaled_previous) ||
               (!iszero(previous) && iszero(scaled_previous))
                return true
            end
        end
    end
    @inbounds for k in eachindex(M.vals)
        source_index = adjoint_operator ? M.rows[k] : M.cols[k]
        matrix_value = adjoint_operator ? conj(M.vals[k]) : M.vals[k]
        source_value = x[source_index]
        _local_mass_finite(source_value) || return false
        contribution = alpha * matrix_value * source_value
        if !_local_mass_finite(contribution) ||
           (!iszero(alpha) && !iszero(matrix_value) &&
            !iszero(source_value) && iszero(contribution))
            return true
        end
    end
    return false
end

function _local_mass_mul_needs_bigfloat(
        y::AbstractVector,
        M::LocalMassMatrix,
        x::AbstractVector,
        alpha::Number,
        beta::Number,
        adjoint_operator::Bool)
    _local_mass_finite(alpha) && _local_mass_finite(beta) || return false
    real_type = _local_mass_ieee_real_type(eltype(y))
    real_type === nothing &&
        return _local_mass_mul_needs_bigfloat_non_ieee(
            y, M, x, alpha, beta, adjoint_operator)
    return adjoint_operator ?
        _local_mass_mul_needs_bigfloat_ordered(
            y, M, x, alpha, beta, M.col_order,
            Val(true), real_type) :
        _local_mass_mul_needs_bigfloat_ordered(
            y, M, x, alpha, beta, eachindex(M.vals),
            Val(false), real_type)
end

function _local_mass_scale_needs_bigfloat(
        y::AbstractVector,
        beta::Number)
    _local_mass_finite(beta) || return false
    real_type = _local_mass_ieee_real_type(eltype(y))
    beta_is_extreme = real_type !== nothing &&
                      _local_mass_extreme_factor(beta, real_type)
    @inbounds for previous in y
        _local_mass_finite(previous) || return false
        iszero(previous) && continue
        if real_type !== nothing &&
           (beta_is_extreme ||
            _local_mass_extreme_factor(previous, real_type))
            return true
        end
        term = beta * previous
        (!_local_mass_finite(term) || iszero(term)) && return true
        if real_type !== nothing
            converted = convert(eltype(y), term)
            (!_local_mass_finite(converted) || iszero(converted)) &&
                return true
            real_magnitude, imag_magnitude =
                _local_mass_product_component_bounds(beta, previous)
            (!isfinite(real_magnitude) ||
             !isfinite(imag_magnitude) ||
             _local_mass_reduction_requires_exact(
                 converted, real_magnitude, imag_magnitude,
                 2, real_type)) && return true
        end
    end
    return false
end

@noinline function _local_mass_scale_bigfloat!(
        y::AbstractVector{T},
        beta::Number) where {T}
    return setprecision(BigFloat, _local_mass_dyadic_scaled_sum_precision(
            (beta,), y, 1)) do
        scale = Complex{BigFloat}(beta)
        @inbounds for index in eachindex(y)
            total = scale * Complex{BigFloat}(y[index])
            y[index] = _local_mass_convert_bigfloat(
                T, total, "LocalMassMatrix output scaling", index)
        end
        return y
    end
end

@noinline function _local_mass_mul_bigfloat!(
        y::AbstractVector{T},
        M::LocalMassMatrix,
        x::AbstractVector,
        alpha::Number,
        beta::Number,
        adjoint_operator::Bool) where {T}
    return setprecision(BigFloat,
        _local_mass_dyadic_mul_precision(M, x, alpha, beta, y)) do
        alpha_big = Complex{BigFloat}(alpha)
        beta_big = Complex{BigFloat}(beta)
        order = adjoint_operator ? M.col_order : eachindex(M.vals)
        position = firstindex(order)
        if iszero(beta) || beta == one(beta)
            iszero(beta) && fill!(y, zero(T))
            @inbounds while position <= lastindex(order)
                k = order[position]
                row = adjoint_operator ? M.cols[k] : M.rows[k]
                total = iszero(beta) ? zero(Complex{BigFloat}) :
                        Complex{BigFloat}(y[row])
                while position <= lastindex(order)
                    j = order[position]
                    target_index = adjoint_operator ? M.cols[j] : M.rows[j]
                    target_index == row || break
                    source_index = adjoint_operator ? M.rows[j] : M.cols[j]
                    matrix_value = adjoint_operator ? conj(M.vals[j]) : M.vals[j]
                    total += alpha_big * Complex{BigFloat}(matrix_value) *
                             Complex{BigFloat}(x[source_index])
                    position += 1
                end
                y[row] = _local_mass_convert_bigfloat(
                    T, total, "LocalMassMatrix product", row)
            end
            return y
        end

        @inbounds for row in 1:M.n
            total = beta_big * Complex{BigFloat}(y[row])
            while position <= lastindex(order)
                k = order[position]
                target_index = adjoint_operator ? M.cols[k] : M.rows[k]
                target_index == row || break
                source_index = adjoint_operator ? M.rows[k] : M.cols[k]
                matrix_value = adjoint_operator ? conj(M.vals[k]) : M.vals[k]
                total += alpha_big * Complex{BigFloat}(matrix_value) *
                         Complex{BigFloat}(x[source_index])
                position += 1
            end
            y[row] = _local_mass_convert_bigfloat(
                T, total, "LocalMassMatrix product", row)
        end
        return y
    end
end

function LinearAlgebra.mul!(y::AbstractVector, M::LocalMassMatrix, x::AbstractVector,
                            alpha::Number, beta::Number)
    length(x) == M.n || throw(DimensionMismatch("x length $(length(x)) != $(M.n)"))
    length(y) == M.n || throw(DimensionMismatch("y length $(length(y)) != $(M.n)"))
    if iszero(alpha)
        if iszero(beta)
            fill!(y, zero(eltype(y)))
        elseif beta != one(beta)
            if _local_mass_scale_needs_bigfloat(y, beta)
                return _local_mass_scale_bigfloat!(y, beta)
            end
            y .*= beta
        end
        return y
    end
    xread = Base.mightalias(y, x) ? copy(x) : x
    if _local_mass_mul_needs_bigfloat(
            y, M, xread, alpha, beta, false)
        return _local_mass_mul_bigfloat!(
            y, M, xread, alpha, beta, false)
    end
    if iszero(beta)
        fill!(y, zero(eltype(y)))
    elseif beta != one(beta)
        y .*= beta
    end
    @inbounds for k in eachindex(M.vals)
        y[M.rows[k]] += alpha * M.vals[k] * xread[M.cols[k]]
    end
    return y
end

LinearAlgebra.mul!(y::AbstractVector, M::LocalMassMatrix, x::AbstractVector) =
    mul!(y, M, x, one(eltype(M)), zero(eltype(y)))

function LinearAlgebra.mul!(y::AbstractVector,
                            A::Adjoint{<:Any,<:LocalMassMatrix},
                            x::AbstractVector,
                            alpha::Number, beta::Number)
    M = parent(A)
    length(x) == M.n || throw(DimensionMismatch("x length $(length(x)) != $(M.n)"))
    length(y) == M.n || throw(DimensionMismatch("y length $(length(y)) != $(M.n)"))
    if iszero(alpha)
        if iszero(beta)
            fill!(y, zero(eltype(y)))
        elseif beta != one(beta)
            if _local_mass_scale_needs_bigfloat(y, beta)
                return _local_mass_scale_bigfloat!(y, beta)
            end
            y .*= beta
        end
        return y
    end
    xread = Base.mightalias(y, x) ? copy(x) : x
    if _local_mass_mul_needs_bigfloat(
            y, M, xread, alpha, beta, true)
        return _local_mass_mul_bigfloat!(
            y, M, xread, alpha, beta, true)
    end
    if iszero(beta)
        fill!(y, zero(eltype(y)))
    elseif beta != one(beta)
        y .*= beta
    end
    @inbounds for k in eachindex(M.vals)
        y[M.cols[k]] += alpha * conj(M.vals[k]) * xread[M.rows[k]]
    end
    return y
end

LinearAlgebra.mul!(y::AbstractVector, A::Adjoint{<:Any,<:LocalMassMatrix}, x::AbstractVector) =
    mul!(y, A, x, one(eltype(parent(A))), zero(eltype(y)))

function _generic_matrix_add_needs_bigfloat(
        Y::AbstractMatrix,
        alpha::Number,
        A::AbstractMatrix)
    _local_mass_finite(alpha) || return false
    real_type = _local_mass_ieee_real_type(eltype(Y))
    real_type === nothing && return false
    alpha_is_extreme = _local_mass_extreme_factor(alpha, real_type)
    @inbounds for index in eachindex(Y, A)
        current = Y[index]
        value = A[index]
        (_local_mass_finite(current) &&
         _local_mass_finite(value)) || return false
        if !iszero(value) &&
           (alpha_is_extreme ||
            _local_mass_extreme_factor(value, real_type) ||
            (!iszero(current) &&
             _local_mass_extreme_factor(current, real_type)))
            return true
        end
        term = alpha * value
        if !_local_mass_finite(term) ||
           (!iszero(alpha) && !iszero(value) && iszero(term))
            return true
        end
        combined = convert(eltype(Y), current + term)
        term_real, term_imag =
            _local_mass_product_component_bounds(alpha, value)
        real_magnitude =
            abs(Float64(real(current))) + term_real
        imag_magnitude =
            abs(Float64(imag(current))) + term_imag
        if !_local_mass_finite(combined) ||
           !isfinite(real_magnitude) ||
           !isfinite(imag_magnitude) ||
           _local_mass_reduction_requires_exact(
               combined, real_magnitude, imag_magnitude,
               3, real_type)
            return true
        end
    end
    return false
end

@noinline function _add_scaled_generic_matrix_bigfloat!(
        Y::AbstractMatrix{T},
        alpha::Number,
        A::AbstractMatrix) where {T}
    return setprecision(BigFloat, _local_mass_dyadic_scaled_add_precision(
            Y, (alpha,), A, 1)) do
        scale = Complex{BigFloat}(alpha)
        @inbounds for index in eachindex(Y, A)
            total = Complex{BigFloat}(Y[index]) +
                    scale * Complex{BigFloat}(A[index])
            Y[index] = _local_mass_convert_bigfloat(
                T, total, "scaled matrix accumulation", index)
        end
        return Y
    end
end

function _add_scaled_matrix!(
        Y::AbstractMatrix,
        alpha::Number,
        A::AbstractMatrix)
    if axes(Y) == axes(A) &&
       _generic_matrix_add_needs_bigfloat(Y, alpha, A)
        return _add_scaled_generic_matrix_bigfloat!(Y, alpha, A)
    end
    Y .+= alpha .* A
    return Y
end

function _local_mass_add_needs_bigfloat(
        Y::AbstractMatrix,
        alpha::Number,
        A::LocalMassMatrix)
    _local_mass_finite(alpha) || return false
    real_type = _local_mass_ieee_real_type(eltype(Y))
    alpha_is_extreme = real_type !== nothing &&
                       _local_mass_extreme_factor(alpha, real_type)
    @inbounds for k in eachindex(A.vals)
        current = Y[A.rows[k], A.cols[k]]
        _local_mass_finite(current) || return false
        if !iszero(A.vals[k]) && real_type !== nothing &&
           (alpha_is_extreme ||
            _local_mass_extreme_factor(A.vals[k], real_type) ||
            (!iszero(current) &&
             _local_mass_extreme_factor(current, real_type)))
            return true
        end
        term = alpha * A.vals[k]
        if !_local_mass_finite(term) ||
           (!iszero(alpha) && !iszero(A.vals[k]) && iszero(term))
            return true
        end
        combined = convert(eltype(Y), current + term)
        _local_mass_finite(combined) || return true
        if real_type !== nothing
            term_real, term_imag =
                _local_mass_product_component_bounds(alpha, A.vals[k])
            real_magnitude =
                abs(Float64(real(current))) + term_real
            imag_magnitude =
                abs(Float64(imag(current))) + term_imag
            (!isfinite(real_magnitude) ||
             !isfinite(imag_magnitude) ||
             _local_mass_reduction_requires_exact(
                 combined, real_magnitude, imag_magnitude,
                 3, real_type)) && return true
        end
    end
    return false
end

@noinline function _add_scaled_local_mass_bigfloat!(
        Y::AbstractMatrix{T},
        alpha::Number,
        A::LocalMassMatrix) where {T}
    return setprecision(BigFloat, _local_mass_dyadic_scaled_add_precision(
            Y, (alpha,), A.vals, 1)) do
        scale = Complex{BigFloat}(alpha)
        @inbounds for k in eachindex(A.vals)
            row = A.rows[k]
            col = A.cols[k]
            total = Complex{BigFloat}(Y[row, col]) +
                    scale * Complex{BigFloat}(A.vals[k])
            Y[row, col] = _local_mass_convert_bigfloat(
                T, total, "scaled LocalMassMatrix accumulation", (row, col))
        end
        return Y
    end
end

function _add_scaled_matrix!(Y::AbstractMatrix, alpha::Number, A::LocalMassMatrix)
    iszero(alpha) && return Y
    if _local_mass_add_needs_bigfloat(Y, alpha, A)
        return _add_scaled_local_mass_bigfloat!(Y, alpha, A)
    end
    @inbounds for k in eachindex(A.vals)
        Y[A.rows[k], A.cols[k]] += alpha * A.vals[k]
    end
    return Y
end

@inline function _try_add_scaled_matrix!(
        Y::AbstractMatrix,
        alpha::Number,
        A::LocalMassMatrix)
    iszero(alpha) && return true
    _local_mass_add_needs_bigfloat(Y, alpha, A) && return false
    @inbounds for k in eachindex(A.vals)
        Y[A.rows[k], A.cols[k]] += alpha * A.vals[k]
    end
    return true
end

@inline function _try_add_scaled_matrix!(
        Y::AbstractMatrix,
        alpha::Number,
        A::AbstractMatrix)
    iszero(alpha) && return true
    real_type = _local_mass_ieee_real_type(eltype(Y))
    real_type === nothing && return (_add_scaled_matrix!(Y, alpha, A); true)
    alpha_finite = _local_mass_finite(alpha)
    alpha_extreme = alpha_finite &&
                    _local_mass_extreme_factor(alpha, real_type)
    @inbounds for index in eachindex(Y, A)
        current = Y[index]
        value = A[index]
        if !_local_mass_finite(current) ||
           !_local_mass_finite(value) ||
           !alpha_finite
            Y[index] += alpha * value
            continue
        end
        if (!iszero(value) &&
            (alpha_extreme ||
             _local_mass_extreme_factor(value, real_type) ||
             (!iszero(current) &&
              _local_mass_extreme_factor(current, real_type))))
            return false
        end
        term = alpha * value
        if !_local_mass_finite(term) ||
           (!iszero(alpha) && !iszero(value) && iszero(term))
            return false
        end
        combined = convert(eltype(Y), current + term)
        term_real, term_imag =
            _local_mass_product_component_bounds(alpha, value)
        real_magnitude =
            abs(Float64(real(current))) + term_real
        imag_magnitude =
            abs(Float64(imag(current))) + term_imag
        if !_local_mass_finite(combined) ||
           !isfinite(real_magnitude) ||
           !isfinite(imag_magnitude) ||
           _local_mass_reduction_requires_exact(
               combined, real_magnitude, imag_magnitude,
               3, real_type)
            return false
        end
        Y[index] = combined
    end
    return true
end

@inline function _reset_scaled_matrix_sum!(
        output::AbstractMatrix,
        base::Union{Nothing,AbstractMatrix})
    if base === nothing
        fill!(output, zero(eltype(output)))
    else
        copyto!(output, base)
    end
    return output
end

@inline function _local_mass_cursor_linear_index(
        matrices::AbstractVector,
        positions::Vector{Int},
        matrix_index::Int,
        row_count::Int)
    matrix = matrices[matrix_index]::LocalMassMatrix
    triplet = matrix.col_order[positions[matrix_index]]
    return matrix.rows[triplet] +
           (matrix.cols[triplet] - 1) * row_count
end

@inline function _local_mass_cursor_less(
        matrices::AbstractVector,
        positions::Vector{Int},
        first::Int,
        second::Int,
        row_count::Int)
    first_key = _local_mass_cursor_linear_index(
        matrices, positions, first, row_count)
    second_key = _local_mass_cursor_linear_index(
        matrices, positions, second, row_count)
    return first_key < second_key ||
           (first_key == second_key && first < second)
end

function _local_mass_cursor_push!(
        heap::Vector{Int},
        matrix_index::Int,
        matrices::AbstractVector,
        positions::Vector{Int},
        row_count::Int)
    push!(heap, matrix_index)
    child = length(heap)
    @inbounds while child > 1
        parent = child >>> 1
        _local_mass_cursor_less(
            matrices, positions, heap[child], heap[parent], row_count) || break
        heap[child], heap[parent] = heap[parent], heap[child]
        child = parent
    end
    return heap
end

function _local_mass_cursor_sift_root!(
        heap::Vector{Int},
        matrices::AbstractVector,
        positions::Vector{Int},
        row_count::Int)
    parent = 1
    @inbounds while true
        left = parent << 1
        left <= length(heap) || break
        right = left + 1
        child = if right <= length(heap) &&
                   _local_mass_cursor_less(
                       matrices, positions,
                       heap[right], heap[left], row_count)
            right
        else
            left
        end
        _local_mass_cursor_less(
            matrices, positions,
            heap[child], heap[parent], row_count) || break
        heap[parent], heap[child] = heap[child], heap[parent]
        parent = child
    end
    return heap
end

@inline function _advance_local_mass_cursor!(
        heap::Vector{Int},
        matrices::AbstractVector,
        positions::Vector{Int},
        row_count::Int)
    matrix_index = heap[1]
    positions[matrix_index] += 1
    matrix = matrices[matrix_index]::LocalMassMatrix
    if positions[matrix_index] > length(matrix.vals)
        last_index = pop!(heap)
        isempty(heap) && return matrix_index
        heap[1] = last_index
    end
    _local_mass_cursor_sift_root!(
        heap, matrices, positions, row_count)
    return matrix_index
end

@noinline function _scaled_local_mass_sum_bigfloat!(
        output::AbstractMatrix{T},
        base::Union{Nothing,AbstractMatrix},
        matrices::AbstractVector,
        scale_at,
        label::AbstractString) where {T}
    scales = [scale_at(matrix_index) for matrix_index in eachindex(matrices)]
    return setprecision(BigFloat, _local_mass_dyadic_multi_sum_precision(
            base, scales,
            (matrix.vals for matrix in matrices), length(matrices))) do
        _reset_scaled_matrix_sum!(output, base)
        positions = zeros(Int, length(matrices))
        heap = Int[]
        sizehint!(heap, length(matrices))
        row_count = size(output, 1)
        @inbounds for matrix_index in eachindex(matrices)
            matrix = matrices[matrix_index]::LocalMassMatrix
            isempty(matrix.vals) && continue
            positions[matrix_index] = 1
            _local_mass_cursor_push!(
                heap, matrix_index, matrices, positions, row_count)
        end

        @inbounds while !isempty(heap)
            linear_index = _local_mass_cursor_linear_index(
                matrices, positions, heap[1], row_count)
            total = base === nothing ? zero(Complex{BigFloat}) :
                    Complex{BigFloat}(base[linear_index])
            while !isempty(heap) &&
                  _local_mass_cursor_linear_index(
                      matrices, positions, heap[1], row_count) == linear_index
                matrix_index = heap[1]
                matrix = matrices[matrix_index]::LocalMassMatrix
                triplet = matrix.col_order[positions[matrix_index]]
                total += Complex{BigFloat}(scales[matrix_index]) *
                         Complex{BigFloat}(matrix.vals[triplet])
                _advance_local_mass_cursor!(
                    heap, matrices, positions, row_count)
            end
            output[linear_index] = _local_mass_convert_bigfloat(
                T, total, label, linear_index)
        end
        return output
    end
end

@noinline function _scaled_generic_matrix_sum_bigfloat!(
        output::AbstractMatrix{T},
        base::Union{Nothing,AbstractMatrix},
        matrices::AbstractVector,
        scale_at,
        label::AbstractString) where {T}
    scales = [scale_at(matrix_index) for matrix_index in eachindex(matrices)]
    return setprecision(BigFloat, _local_mass_dyadic_multi_sum_precision(
            base, scales, matrices, length(matrices))) do
        @inbounds for index in eachindex(output)
            total = base === nothing ? zero(Complex{BigFloat}) :
                    Complex{BigFloat}(base[index])
            for matrix_index in eachindex(matrices)
                total += Complex{BigFloat}(scales[matrix_index]) *
                         Complex{BigFloat}(matrices[matrix_index][index])
            end
            output[index] = _local_mass_convert_bigfloat(
                T, total, label, index)
        end
        return output
    end
end

function _scaled_matrix_sum_bigfloat!(
        output::AbstractMatrix,
        base::Union{Nothing,AbstractMatrix},
        matrices::AbstractVector,
        scale_at,
        label::AbstractString)
    if all(matrix -> matrix isa LocalMassMatrix, matrices)
        return _scaled_local_mass_sum_bigfloat!(
            output, base, matrices, scale_at, label)
    end
    return _scaled_generic_matrix_sum_bigfloat!(
        output, base, matrices, scale_at, label)
end

function _accumulate_scaled_matrices!(
        output::AbstractMatrix,
        base::Union{Nothing,AbstractMatrix},
        matrices::AbstractVector,
        scale_at,
        label::AbstractString)
    _reset_scaled_matrix_sum!(output, base)
    @inbounds for matrix_index in eachindex(matrices)
        _try_add_scaled_matrix!(
            output, scale_at(matrix_index), matrices[matrix_index]) ||
            return _scaled_matrix_sum_bigfloat!(
                output, base, matrices, scale_at, label)
    end
    return output
end

function _dot_left_matrix_right(left::AbstractVector, A::AbstractMatrix, right::AbstractVector)
    return dot(left, A * right)
end

function _dot_left_matrix_right(left::AbstractVector, A::StridedMatrix,
                                right::AbstractVector)
    return dot(left, A, right)
end

function _dot_left_matrix_right(left::AbstractVector,
                                A::SparseArrays.AbstractSparseMatrixCSC,
                                right::AbstractVector)
    return dot(left, A, right)
end

function _dot_left_matrix_right(left::AbstractVector, A::LocalMassMatrix, right::AbstractVector)
    length(left) == A.n || throw(DimensionMismatch("left length $(length(left)) != $(A.n)"))
    length(right) == A.n || throw(DimensionMismatch("right length $(length(right)) != $(A.n)"))
    acc = zero(promote_type(eltype(left), eltype(A), eltype(right)))
    @inbounds for k in eachindex(A.vals)
        acc += conj(left[A.rows[k]]) * A.vals[k] * right[A.cols[k]]
    end
    return acc
end

"""
Patch partition: maps each triangle to a design patch.
"""
struct PatchPartition
    tri_patch::Vector{Int}      # length Nt: patch id for each triangle
    P::Int                      # number of patches

    function PatchPartition(tri_patch::Vector{Int}, P::Int)
        P >= 0 ||
            throw(ArgumentError(
                "PatchPartition patch count must be nonnegative, got $P"))
        @inbounds for t in eachindex(tri_patch)
            1 <= tri_patch[t] <= P ||
                throw(ArgumentError(
                    "PatchPartition triangle $t has patch ID $(tri_patch[t]), " *
                    "expected an ID in 1:$P"
                ))
        end
        return new(tri_patch, P)
    end
end

"""
Spherical far-field sampling grid.
"""
struct SphGrid
    rhat::Matrix{Float64}       # (3, NΩ) unit direction vectors
    theta::Vector{Float64}      # polar angles
    phi::Vector{Float64}        # azimuthal angles
    w::Vector{Float64}          # quadrature weights
end

"""
    ScatteringResult

Result from `solve_scattering`, containing the solution and metadata.
`formulation` records the solved PEC integral equation (`:efie`, `:mfie`, or
`:cfie`); the RWG coefficients `I_coeffs` have the same meaning for all three.
"""
struct ScatteringResult
    I_coeffs::Vector{ComplexF64}
    method::Symbol
    N::Int
    assembly_time_s::Float64
    solve_time_s::Float64
    preconditioner_time_s::Float64
    gmres_iters::Int
    gmres_residual::Float64
    mesh_report::NamedTuple
    warnings::Vector{String}
    formulation::Symbol
end

# Positional constructor of the EFIE-only result layout.
ScatteringResult(I_coeffs, method, N, assembly_time_s, solve_time_s,
                 preconditioner_time_s, gmres_iters, gmres_residual,
                 mesh_report, warnings) =
    ScatteringResult(I_coeffs, method, N, assembly_time_s, solve_time_s,
                     preconditioner_time_s, gmres_iters, gmres_residual,
                     mesh_report, warnings, :efie)
