# MLFMA.jl — Multi-Level Fast Multipole Algorithm operator
#
# Provides O(N log N) matvec for the EFIE system matrix via octree-based
# plane-wave decomposition of the Green's function. Integrates with the
# existing GMRES/preconditioner infrastructure.
#
# Reference: Chew, Jin, Michielssen, Song, "Fast and Efficient Algorithms
# in Computational Electromagnetics", Artech House, 2001.

export MLFMAOperator, MLFMAAdjointOperator, build_mlfma_operator
export SphereSampling, assemble_mlfma_nearfield

const _MLFMA_TRUNCATION_FALLBACK_PRECISION = 256
const _DEFAULT_MAX_SPHERE_SAMPLING_POINTS = 2_100_000
const _DEFAULT_MAX_MLFMA_NEARFIELD_ENTRIES = 50_000_000
const _DEFAULT_MAX_MLFMA_TRANSLATION_TERMS = 50_000_000
const _DEFAULT_MAX_MLFMA_MATVEC_SCRATCH_BYTES = 512 * 1024 * 1024
const _DEFAULT_MAX_MLFMA_EXACT_COMBINE_WORK = 2_000_000
# Per-entry CSC payload (row index + value) plus the amortized colptr share
# of one Int per column is bounded by adding a per-entry Int; this slightly
# overestimates when a column is empty, which is the safe direction.
const _MLFMA_NEARFIELD_ENTRY_BYTES =
    2 * sizeof(Int) + sizeof(ComplexF64)

# ─── Spherical sampling ─────────────────────────────────────────

struct SphereSampling
    L::Int                    # truncation order
    ntheta::Int
    nphi::Int
    npts::Int                 # = ntheta * nphi
    theta::Vector{Float64}
    phi::Vector{Float64}
    weights::Vector{Float64}
    khat::Matrix{Float64}     # (3, npts) unit direction vectors
end

"""
    gauss_legendre(n)

Compute Gauss-Legendre nodes on [-1,1] and weights using the
symmetric tridiagonal eigenvalue method.
"""
function gauss_legendre(n::Int)
    n >= 1 || error("gauss_legendre: n must be >= 1")
    if n == 1
        return [0.0], [2.0]
    end
    β = [i / sqrt(4.0 * i^2 - 1.0) for i in 1:n-1]
    J = SymTridiagonal(zeros(n), β)
    eig = eigen(J)
    nodes = eig.values
    weights = 2.0 .* eig.vectors[1, :].^2
    # Sort by node value
    p = sortperm(nodes)
    return nodes[p], weights[p]
end

"""
    truncation_order(box_edge, k; precision=3)

Compute the MLFMA truncation order L for a box with given edge length.
Uses the empirical formula: L = floor(k*d + 2.16 * p^(2/3) * (k*e)^(1/3))
where d = √3 * e (box diagonal), e = box edge length.
"""
function truncation_order(box_edge::Float64, k::Float64; precision::Int=3)
    isfinite(box_edge) && box_edge > 0.0 ||
        throw(ArgumentError(
            "truncation_order: box_edge must be finite and positive, got $box_edge"))
    isfinite(k) && k > 0.0 ||
        throw(ArgumentError(
            "truncation_order: k must be finite and positive, got $k"))
    precision >= 1 ||
        throw(ArgumentError(
            "truncation_order: precision must be at least 1, got $precision"))

    needs_exact = _octree_scale_requires_exact(box_edge) ||
                  _octree_scale_requires_exact(k)
    ke = k * box_edge
    needs_exact |= !isfinite(ke) || iszero(ke)
    if needs_exact
        return setprecision(BigFloat, _MLFMA_TRUNCATION_FALLBACK_PRECISION) do
            ke_big = BigFloat(k) * BigFloat(box_edge)
            precision_big = BigFloat(precision)
            estimate_big = sqrt(BigFloat(3)) * ke_big +
                           BigFloat(2.16) *
                           precision_big^(BigFloat(2) / 3) * cbrt(ke_big)
            estimate_big <= typemax(Int) ||
                throw(OverflowError(
                    "truncation_order: order estimate is not representable"))
            return max(floor(Int, estimate_big), 3)
        end
    end

    kd = sqrt(3.0) * ke          # main term uses the box diagonal
    estimate = kd + 2.16 * precision^(2/3) * cbrt(ke)
    isfinite(estimate) && estimate <= typemax(Int) ||
        throw(OverflowError(
            "truncation_order: order estimate is not representable"))
    L = floor(Int, estimate)
    return max(L, 3)
end

"""
    make_sphere_sampling(L; max_points=2_100_000)

Create a spherical sampling grid for truncation order L.
θ: Gauss-Legendre with Nθ = L+1 points
φ: Uniform with Nφ = 2L+2 points on [0, 2π)
"""
@inline function _validated_sphere_sampling_dimensions(
    L::Int,
    max_points::Int,
)
    L >= 0 ||
        throw(ArgumentError(
            "make_sphere_sampling: L must be nonnegative, got $L"))
    max_points >= 1 ||
        throw(ArgumentError(
            "make_sphere_sampling: max_points must be positive, got $max_points"))
    ntheta = Base.checked_add(L, 1)
    nphi = Base.checked_add(Base.checked_mul(2, L), 2)
    npts = Base.checked_mul(ntheta, nphi)
    npts <= max_points ||
        throw(ArgumentError(
            "make_sphere_sampling: L=$L requires $npts points, exceeding " *
            "the max_points=$max_points resource limit"))
    return ntheta, nphi, npts
end

function make_sphere_sampling(
    L::Int;
    max_points::Int=_DEFAULT_MAX_SPHERE_SAMPLING_POINTS,
)
    ntheta, nphi, npts =
        _validated_sphere_sampling_dimensions(L, max_points)

    # Gauss-Legendre nodes on [-1,1] → θ via acos
    gl_nodes, gl_weights = gauss_legendre(ntheta)

    # Uniform φ
    dphi = 2π / nphi
    phi_vals = [(j - 0.5) * dphi for j in 1:nphi]

    theta = Vector{Float64}(undef, npts)
    phi = Vector{Float64}(undef, npts)
    weights = Vector{Float64}(undef, npts)
    khat = Matrix{Float64}(undef, 3, npts)

    idx = 0
    for it in 1:ntheta
        θ = acos(clamp(gl_nodes[it], -1.0, 1.0))
        wθ = gl_weights[it]
        sθ = sin(θ)
        cθ = cos(θ)
        for ip in 1:nphi
            idx += 1
            φ = phi_vals[ip]
            theta[idx] = θ
            phi[idx] = φ
            weights[idx] = wθ * dphi  # GL weight × uniform φ spacing
            khat[1, idx] = sθ * cos(φ)
            khat[2, idx] = sθ * sin(φ)
            khat[3, idx] = cθ
        end
    end

    return SphereSampling(L, ntheta, nphi, npts, theta, phi, weights, khat)
end

function _mlfma_level_interaction_counts(level::OctreeLevel)
    offsets = Set{NTuple{3,Int}}()
    interaction_count = 0
    for box in level.boxes
        interaction_count = Base.checked_add(
            interaction_count, length(box.interaction_list))
        for source_id in box.interaction_list
            source = level.boxes[source_id]
            push!(offsets, (
                box.ijk[1] - source.ijk[1],
                box.ijk[2] - source.ijk[2],
                box.ijk[3] - source.ijk[3],
            ))
        end
    end
    return length(offsets), interaction_count
end

function _estimated_mlfma_setup_bytes(
    octree::Octree,
    orders::Vector{Int},
    N::Int;
    separate_receive_patterns::Bool=false,
)
    length(orders) == octree.nLevels - 1 ||
        throw(ArgumentError(
            "MLFMA resource estimate requires one order per non-root level"))

    nlevels = length(orders)
    ntheta = Vector{Int}(undef, nlevels)
    nphi = Vector{Int}(undef, nlevels)
    npts = Vector{Int}(undef, nlevels)
    octree_bytes = _estimated_octree_storage_bytes(octree) +
                   BigInt(N) * sizeof(Vec3)
    total = BigInt(0)

    for index in eachindex(orders)
        ntheta[index], nphi[index], npts[index] =
            _validated_sphere_sampling_dimensions(
                orders[index], typemax(Int))

        level = octree.levels[index + 1]
        nboxes = length(level.boxes)
        unique_offsets, interaction_count =
            _mlfma_level_interaction_counts(level)

        # Persistent sampling arrays plus the peak dense eigenvector workspace
        # used by the Gauss-Legendre construction.
        total += BigInt(48) * npts[index]
        total += BigInt(16) * ntheta[index] * ntheta[index]

        # Translation tables and their flattened interaction plans.
        total += BigInt(16) * unique_offsets * npts[index]
        total += BigInt(16) * interaction_count +
                 BigInt(8) * (nboxes + 1)

        # Aggregation and incoming workspaces: two 4×npts ComplexF64 arrays
        # for every occupied box.
        total += BigInt(128) * nboxes * npts[index]
    end

    # Four ComplexF64 radiation-pattern components per leaf sample and BF,
    # plus a second (receive) array for the MFIE and CFIE.
    total += BigInt(separate_receive_patterns ? 128 : 64) * npts[end] * N
    # One bit per output row marks an exceptional near/far cancellation.
    total += cld(BigInt(N), 8)

    for index in 1:nlevels-1
        parent_ntheta = ntheta[index]
        child_ntheta = ntheta[index + 1]
        parent_npts = npts[index]
        child_npts = npts[index + 1]
        modes = orders[index + 1] + 1

        # Both aggregation and disaggregation banks store one dense Float64
        # theta matrix per azimuthal mode.
        total += BigInt(16) * modes * parent_ntheta * child_ntheta

        # Two reusable DisaggFilterScratch instances per level transition.
        total += BigInt(256) * modes *
                 (parent_ntheta + child_ntheta)

        # Interpolation, shifted, and filter-result ComplexF64 buffers.
        total += BigInt(64) * (2 * parent_npts + child_npts)
    end

    # Account for Julia array/dictionary headers, alignment, and bounded setup
    # temporaries not represented by the raw payload formulas above.
    return octree_bytes + cld(5 * total, 4)
end

function _validate_mlfma_setup_resources(
    octree::Octree,
    orders::Vector{Int},
    N::Int,
    max_setup_bytes::Int;
    separate_receive_patterns::Bool=false,
)
    max_setup_bytes >= 1 ||
        throw(ArgumentError(
            "build_mlfma_operator: max_setup_bytes must be positive, got $max_setup_bytes"))
    estimated_bytes = _estimated_mlfma_setup_bytes(
        octree, orders, N;
        separate_receive_patterns=separate_receive_patterns)
    estimated_bytes <= max_setup_bytes || begin
        estimated_gib = round(Float64(estimated_bytes) / 2.0^30; digits=3)
        limit_gib = round(max_setup_bytes / 2.0^30; digits=3)
        throw(ArgumentError(
            "build_mlfma_operator: estimated octree, sampling, translation, " *
            "filter, pattern, and workspace storage is $estimated_gib GiB, " *
            "exceeding max_setup_bytes=$max_setup_bytes ($limit_gib GiB). " *
            "Increase the limit explicitly only after budgeting memory."))
    end
    return estimated_bytes
end

function _mlfma_nearfield_entry_count(octree::Octree)
    leaf_level = octree.levels[octree.nLevels]
    total = BigInt(0)
    @inbounds for box in leaf_level.boxes
        destination_count = length(box.bf_range)
        for neighbor_id in box.neighbors
            total += BigInt(destination_count) *
                     length(leaf_level.boxes[neighbor_id].bf_range)
        end
    end
    return total
end

function _validate_mlfma_nearfield_resources(
    octree::Octree,
    max_nearfield_entries::Int,
    max_nearfield_bytes::Int,
    label::AbstractString="MLFMA near-field assembly",
)
    max_nearfield_entries >= 1 ||
        throw(ArgumentError(
            "$label: max_nearfield_entries must be positive, got $max_nearfield_entries"))
    max_nearfield_bytes >= 1 ||
        throw(ArgumentError(
            "$label: max_nearfield_bytes must be positive, got $max_nearfield_bytes"))
    entries = _mlfma_nearfield_entry_count(octree)
    raw_bytes = entries * _MLFMA_NEARFIELD_ENTRY_BYTES
    entries <= max_nearfield_entries ||
        throw(ArgumentError(
            "$label: estimated near-field entry count " *
            "$entries exceeds max_nearfield_entries=$max_nearfield_entries"))
    raw_bytes <= max_nearfield_bytes ||
        throw(ArgumentError(
            "$label: estimated near-field CSC payload " *
            "$raw_bytes bytes exceeds max_nearfield_bytes=$max_nearfield_bytes"))
    return Int(entries)
end

# ─── Special functions ──────────────────────────────────────────

"""
    spherical_hankel2_all(l_max, x)

Compute h_l^(2)(x) = j_l(x) - i*y_l(x) for l = 0, 1, ..., l_max.
The dominant `y_l` solution is advanced forward. The minimal `j_l` solution
uses forward recurrence only through the oscillatory regime and otherwise
uses Miller's backward recurrence.
"""
@noinline function _spherical_bessel_j_miller_exact(
    l_max::Int,
    x::Float64,
    l_start::Int,
)
    return setprecision(BigFloat, 512) do
        x_big = BigFloat(x)
        values = Vector{BigFloat}(undef, Base.checked_add(l_start, 2))
        values[l_start + 2] = zero(BigFloat)
        values[l_start + 1] = one(BigFloat)
        for l in (l_start - 1):-1:0
            recurrence_numerator = 2 * BigFloat(l) + 3
            values[l + 1] = (recurrence_numerator / x_big) * values[l + 2] -
                            values[l + 3]
        end

        sx, cx = sincos(x_big)
        j0 = sx / x_big
        j1 = (j0 - cx) / x_big
        reference_order = abs(j0) >= abs(j1) ? 0 : 1
        reference = reference_order == 0 ? j0 : j1
        scale = reference / values[reference_order + 1]

        result = Vector{Float64}(undef, Base.checked_add(l_max, 1))
        @inbounds for l in 0:l_max
            result[l + 1] = Float64(values[l + 1] * scale)
        end
        return result
    end
end

function spherical_hankel2_all(l_max::Int, x::Float64)
    l_max >= 0 ||
        throw(ArgumentError(
            "spherical_hankel2_all: l_max must be nonnegative, got $l_max"))
    isfinite(x) && !iszero(x) ||
        throw(ArgumentError(
            "spherical_hankel2_all: x must be finite and nonzero, got $x"))

    result_length = Base.checked_add(l_max, 1)
    h = Vector{ComplexF64}(undef, result_length)
    sx, cx = sincos(x)
    inv_x = inv(x)

    # Stage y1 with 1/x rather than 1/x^2. This preserves finite results when
    # x^2 underflows and avoids an unnecessary square.
    j0 = sx * inv_x
    y0 = -cx * inv_x
    y = Vector{Float64}(undef, result_length)
    y[1] = y0
    isfinite(y0) ||
        throw(OverflowError(
            "spherical_hankel2_all: order 0 is not representable for x=$x"))

    if l_max >= 1
        y[2] = (-cx * inv_x - sx) * inv_x
        isfinite(y[2]) ||
            throw(OverflowError(
                "spherical_hankel2_all: order 1 is not representable for x=$x"))
    end
    @inbounds for l in 1:l_max-1
        recurrence_factor = muladd(2.0, Float64(l), 1.0) * inv_x
        y[l + 2] = recurrence_factor * y[l + 1] - y[l]
        isfinite(y[l + 2]) ||
            throw(OverflowError(
                "spherical_hankel2_all: order $(l + 1) is not representable for x=$x"))
    end

    j = Vector{Float64}(undef, result_length)
    j[1] = j0
    if l_max >= 1
        if abs(x) <= 0.125
            x2 = x * x
            series = evalpoly(
                x2,
                (1.0, -1 / 10, 1 / 280, -1 / 15120,
                 1 / 1330560, -1 / 172972800),
            )
            j[2] = (x / 3) * series
        else
            j[2] = (j0 - cx) * inv_x
        end
    end

    if l_max >= 2 && abs(x) > l_max
        @inbounds for l in 1:l_max-1
            recurrence_factor = muladd(2.0, Float64(l), 1.0) * inv_x
            j[l + 2] = recurrence_factor * j[l + 1] - j[l]
        end
    elseif l_max >= 2
        l_start = Base.checked_add(
            l_max, max(15, ceil(Int, sqrt(40.0 * l_max))))
        unnormalized = Vector{Float64}(undef, Base.checked_add(l_start, 2))
        unnormalized[l_start + 2] = 0.0
        unnormalized[l_start + 1] = 1.0
        finite_recurrence = true
        @inbounds for l in (l_start - 1):-1:0
            unnormalized[l + 1] =
                muladd(2.0, Float64(l), 3.0) * inv_x *
                unnormalized[l + 2] - unnormalized[l + 3]
            if !isfinite(unnormalized[l + 1])
                finite_recurrence = false
                break
            end
        end

        if finite_recurrence
            reference_order = abs(j[1]) >= abs(j[2]) ? 0 : 1
            reference = j[reference_order + 1]
            scale = reference / unnormalized[reference_order + 1]
            finite_recurrence = isfinite(scale)
            if finite_recurrence
                @inbounds for l in 0:l_max
                    j[l + 1] = unnormalized[l + 1] * scale
                    if !isfinite(j[l + 1])
                        finite_recurrence = false
                        break
                    end
                end
            end
        end
        if !finite_recurrence
            j = _spherical_bessel_j_miller_exact(l_max, x, l_start)
        end
    end

    @inbounds for l in 0:l_max
        h[l + 1] = ComplexF64(j[l + 1], -y[l + 1])
        isfinite(h[l + 1]) ||
            throw(OverflowError(
                "spherical_hankel2_all: order $l is not representable for x=$x"))
    end
    return h
end

# ─── Translation operators ──────────────────────────────────────

"""
    compute_translation_factor(d_vec, k, sampling)

Compute the translation operator T_L(k̂; d) at all sample directions k̂_q.

T_L(k̂; d) = Σ_{l=0}^{L} (-i)^l (2l+1) h_l^(2)(k|d|) P_l(k̂·d̂)

Returns a vector of length npts.
"""
function compute_translation_factor(
        d_vec::Vec3, k::Float64, sampling::SphereSampling;
        max_terms::Int=_DEFAULT_MAX_MLFMA_TRANSLATION_TERMS)
    isfinite(k) && k > 0.0 ||
        throw(ArgumentError(
            "compute_translation_factor: k must be finite and positive, got $k"))
    all(isfinite, d_vec) ||
        throw(ArgumentError(
            "compute_translation_factor: displacement must be finite, got $d_vec"))
    displacement_scale = max(
        abs(d_vec[1]), abs(d_vec[2]), abs(d_vec[3]))
    displacement_scale > 0.0 ||
        throw(ArgumentError(
            "compute_translation_factor: displacement must be nonzero"))
    scaled_displacement = d_vec / displacement_scale
    scaled_norm = hypot(
        hypot(scaled_displacement[1], scaled_displacement[2]),
        scaled_displacement[3])
    d_hat = scaled_displacement / scaled_norm
    argument = _mlfma_scaled_translation_argument(
        k, displacement_scale, scaled_norm)
    return _compute_translation_factor(
        d_hat, argument, sampling; max_terms=max_terms)
end

function _compute_translation_factor(
        d_hat::Vec3, argument::Float64, sampling::SphereSampling;
        max_terms::Int=_DEFAULT_MAX_MLFMA_TRANSLATION_TERMS)
    L = sampling.L
    term_count = Base.checked_mul(sampling.npts, Base.checked_add(L, 1))
    max_terms >= 1 ||
        throw(ArgumentError(
            "compute_translation_factor: max_terms must be positive, got $max_terms"))
    term_count <= max_terms ||
        throw(ArgumentError(
            "compute_translation_factor requires $term_count Legendre terms, " *
            "exceeding max_terms=$max_terms"))
    h = spherical_hankel2_all(L, argument)

    # Precompute (-i)^l * (2l+1) * h_l
    coeffs = Vector{ComplexF64}(undef, L + 1)
    neg_i_pow = ComplexF64(1.0)  # (-i)^0 = 1
    for l in 0:L
        coefficient = neg_i_pow * (2l + 1) * h[l + 1]
        coeffs[l + 1] = coefficient
        neg_i_pow *= -im
    end

    T = Vector{ComplexF64}(undef, sampling.npts)
    for q in 1:sampling.npts
        cos_alpha = dot(Vec3(sampling.khat[1, q], sampling.khat[2, q], sampling.khat[3, q]), d_hat)
        cos_alpha = clamp(cos_alpha, -1.0, 1.0)
        p_previous = 1.0
        val = coeffs[1]
        if L >= 1
            p_current = cos_alpha
            val += coeffs[2] * p_current
            for l in 1:(L - 1)
                p_following = ((2l + 1) * cos_alpha * p_current -
                               l * p_previous) / (l + 1)
                val += coeffs[l + 2] * p_following
                p_previous, p_current = p_current, p_following
            end
        end
        if !isfinite(val)
            val = _mlfma_translation_sum_big(
                cos_alpha, h, L)
        end
        T[q] = val
    end
    return T
end

@noinline function _mlfma_translation_sum_big(
        cosine::Float64, h::Vector{ComplexF64}, L::Int)
    return setprecision(BigFloat, 512) do
        p_previous = one(BigFloat)
        neg_i_pow = Complex{BigFloat}(1)
        value = neg_i_pow * Complex{BigFloat}(h[1])
        if L >= 1
            p_current = BigFloat(cosine)
            neg_i_pow *= Complex{BigFloat}(0, -1)
            value += neg_i_pow * BigFloat(3) *
                     Complex{BigFloat}(h[2]) * p_current
            for l in 1:(L - 1)
                p_following =
                    (BigFloat(2l + 1) * BigFloat(cosine) * p_current -
                     BigFloat(l) * p_previous) / BigFloat(l + 1)
                neg_i_pow *= Complex{BigFloat}(0, -1)
                value += neg_i_pow * BigFloat(2l + 3) *
                         Complex{BigFloat}(h[l + 2]) * p_following
                p_previous, p_current = p_current, p_following
            end
        end
        converted = ComplexF64(value)
        isfinite(converted) ||
            throw(OverflowError(
                "compute_translation_factor result is outside the " *
                "representable ComplexF64 range"))
        return converted
    end
end

function _compute_grid_translation_factor(
        dijk::NTuple{3,Int}, edge::Float64, k::Float64,
        sampling::SphereSampling;
        max_terms::Int=_DEFAULT_MAX_MLFMA_TRANSLATION_TERMS)
    isfinite(edge) && edge > 0.0 ||
        throw(ArgumentError(
            "precompute_translation_factors: edge must be finite and positive, got $edge"))
    isfinite(k) && k > 0.0 ||
        throw(ArgumentError(
            "precompute_translation_factors: k must be finite and positive, got $k"))
    direction = Vec3(Float64(dijk[1]), Float64(dijk[2]), Float64(dijk[3]))
    all(isfinite, direction) ||
        throw(OverflowError(
            "precompute_translation_factors: grid displacement is outside the Float64 range"))
    direction_norm = hypot(hypot(direction[1], direction[2]), direction[3])
    direction_norm > 0.0 ||
        throw(ArgumentError(
            "precompute_translation_factors: grid displacement must be nonzero"))
    d_hat = direction / direction_norm
    argument = _mlfma_scaled_translation_argument(k, edge, direction_norm)
    return _compute_translation_factor(
        d_hat, argument, sampling; max_terms=max_terms)
end

@noinline function _mlfma_translation_argument_exact(
    k::Float64,
    displacement_scale::Float64,
    scaled_norm::Float64,
)
    return setprecision(BigFloat, 256) do
        converted = Float64(
            BigFloat(k) * BigFloat(displacement_scale) * BigFloat(scaled_norm))
        isfinite(converted) && converted > 0.0 ||
            throw(OverflowError(
                "compute_translation_factor: k*norm(displacement) is outside the positive finite Float64 range"))
        converted
    end
end

@inline function _mlfma_scaled_translation_argument(
    k::Float64,
    displacement_scale::Float64,
    scaled_norm::Float64,
)
    first = k * displacement_scale
    if isfinite(first) && first > 0.0
        argument = first * scaled_norm
        isfinite(argument) && argument > 0.0 && return argument
    end
    return _mlfma_translation_argument_exact(
        k, displacement_scale, scaled_norm)
end

"""
    precompute_translation_factors(level, k, sampling)

Precompute translation factors for all unique relative positions
in the interaction lists at the given level.
"""
function precompute_translation_factors(
        level::OctreeLevel, k::Float64, sampling::SphereSampling;
        max_terms::Int=_DEFAULT_MAX_MLFMA_TRANSLATION_TERMS)
    edge = level.edge_length
    factors = Dict{NTuple{3,Int}, Vector{ComplexF64}}()

    # Collect all unique relative positions from interaction lists
    for box in level.boxes
        for il_id in box.interaction_list
            il_box = level.boxes[il_id]
            dijk = (box.ijk[1] - il_box.ijk[1],
                    box.ijk[2] - il_box.ijk[2],
                    box.ijk[3] - il_box.ijk[3])
            if !haskey(factors, dijk)
                factors[dijk] = _compute_grid_translation_factor(
                    dijk, edge, k, sampling; max_terms=max_terms)
            end
        end
    end
    return factors
end

"""
    TranslationPlan

Flattened, per-level translation schedule built once from the interaction
lists and the translation-factor `Dict`. Replaces the per-interaction
`Dict{NTuple{3,Int}}` lookup (`tf[dijk]`) in the hot matvec loop with a plain
array index.

Interactions for destination box `bi` occupy the contiguous slice
`offsets[bi]:offsets[bi+1]-1`. For interaction `e` in that slice,
`src_idx[e]` is the source (interaction-list) box index and `T[e]` is a direct
reference to the translation-factor vector for that box pair.
"""
struct TranslationPlan
    offsets::Vector{Int}              # length nboxes+1, CSR-style row pointers
    src_idx::Vector{Int}             # length n_interactions, source box index
    T::Vector{Vector{ComplexF64}}    # length n_interactions, refs to T factors
end

"""
    build_translation_plan(level, factors)

Build a `TranslationPlan` for `level`, resolving every interaction-list entry
to a direct reference to its precomputed translation-factor vector in
`factors`. Done once at operator-build time so the matvec inner loop indexes an
array instead of hashing a relative-position tuple.
"""
function build_translation_plan(level::OctreeLevel,
                                 factors::Dict{NTuple{3,Int}, Vector{ComplexF64}})
    nboxes = length(level.boxes)
    offsets = Vector{Int}(undef, nboxes + 1)

    n_interactions = 0
    for box in level.boxes
        n_interactions += length(box.interaction_list)
    end

    src_idx = Vector{Int}(undef, n_interactions)
    T = Vector{Vector{ComplexF64}}(undef, n_interactions)

    e = 0
    for (bi, box) in enumerate(level.boxes)
        offsets[bi] = e + 1
        for il_id in box.interaction_list
            il_box = level.boxes[il_id]
            dijk = (box.ijk[1] - il_box.ijk[1],
                    box.ijk[2] - il_box.ijk[2],
                    box.ijk[3] - il_box.ijk[3])
            e += 1
            src_idx[e] = il_id
            T[e] = factors[dijk]   # reference to existing vector, no copy
        end
    end
    offsets[nboxes + 1] = e + 1

    return TranslationPlan(offsets, src_idx, T)
end

# ─── Lagrange interpolation ─────────────────────────────────────

const _LAGRANGE_WEIGHT_FALLBACK_PRECISION = 4352

function _validate_lagrange_grid(
        target_pts::Vector{Float64},
        source_pts::Vector{Float64},
        order::Int,
        cyclic::Bool,
        period::Float64,
        polar_theta::Bool)
    isempty(source_pts) &&
        throw(ArgumentError(
            "Lagrange interpolation requires at least one source point"))
    order >= 1 ||
        throw(ArgumentError(
            "Lagrange interpolation order must be positive, got $order"))
    all(isfinite, target_pts) ||
        throw(ArgumentError(
            "Lagrange interpolation target points must be finite"))
    all(isfinite, source_pts) ||
        throw(ArgumentError(
            "Lagrange interpolation source points must be finite"))
    @inbounds for index in 2:length(source_pts)
        source_pts[index] > source_pts[index - 1] ||
            throw(ArgumentError(
                "Lagrange interpolation source points must be strictly increasing"))
    end
    cyclic && polar_theta &&
        throw(ArgumentError(
            "cyclic and polar-theta interpolation modes are mutually exclusive"))
    if cyclic
        isfinite(period) && period > 0.0 ||
            throw(ArgumentError(
                "cyclic interpolation period must be finite and positive, got $period"))
        span_is_valid = setprecision(BigFloat, 256) do
            BigFloat(last(source_pts)) - BigFloat(first(source_pts)) <
                BigFloat(period)
        end
        span_is_valid ||
            throw(ArgumentError(
                "cyclic source points must span less than one period"))
    end
    return min(order, length(source_pts))
end

@noinline function _lagrange_weight_bigfloat(
        target::Float64,
        points::Vector{Float64},
        point_index::Int)
    return setprecision(BigFloat, _LAGRANGE_WEIGHT_FALLBACK_PRECISION) do
        target_big = BigFloat(target)
        selected_big = BigFloat(points[point_index])
        weight = one(BigFloat)
        @inbounds for other_index in eachindex(points)
            other_index == point_index && continue
            other_big = BigFloat(points[other_index])
            denominator = selected_big - other_big
            iszero(denominator) &&
                throw(ArgumentError(
                    "Lagrange interpolation stencil contains duplicate points"))
            weight *= (target_big - other_big) / denominator
        end
        converted = Float64(weight)
        isfinite(converted) ||
            throw(OverflowError(
                "Lagrange interpolation weight is outside the finite Float64 range"))
        (!iszero(weight) && iszero(converted)) &&
            throw(OverflowError(
                "Lagrange interpolation weight is below the representable Float64 range"))
        return converted
    end
end

@inline function _lagrange_weight(
        target::Float64,
        points::Vector{Float64},
        point_index::Int)
    selected = points[point_index]
    needs_exact = _local_mass_extreme_factor(target, Float64) ||
                  _local_mass_extreme_factor(selected, Float64)
    @inbounds for other_index in eachindex(points)
        other_index == point_index && continue
        needs_exact |=
            _local_mass_extreme_factor(points[other_index], Float64)
        needs_exact && break
    end
    needs_exact &&
        return _lagrange_weight_bigfloat(target, points, point_index)

    weight = 1.0
    @inbounds for other_index in eachindex(points)
        other_index == point_index && continue
        other = points[other_index]
        denominator = selected - other
        iszero(denominator) &&
            throw(ArgumentError(
                "Lagrange interpolation stencil contains duplicate points"))
        numerator = target - other
        ratio = numerator / denominator
        next_weight = weight * ratio
        if !isfinite(ratio) || !isfinite(next_weight) ||
           (!iszero(numerator) && iszero(ratio)) ||
           (!iszero(weight) && !iszero(ratio) && iszero(next_weight))
            return _lagrange_weight_bigfloat(
                target, points, point_index)
        end
        weight = next_weight
    end
    return weight
end

"""
    build_lagrange_interp_1d(target_pts, source_pts; order=6, cyclic=false, period=0.0, polar_theta=false)

Build a sparse 1D Lagrange interpolation matrix from source_pts to target_pts.
Each row has at most `order` nonzero entries.

If `cyclic=true`, wrapping at boundaries is handled with given `period`.
If `polar_theta=true`, θ-direction polar reflection is used at θ=0 and θ=π
boundaries: stencils extending past the pole are reflected with sign-flipped
weights (matching the standard MLFMA anterpolation convention).
"""
function build_lagrange_interp_1d(target_pts::Vector{Float64}, source_pts::Vector{Float64};
                                   order::Int=6, cyclic::Bool=false, period::Float64=0.0,
                                   polar_theta::Bool=false)
    nt = length(target_pts)
    ns = length(source_pts)
    order = _validate_lagrange_grid(
        target_pts, source_pts, order, cyclic, period, polar_theta)

    rows = Int[]
    cols = Int[]
    vals = Float64[]

    for i in 1:nt
        t = target_pts[i]

        if cyclic
            # Find nearest source points considering periodicity
            best_start = _find_nearest_start_cyclic(t, source_pts, order, period)
            indices = _cyclic_indices(best_start, order, ns)
            # Weights are translation invariant. Signed offsets around zero
            # stay distinct even when the absolute target coordinate is huge.
            pts = [_cyclic_dist(t, source_pts[idx], period) for idx in indices]
            weight_target = 0.0
            signs = ones(Float64, length(indices))
        elseif polar_theta
            # θ-direction with polar reflection at north (θ=0) and south (θ=π) poles
            best_start = _find_nearest_start(t, source_pts, order; allow_oob=true)
            raw_indices = best_start:(best_start + order - 1)
            indices = Int[]
            pts = Float64[]
            signs = Float64[]
            for idx in raw_indices
                col, pt, sgn = _pick_theta(idx, source_pts)
                push!(indices, col)
                push!(pts, pt)
                push!(signs, sgn)
            end
            weight_target = t
        else
            # Find nearest source points (standard clamped)
            best_start = _find_nearest_start(t, source_pts, order)
            indices = collect(best_start:min(best_start + order - 1, ns))
            pts = source_pts[indices]
            weight_target = t
            signs = ones(Float64, length(indices))
        end

        # Lagrange weights
        for (ji, j) in enumerate(indices)
            w = _lagrange_weight(weight_target, pts, ji)
            w *= signs[ji]  # apply sign flip for polar reflection
            if !iszero(w)
                push!(rows, i)
                push!(cols, j)
                push!(vals, w)
            end
        end
    end

    return sparse(rows, cols, vals, nt, ns)
end

"""
Pick θ value with polar reflection for out-of-range stencil indices.
Returns (clamped_index, reflected_theta, sign_factor).
At the north pole (index < 1): θ → -θ, sign = -1
At the south pole (index > n): θ → 2π - θ, sign = -1
"""
function _pick_theta(index::Int, θs::Vector{Float64})
    n = length(θs)
    if index < 1
        reflected = 1 - index + 1  # map to positive side
        reflected = clamp(reflected, 1, n)
        return reflected, -θs[reflected], -1.0
    elseif index > n
        reflected = 2 * n + 1 - index
        reflected = clamp(reflected, 1, n)
        return reflected, 2π - θs[reflected], -1.0
    else
        return index, θs[index], 1.0
    end
end

function _find_nearest_start(t::Float64, pts::Vector{Float64}, order::Int;
                              allow_oob::Bool=false)
    ns = length(pts)
    # Binary search for nearest point
    idx = searchsortedfirst(pts, t)
    # Center the stencil
    start = idx - order ÷ 2
    if allow_oob
        # Allow out-of-bounds starts for polar reflection handling
        return clamp(start, 1 - order ÷ 2, max(1, ns - order ÷ 2))
    else
        return clamp(start, 1, max(1, ns - order + 1))
    end
end

function _find_nearest_start_cyclic(t::Float64, pts::Vector{Float64}, order::Int, period::Float64)
    ns = length(pts)
    # Find nearest point considering periodicity
    best_idx = 1
    best_dist = Inf
    for j in 1:ns
        d = abs(_cyclic_dist(t, pts[j], period))
        if d < best_dist
            best_dist = d
            best_idx = j
        end
    end
    start = best_idx - order ÷ 2
    return mod1(start, ns)
end

function _cyclic_indices(start::Int, order::Int, ns::Int)
    return [mod1(start + j - 1, ns) for j in 1:order]
end

function _cyclic_dist(a::Float64, b::Float64, period::Float64)
    d = a - b
    if isfinite(d) &&
       !_local_mass_extreme_factor(a, Float64) &&
       !_local_mass_extreme_factor(b, Float64) &&
       !_local_mass_extreme_factor(period, Float64)
        return rem(d, period, RoundNearest)
    end
    return setprecision(BigFloat, _LAGRANGE_WEIGHT_FALLBACK_PRECISION) do
        Float64(rem(
            BigFloat(a) - BigFloat(b), BigFloat(period), RoundNearest))
    end
end

# ─── Radiation patterns ─────────────────────────────────────────

"""
    compute_bf_radiation_patterns(mesh, rwg, k, octree, sampling; quad_order=3)

Compute 4-component radiation patterns for each RWG basis function
at the leaf-level spherical sampling points.

Components 1:3 = vector pattern S_n(k̂), component 4 = scalar pattern D_n(k̂)/k.

Phase is relative to the leaf box center: exp(+jk k̂·(r' - r_c)).
"""
function compute_bf_radiation_patterns(mesh::TriMesh, rwg::RWGData, k::Float64,
                                        octree::Octree, sampling::SphereSampling;
                                        quad_order::Int=3)
    _validate_mesh_rwg_pair(mesh, rwg)
    N = rwg.nedges
    npts = sampling.npts
    patterns = zeros(ComplexF64, 4, npts, N)

    xi, wq = tri_quad_rule(quad_order)
    Nq = length(wq)

    leaf_level = octree.levels[octree.nLevels]

    for box in leaf_level.boxes
        r_c = box.center
        for n_perm in box.bf_range
            n = octree.perm[n_perm]  # original BF index

            for t in (rwg.tplus[n], rwg.tminus[n])
                A = triangle_area(mesh, t)
                pts = tri_quad_points(mesh, t, xi)
                dv = div_rwg(rwg, n, t)

                for qq in 1:Nq
                    rp = pts[qq]
                    fn = eval_rwg(rwg, n, rp, t)
                    wt = wq[qq] * 2 * A  # quadrature weight × Jacobian

                    dr = rp - r_c  # r' - r_c

                    for q in 1:npts
                        kh = Vec3(sampling.khat[1, q], sampling.khat[2, q], sampling.khat[3, q])
                        phase = exp(im * k * dot(kh, dr)) * wt

                        # Vector components
                        patterns[1, q, n] += fn[1] * phase
                        patterns[2, q, n] += fn[2] * phase
                        patterns[3, q, n] += fn[3] * phase
                        # Scalar component (div/k)
                        patterns[4, q, n] += (dv / k) * phase
                    end
                end
            end
        end
    end

    return patterns
end

"""
    _mlfma_receive_patterns(mesh, rwg, k, octree, sampling, bf_patterns,
                            formulation, cfie_alpha, eta0; quad_order=3)

Receive patterns for the leaf disaggregation of the MFIE and CFIE. With the
plane-wave expansion used by the EFIE operator,
`∇_r G → -ik k̂ G`, the far part of `<f_m, n̂ × ∫ ∇G × f_n dS'>` is
`(-k²/16π²) Σ_q w_q T_q conj(Q_m)·S_n` with
`Q_m(k̂) = [∫ (f_m × n̂) exp(+ik k̂·(r - r_c)) dS] × k̂`. Because `η` times this
prefactor equals the EFIE prefactor `-k²η/16π²`, the operator keeps the EFIE
prefactor and uses receive patterns
`[α S_m + (1-α) Q_m ; α D_m/k]` for the CFIE and `[Q_m/η ; 0]` for the MFIE.
The EFIE receives with its radiation patterns.
"""
function _mlfma_receive_patterns(mesh::TriMesh, rwg::RWGData, k::Float64,
                                 octree::Octree, sampling::SphereSampling,
                                 bf_patterns::Array{ComplexF64,3},
                                 formulation::Symbol, cfie_alpha::Float64,
                                 eta0::Float64;
                                 quad_order::Int=3)
    formulation === :efie && return bf_patterns
    normals = _closed_surface_outward_normals(mesh, rwg)
    N = rwg.nedges
    npts = sampling.npts
    rx = zeros(ComplexF64, 4, npts, N)
    xi, wq = tri_quad_rule(quad_order)
    Nq = length(wq)
    leaf_level = octree.levels[octree.nLevels]
    alpha = formulation === :cfie ? cfie_alpha : 0.0
    mfie_scale = formulation === :cfie ? (1.0 - alpha) : inv(eta0)
    P = Vector{CVec3}(undef, npts)
    for box in leaf_level.boxes
        r_c = box.center
        for n_perm in box.bf_range
            m = octree.perm[n_perm]
            fill!(P, zero(CVec3))
            for t in (rwg.tplus[m], rwg.tminus[m])
                A = triangle_area(mesh, t)
                pts = tri_quad_points(mesh, t, xi)
                normal = normals[t]
                for qq in 1:Nq
                    rp = pts[qq]
                    tangential = cross(eval_rwg(rwg, m, rp, t), normal) *
                                 (wq[qq] * 2 * A)
                    dr = rp - r_c
                    @inbounds for q in 1:npts
                        kh = Vec3(sampling.khat[1, q], sampling.khat[2, q],
                                  sampling.khat[3, q])
                        P[q] += exp(im * k * dot(kh, dr)) * tangential
                    end
                end
            end
            @inbounds for q in 1:npts
                kh = Vec3(sampling.khat[1, q], sampling.khat[2, q],
                          sampling.khat[3, q])
                Q = cross(P[q], kh)
                for c in 1:3
                    rx[c, q, m] = alpha * bf_patterns[c, q, m] +
                                  mfie_scale * Q[c]
                end
                rx[4, q, m] = alpha * bf_patterns[4, q, m]
            end
        end
    end
    all(isfinite, rx) ||
        throw(OverflowError("MLFMA receive patterns are non-finite"))
    return rx
end

# ─── Near-field sparse matrix ───────────────────────────────────

"""
    assemble_mlfma_nearfield(octree, mesh, rwg, k; kwargs...)

Assemble the near-field (neighbor interaction) sparse matrix for MLFMA.
Only computes entries for BF pairs in neighboring leaf boxes.
Returns a CSC sparse matrix in original BF ordering, assembled directly in
column-major order without a triplet intermediate.
The exact entry count and raw CSC payload are capped before the EFIE
cache or output arrays are allocated.
"""
function assemble_mlfma_nearfield(octree::Octree, mesh::TriMesh, rwg::RWGData, k::Float64;
                                   quad_order::Int=3,
                                   eta0::Float64=376.730313668,
                                   max_nearfield_entries::Int=
                                       _DEFAULT_MAX_MLFMA_NEARFIELD_ENTRIES,
                                   max_nearfield_bytes::Int=
                                       _default_max_dense_payload_bytes(),
                                   max_cache_bytes::Integer=
                                       _default_max_dense_payload_bytes(),
                                   max_adjacency_pairs::Integer=
                                       _DEFAULT_MAX_EFIE_ADJACENCY_PAIRS,
                                   formulation::Symbol=:efie,
                                   cfie_alpha::Real=_DEFAULT_CFIE_ALPHA,
                                   near_quad_order::Int=7,
                                   singular_quad_points::Int=8)
    _validate_mesh_rwg_pair(mesh, rwg)
    _validated_pec_formulation(formulation)
    N = rwg.nedges
    entry_count = _validate_mlfma_nearfield_resources(
        octree, max_nearfield_entries, max_nearfield_bytes,
        "assemble_mlfma_nearfield")
    cache = if formulation === :efie
        _build_efie_cache(
            mesh, rwg, k;
            quad_order=quad_order,
            eta0=eta0,
            max_cache_bytes=max_cache_bytes,
            max_adjacency_pairs=max_adjacency_pairs)
    elseif formulation === :mfie
        _build_mfie_cache(
            mesh, rwg, k;
            quad_order=quad_order,
            near_quad_order=near_quad_order,
            singular_quad_points=singular_quad_points,
            max_cache_bytes=max_cache_bytes)
    else
        _build_cfie_cache(
            mesh, rwg, k;
            alpha=cfie_alpha,
            eta0=eta0,
            quad_order=quad_order,
            near_quad_order=near_quad_order,
            singular_quad_points=singular_quad_points,
            max_cache_bytes=max_cache_bytes,
            max_adjacency_pairs=max_adjacency_pairs)
    end
    leaf_level = octree.levels[octree.nLevels]

    # Direct column-major CSC assembly — no triplet intermediate. Neighbor
    # lists are symmetric (boxes within ±1 ijk), so column n ∈ box B receives
    # exactly the basis functions of B's neighbor boxes; per-column counts are
    # box sums, and the fill pass writes each column's segment contiguously.
    colptr = Vector{Int}(undef, N + 1)
    colptr[1] = 1
    @inbounds for box in leaf_level.boxes
        column_entries = 0
        for nbr_id in box.neighbors
            column_entries += length(leaf_level.boxes[nbr_id].bf_range)
        end
        for n_perm in box.bf_range
            colptr[octree.perm[n_perm] + 1] = column_entries
        end
    end
    @inbounds for column in 1:N
        colptr[column + 1] += colptr[column]
    end
    colptr[N + 1] - 1 == entry_count ||
        error("MLFMA near-field column counts disagree with the entry-count estimate")
    rowval = Vector{Int}(undef, entry_count)
    nzval = Vector{ComplexF64}(undef, entry_count)
    cursor = copy(colptr)

    if cache isa EFIEApplyCache
        for box in leaf_level.boxes
            for n_perm in box.bf_range
                n = octree.perm[n_perm]
                position = cursor[n]
                for nbr_id in box.neighbors
                    nbr_box = leaf_level.boxes[nbr_id]
                    # Emit Z[m, n] for m ∈ nbr_box into column n
                    for m_perm in nbr_box.bf_range
                        m = octree.perm[m_perm]
                        rowval[position] = m
                        nzval[position] = _efie_entry(cache, m, n)
                        position += 1
                    end
                end
                cursor[n] = position
            end
        end
    else
        # MFIE/CFIE: fill each (neighbor box, box) block at once so every
        # triangle-pair block is evaluated once per box pair. Columns receive
        # the same neighbor-box order as the EFIE path.
        for box in leaf_level.boxes
            columns = [octree.perm[n_perm] for n_perm in box.bf_range]
            for nbr_id in box.neighbors
                rows = [octree.perm[m_perm]
                        for m_perm in leaf_level.boxes[nbr_id].bf_range]
                block = Matrix{ComplexF64}(undef, length(rows), length(columns))
                _fill_dense_block_batched!(block, cache, rows, columns)
                for (jj, n) in enumerate(columns)
                    position = cursor[n]
                    for (ii, m) in enumerate(rows)
                        rowval[position] = m
                        nzval[position] = block[ii, jj]
                        position += 1
                    end
                    cursor[n] = position
                end
            end
        end
    end
    view(cursor, 1:N) == view(colptr, 2:N + 1) ||
        error("MLFMA near-field fill did not match the computed column counts")
    _sort_nearfield_csc_columns!(colptr, rowval, nzval)

    return SparseMatrixCSC{ComplexF64,Int}(N, N, colptr, rowval, nzval)
end

"""
    _normalized_legendre_m_all(l_max, m, x)

Compute the normalized associated Legendre functions
`P̄_l^m(x) = sqrt((2l+1)/2 · (l-m)!/(l+m)!) · P_l^m(x)` for `l = m, …, l_max`
via a stable normalized recurrence. Unlike forming the unnormalized `P_l^m`
and the factorial ratio separately (which overflow/underflow to NaN around
`l ≈ 90`), the normalized values stay O(1) for all `l`, so the MLFMA θ filter
is well-defined at coarse levels (large boxes ⇒ large `L`). Sign conventions
are irrelevant here because the filter only uses the product `P̄_l^m(x_i)·P̄_l^m(x_j)`.
"""
function _normalized_legendre_m_all(l_max::Int, m::Int, x::Float64)
    m >= 0 || error("m must be non-negative")
    l_max >= m || error("l_max must be >= m")

    P = Vector{Float64}(undef, l_max - m + 1)

    # Seed P̄_m^m from P̄_0^0 = sqrt(1/2):
    #   P̄_k^k = sqrt((2k+1)/(2k)) · sqrt(1-x²) · P̄_{k-1}^{k-1}
    s = sqrt(max(1.0 - x * x, 0.0))
    pmm = sqrt(0.5)
    for k in 1:m
        pmm *= sqrt((2k + 1) / (2k)) * s
    end
    P[1] = pmm
    l_max == m && return P

    # P̄_{m+1}^m = x · sqrt(2m+3) · P̄_m^m
    P[2] = x * sqrt(2m + 3) * pmm

    # P̄_l^m = a x P̄_{l-1}^m - b P̄_{l-2}^m
    for l in (m + 2):l_max
        a = sqrt((2l + 1) * (2l - 1) / ((l - m) * (l + m)))
        b = sqrt((2l + 1) * (l + m - 1) * (l - m - 1) / ((2l - 3) * (l - m) * (l + m)))
        P[l - m + 1] = a * x * P[l - m] - b * P[l - m - 1]
    end

    return P
end

"""
    _build_theta_filter_m(src_samp, tgt_samp, L_trunc, m)

Build the θ spectral filter matrix for azimuthal mode m.
Uses associated Legendre functions P_l^m for proper band-limiting of mode m.

    Ft_m[i,j] = wθ_j * Σ_{l=m}^{L_trunc} (2l+1)/2 * [(l-m)!/(l+m)!] * P_l^m(x_i) * P_l^m(x_j)

For m=0, this reduces to the standard Legendre filter.
"""
function _build_theta_filter_m(src_samp::SphereSampling, tgt_samp::SphereSampling,
                                L_trunc::Int, m::Int)
    nθs = src_samp.ntheta
    nθt = tgt_samp.ntheta

    src_gl_nodes, src_gl_weights = gauss_legendre(nθs)
    tgt_gl_nodes, _ = gauss_legendre(nθt)

    # Use normalized associated Legendre functions P̄_l^m, which absorb the
    # (2l+1)/2 · (l-m)!/(l+m)! weight: the filter weight is then simply
    # Σ_l P̄_l^m(x_i)·P̄_l^m(x_j). This avoids the separate huge-P_l^m /
    # tiny-factorial product that overflows to NaN for L ≳ 90 (coarse levels).
    F = zeros(Float64, nθt, nθs)
    for j in 1:nθs
        xj = src_gl_nodes[j]
        wj = src_gl_weights[j]
        Pj = _normalized_legendre_m_all(L_trunc, m, xj)
        for i in 1:nθt
            xi = tgt_gl_nodes[i]
            Pi = _normalized_legendre_m_all(L_trunc, m, xi)
            val = 0.0
            for l in m:L_trunc
                idx = l - m + 1
                val += Pi[idx] * Pj[idx]
            end
            F[i, j] = wj * val
        end
    end
    return F
end

"""
    _build_disagg_filters_all_m(parent_samp, child_samp, L_child)

Build per-m θ filter matrices for disaggregation.
Returns a Vector{Matrix{Float64}} indexed by m+1 (m = 0, ..., M_child),
each of size (nθ_child × nθ_parent).
"""
function _build_disagg_filters_all_m(parent_samp::SphereSampling,
                                      child_samp::SphereSampling,
                                      L_child::Int)
    M_child = div(child_samp.nphi, 2)
    M_eff = min(M_child, L_child)  # can't have m > L_child

    filters = Vector{Matrix{Float64}}(undef, M_eff + 1)
    for m in 0:M_eff
        filters[m + 1] = _build_theta_filter_m(parent_samp, child_samp, L_child, m)
    end
    return filters
end

"""
Apply disaggregation spectral filter using per-m θ filters.
Decomposes data into φ Fourier modes, applies P_l^m band-limiting for each m,
then reconstructs at child φ points. Correctly handles all m modes.

data: (4, npts_parent) → result: (4, npts_child)
"""
function _apply_disagg_filter(data::Matrix{ComplexF64},
                               filters_m::Vector{Matrix{Float64}},
                               parent_samp::SphereSampling,
                               child_samp::SphereSampling)
    nθp, nφp = parent_samp.ntheta, parent_samp.nphi
    nθc, nφc = child_samp.ntheta, child_samp.nphi
    M_eff = length(filters_m) - 1  # max m index

    # φ values (uniform grid with half-sample offset)
    parent_phi = [(j - 0.5) * 2π / nφp for j in 1:nφp]
    child_phi  = [(j - 0.5) * 2π / nφc for j in 1:nφc]

    # Step 1: DFT analysis in φ at parent sampling
    # For each θ_s and component c, compute Fourier coefficients a_m, b_m
    # a_0 = (1/nφ) Σ_j f(φ_j)
    # a_m = (2/nφ) Σ_j f(φ_j) cos(mφ_j)  for m > 0
    # b_m = (2/nφ) Σ_j f(φ_j) sin(mφ_j)  for m > 0
    a_coeff = zeros(ComplexF64, 4, nθp, M_eff + 1)  # a_m[c, θ, m+1]
    b_coeff = zeros(ComplexF64, 4, nθp, M_eff + 1)  # b_m[c, θ, m+1]

    for it in 1:nθp
        for ip in 1:nφp
            q = (it - 1) * nφp + ip
            φ = parent_phi[ip]
            @inbounds for c in 1:4
                dval = data[c, q]
                a_coeff[c, it, 1] += dval  # m=0
                for m in 1:M_eff
                    a_coeff[c, it, m + 1] += dval * cos(m * φ)
                    b_coeff[c, it, m + 1] += dval * sin(m * φ)
                end
            end
        end
        # Normalize
        @inbounds for c in 1:4
            a_coeff[c, it, 1] /= nφp
            for m in 1:M_eff
                a_coeff[c, it, m + 1] *= 2.0 / nφp
                b_coeff[c, it, m + 1] *= 2.0 / nφp
            end
        end
    end

    # Step 2: Apply per-m θ filters
    a_out = zeros(ComplexF64, 4, nθc, M_eff + 1)
    b_out = zeros(ComplexF64, 4, nθc, M_eff + 1)

    for m in 0:M_eff
        Ft = filters_m[m + 1]  # (nθc, nθp)
        for it_t in 1:nθc
            @inbounds for c in 1:4
                va = zero(ComplexF64)
                vb = zero(ComplexF64)
                for it_s in 1:nθp
                    w = Ft[it_t, it_s]
                    va += w * a_coeff[c, it_s, m + 1]
                    if m > 0
                        vb += w * b_coeff[c, it_s, m + 1]
                    end
                end
                a_out[c, it_t, m + 1] = va
                b_out[c, it_t, m + 1] = vb
            end
        end
    end

    # Step 3: IDFT synthesis at child φ points
    result = zeros(ComplexF64, 4, nθc * nφc)
    for it in 1:nθc
        for ip in 1:nφc
            q = (it - 1) * nφc + ip
            φ = child_phi[ip]
            @inbounds for c in 1:4
                val = a_out[c, it, 1]  # m=0
                for m in 1:M_eff
                    val += a_out[c, it, m + 1] * cos(m * φ) +
                           b_out[c, it, m + 1] * sin(m * φ)
                end
                result[c, q] = val
            end
        end
    end

    return result
end

"""
Pre-allocated scratch arrays for `_apply_disagg_filter!`, sized for a
specific parent↔child level transition.
"""
struct DisaggFilterScratch
    a_coeff::Array{ComplexF64,3}   # (4, nθ_parent, M_eff+1)
    b_coeff::Array{ComplexF64,3}   # (4, nθ_parent, M_eff+1)
    a_out::Array{ComplexF64,3}     # (4, nθ_child,  M_eff+1)
    b_out::Array{ComplexF64,3}     # (4, nθ_child,  M_eff+1)
    parent_phi::Vector{Float64}    # uniform φ grid at parent sampling
    child_phi::Vector{Float64}     # uniform φ grid at child sampling
end

function DisaggFilterScratch(parent_samp::SphereSampling,
                              child_samp::SphereSampling,
                              M_eff::Int)
    nθp, nφp = parent_samp.ntheta, parent_samp.nphi
    nθc, nφc = child_samp.ntheta, child_samp.nphi
    return DisaggFilterScratch(
        zeros(ComplexF64, 4, nθp, M_eff + 1),
        zeros(ComplexF64, 4, nθp, M_eff + 1),
        zeros(ComplexF64, 4, nθc, M_eff + 1),
        zeros(ComplexF64, 4, nθc, M_eff + 1),
        [(j - 0.5) * 2π / nφp for j in 1:nφp],
        [(j - 0.5) * 2π / nφc for j in 1:nφc],
    )
end

"""
In-place variant of `_apply_disagg_filter` that writes into pre-allocated
`result` (4, nθc*nφc) and uses `scratch` buffers to avoid heap allocations.
"""
function _apply_disagg_filter!(result::Matrix{ComplexF64},
                                data::Matrix{ComplexF64},
                                filters_m::Vector{Matrix{Float64}},
                                parent_samp::SphereSampling,
                                child_samp::SphereSampling,
                                scratch::DisaggFilterScratch)
    nθp, nφp = parent_samp.ntheta, parent_samp.nphi
    nθc, nφc = child_samp.ntheta, child_samp.nphi
    M_eff = length(filters_m) - 1

    a_coeff = scratch.a_coeff
    b_coeff = scratch.b_coeff
    a_out   = scratch.a_out
    b_out   = scratch.b_out

    fill!(a_coeff, zero(ComplexF64))
    fill!(b_coeff, zero(ComplexF64))
    fill!(a_out, zero(ComplexF64))
    fill!(b_out, zero(ComplexF64))
    fill!(result, zero(ComplexF64))

    # Step 1: DFT analysis in φ at parent sampling
    for it in 1:nθp
        for ip in 1:nφp
            q = (it - 1) * nφp + ip
            φ = scratch.parent_phi[ip]
            @inbounds for c in 1:4
                dval = data[c, q]
                a_coeff[c, it, 1] += dval
                for m in 1:M_eff
                    a_coeff[c, it, m + 1] += dval * cos(m * φ)
                    b_coeff[c, it, m + 1] += dval * sin(m * φ)
                end
            end
        end
        @inbounds for c in 1:4
            a_coeff[c, it, 1] /= nφp
            for m in 1:M_eff
                a_coeff[c, it, m + 1] *= 2.0 / nφp
                b_coeff[c, it, m + 1] *= 2.0 / nφp
            end
        end
    end

    # Step 2: Apply per-m θ filters
    for m in 0:M_eff
        Ft = filters_m[m + 1]
        for it_t in 1:nθc
            @inbounds for c in 1:4
                va = zero(ComplexF64)
                vb = zero(ComplexF64)
                for it_s in 1:nθp
                    w = Ft[it_t, it_s]
                    va += w * a_coeff[c, it_s, m + 1]
                    if m > 0
                        vb += w * b_coeff[c, it_s, m + 1]
                    end
                end
                a_out[c, it_t, m + 1] = va
                b_out[c, it_t, m + 1] = vb
            end
        end
    end

    # Step 3: IDFT synthesis at child φ points
    for it in 1:nθc
        for ip in 1:nφc
            q = (it - 1) * nφc + ip
            φ = scratch.child_phi[ip]
            @inbounds for c in 1:4
                val = a_out[c, it, 1]
                for m in 1:M_eff
                    val += a_out[c, it, m + 1] * cos(m * φ) +
                           b_out[c, it, m + 1] * sin(m * φ)
                end
                result[c, q] = val
            end
        end
    end

    return result
end

"""
Adjoint of `_apply_disagg_filter!`.

The forward filter maps data from `parent_samp` to `child_samp`. This routine
maps a cotangent on the child grid back to the parent grid by reversing the
Fourier synthesis, per-mode theta filtering, and Fourier analysis steps.
"""
function _apply_disagg_filter_adjoint!(result::Matrix{ComplexF64},
                                       data::Matrix{ComplexF64},
                                       filters_m::Vector{Matrix{Float64}},
                                       parent_samp::SphereSampling,
                                       child_samp::SphereSampling,
                                       scratch::DisaggFilterScratch)
    nθp, nφp = parent_samp.ntheta, parent_samp.nphi
    nθc, nφc = child_samp.ntheta, child_samp.nphi
    M_eff = length(filters_m) - 1

    a_coeff = scratch.a_coeff
    b_coeff = scratch.b_coeff
    a_out   = scratch.a_out
    b_out   = scratch.b_out

    fill!(a_coeff, zero(ComplexF64))
    fill!(b_coeff, zero(ComplexF64))
    fill!(a_out, zero(ComplexF64))
    fill!(b_out, zero(ComplexF64))
    fill!(result, zero(ComplexF64))

    # Reverse of IDFT synthesis at child phi points.
    for it in 1:nθc
        for ip in 1:nφc
            q = (it - 1) * nφc + ip
            φ = scratch.child_phi[ip]
            @inbounds for c in 1:4
                dval = data[c, q]
                a_out[c, it, 1] += dval
                for m in 1:M_eff
                    a_out[c, it, m + 1] += dval * cos(m * φ)
                    b_out[c, it, m + 1] += dval * sin(m * φ)
                end
            end
        end
    end

    # Reverse of per-m theta filtering.
    for m in 0:M_eff
        Ft = filters_m[m + 1]
        for it_p in 1:nθp
            @inbounds for c in 1:4
                va = zero(ComplexF64)
                vb = zero(ComplexF64)
                for it_c in 1:nθc
                    w = Ft[it_c, it_p]
                    va += w * a_out[c, it_c, m + 1]
                    if m > 0
                        vb += w * b_out[c, it_c, m + 1]
                    end
                end
                a_coeff[c, it_p, m + 1] = va
                b_coeff[c, it_p, m + 1] = vb
            end
        end
    end

    # Reverse of DFT analysis at parent phi points.
    for it in 1:nθp
        for ip in 1:nφp
            q = (it - 1) * nφp + ip
            φ = scratch.parent_phi[ip]
            @inbounds for c in 1:4
                val = a_coeff[c, it, 1] / nφp
                for m in 1:M_eff
                    val += (2.0 / nφp) *
                           (a_coeff[c, it, m + 1] * cos(m * φ) +
                            b_coeff[c, it, m + 1] * sin(m * φ))
                end
                result[c, q] = val
            end
        end
    end

    return result
end

# ─── Workspace structs for allocation-free mul! ────────────────

"""
Pre-allocated workspace for MLFMA `mul!`, eliminating per-call heap
allocations. Created once by `build_mlfma_operator` and reused in every
matvec. Forward and adjoint access is serialized so one operator can be
shared safely across threads.
"""
mutable struct MLFMAWorkspace
    # agg[idx][box] = (4, npts) buffer, idx = 1..nL-1 → octree level idx+1
    agg::Vector{Vector{Matrix{ComplexF64}}}
    # incoming[idx][box] = (4, npts) buffer, same indexing
    incoming::Vector{Vector{Matrix{ComplexF64}}}
    # Per-level-transition scratch for _apply_disagg_filter! (aggregation direction)
    agg_disagg_scratch::Vector{DisaggFilterScratch}
    # Per-level-transition scratch for _apply_disagg_filter! (disaggregation direction)
    disagg_disagg_scratch::Vector{DisaggFilterScratch}
    # Per-level-transition scratch: interpolation result (4, parent_npts) for aggregation
    interp_result::Vector{Matrix{ComplexF64}}
    # Per-level-transition scratch: shifted copy (4, parent_npts) for disaggregation
    shifted_buf::Vector{Matrix{ComplexF64}}
    # Per-level-transition scratch: filter result (4, child_npts) for disaggregation
    filter_result::Vector{Matrix{ComplexF64}}
    # Input snapshot used only when x and y overlap.
    input_copy::Vector{ComplexF64}
    # Lazily sized unscaled-product buffer, also used by scalar indexing.
    entry_output::Vector{ComplexF64}
    # Reused cancellation markers keep the ordinary matvec allocation-free.
    exact_rows::BitVector
    # Forward and adjoint matvecs reuse every buffer above.
    work_lock::ReentrantLock
end

MLFMAWorkspace(
    agg::Vector{Vector{Matrix{ComplexF64}}},
    incoming::Vector{Vector{Matrix{ComplexF64}}},
    agg_disagg_scratch::Vector{DisaggFilterScratch},
    disagg_disagg_scratch::Vector{DisaggFilterScratch},
    interp_result::Vector{Matrix{ComplexF64}},
    shifted_buf::Vector{Matrix{ComplexF64}},
    filter_result::Vector{Matrix{ComplexF64}},
    input_copy::Vector{ComplexF64},
) = MLFMAWorkspace(
    agg, incoming, agg_disagg_scratch, disagg_disagg_scratch,
    interp_result, shifted_buf, filter_result, input_copy,
    ComplexF64[], falses(length(input_copy)), ReentrantLock(),
)

MLFMAWorkspace(
    agg::Vector{Vector{Matrix{ComplexF64}}},
    incoming::Vector{Vector{Matrix{ComplexF64}}},
    agg_disagg_scratch::Vector{DisaggFilterScratch},
    disagg_disagg_scratch::Vector{DisaggFilterScratch},
    interp_result::Vector{Matrix{ComplexF64}},
    shifted_buf::Vector{Matrix{ComplexF64}},
    filter_result::Vector{Matrix{ComplexF64}},
    input_copy::Vector{ComplexF64},
    work_lock::ReentrantLock,
) = MLFMAWorkspace(
    agg, incoming, agg_disagg_scratch, disagg_disagg_scratch,
    interp_result, shifted_buf, filter_result, input_copy,
    ComplexF64[], falses(length(input_copy)), work_lock,
)

function _build_mlfma_workspace(octree::Octree,
                                 samplings::Vector{SphereSampling},
                                 agg_filters::Vector{Vector{Matrix{Float64}}},
                                 disagg_filters::Vector{Vector{Matrix{Float64}}})
    nL = octree.nLevels

    # Pre-allocate agg and incoming with correct sizes per level
    agg = Vector{Vector{Matrix{ComplexF64}}}(undef, nL - 1)
    incoming = Vector{Vector{Matrix{ComplexF64}}}(undef, nL - 1)
    for idx in 1:(nL - 1)
        level = idx + 1  # octree level
        nboxes = length(octree.levels[level].boxes)
        npts = samplings[idx].npts
        agg[idx] = [zeros(ComplexF64, 4, npts) for _ in 1:nboxes]
        incoming[idx] = [zeros(ComplexF64, 4, npts) for _ in 1:nboxes]
    end

    # Per-level-transition scratch for disagg filters
    n_transitions = max(nL - 2, 0)  # number of level transitions (levels 2..nL-1)
    agg_disagg_scratch = Vector{DisaggFilterScratch}(undef, n_transitions)
    disagg_disagg_scratch = Vector{DisaggFilterScratch}(undef, n_transitions)
    interp_result_vec = Vector{Matrix{ComplexF64}}(undef, n_transitions)
    shifted_buf_vec = Vector{Matrix{ComplexF64}}(undef, n_transitions)
    filter_result_vec = Vector{Matrix{ComplexF64}}(undef, n_transitions)

    for i in 1:n_transitions
        # interp_idx = i corresponds to l-1 where l goes from 2 to nL-1
        # child_samp = samplings[i+1], parent_samp = samplings[i]
        child_samp = samplings[i + 1]
        parent_samp = samplings[i]

        # Aggregation filters: child→parent
        if i <= length(agg_filters)
            M_eff_agg = length(agg_filters[i]) - 1
        else
            M_eff_agg = 0
        end
        agg_disagg_scratch[i] = DisaggFilterScratch(child_samp, parent_samp, M_eff_agg)

        # Disaggregation filters: parent→child
        if i <= length(disagg_filters)
            M_eff_disagg = length(disagg_filters[i]) - 1
        else
            M_eff_disagg = 0
        end
        disagg_disagg_scratch[i] = DisaggFilterScratch(parent_samp, child_samp, M_eff_disagg)

        # Interpolation result: (4, parent_npts) for aggregation
        interp_result_vec[i] = zeros(ComplexF64, 4, parent_samp.npts)
        # Shifted buffer: (4, parent_npts) for disaggregation
        shifted_buf_vec[i] = zeros(ComplexF64, 4, parent_samp.npts)
        # Filter result: (4, child_npts) for disaggregation
        filter_result_vec[i] = zeros(ComplexF64, 4, child_samp.npts)
    end

    return MLFMAWorkspace(agg, incoming,
                           agg_disagg_scratch, disagg_disagg_scratch,
                           interp_result_vec, shifted_buf_vec, filter_result_vec,
                           zeros(ComplexF64, length(octree.perm)))
end

# ─── MLFMAOperator ──────────────────────────────────────────────

struct MLFMAOperator <: AbstractMatrix{ComplexF64}
    octree::Octree
    Z_near::SparseMatrixCSC{ComplexF64,Int}
    k::Float64
    eta0::Float64
    prefactor::ComplexF64
    samplings::Vector{SphereSampling}        # indexed by level (2:nLevels), so samplings[l-1]
    trans_factors::Vector{Dict{NTuple{3,Int}, Vector{ComplexF64}}}  # indexed same
    trans_plans::Vector{TranslationPlan}     # flattened per-level translation schedule, indexed same
    bf_patterns::Array{ComplexF64,3}         # (4, npts_leaf, N)
    interp_theta::Vector{Matrix{Float64}}    # aggregation: Lagrange interp child→parent (θ) [unused, kept for compat]
    interp_phi::Vector{Matrix{Float64}}      # aggregation: Lagrange interp child→parent (φ) [unused, kept for compat]
    agg_filters::Vector{Vector{Matrix{Float64}}}    # aggregation: per-m θ filters [level][m+1]
    disagg_filters::Vector{Vector{Matrix{Float64}}}  # disaggregation: per-m θ filters [level][m+1]
    N::Int
    workspace::MLFMAWorkspace               # pre-allocated buffers for mul!
    max_matvec_scratch_bytes::Int
    max_exact_combine_work::Int
    rx_patterns::Array{ComplexF64,3}         # (4, npts_leaf, N) leaf receive patterns; the EFIE shares bf_patterns
    formulation::Symbol                      # :efie, :mfie, or :cfie
end

# EFIE layout without explicit receive patterns: the operator receives with
# its radiation patterns.
MLFMAOperator(
    octree::Octree,
    Z_near::SparseMatrixCSC{ComplexF64,Int},
    k::Float64,
    eta0::Float64,
    prefactor::ComplexF64,
    samplings::Vector{SphereSampling},
    trans_factors::Vector{Dict{NTuple{3,Int},Vector{ComplexF64}}},
    trans_plans::Vector{TranslationPlan},
    bf_patterns::Array{ComplexF64,3},
    interp_theta::Vector{Matrix{Float64}},
    interp_phi::Vector{Matrix{Float64}},
    agg_filters::Vector{Vector{Matrix{Float64}}},
    disagg_filters::Vector{Vector{Matrix{Float64}}},
    N::Int,
    workspace::MLFMAWorkspace,
    max_matvec_scratch_bytes::Int,
    max_exact_combine_work::Int,
) = MLFMAOperator(
    octree, Z_near, k, eta0, prefactor, samplings, trans_factors,
    trans_plans, bf_patterns, interp_theta, interp_phi, agg_filters,
    disagg_filters, N, workspace, max_matvec_scratch_bytes,
    max_exact_combine_work, bf_patterns, :efie,
)

# Preserve the public positional constructor that existed before the bounded
# exceptional-matvec resource controls became fields on the operator.
MLFMAOperator(
    octree::Octree,
    Z_near::SparseMatrixCSC{ComplexF64,Int},
    k::Float64,
    eta0::Float64,
    prefactor::ComplexF64,
    samplings::Vector{SphereSampling},
    trans_factors::Vector{Dict{NTuple{3,Int},Vector{ComplexF64}}},
    trans_plans::Vector{TranslationPlan},
    bf_patterns::Array{ComplexF64,3},
    interp_theta::Vector{Matrix{Float64}},
    interp_phi::Vector{Matrix{Float64}},
    agg_filters::Vector{Vector{Matrix{Float64}}},
    disagg_filters::Vector{Vector{Matrix{Float64}}},
    N::Int,
    workspace::MLFMAWorkspace,
) = MLFMAOperator(
    octree, Z_near, k, eta0, prefactor, samplings, trans_factors,
    trans_plans, bf_patterns, interp_theta, interp_phi, agg_filters,
    disagg_filters, N, workspace,
    _DEFAULT_MAX_MLFMA_MATVEC_SCRATCH_BYTES,
    _DEFAULT_MAX_MLFMA_EXACT_COMBINE_WORK,
)

struct MLFMAAdjointOperator <: AbstractMatrix{ComplexF64}
    op::MLFMAOperator
end

Base.size(A::MLFMAOperator) = (A.N, A.N)
Base.eltype(::MLFMAOperator) = ComplexF64
Base.size(A::MLFMAAdjointOperator) = size(A.op)
Base.eltype(::MLFMAAdjointOperator) = ComplexF64
Base.adjoint(A::MLFMAOperator) = MLFMAAdjointOperator(A)
Base.adjoint(A::MLFMAAdjointOperator) = A.op

function Base.getindex(A::MLFMAOperator, i::Int, j::Int)
    checkbounds(A, i, j)
    ws = A.workspace
    lock(ws.work_lock)
    try
        length(ws.entry_output) == A.N || resize!(ws.entry_output, A.N)
        fill!(ws.input_copy, zero(ComplexF64))
        ws.input_copy[j] = one(ComplexF64)
        _mlfma_forward_mul!(
            ws.entry_output, A, ws.input_copy,
            one(ComplexF64), zero(ComplexF64))
        return ws.entry_output[i]
    finally
        unlock(ws.work_lock)
    end
end

function Base.getindex(A::MLFMAAdjointOperator, i::Int, j::Int)
    checkbounds(A, i, j)
    return conj(A.op[j, i])
end

"""
    build_mlfma_operator(mesh, rwg, k; kwargs...)

Build an MLFMA operator for the PEC EFIE (default), MFIE, or CFIE system.
The MFIE and CFIE use the same octree, translations, and radiation
(aggregation) patterns as the EFIE; only the leaf receive patterns and the
near-field entries change (see [`assemble_Z_pec`](@ref)). They require a
closed surface and store a second leaf-pattern array.

# Arguments
- `leaf_lambda=0.25`: leaf box edge length in wavelengths
- `quad_order=3`: surface quadrature order
- `precision=3`: translation truncation precision parameter
- `eta0=376.730313668`: free-space impedance
- `max_sampling_points=2_100_000`: per-level spherical-grid resource limit
- `max_setup_bytes=Sys.free_memory()`: estimated octree and MLFMA setup-storage limit
- `max_nearfield_entries=50_000_000`: exact near-field entry-count limit
- `max_nearfield_bytes=Sys.free_memory()`: raw near-field CSC-payload limit
- `max_adjacency_pairs=20_000_000`: triangle-adjacency pair-record limit
- `max_translation_terms=50_000_000`: per-offset Legendre work limit
- `max_matvec_scratch_bytes=536_870_912`: exponent-band scratch limit
- `max_exact_combine_work=2_000_000`: exact exponent-band and cancelled-row
  linearity-recovery work limit
- `verbose=false`: print progress
- `formulation=:efie`: `:efie`, `:mfie`, or `:cfie`
- `cfie_alpha=0.5`: CFIE weight `α` in `α Z^E + (1-α) η Z^M`
- `near_quad_order=7`, `singular_quad_points=8`: MFIE near-field rules
"""
function build_mlfma_operator(mesh::TriMesh, rwg::RWGData, k::Float64;
                               leaf_lambda::Float64=0.25,
                               quad_order::Int=3,
                               precision::Int=3,
                               eta0::Float64=376.730313668,
                               max_sampling_points::Int=
                                   _DEFAULT_MAX_SPHERE_SAMPLING_POINTS,
                               max_setup_bytes::Int=
                                   _default_max_dense_payload_bytes(),
                               max_nearfield_entries::Int=
                                   _DEFAULT_MAX_MLFMA_NEARFIELD_ENTRIES,
                               max_nearfield_bytes::Int=
                                   _default_max_dense_payload_bytes(),
                               max_adjacency_pairs::Int=
                                   _DEFAULT_MAX_EFIE_ADJACENCY_PAIRS,
                               max_translation_terms::Int=
                                   _DEFAULT_MAX_MLFMA_TRANSLATION_TERMS,
                               max_matvec_scratch_bytes::Int=
                                   _DEFAULT_MAX_MLFMA_MATVEC_SCRATCH_BYTES,
                               max_exact_combine_work::Int=
                                   _DEFAULT_MAX_MLFMA_EXACT_COMBINE_WORK,
                               verbose::Bool=false,
                               formulation::Symbol=:efie,
                               cfie_alpha::Real=_DEFAULT_CFIE_ALPHA,
                               near_quad_order::Int=7,
                               singular_quad_points::Int=8)
    _validate_mesh_rwg_pair(mesh, rwg)
    _validated_pec_formulation(formulation)
    alpha_value = formulation === :cfie ?
        _validated_cfie_alpha(cfie_alpha) : _DEFAULT_CFIE_ALPHA
    formulation === :efie || _closed_surface_triangle_bases(mesh, rwg)
    leaf_edge = _validated_octree_leaf_edge(k, leaf_lambda)
    precision >= 1 ||
        throw(ArgumentError(
            "build_mlfma_operator: precision must be at least 1, got $precision"))
    isfinite(eta0) && eta0 > 0.0 ||
        throw(ArgumentError(
            "build_mlfma_operator: eta0 must be finite and positive, got $eta0"))
    max_sampling_points >= 1 ||
        throw(ArgumentError(
            "build_mlfma_operator: max_sampling_points must be positive, got $max_sampling_points"))
    max_setup_bytes >= 1 ||
        throw(ArgumentError(
            "build_mlfma_operator: max_setup_bytes must be positive, got $max_setup_bytes"))
    max_nearfield_entries >= 1 ||
        throw(ArgumentError(
            "build_mlfma_operator: max_nearfield_entries must be positive, got $max_nearfield_entries"))
    max_nearfield_bytes >= 1 ||
        throw(ArgumentError(
            "build_mlfma_operator: max_nearfield_bytes must be positive, got $max_nearfield_bytes"))
    max_adjacency_pairs >= 0 ||
        throw(ArgumentError(
            "build_mlfma_operator: max_adjacency_pairs must be nonnegative, got $max_adjacency_pairs"))
    max_translation_terms >= 1 ||
        throw(ArgumentError(
            "build_mlfma_operator: max_translation_terms must be positive, got $max_translation_terms"))
    max_matvec_scratch_bytes >= 1 ||
        throw(ArgumentError(
            "build_mlfma_operator: max_matvec_scratch_bytes must be positive, got $max_matvec_scratch_bytes"))
    max_exact_combine_work >= 1 ||
        throw(ArgumentError(
            "build_mlfma_operator: max_exact_combine_work must be positive, got $max_exact_combine_work"))

    # Reject an impossible precision request before constructing the tree or
    # assembling any matrix. Coarser levels are checked after tree creation.
    leaf_order = truncation_order(leaf_edge, k; precision=precision)
    _validated_sphere_sampling_dimensions(
        leaf_order, max_sampling_points)

    N = rwg.nedges
    center_bytes = _checked_array_payload_bytes(
        Vec3, N; label="MLFMA basis-function centers")
    center_bytes <= max_setup_bytes ||
        throw(ArgumentError(
            "build_mlfma_operator: basis-function centers require " *
            "$center_bytes raw bytes, exceeding " *
            "max_setup_bytes=$max_setup_bytes"))
    centers = rwg_centers(mesh, rwg)

    # 1. Build octree
    verbose && print("  MLFMA: Building octree... ")
    t0 = time()
    octree = build_octree(
        centers, k;
        leaf_lambda=leaf_lambda,
        max_storage_bytes=max_setup_bytes)
    verbose && println("$(round(time()-t0, digits=2))s, $(octree.nLevels) levels, " *
                       "$(length(octree.levels[octree.nLevels].boxes)) leaf boxes")

    # 2. Determine every sampling order and reject oversized setup plans
    # before near-field assembly or spherical-grid allocation.
    nL = octree.nLevels
    orders = Vector{Int}(undef, nL - 1)
    for l in 2:nL
        edge_l = octree.levels[l].edge_length
        orders[l - 1] = truncation_order(edge_l, k; precision=precision)
        _validated_sphere_sampling_dimensions(
            orders[l - 1], max_sampling_points)
    end
    estimated_setup_bytes = _validate_mlfma_setup_resources(
        octree, orders, N, max_setup_bytes;
        separate_receive_patterns=formulation !== :efie)
    nearfield_entries = _validate_mlfma_nearfield_resources(
        octree, max_nearfield_entries, max_nearfield_bytes,
        "build_mlfma_operator")
    verbose && println(
        "  MLFMA: Estimated setup storage — ",
        round(Float64(estimated_setup_bytes) / 2.0^20; digits=2),
        " MiB")
    verbose && println(
        "  MLFMA: Near-field entries — ", nearfield_entries)

    # 3. Near-field matrix
    verbose && print("  MLFMA: Assembling near-field... ")
    t0 = time()
    Z_near = assemble_mlfma_nearfield(octree, mesh, rwg, k;
                                       quad_order=quad_order, eta0=eta0,
                                       max_nearfield_entries=max_nearfield_entries,
                                       max_nearfield_bytes=max_nearfield_bytes,
                                       max_cache_bytes=max_setup_bytes,
                                       max_adjacency_pairs=max_adjacency_pairs,
                                       formulation=formulation,
                                       cfie_alpha=alpha_value,
                                       near_quad_order=near_quad_order,
                                       singular_quad_points=singular_quad_points)
    nnz_ratio = nnz(Z_near) / N^2
    verbose && println("$(round(time()-t0, digits=2))s, nnz=$(round(nnz_ratio*100, digits=1))%")

    # 4. Spherical sampling at each level (for levels 2:nLevels)
    samplings = Vector{SphereSampling}(undef, nL - 1)
    for l in 2:nL
        samplings[l - 1] = make_sphere_sampling(
            orders[l - 1]; max_points=max_sampling_points)
    end
    verbose && println("  MLFMA: Sampling — leaf L=$(samplings[end].L), " *
                       "npts=$(samplings[end].npts)")

    # 5. BF radiation patterns at leaf level
    verbose && print("  MLFMA: Computing radiation patterns... ")
    t0 = time()
    leaf_sampling = samplings[nL - 1]
    bf_patterns = compute_bf_radiation_patterns(mesh, rwg, k, octree, leaf_sampling;
                                                 quad_order=quad_order)
    rx_patterns = _mlfma_receive_patterns(
        mesh, rwg, k, octree, leaf_sampling, bf_patterns,
        formulation, alpha_value, eta0; quad_order=quad_order)
    verbose && println("$(round(time()-t0, digits=2))s")

    # 6. Translation factors at each level
    verbose && print("  MLFMA: Computing translation factors... ")
    t0 = time()
    trans_factors = Vector{Dict{NTuple{3,Int}, Vector{ComplexF64}}}(undef, nL - 1)
    trans_plans = Vector{TranslationPlan}(undef, nL - 1)
    for l in 2:nL
        trans_factors[l - 1] = precompute_translation_factors(
            octree.levels[l], k, samplings[l - 1];
            max_terms=max_translation_terms)
        # Flatten the interaction lists into a direct-index schedule so the
        # matvec inner loop avoids the per-interaction tuple-hash Dict lookup.
        trans_plans[l - 1] = build_translation_plan(
            octree.levels[l], trans_factors[l - 1])
    end
    verbose && println("$(round(time()-t0, digits=2))s")

    # 7. Interpolation (aggregation) and spectral filter (disaggregation) matrices
    #    Aggregation uses Lagrange interpolation (child→parent, upsampling).
    #    Disaggregation uses addition-theorem spectral filter (parent→child, band-limiting).
    interp_theta = Vector{Matrix{Float64}}()
    interp_phi = Vector{Matrix{Float64}}()
    agg_filters = Vector{Vector{Matrix{Float64}}}()
    disagg_filters = Vector{Vector{Matrix{Float64}}}()

    if nL > 2
        verbose && print("  MLFMA: Building interpolation/filter matrices... ")
        t0 = time()
        for l in 2:nL-1
            child_samp = samplings[l]      # level l+1 (finer)
            parent_samp = samplings[l - 1]  # level l (coarser)

            # The matvec uses the per-m spectral filters below. Dense Lagrange
            # interpolation matrices are not built, which avoids O(npts²) setup
            # memory and work per level; interp_theta/interp_phi remain empty for
            # compatibility.

            # Per-m spectral filters using associated Legendre P_l^m
            L_child = child_samp.L
            # Aggregation: child → parent (spectral interp, L_trunc = L_child)
            push!(agg_filters, _build_disagg_filters_all_m(child_samp, parent_samp, L_child))
            # Disaggregation: parent → child (spectral filter, L_trunc = L_child)
            push!(disagg_filters, _build_disagg_filters_all_m(parent_samp, child_samp, L_child))
        end
        verbose && println("$(round(time()-t0, digits=2))s")
    end

    prefactor = -k^2 * eta0 / (16π^2)

    workspace = _build_mlfma_workspace(octree, samplings, agg_filters, disagg_filters)

    return MLFMAOperator(octree, Z_near, k, eta0, prefactor,
                          samplings, trans_factors, trans_plans, bf_patterns,
                          interp_theta, interp_phi, agg_filters, disagg_filters, N,
                          workspace, max_matvec_scratch_bytes,
                          max_exact_combine_work, rx_patterns, formulation)
end

# ─── Phase shift helper ─────────────────────────────────────────

"""
Apply phase shift exp(±jk k̂·d) to a 4×npts aggregation/incoming array.
`sign` should be +1.0 for aggregation (sending) or -1.0 for disaggregation.
"""
function _apply_phase_shift!(data::Matrix{ComplexF64}, sampling::SphereSampling,
                              k::Float64, d::Vec3, sign::Float64)
    for q in 1:sampling.npts
        kh = Vec3(sampling.khat[1, q], sampling.khat[2, q], sampling.khat[3, q])
        phase = exp(im * sign * k * dot(kh, d))
        @inbounds for c in 1:4
            data[c, q] *= phase
        end
    end
end

# ─── Forward matvec ─────────────────────────────────────────────

const _MLFMA_SCALED_OUTPUT_FALLBACK_PRECISION = 4352
const _MLFMA_INTERNAL_RESCALE_STEP = 128
const _MLFMA_INTERNAL_MAX_RESCALE_ATTEMPTS = 18
const _MLFMA_INPUT_BAND_WIDTH = 32
const _MLFMA_EXACT_LINEARITY_PRECISION = 4352
# Every nonzero input band is shifted to at least this exponent before the
# internal product.  Since a band spans fewer than 32 binary exponents, even
# its smallest component multiplied by the smallest positive Float64 remains
# normal.  This prevents product underflow without inspecting a rounded output
# (which cannot distinguish underflow from a genuine nullspace result).
const _MLFMA_INTERNAL_PRODUCT_TARGET_EXPONENT = 128

@inline function _mlfma_output_requires_exact(
        near_value::ComplexF64,
        far_value::ComplexF64,
        far_reduction_magnitude::Float64,
        combined::ComplexF64,
        A)
    isfinite(near_value) && isfinite(far_value) && isfinite(combined) ||
        return false
    isnan(far_reduction_magnitude) && return false
    magnitude = abs(near_value) + far_reduction_magnitude
    # Internal overflow recovery is scale-invariant, so an unrepresentable
    # magnitude bound cannot safely classify cancellation at this scale.
    isfinite(magnitude) || return false
    iszero(magnitude) && return false
    # Include the absolute component terms in the final far-field projection,
    # not merely abs(far_value).  Otherwise cancellation wholly inside the far
    # reduction is invisible when the sparse near-field contribution is zero.
    # Bound the accumulated Float64 error by the larger of the operator
    # dimension and leaf sample count, with a conservative per-stage guard.
    # The square-root-epsilon cap keeps the exceptional path reserved for
    # outputs that have lost useful digits.
    operator = A isa MLFMAAdjointOperator ? A.op : A
    reduction_extent = max(
        operator.N, operator.samplings[end].npts, 1)
    error_factor = min(
        sqrt(eps(Float64)),
        64eps(Float64) * Float64(reduction_extent))
    return abs(combined) <= error_factor * magnitude
end

@inline function _mlfma_exact_linearity_work(
        output_count::Int, nonzero_count::Int, exact_row_count::Int)
    return BigInt(nonzero_count) *
           (BigInt(output_count) + exact_row_count)
end

@inline function _mlfma_exact_linearity_work(
        ::MLFMAOperator, output_count::Int,
        nonzero_count::Int, exact_row_count::Int)
    return _mlfma_exact_linearity_work(
        output_count, nonzero_count, exact_row_count)
end

@inline function _mlfma_exact_linearity_work(
        ::MLFMAAdjointOperator, output_count::Int,
        nonzero_count::Int, exact_row_count::Int)
    # A cancelled row of A' is one conjugated column of A.  One forward basis
    # pass per requested row therefore recovers the public adjoint matrix
    # exactly, independent of how the rounded reverse traversal associates its
    # intermediate sums.
    return BigInt(exact_row_count) *
           (BigInt(output_count) + nonzero_count)
end

@inline function _mlfma_scaled_component_requires_fallback(
        scale::Number, value::ComplexF64)
    scale_value = ComplexF64(scale)
    @inbounds for (scale_component, real_component, imag_component) in (
        (real(scale_value), real(value), imag(value)),
        (imag(scale_value), imag(value), real(value)),
    )
        first_product = scale_component * real_component
        second_product = scale_component * imag_component
        if (iszero(first_product) && !iszero(scale_component) &&
            !iszero(real_component)) ||
           (iszero(second_product) && !iszero(scale_component) &&
            !iszero(imag_component))
            return true
        end
    end
    return false
end

@noinline function _mlfma_scaled_output_bigfloat(
        value::ComplexF64,
        previous::ComplexF64,
        alpha_scale::Number,
        beta_scale::Number,
        overwrite::Bool,
        row::Int)
    return setprecision(
            BigFloat, _MLFMA_SCALED_OUTPUT_FALLBACK_PRECISION) do
        total = Complex{BigFloat}(alpha_scale) *
                Complex{BigFloat}(value)
        if !overwrite
            total += Complex{BigFloat}(beta_scale) *
                     Complex{BigFloat}(previous)
        end
        converted = ComplexF64(total)
        isfinite(converted) ||
            throw(OverflowError(
                "MLFMA scaled output is outside the representable " *
                "ComplexF64 range at row $row."))
        return converted
    end
end

@inline function _mlfma_scaled_output(
        value::ComplexF64,
        previous::ComplexF64,
        alpha_scale::Number,
        beta_scale::Number,
        overwrite::Bool,
        row::Int)
    alpha_term = alpha_scale * value
    if overwrite
        converted = ComplexF64(alpha_term)
        return isfinite(converted) &&
               !_mlfma_scaled_component_requires_fallback(
                   alpha_scale, value) ? converted :
               _mlfma_scaled_output_bigfloat(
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
       !_mlfma_scaled_component_requires_fallback(alpha_scale, value) &&
       !_mlfma_scaled_component_requires_fallback(beta_scale, previous) &&
       !_scaled_sum_requires_exact(alpha_term, beta_term, combined) &&
       !((iszero(real(converted)) && real_magnitude > 0.0) ||
         (iszero(imag(converted)) && imag_magnitude > 0.0) ||
         (0.0 < abs(real(converted)) < floatmin(Float64)) ||
         (0.0 < abs(imag(converted)) < floatmin(Float64)))
        return converted
    end
    return _mlfma_scaled_output_bigfloat(
        value, previous, alpha_scale, beta_scale, false, row)
end

@inline function _mlfma_product_is_finite(product::Vector{ComplexF64})
    @inbounds for value in product
        isfinite(value) || return false
    end
    return true
end

function _mlfma_initial_recovery_shift(x::AbstractVector)
    maximum_exponent = typemin(Int)
    @inbounds for index in eachindex(x)
        value = ComplexF64(x[index])
        isfinite(value) ||
            throw(ArgumentError(
                "MLFMA input contains a non-finite value at index $index: $value"))
        real_value = real(value)
        imag_value = imag(value)
        if !iszero(real_value)
            maximum_exponent = max(
                maximum_exponent, exponent(abs(real_value)))
        end
        if !iszero(imag_value)
            maximum_exponent = max(
                maximum_exponent, exponent(abs(imag_value)))
        end
    end
    maximum_exponent == typemin(Int) && return _MLFMA_INTERNAL_RESCALE_STEP
    return max(
        maximum_exponent - _MLFMA_INTERNAL_PRODUCT_TARGET_EXPONENT,
        _MLFMA_INTERNAL_RESCALE_STEP,
    )
end

function _mlfma_input_exponent_bounds(x::AbstractVector)
    minimum_exponent = typemax(Int)
    maximum_exponent = typemin(Int)
    @inbounds for index in eachindex(x)
        value = ComplexF64(x[index])
        isfinite(value) ||
            throw(ArgumentError(
                "MLFMA input contains a non-finite value at index $index: $value"))
        real_value = real(value)
        imag_value = imag(value)
        if !iszero(real_value)
            value_exponent = exponent(abs(real_value))
            minimum_exponent = min(minimum_exponent, value_exponent)
            maximum_exponent = max(maximum_exponent, value_exponent)
        end
        if !iszero(imag_value)
            value_exponent = exponent(abs(imag_value))
            minimum_exponent = min(minimum_exponent, value_exponent)
            maximum_exponent = max(maximum_exponent, value_exponent)
        end
    end
    return minimum_exponent, maximum_exponent
end

@inline function _mlfma_initial_underflow_upshift(maximum_exponent::Int)
    maximum_exponent == typemin(Int) && return 0
    maximum_exponent >= _MLFMA_INTERNAL_PRODUCT_TARGET_EXPONENT && return 0
    return _MLFMA_INTERNAL_PRODUCT_TARGET_EXPONENT - maximum_exponent
end

function _mlfma_scale_input_losslessly!(
        destination::Vector{ComplexF64},
        source::AbstractVector,
        shift::Int)
    shift > 0 || throw(ArgumentError("MLFMA recovery shift must be positive"))
    length(destination) == length(source) ||
        throw(DimensionMismatch(
            "MLFMA recovery input lengths do not match"))
    @inbounds for index in eachindex(destination, source)
        value = ComplexF64(source[index])
        isfinite(value) ||
            throw(ArgumentError(
                "MLFMA input contains a non-finite value at index $index: $value"))
        scaled = ComplexF64(
            ldexp(real(value), -shift),
            ldexp(imag(value), -shift),
        )
        if ldexp(real(scaled), shift) != real(value) ||
           ldexp(imag(scaled), shift) != imag(value)
            throw(OverflowError(
                "MLFMA input spans too much exponent range for a lossless " *
                "internal rescaling at index $index"))
        end
        destination[index] = scaled
    end
    return destination
end

function _mlfma_upscale_input_losslessly!(
        destination::Vector{ComplexF64},
        source::AbstractVector,
        shift::Int)
    shift > 0 || throw(ArgumentError("MLFMA recovery shift must be positive"))
    length(destination) == length(source) ||
        throw(DimensionMismatch(
            "MLFMA recovery input lengths do not match"))
    @inbounds for index in eachindex(destination, source)
        value = ComplexF64(source[index])
        isfinite(value) ||
            throw(ArgumentError(
                "MLFMA input contains a non-finite value at index $index: $value"))
        scaled = ComplexF64(
            ldexp(real(value), shift),
            ldexp(imag(value), shift),
        )
        if ldexp(real(scaled), -shift) != real(value) ||
           ldexp(imag(scaled), -shift) != imag(value)
            throw(OverflowError(
                "MLFMA input spans too much exponent range for a lossless " *
                "internal rescaling at index $index"))
        end
        destination[index] = scaled
    end
    return destination
end

@noinline function _mlfma_shifted_scaled_output!(
        product::Vector{ComplexF64},
        previous::AbstractVector{ComplexF64},
        alpha_scale::Number,
        beta_scale::Number,
        product_shift::Int,
        overwrite::Bool)
    @inbounds for row in eachindex(product, previous)
        value = product[row]
        real_unscaled = ldexp(real(value), product_shift)
        imag_unscaled = ldexp(imag(value), product_shift)
        lost_component =
            (iszero(real_unscaled) && !iszero(real(value))) ||
            (iszero(imag_unscaled) && !iszero(imag(value)))
        if isfinite(real_unscaled) && isfinite(imag_unscaled) &&
           !lost_component
            product[row] = _mlfma_scaled_output(
                ComplexF64(real_unscaled, imag_unscaled), previous[row],
                alpha_scale, beta_scale, overwrite, row)
        else
            product[row] = setprecision(
                    BigFloat, _MLFMA_SCALED_OUTPUT_FALLBACK_PRECISION) do
                unscaled_value = Complex{BigFloat}(
                    ldexp(BigFloat(real(value)), product_shift),
                    ldexp(BigFloat(imag(value)), product_shift),
                )
                total = Complex{BigFloat}(alpha_scale) * unscaled_value
                if !overwrite
                    total += Complex{BigFloat}(beta_scale) *
                             Complex{BigFloat}(previous[row])
                end
                converted = ComplexF64(total)
                isfinite(converted) ||
                    throw(OverflowError(
                        "MLFMA scaled output is outside the representable " *
                        "ComplexF64 range at row $row."))
                converted
            end
        end
    end
    return product
end

@noinline function _mlfma_banded_scaled_output!(
        output::Vector{ComplexF64},
        products::Matrix{ComplexF64},
        product_shifts::Vector{Int},
        previous::AbstractVector{ComplexF64},
        alpha_scale::Number,
        beta_scale::Number,
        overwrite::Bool)
    return setprecision(
            BigFloat, _MLFMA_SCALED_OUTPUT_FALLBACK_PRECISION) do
        alpha_big = Complex{BigFloat}(alpha_scale)
        beta_big = Complex{BigFloat}(beta_scale)
        @inbounds for row in axes(products, 1)
            total = overwrite ? zero(Complex{BigFloat}) :
                    beta_big * Complex{BigFloat}(previous[row])
            for band in axes(products, 2)
                value = products[row, band]
                unscaled_value = Complex{BigFloat}(
                    ldexp(BigFloat(real(value)), product_shifts[band]),
                    ldexp(BigFloat(imag(value)), product_shifts[band]),
                )
                total += alpha_big * unscaled_value
            end
            converted = ComplexF64(total)
            isfinite(converted) ||
                throw(OverflowError(
                    "MLFMA scaled output is outside the representable " *
                    "ComplexF64 range at row $row."))
            output[row] = converted
        end
        return output
    end
end

@inline _mlfma_internal_workspace(A::MLFMAOperator) = A.workspace
@inline _mlfma_internal_workspace(A::MLFMAAdjointOperator) = A.op.workspace
@inline _mlfma_matvec_scratch_limit(A::MLFMAOperator) =
    A.max_matvec_scratch_bytes
@inline _mlfma_matvec_scratch_limit(A::MLFMAAdjointOperator) =
    A.op.max_matvec_scratch_bytes
@inline _mlfma_exact_combine_limit(A::MLFMAOperator) =
    A.max_exact_combine_work
@inline _mlfma_exact_combine_limit(A::MLFMAAdjointOperator) =
    A.op.max_exact_combine_work

@noinline function _mlfma_recompute_cancelled_rows!(
        product::Vector{ComplexF64}, A, x::AbstractVector)
    workspace = _mlfma_internal_workspace(A)
    exact_row_count = count(workspace.exact_rows)
    iszero(exact_row_count) && return product

    nonzero_count = count(value ->
        !iszero(ComplexF64(value)), x)
    exact_work = _mlfma_exact_linearity_work(
        A, length(product), nonzero_count, exact_row_count)
    exact_limit = _mlfma_exact_combine_limit(A)
    exact_work <= exact_limit ||
        throw(ArgumentError(
            "MLFMA cancelled-row retry requires $exact_work exact " *
            "linearity units, exceeding " *
            "max_exact_combine_work=$exact_limit"))

    exact_rows = findall(workspace.exact_rows)
    vector_bytes = BigInt(3) * sizeof(ComplexF64) * length(product)
    index_bytes = BigInt(sizeof(Int)) * length(exact_rows)
    exact_value_bytes = BigInt(2) *
        cld(_MLFMA_EXACT_LINEARITY_PRECISION, 8) * length(exact_rows)
    scratch_bytes = vector_bytes + index_bytes + exact_value_bytes
    scratch_limit = _mlfma_matvec_scratch_limit(A)
    scratch_bytes <= scratch_limit ||
        throw(ArgumentError(
            "MLFMA cancelled-row retry requires $scratch_bytes scratch " *
            "bytes, exceeding max_matvec_scratch_bytes=$scratch_limit"))

    ordinary = copy(product)
    basis_input = zeros(ComplexF64, length(product))
    basis_product = similar(product)
    setprecision(BigFloat, _MLFMA_EXACT_LINEARITY_PRECISION) do
        totals = zeros(Complex{BigFloat}, length(exact_rows))
        if A isa MLFMAOperator
            @inbounds for column in eachindex(x)
                coefficient = ComplexF64(x[column])
                iszero(coefficient) && continue
                basis_input[column] = one(ComplexF64)
                _mlfma_forward_product_raw!(
                    basis_product, A, basis_input)
                basis_input[column] = zero(ComplexF64)
                coefficient_big = Complex{BigFloat}(coefficient)
                for (row_index, row) in pairs(exact_rows)
                    totals[row_index] += coefficient_big *
                                         Complex{BigFloat}(
                                             basis_product[row])
                end
            end
        else
            @inbounds for (row_index, row) in pairs(exact_rows)
                basis_input[row] = one(ComplexF64)
                _mlfma_forward_product_raw!(
                    basis_product, A.op, basis_input)
                basis_input[row] = zero(ComplexF64)
                for column in eachindex(x)
                    coefficient = ComplexF64(x[column])
                    iszero(coefficient) && continue
                    totals[row_index] +=
                        Complex{BigFloat}(coefficient) *
                        conj(Complex{BigFloat}(basis_product[column]))
                end
            end
        end

        copyto!(product, ordinary)
        @inbounds for (row_index, row) in pairs(exact_rows)
            converted = ComplexF64(totals[row_index])
            isfinite(converted) ||
                throw(OverflowError(
                    "MLFMA exact linearity retry is outside the " *
                    "ComplexF64 range at row $row"))
            product[row] = converted
        end
    end
    return product
end

@inline function _mlfma_internal_product!(
        product::Vector{ComplexF64},
        A::MLFMAOperator,
        x::AbstractVector)
    return _mlfma_forward_product!(product, A, x)
end

@inline function _mlfma_internal_recover_product!(
        product::Vector{ComplexF64},
        A::MLFMAOperator,
        x::AbstractVector)
    return _mlfma_recover_forward_product!(product, A, x)
end

@noinline function _mlfma_banded_mul!(
        output::Vector{ComplexF64},
        A,
        x::AbstractVector,
        previous::AbstractVector{ComplexF64},
        alpha_scale::Number,
        beta_scale::Number,
        minimum_exponent::Int,
        maximum_exponent::Int,
        overwrite::Bool)
    bucket_count = fld(
        maximum_exponent - minimum_exponent,
        _MLFMA_INPUT_BAND_WIDTH,
    ) + 1
    scratch_limit = _mlfma_matvec_scratch_limit(A)
    bucket_bytes = try
        Base.Checked.checked_mul(sizeof(Int), bucket_count)
    catch error
        error isa OverflowError || rethrow()
        throw(ArgumentError(
            "MLFMA exponent-band index scratch size overflows Int"))
    end
    bucket_bytes <= scratch_limit ||
        throw(ArgumentError(
            "MLFMA exponent-band matvec requires at least $bucket_bytes " *
            "scratch bytes, exceeding max_matvec_scratch_bytes=$scratch_limit"))
    band_maxima = fill(typemin(Int), bucket_count)
    @inbounds for raw_value in x
        # Exponent bounds, band classification, and the eventual source copy
        # must observe exactly the same ComplexF64 values.  In particular, an
        # underflowing BigFloat input must not select a bucket that was omitted
        # when `_mlfma_input_exponent_bounds` converted it to ComplexF64.
        value = ComplexF64(raw_value)
        for component in (real(value), imag(value))
            iszero(component) && continue
            value_exponent = exponent(abs(component))
            bucket = fld(
                maximum_exponent - value_exponent,
                _MLFMA_INPUT_BAND_WIDTH,
            ) + 1
            band_maxima[bucket] = max(
                band_maxima[bucket], value_exponent)
        end
    end

    occupied_count = count(!=(typemin(Int)), band_maxima)
    complex_bytes = try
        Base.Checked.checked_mul(
            sizeof(ComplexF64),
            Base.Checked.checked_mul(length(output), occupied_count + 1))
    catch error
        error isa OverflowError || rethrow()
        throw(ArgumentError(
            "MLFMA exponent-band matvec scratch size overflows Int"))
    end
    shift_bytes = try
        Base.Checked.checked_mul(sizeof(Int), occupied_count)
    catch error
        error isa OverflowError || rethrow()
        throw(ArgumentError(
            "MLFMA exponent-band shift scratch size overflows Int"))
    end
    scratch_bytes = try
        Base.Checked.checked_add(
            complex_bytes,
            Base.Checked.checked_add(bucket_bytes, shift_bytes))
    catch error
        error isa OverflowError || rethrow()
        throw(ArgumentError(
            "MLFMA exponent-band total scratch size overflows Int"))
    end
    scratch_bytes <= scratch_limit ||
        throw(ArgumentError(
            "MLFMA exponent-band matvec requires $scratch_bytes scratch " *
            "bytes, exceeding max_matvec_scratch_bytes=$scratch_limit"))
    exact_work = try
        Base.Checked.checked_mul(length(output), occupied_count)
    catch error
        error isa OverflowError || rethrow()
        throw(ArgumentError(
            "MLFMA exponent-band combination work overflows Int"))
    end
    exact_limit = _mlfma_exact_combine_limit(A)
    exact_work <= exact_limit ||
        throw(ArgumentError(
            "MLFMA exponent-band matvec requires $exact_work exact " *
            "combination units, exceeding max_exact_combine_work=$exact_limit"))
    source = Vector{ComplexF64}(x)
    products = Matrix{ComplexF64}(
        undef, length(output), occupied_count)
    product_shifts = Vector{Int}(undef, occupied_count)
    workspace = _mlfma_internal_workspace(A)
    scaled_input = workspace.input_copy
    occupied_band = 0
    @inbounds for bucket in eachindex(band_maxima)
        band_maximum = band_maxima[bucket]
        band_maximum == typemin(Int) && continue
        occupied_band += 1
        fill!(scaled_input, zero(ComplexF64))
        for index in eachindex(source, scaled_input)
            value = source[index]
            real_value = real(value)
            imag_value = imag(value)
            scaled_real = zero(Float64)
            scaled_imag = zero(Float64)
            if !iszero(real_value)
                real_exponent = exponent(abs(real_value))
                real_bucket = fld(
                    maximum_exponent - real_exponent,
                    _MLFMA_INPUT_BAND_WIDTH,
                ) + 1
                if real_bucket == bucket
                    scaled_real = ldexp(
                        real_value,
                        -band_maximum +
                        _MLFMA_INTERNAL_PRODUCT_TARGET_EXPONENT,
                    )
                    ldexp(
                        scaled_real,
                        band_maximum -
                        _MLFMA_INTERNAL_PRODUCT_TARGET_EXPONENT,
                    ) == real_value ||
                        throw(OverflowError(
                            "MLFMA real input component could not be " *
                            "rescaled losslessly at index $index"))
                end
            end
            if !iszero(imag_value)
                imag_exponent = exponent(abs(imag_value))
                imag_bucket = fld(
                    maximum_exponent - imag_exponent,
                    _MLFMA_INPUT_BAND_WIDTH,
                ) + 1
                if imag_bucket == bucket
                    scaled_imag = ldexp(
                        imag_value,
                        -band_maximum +
                        _MLFMA_INTERNAL_PRODUCT_TARGET_EXPONENT,
                    )
                    ldexp(
                        scaled_imag,
                        band_maximum -
                        _MLFMA_INTERNAL_PRODUCT_TARGET_EXPONENT,
                    ) == imag_value ||
                        throw(OverflowError(
                            "MLFMA imaginary input component could not be " *
                            "rescaled losslessly at index $index"))
                end
            end
            scaled_input[index] = ComplexF64(scaled_real, scaled_imag)
        end

        _mlfma_internal_product!(output, A, scaled_input)
        recovery_shift = if _mlfma_product_is_finite(output)
            0
        else
            _mlfma_internal_recover_product!(output, A, scaled_input)
        end
        product_shifts[occupied_band] =
            band_maximum - _MLFMA_INTERNAL_PRODUCT_TARGET_EXPONENT +
            recovery_shift
        for row in eachindex(output)
            products[row, occupied_band] = output[row]
        end
    end

    return _mlfma_banded_scaled_output!(
        output, products, product_shifts, previous,
        alpha_scale, beta_scale, overwrite)
end

function _mlfma_forward_product_raw!(
        product::Vector{ComplexF64},
        A::MLFMAOperator,
        x::AbstractVector,
        exact_rows::Union{Nothing,BitVector}=nothing)
    nL = A.octree.nLevels
    ws = A.workspace
    agg = ws.agg
    incoming = ws.incoming

    # 1. Near-field
    mul!(product, A.Z_near, x,
         one(ComplexF64), zero(ComplexF64))

    # 2. Aggregation at leaf level
    leaf_level = A.octree.levels[nL]
    leaf_samp = A.samplings[nL - 1]

    # Zero leaf agg buffers and aggregate
    for (bi, box) in enumerate(leaf_level.boxes)
        a = agg[nL - 1][bi]
        fill!(a, zero(ComplexF64))
        for n_perm in box.bf_range
            n = A.octree.perm[n_perm]
            xn = x[n]
            if abs(xn) > 0
                @inbounds for q in 1:leaf_samp.npts
                    for c in 1:4
                        a[c, q] += xn * A.bf_patterns[c, q, n]
                    end
                end
            end
        end
    end

    # Bottom-up aggregation: spectral filter, then phase shift
    for l in (nL - 1):-1:2
        parent_level = A.octree.levels[l]
        child_level = A.octree.levels[l + 1]
        parent_samp = A.samplings[l - 1]
        child_samp = A.samplings[l]
        nboxes_p = length(parent_level.boxes)
        interp_idx = l - 1

        # Zero parent agg buffers
        for bi in 1:nboxes_p
            fill!(agg[l - 1][bi], zero(ComplexF64))
        end

        for (ci, cbox) in enumerate(child_level.boxes)
            pid = cbox.parent
            pid > 0 || continue
            pbox = parent_level.boxes[pid]
            d = cbox.center - pbox.center

            # Step 1: Spectral interpolation from child to parent sampling
            interp_buf = ws.interp_result[interp_idx]
            if !isempty(A.agg_filters) && interp_idx <= length(A.agg_filters)
                _apply_disagg_filter!(interp_buf, agg[l][ci],
                                       A.agg_filters[interp_idx],
                                       child_samp, parent_samp,
                                       ws.agg_disagg_scratch[interp_idx])
            else
                copyto!(interp_buf, agg[l][ci])
            end

            # Step 2: Phase shift child → parent center (at parent sampling)
            _apply_phase_shift!(interp_buf, parent_samp, A.k, d, 1.0)

            agg[l - 1][pid] .+= interp_buf
        end
    end

    # 3. Translation at each level
    for l in 2:nL
        level = A.octree.levels[l]
        samp = A.samplings[l - 1]
        nboxes = length(level.boxes)

        # Zero incoming buffers
        for bi in 1:nboxes
            fill!(incoming[l - 1][bi], zero(ComplexF64))
        end

        # Flattened translation schedule: indexes precomputed T-vector
        # references directly instead of hashing a relative-position tuple.
        plan = A.trans_plans[l - 1]
        for bi in 1:nboxes
            dst = incoming[l - 1][bi]
            @inbounds for e in plan.offsets[bi]:(plan.offsets[bi + 1] - 1)
                T = plan.T[e]
                src = agg[l - 1][plan.src_idx[e]]
                for q in 1:samp.npts
                    Tq = T[q]
                    for c in 1:4
                        dst[c, q] += Tq * src[c, q]
                    end
                end
            end
        end
    end

    # 4. Disaggregation (top-down): phase shift first, then spectral filter
    for l in 2:nL-1
        parent_level = A.octree.levels[l]
        child_level = A.octree.levels[l + 1]
        parent_samp = A.samplings[l - 1]
        interp_idx = l - 1

        for (ci, cbox) in enumerate(child_level.boxes)
            pid = cbox.parent
            pid > 0 || continue
            pbox = parent_level.boxes[pid]
            d = cbox.center - pbox.center

            # Step 1: Phase shift parent → child center (at parent sampling)
            shifted = ws.shifted_buf[interp_idx]
            copyto!(shifted, incoming[l - 1][pid])
            _apply_phase_shift!(shifted, parent_samp, A.k, d, -1.0)

            # Step 2: Spectral filter from parent to child sampling (band-limiting)
            if !isempty(A.disagg_filters) && interp_idx <= length(A.disagg_filters)
                child_samp = A.samplings[l]
                filtered = ws.filter_result[interp_idx]
                _apply_disagg_filter!(filtered, shifted,
                                       A.disagg_filters[interp_idx],
                                       parent_samp, child_samp,
                                       ws.disagg_disagg_scratch[interp_idx])
            else
                filtered = shifted
            end

            # Child level l+1 → incoming index l (since incoming[j] ↔ level j+1)
            incoming[l][ci] .+= filtered
        end
    end

    # 5. Disaggregate to BFs at leaf level
    for (bi, box) in enumerate(leaf_level.boxes)
        for n_perm in box.bf_range
            n = A.octree.perm[n_perm]
            val = zero(ComplexF64)
            inc = incoming[nL - 1][bi]
            @inbounds for q in 1:leaf_samp.npts
                dot4 = zero(ComplexF64)
                for c in 1:3
                    dot4 += conj(A.rx_patterns[c, q, n]) * inc[c, q]
                end
                # Scalar part with minus sign (Z = vec - scl)
                dot4 -= conj(A.rx_patterns[4, q, n]) * inc[4, q]
                val += leaf_samp.weights[q] * dot4
            end
            near_value = product[n]
            far_value = A.prefactor * val
            combined = near_value + far_value
            if exact_rows !== nothing
                far_reduction_magnitude = 0.0
                @inbounds for q in 1:leaf_samp.npts
                    dot4_magnitude = 0.0
                    for c in 1:4
                        pattern = A.rx_patterns[c, q, n]
                        incoming_value = inc[c, q]
                        dot4_magnitude +=
                            (abs(real(pattern)) + abs(imag(pattern))) *
                            (abs(real(incoming_value)) +
                             abs(imag(incoming_value)))
                    end
                    far_reduction_magnitude +=
                        abs(leaf_samp.weights[q]) * dot4_magnitude
                end
                far_reduction_magnitude *= abs(A.prefactor)
                if _mlfma_output_requires_exact(
                        near_value, far_value, far_reduction_magnitude,
                        combined, A)
                    exact_rows[n] = true
                end
            end
            product[n] = combined
        end
    end

    return product
end

function _mlfma_forward_product!(
        product::Vector{ComplexF64},
        A::MLFMAOperator,
        x::AbstractVector)
    exact_rows = A.workspace.exact_rows
    fill!(exact_rows, false)
    _mlfma_forward_product_raw!(product, A, x, exact_rows)
    any(exact_rows) &&
        _mlfma_recompute_cancelled_rows!(product, A, x)
    return product
end

@noinline function _mlfma_recover_forward_product!(
        product::Vector{ComplexF64},
        A::MLFMAOperator,
        x::AbstractVector)
    shift = _mlfma_initial_recovery_shift(x)
    scaled_input = A.workspace.input_copy
    _mlfma_scale_input_losslessly!(scaled_input, x, shift)
    _mlfma_forward_product!(product, A, scaled_input)
    attempts = 1
    while !_mlfma_product_is_finite(product)
        attempts < _MLFMA_INTERNAL_MAX_RESCALE_ATTEMPTS ||
            throw(OverflowError(
                "MLFMA forward product remains non-finite after " *
                "$attempts lossless internal rescaling attempts"))
        _mlfma_scale_input_losslessly!(
            scaled_input, scaled_input, _MLFMA_INTERNAL_RESCALE_STEP)
        shift += _MLFMA_INTERNAL_RESCALE_STEP
        _mlfma_forward_product!(product, A, scaled_input)
        attempts += 1
    end
    return shift
end

function _mlfma_forward_mul!(y::AbstractVector{ComplexF64}, A::MLFMAOperator,
                             x::AbstractVector, alpha_scale::Number,
                             beta_scale::Number)
    N = A.N
    length(x) == N || throw(DimensionMismatch("x length $(length(x)) != $N"))
    length(y) == N || throw(DimensionMismatch("y length $(length(y)) != $N"))
    ws = A.workspace
    if iszero(alpha_scale)
        if iszero(beta_scale)
            fill!(y, zero(ComplexF64))
        elseif beta_scale != one(beta_scale)
            length(ws.entry_output) == N || resize!(ws.entry_output, N)
            @inbounds for row in eachindex(y)
                ws.entry_output[row] = _mlfma_scaled_output(
                    zero(ComplexF64), y[row], alpha_scale,
                    beta_scale, false, row)
            end
            copyto!(y, ws.entry_output)
        end
        return y
    end

    xread = if Base.mightalias(y, x) || eltype(x) !== ComplexF64
        copyto!(ws.input_copy, x)
        ws.input_copy
    else
        x
    end
    length(ws.entry_output) == N || resize!(ws.entry_output, N)
    minimum_exponent, maximum_exponent =
        _mlfma_input_exponent_bounds(xread)
    overwrite = iszero(beta_scale)
    if maximum_exponent != typemin(Int) &&
       maximum_exponent - minimum_exponent >= _MLFMA_INPUT_BAND_WIDTH
        _mlfma_banded_mul!(
            ws.entry_output, A, xread, y,
            alpha_scale, beta_scale,
            minimum_exponent, maximum_exponent, overwrite)
        copyto!(y, ws.entry_output)
        return y
    end
    underflow_upshift =
        _mlfma_initial_underflow_upshift(maximum_exponent)
    product_input = if iszero(underflow_upshift)
        xread
    else
        _mlfma_upscale_input_losslessly!(
            ws.input_copy, xread, underflow_upshift)
    end
    _mlfma_forward_product!(ws.entry_output, A, product_input)
    product_shift = -underflow_upshift
    if !_mlfma_product_is_finite(ws.entry_output)
        product_shift += _mlfma_recover_forward_product!(
            ws.entry_output, A, product_input)
    end
    if iszero(product_shift)
        @inbounds for row in eachindex(y)
            ws.entry_output[row] = _mlfma_scaled_output(
                ws.entry_output[row], y[row],
                alpha_scale, beta_scale, overwrite, row)
        end
    else
        _mlfma_shifted_scaled_output!(
            ws.entry_output, y, alpha_scale, beta_scale,
            product_shift, overwrite)
    end
    copyto!(y, ws.entry_output)
    return y
end

function LinearAlgebra.mul!(y::AbstractVector{ComplexF64}, A::MLFMAOperator,
                            x::AbstractVector, alpha_scale::Number,
                            beta_scale::Number)
    work_lock = A.workspace.work_lock
    lock(work_lock)
    try
        return _mlfma_forward_mul!(y, A, x, alpha_scale, beta_scale)
    finally
        unlock(work_lock)
    end
end

LinearAlgebra.mul!(y::AbstractVector{ComplexF64}, A::MLFMAOperator,
                   x::AbstractVector) =
    LinearAlgebra.mul!(y, A, x, one(ComplexF64), zero(ComplexF64))

function Base.:*(A::MLFMAOperator, x::AbstractVector)
    y = zeros(ComplexF64, size(A, 1))
    mul!(y, A, _complex_vector_input(x))
    return y
end

# ─── Adjoint matvec ─────────────────────────────────────────────

function _mlfma_adjoint_product_raw!(
        product::Vector{ComplexF64},
        A::MLFMAAdjointOperator,
        x::AbstractVector,
        exact_rows::Union{Nothing,BitVector}=nothing)
    nL = A.op.octree.nLevels
    ws = A.op.workspace
    agg = ws.agg
    incoming = ws.incoming

    # Near-field adjoint
    mul!(product, adjoint(A.op.Z_near), x,
         one(ComplexF64), zero(ComplexF64))

    leaf_level = A.op.octree.levels[nL]
    leaf_samp = A.op.samplings[nL - 1]

    # Clear all far-field adjoint buffers before accumulating cotangents.
    for idx in 1:(nL - 1)
        for bi in eachindex(agg[idx])
            fill!(agg[idx][bi], zero(ComplexF64))
        end
        for bi in eachindex(incoming[idx])
            fill!(incoming[idx][bi], zero(ComplexF64))
        end
    end

    # Adjoint of the final leaf disaggregation in the forward matvec.
    for (bi, box) in enumerate(leaf_level.boxes)
        inc_adj = incoming[nL - 1][bi]
        for n_perm in box.bf_range
            n = A.op.octree.perm[n_perm]
            xn = x[n]
            if abs(xn) > 0
                @inbounds for q in 1:leaf_samp.npts
                    weighted = leaf_samp.weights[q] * xn
                    for c in 1:3
                        inc_adj[c, q] += weighted * A.op.rx_patterns[c, q, n]
                    end
                    inc_adj[4, q] -= weighted * A.op.rx_patterns[4, q, n]
                end
            end
        end
    end

    # Reverse of top-down disaggregation: child incoming cotangents accumulate
    # into parent incoming cotangents.
    for l in (nL - 1):-1:2
        parent_level = A.op.octree.levels[l]
        child_level = A.op.octree.levels[l + 1]
        parent_samp = A.op.samplings[l - 1]
        child_samp = A.op.samplings[l]
        interp_idx = l - 1

        for (ci, cbox) in enumerate(child_level.boxes)
            pid = cbox.parent
            pid > 0 || continue
            pbox = parent_level.boxes[pid]
            d = cbox.center - pbox.center

            shifted = ws.shifted_buf[interp_idx]
            if !isempty(A.op.disagg_filters) && interp_idx <= length(A.op.disagg_filters)
                _apply_disagg_filter_adjoint!(shifted, incoming[l][ci],
                                              A.op.disagg_filters[interp_idx],
                                              parent_samp, child_samp,
                                              ws.disagg_disagg_scratch[interp_idx])
            else
                copyto!(shifted, incoming[l][ci])
            end

            _apply_phase_shift!(shifted, parent_samp, A.op.k, d, 1.0)

            incoming[l - 1][pid] .+= shifted
        end
    end

    # Reverse of translation: destination incoming cotangents accumulate into
    # source aggregation cotangents.
    for l in 2:nL
        level = A.op.octree.levels[l]
        samp = A.op.samplings[l - 1]
        nboxes = length(level.boxes)

        # Flattened translation schedule (same plan as the forward matvec);
        # indexes precomputed T-vector references directly.
        plan = A.op.trans_plans[l - 1]
        for bi in 1:nboxes
            dst_adj = incoming[l - 1][bi]
            @inbounds for e in plan.offsets[bi]:(plan.offsets[bi + 1] - 1)
                T = plan.T[e]
                src_adj = agg[l - 1][plan.src_idx[e]]
                for q in 1:samp.npts
                    Tq = conj(T[q])  # conjugate for adjoint
                    for c in 1:4
                        src_adj[c, q] += Tq * dst_adj[c, q]
                    end
                end
            end
        end
    end

    # Reverse of bottom-up aggregation: parent aggregation cotangents accumulate
    # into child aggregation cotangents.
    for l in 2:nL-1
        parent_level = A.op.octree.levels[l]
        child_level = A.op.octree.levels[l + 1]
        parent_samp = A.op.samplings[l - 1]
        child_samp = A.op.samplings[l]
        interp_idx = l - 1

        for (ci, cbox) in enumerate(child_level.boxes)
            pid = cbox.parent
            pid > 0 || continue
            pbox = parent_level.boxes[pid]
            d = cbox.center - pbox.center

            shifted = ws.shifted_buf[interp_idx]
            copyto!(shifted, agg[l - 1][pid])
            _apply_phase_shift!(shifted, parent_samp, A.op.k, d, -1.0)

            if !isempty(A.op.agg_filters) && interp_idx <= length(A.op.agg_filters)
                filtered = ws.filter_result[interp_idx]
                _apply_disagg_filter_adjoint!(filtered, shifted,
                                              A.op.agg_filters[interp_idx],
                                              child_samp, parent_samp,
                                              ws.agg_disagg_scratch[interp_idx])
            else
                filtered = shifted
            end

            agg[l][ci] .+= filtered
        end
    end

    # Adjoint of the initial leaf aggregation in the forward matvec.
    for (bi, box) in enumerate(leaf_level.boxes)
        for n_perm in box.bf_range
            n = A.op.octree.perm[n_perm]
            val = zero(ComplexF64)
            a_adj = agg[nL - 1][bi]
            @inbounds for q in 1:leaf_samp.npts
                for c in 1:4
                    val += conj(A.op.bf_patterns[c, q, n]) * a_adj[c, q]
                end
            end
            near_value = product[n]
            far_value = conj(A.op.prefactor) * val
            combined = near_value + far_value
            if exact_rows !== nothing
                far_reduction_magnitude = 0.0
                @inbounds for q in 1:leaf_samp.npts
                    for c in 1:4
                        pattern = A.op.bf_patterns[c, q, n]
                        aggregate_value = a_adj[c, q]
                        far_reduction_magnitude +=
                            (abs(real(pattern)) + abs(imag(pattern))) *
                            (abs(real(aggregate_value)) +
                             abs(imag(aggregate_value)))
                    end
                end
                far_reduction_magnitude *= abs(A.op.prefactor)
                if _mlfma_output_requires_exact(
                        near_value, far_value, far_reduction_magnitude,
                        combined, A)
                    exact_rows[n] = true
                end
            end
            product[n] = combined
        end
    end

    return product
end

function _mlfma_adjoint_product!(
        product::Vector{ComplexF64},
        A::MLFMAAdjointOperator,
        x::AbstractVector)
    exact_rows = A.op.workspace.exact_rows
    fill!(exact_rows, false)
    _mlfma_adjoint_product_raw!(product, A, x, exact_rows)
    any(exact_rows) &&
        _mlfma_recompute_cancelled_rows!(product, A, x)
    return product
end

@noinline function _mlfma_recover_adjoint_product!(
        product::Vector{ComplexF64},
        A::MLFMAAdjointOperator,
        x::AbstractVector)
    shift = _mlfma_initial_recovery_shift(x)
    scaled_input = A.op.workspace.input_copy
    _mlfma_scale_input_losslessly!(scaled_input, x, shift)
    _mlfma_adjoint_product!(product, A, scaled_input)
    attempts = 1
    while !_mlfma_product_is_finite(product)
        attempts < _MLFMA_INTERNAL_MAX_RESCALE_ATTEMPTS ||
            throw(OverflowError(
                "MLFMA adjoint product remains non-finite after " *
                "$attempts lossless internal rescaling attempts"))
        _mlfma_scale_input_losslessly!(
            scaled_input, scaled_input, _MLFMA_INTERNAL_RESCALE_STEP)
        shift += _MLFMA_INTERNAL_RESCALE_STEP
        _mlfma_adjoint_product!(product, A, scaled_input)
        attempts += 1
    end
    return shift
end

@inline function _mlfma_internal_product!(
        product::Vector{ComplexF64},
        A::MLFMAAdjointOperator,
        x::AbstractVector)
    return _mlfma_adjoint_product!(product, A, x)
end

@inline function _mlfma_internal_recover_product!(
        product::Vector{ComplexF64},
        A::MLFMAAdjointOperator,
        x::AbstractVector)
    return _mlfma_recover_adjoint_product!(product, A, x)
end

function _mlfma_adjoint_mul!(y::AbstractVector{ComplexF64}, A::MLFMAAdjointOperator,
                             x::AbstractVector, alpha_scale::Number,
                             beta_scale::Number)
    N = A.op.N
    length(x) == N || throw(DimensionMismatch("x length $(length(x)) != $N"))
    length(y) == N || throw(DimensionMismatch("y length $(length(y)) != $N"))
    ws = A.op.workspace
    if iszero(alpha_scale)
        if iszero(beta_scale)
            fill!(y, zero(ComplexF64))
        elseif beta_scale != one(beta_scale)
            length(ws.entry_output) == N || resize!(ws.entry_output, N)
            @inbounds for row in eachindex(y)
                ws.entry_output[row] = _mlfma_scaled_output(
                    zero(ComplexF64), y[row], alpha_scale,
                    beta_scale, false, row)
            end
            copyto!(y, ws.entry_output)
        end
        return y
    end

    xread = if Base.mightalias(y, x) || eltype(x) !== ComplexF64
        copyto!(ws.input_copy, x)
        ws.input_copy
    else
        x
    end
    length(ws.entry_output) == N || resize!(ws.entry_output, N)
    minimum_exponent, maximum_exponent =
        _mlfma_input_exponent_bounds(xread)
    overwrite = iszero(beta_scale)
    if maximum_exponent != typemin(Int) &&
       maximum_exponent - minimum_exponent >= _MLFMA_INPUT_BAND_WIDTH
        _mlfma_banded_mul!(
            ws.entry_output, A, xread, y,
            alpha_scale, beta_scale,
            minimum_exponent, maximum_exponent, overwrite)
        copyto!(y, ws.entry_output)
        return y
    end
    underflow_upshift =
        _mlfma_initial_underflow_upshift(maximum_exponent)
    product_input = if iszero(underflow_upshift)
        xread
    else
        _mlfma_upscale_input_losslessly!(
            ws.input_copy, xread, underflow_upshift)
    end
    _mlfma_adjoint_product!(ws.entry_output, A, product_input)
    product_shift = -underflow_upshift
    if !_mlfma_product_is_finite(ws.entry_output)
        product_shift += _mlfma_recover_adjoint_product!(
            ws.entry_output, A, product_input)
    end
    if iszero(product_shift)
        @inbounds for row in eachindex(y)
            ws.entry_output[row] = _mlfma_scaled_output(
                ws.entry_output[row], y[row],
                alpha_scale, beta_scale, overwrite, row)
        end
    else
        _mlfma_shifted_scaled_output!(
            ws.entry_output, y, alpha_scale, beta_scale,
            product_shift, overwrite)
    end
    copyto!(y, ws.entry_output)
    return y
end

function LinearAlgebra.mul!(y::AbstractVector{ComplexF64}, A::MLFMAAdjointOperator,
                            x::AbstractVector, alpha_scale::Number,
                            beta_scale::Number)
    work_lock = A.op.workspace.work_lock
    lock(work_lock)
    try
        return _mlfma_adjoint_mul!(y, A, x, alpha_scale, beta_scale)
    finally
        unlock(work_lock)
    end
end

LinearAlgebra.mul!(y::AbstractVector{ComplexF64}, A::MLFMAAdjointOperator,
                   x::AbstractVector) =
    LinearAlgebra.mul!(y, A, x, one(ComplexF64), zero(ComplexF64))

function Base.:*(A::MLFMAAdjointOperator, x::AbstractVector)
    y = zeros(ComplexF64, size(A, 1))
    mul!(y, A, _complex_vector_input(x))
    return y
end
