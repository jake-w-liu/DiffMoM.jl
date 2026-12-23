# Dense solution at low frequencies.
#
# The reaction between charges grows as 1/f, that of the vector potential falls
# as f. Their stored sum has no digits left for the second one where the cells
# are small compared with the wavelength: the inductance of a loop of 1 um
# cells was wrong by 0.3 % at 5 MHz and by 20 % at 0.5 MHz. Here the matrix
#     Z = transpose(D)*P*D + C + R
# stays split. D holds the charges that each current leaves, P their
# potentials, and C the reactions of polarization currents with themselves,
# which grow as 1/f, too. R is the remainder. A current around a loop leaves no
# charge, if the currents have more digits than the entries of the matrix.

struct _PlanarSplitReactions
    charges::SparseMatrixCSC{Float64,Int}        # D
    potentials::Matrix{ComplexF64}               # P
    capacitive::SparseMatrixCSC{ComplexF64,Int}  # C
    remainder::Matrix{ComplexF64}                # R
end

# Families of currents and charges on the grid, and the matrix D of the latter
function _planar_split_families(prob::PlanarProblem; mx::Integer, my::Integer, sheet_coupling_zs=nothing)
    (; grid, basis) = prob
    modes, n = planar_mode_grid(grid, mx, my), planar_basis_count(basis)
    layout = _planar_fft_layout(prob, true; mx, my, sheet_coupling_zs)
    families = [_ufft_family(grid, modes, basis,
        findall(p -> layout.elements[p] == e && basis.kind[p] == k, 1:n), e)
        for (e, k) in layout.group_keys]
    elements = first.(layout.group_keys)
    D, charges = _planar_charges(prob, families, modes, elements, n)
    return (; modes, families, elements, charges, D)
end

# The vertical field of a mode differs from the slope of its TM voltage by this part
# of itself.
_planar_field_ratio(layer, omega, k2) =
    iszero(k2) ? zero(omega) : planar_k2_layer(omega, layer.epsr_z, layer.mur) / k2

# With a stackup of dual numbers and `part` for their derivative, the modal terms
# are differentiated. The ohmic terms and those of the bricks are left out then.
function _planar_split_reactions(prob::PlanarProblem, omega::ComplexF64;
        mx::Integer=2prob.grid.nx, my::Integer=2prob.grid.ny,
        surface_zs=zero(ComplexF64), sheet_coupling_zs=nothing,
        via_sigma=Inf, volume_sigma=Inf, max_bytes::Integer, reserved::Integer,
        stack::PlanarStackup=prob.stack, part=identity, _...)
    (; grid, basis) = prob
    T = promote_type(ComplexF64, typeof(stack.layers[1].thickness))
    n, pec = planar_basis_count(basis), grid.walls === WALL_PEC
    (; modes, families, elements, charges, D) = _planar_split_families(prob; mx, my, sheet_coupling_zs)

    # Modal voltages between all levels and vertical elements
    members = unique([[f.element for f in charges]; elements])
    place = Dict(e => k for (k, e) in enumerate(members))
    pair(a, b) = (place[a] - 1) * length(members) + place[b]
    vertical = [_is_via_kind(f.kind) for f in families]
    columns = sort!(unique(elements[vertical]))
    ends = Dict(e => [(level, charge) for (level, _, _, _, charge) in
        _planar_charge_stencil(_via_elem_kind(e), e, grid) if haskey(place, level)] for e in columns)
    vlay = sort!(unique(Int[_via_elem_layer(e) for e in columns]))
    volay = sort!(unique(Int[_vol_elem_layer(e) for e in members if _is_vol_elem(e)]))
    # Between magnetic walls the uniform vertical field reacts with the sum of
    # the vertical currents of an element. It acts like one more charge.
    fields = pec ? Int[] : columns
    nodes = size(D, 1)
    _enforce_payload_limit(_checked_payload_sum("planar split solve", reserved,
        _checked_array_payload_bytes(ComplexF64, n, n, 2), # R and the factors
        _checked_array_payload_bytes(ComplexF64, nodes + length(fields), nodes + length(fields)),
        _checked_array_payload_bytes(T, mx, my, 2length(members)^2 + length(vlay) + 3),
        _checked_array_payload_bytes(ComplexF64, 2grid.nx, 2grid.ny)),
        max_bytes, "planar split solve", "max_bytes")
    nmode = mx * my
    te = Matrix{T}(undef, nmode, length(members)^2); tm = similar(te)
    mlist, nlist = repeat(1:mx, my), repeat(1:my; inner=mx)
    cte, ctm, scratch, vsts, volsts = _planar_mode_workspace(length(stack.layers), !isempty(vlay), !isempty(volay), T)
    _planar_mode_voltages!(te, tm, cte, ctm, scratch, stack, omega, modes, mlist, nlist,
        [(a, b) for a in members for b in members], vsts, vlay, volsts, volay)
    all(isfinite, te) && all(isfinite, tm) ||
        throw(ArgumentError("planar modal kernel is non-finite: frequency is at a box resonance"))
    square = [modes.kx[m]^2 + modes.ky[l]^2 for (m, l) in zip(mlist, nlist)]
    slope(f) = _is_xdir(f.kind) ? modes.kx[mlist] : modes.ky[nlist]

    kernel = Vector{T}(undef, nmode)
    lattice = zeros(ComplexF64, 2grid.nx, 2grid.ny)
    backward = FFTW.plan_bfft!(lattice)
    # Adds the reaction of family s with f, and the reverse. Rounding errors of the
    # imaginary part can exceed a small real part, for example with a complex step
    # of the frequency. Each has its own transform, which gives real numbers.
    function add!(M, f, s)
        for imaginary in (false, true)
            component = (imaginary ? imag : real) ∘ part
            all(iszero ∘ component, kernel) && continue
            for rx in (-1, 1), ry in (-1, 1)
                fill!(lattice, 0)
                for t in eachindex(kernel)
                    _planar_fft_fold_family_mode!(lattice, component(kernel[t]), f, s,
                        mlist[t] - 1, nlist[t] - 1, rx, ry)
                end
                backward * lattice
                imaginary || (lattice .= real.(lattice))
                _planar_fft_dense_update!(M, lattice, f, s, rx, ry, imaginary)
            end
        end
        f === s || (M[s.indices, f.indices] = transpose(view(M, f.indices, s.indices)))
    end

    P = zeros(ComplexF64, nodes + length(fields), nodes + length(fields))
    for (i, f) in enumerate(charges), s in view(charges, i:length(charges))
        kernel .= view(te, :, pair(f.element, s.element)) .- view(tm, :, pair(f.element, s.element))
        add!(P, f, s)
    end
    if !isempty(fields)
        area = [4real(f.xplus[1] * f.yplus[1]) for f in families]
        rows = [searchsortedfirst(fields, e) for (e, v) in zip(elements, vertical) for _ in 1:v]
        V = zeros(length(fields), n)
        for (row, k) in zip(rows, findall(vertical))
            V[row, families[k].indices] .= area[k]
        end
        D = [D; sparse(V)]
        for (i, a) in enumerate(fields), (j, b) in enumerate(fields)
            P[nodes+i, nodes+j] = -part(tm[1, pair(a, b)])
        end
    end

    # The vertical field differs from the slope of the TM voltage by `ratio` of itself,
    # and by that of a source at the same place. The difference of both large terms
    # would have no digits left.
    ratio = Dict(l => T[_planar_field_ratio(stack.layers[l], omega, k2) for k2 in square] for l in vlay)
    R = zeros(ComplexF64, n, n)
    for (i, f) in enumerate(families), j in i:length(families)
        s = families[j]
        a, b = elements[i], elements[j]
        v = view(tm, :, pair(a, b))
        if vertical[i] && vertical[j]
            la, lb = _via_elem_layer(a), _via_elem_layer(b)
            xa, xb = ratio[la], ratio[lb]
            if la == lb
                overlap = _via_overlap(_via_elem_kind(a), _via_elem_kind(b), stack.layers[la].thickness)
                filament = 1im * overlap / (omega * stack.layers[la].epsr_z * _EPS0)
                for t in eachindex(kernel)
                    m, l = mlist[t], nlist[t]
                    shape = pec ? modes.is[m] * modes.js[l] : modes.ic[m] * modes.jc[l]
                    kernel[t] = iszero(v[t]) ? 0 :
                        -xa[t] * (v[t] + (1 - xa[t]) * (v[t] + filament / shape))
                end
            else
                kernel .= .-v .* (xa .+ xb .- xa .* xb)
            end
            for (level, p) in ends[a], (other, q) in ends[b]
                kernel .-= p * q .* view(te, :, pair(level, other))
            end
        elseif vertical[i] || vertical[j]
            # The sign of the slope changes with the kind of wall.
            via, other = vertical[i] ? (a, b) : (b, a)
            kernel .= .-v .* ratio[_via_elem_layer(via)]
            for (level, p) in ends[via]
                kernel .-= (pec ? p : -p) .* view(te, :, pair(level, other))
            end
            kernel .*= slope(vertical[i] ? s : f)
        elseif _is_xdir(f.kind) == _is_xdir(s.kind)
            kernel .= .-view(te, :, pair(a, b)) .* square
        else
            continue
        end
        add!(R, f, s)
    end
    part === identity || return _PlanarSplitReactions(D, P, sparse(Int[], Int[], ComplexF64[], n, n), R)
    ohmic(p, q, value, _...) = (R[p, q] += value; nothing)
    _planar_sheet_loss_entries(ohmic, basis, grid, surface_zs, sheet_coupling_zs)
    _planar_bulk_loss_entries(ohmic, basis, grid, stack, prob.vias, prob.vols,
        _planar_bulk_resistivities(via_sigma, length(prob.vias), "via_sigma"),
        _planar_bulk_resistivities(volume_sigma, length(prob.vols), "volume_sigma"))
    rows, cols, values = Int[], Int[], ComplexF64[]
    _planar_brick_constitutive_entries(basis, grid, stack, prob.bricks, omega) do p, q, value, _...
        push!(rows, p); push!(cols, q); push!(values, value)
    end
    return _PlanarSplitReactions(D, P, sparse(rows, cols, values, n, n), R)
end

# (high, low) + a*b with twice the digits of Float64
@inline function _planar_double_add(high, low, a, b)
    product = a * b
    total = high + product
    recovered = total - high
    return total, low + (fma(a, b, -product) + (high - (total - recovered)) + (product - recovered))
end

# total .+= A*(x + tail). Each row of `total` holds a real and an imaginary
# part with twice the digits of Float64, as (value, tail, value, tail).
@inline function _planar_double_add!(total, i, a::ComplexF64, x::ComplexF64, tail::ComplexF64)
    (ar, ai), (xr, xi), (tr, ti) = reim(a), reim(x), reim(tail)
    @inbounds begin
        high, low = _planar_double_add(total[i, 1], total[i, 2] + (ar * tr - ai * ti), ar, xr)
        total[i, 1], total[i, 2] = _planar_double_add(high, low, -ai, xi)
        high, low = _planar_double_add(total[i, 3], total[i, 4] + (ar * ti + ai * tr), ar, xi)
        total[i, 3], total[i, 4] = _planar_double_add(high, low, ai, xr)
    end
    return nothing
end

function _planar_double_mul!(total, A::AbstractMatrix{ComplexF64}, x, tail)
    size(A) == (size(total, 1), length(x)) || throw(DimensionMismatch("matrix and vector sizes differ"))
    @inbounds for j in axes(A, 2)
        @simd ivdep for i in axes(A, 1)
            _planar_double_add!(total, i, A[i, j], x[j], tail[j])
        end
    end
    return total
end

function _planar_double_mul!(total, A::SparseMatrixCSC, x, tail)
    for j in axes(A, 2), k in nzrange(A, j)
        _planar_double_add!(total, rowvals(A)[k], ComplexF64(nonzeros(A)[k]), x[j], tail[j])
    end
    return total
end

function _planar_double_mul!(total, A::Transpose{Float64,<:SparseMatrixCSC}, x, tail)
    D = parent(A)
    for i in axes(D, 2), k in nzrange(D, i)
        _planar_double_add!(total, i, ComplexF64(nonzeros(D)[k]), x[rowvals(D)[k]], tail[rowvals(D)[k]])
    end
    return total
end

# rhs - Z*x for currents x of Float64. A workspace `total` can be given.
function _planar_double_residual!(out, Z, x, rhs, total=Matrix{Float64}(undef, length(x), 4))
    fill!(total, 0)
    _planar_double_mul!(total, Z, x, _PlanarNoTail())
    return _planar_double_difference!(out, rhs, total)
end

struct _PlanarNoTail end
@inline Base.getindex(::_PlanarNoTail, _) = zero(ComplexF64)

function _planar_double_difference!(out, rhs, total)
    @inbounds for i in eachindex(out, rhs)
        out[i] = complex((real(rhs[i]) - total[i, 1]) - total[i, 2], (imag(rhs[i]) - total[i, 3]) - total[i, 4])
    end
    return out
end

_planar_double(x) = (value = ComplexF64.(x); (value, ComplexF64.(x .- value)))
_planar_double(total::Matrix{Float64}) = (complex.(total[:, 1], total[:, 3]), complex.(total[:, 2], total[:, 4]))

# rhs - Z*X for currents with more digits than Float64
function _planar_split_residual!(out, S::_PlanarSplitReactions, X, rhs)
    for p in axes(rhs, 2)
        x = view(X, :, p)
        potentials = _planar_double_mul!(zeros(size(S.potentials, 1), 4), S.potentials,
            _planar_double(S.charges * x)...)
        total = _planar_double_mul!(zeros(length(x), 4), S.remainder, _planar_double(x)...)
        _planar_double_mul!(total, S.capacitive, _planar_double(x)...)
        _planar_double_mul!(total, transpose(S.charges), _planar_double(potentials)...)
        _planar_double_difference!(view(out, :, p), view(rhs, :, p), total)
    end
    return out
end

# Factors of (R + scale*(transpose(D)*P*D + C)) ./ (weights*transpose(weights)),
# and the scale. A smaller part of the charges leaves more digits to the loops,
# but needs a correction of the other currents, whose error grows as 1/scale^2.
# Both errors are equal at this scale.
function _planar_split_factor(S::_PlanarSplitReactions, weights)
    M = similar(S.remainder)
    for j in eachindex(weights)
        mul!(view(M, :, j), transpose(S.charges), S.potentials * S.charges[:, j])
    end
    for j in eachindex(weights), k in nzrange(S.capacitive, j)
        M[rowvals(S.capacitive)[k], j] += nonzeros(S.capacitive)[k]
    end
    ratios = [abs(S.remainder[i, i] / M[i, i]) for i in eachindex(weights) if !iszero(M[i, i])]
    scale = isempty(ratios) ? 1.0 : min(1.0, cbrt(minimum(ratios) * maximum(ratios) / eps()))
    M .= (S.remainder .+ scale .* M) ./ (weights .* transpose(weights))
    return lu!(M), scale
end

# The currents and a correction with many digits, and Float64 arrays of the same size
_planar_split_solve_bytes(n, ports) = _checked_payload_sum("planar split solve",
    _checked_array_payload_bytes(UInt8, _planar_wide_complex_payload(_planar_dense_current_precision(n)), n, 2ports + 2),
    _checked_array_payload_bytes(ComplexF64, n, 6ports))

# Currents with `bits` digits and the residuals that they leave. The voltages
# agree with `rhs` to `rtol`. This says little about currents around loops, whose
# voltages are small. They are accurate if the last correction was small, too.
function _planar_split_currents(S::_PlanarSplitReactions, rhs, weights, rtol, bits)
    factor, scale = _planar_split_factor(S, weights)
    solve!(v) = (v ./= weights; ldiv!(factor, v); v ./= weights)
    ratio(a, b) = maximum(norm(view(a, :, p)) / norm(view(b, :, p)) for p in axes(rhs, 2))
    return setprecision(BigFloat, bits) do
        setrounding(BigFloat, RoundNearest) do
            X, previous, change = zeros(Complex{BigFloat}, size(rhs)), Inf, Inf
            while true
                residual = _planar_split_residual!(similar(rhs), S, X, rhs)
                relative = ratio(residual ./ weights, rhs ./ weights)
                progress = relative < previous / 2
                relative <= rtol && !(progress && change > 1e-12) && return X, residual
                progress || throw(ErrorException(
                    "planar currents do not converge: relative voltage residual $relative > $rtol; " *
                    "the frequency is too low for these cells or at a box resonance, or there are " *
                    "too few modes for thin triangles"))
                step = Complex{BigFloat}.(solve!(copy(residual)))
                if scale < 1
                    # The sum of both terms needs all digits.
                    potentials = S.potentials * ComplexF64.(S.charges * step)
                    rest = transpose(S.charges) * potentials .+ S.capacitive * ComplexF64.(step)
                    step .+= scale .* solve!((scale - 1) .* rest)
                end
                X .+= step
                previous, change = relative, ratio(ComplexF64.(step) .* weights, ComplexF64.(X) .* weights)
            end
        end
    end
end
