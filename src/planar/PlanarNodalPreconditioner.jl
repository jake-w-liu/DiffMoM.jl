# Preconditioner of the planar FFT solver.
#
# Every reaction is the sum of a part between charges and a remainder,
#     Z = transpose(D) * P * D + R.
# D holds the charges that each current leaves on the cells of an interface or
# volume layer and on the edge where a half rooftop ends. P is the potential of
# one charge at another, R the reaction of the vector potential with all ohmic
# and polarization terms. A loop current has no charge and only the small
# reaction R. An approximation keeps the loops if D stays exact.
# Sparse approximate inverses of P and R from the neighbours within one cell on
# all levels are capacitances C and branch admittances K, and
#     inv(inv(K) + transpose(D)*inv(C)*D) = K - K*transpose(D)*inv(C + D*K*transpose(D))*D*K
# needs the factors of a nodal matrix with one equation for each charge.
# Between magnetic walls a uniform vertical field adds V*U*transpose(V), where V
# sums the vertical currents of each element. It is large at low frequencies,
# where no net current can cross the box, and is included exactly.

# Kinds of charge families: a cell has the shape of a uniform via.
const _CHARGE_CELL = _BASIS_VIA_U
const _CHARGE_X_LINE = UInt8(22)  # line on an x edge
const _CHARGE_Y_LINE = UInt8(23)  # line on a y edge

struct _PlanarNodalPreconditioner{F}
    weights::Vector{Float64}
    admittance::SparseMatrixCSC{ComplexF64,Int}
    capacitance::SparseMatrixCSC{ComplexF64,Int}
    charges::SparseMatrixCSC{Float64,Int}
    nodal::F
    uniform::Matrix{Float64}         # V
    correction::Matrix{ComplexF64}
    total::Vector{ComplexF64}
    current::Vector{ComplexF64}
    charge::Vector{ComplexF64}
    potential::Vector{ComplexF64}
end

Base.size(P::_PlanarNodalPreconditioner) = size(P.admittance)
Base.size(P::_PlanarNodalPreconditioner, d::Integer) = size(P.admittance, d)
Base.eltype(::Type{<:_PlanarNodalPreconditioner}) = ComplexF64

function LinearAlgebra.mul!(y::AbstractVector, P::_PlanarNodalPreconditioner, x::AbstractVector)
    P.current .= P.weights .* x
    mul!(y, P.admittance, P.current)
    mul!(P.charge, P.charges, y)
    for refine in (false, true)
        ldiv!(P.potential, P.nodal, P.charge)
        mul!(P.current, transpose(P.charges), P.potential)
        mul!(y, P.admittance, P.current, -1, 1)
        # Where the potentials balance the applied voltage, `y` is a small
        # difference of large currents. The charges that it leaves beyond
        # those of the potentials are rounding errors, and are removed.
        refine || (mul!(P.charge, P.charges, y); mul!(P.charge, P.capacitance, P.potential, -1, 1))
    end
    if !isempty(P.total)
        mul!(P.total, transpose(P.uniform), y)
        mul!(y, P.correction, P.total, -1, 1)
    end
    return y
end

# Charges of a unit current as (level, kind, steps to the cell or edge, charge).
# Levels are numbered like elements: interfaces, and volume layers as negative
# numbers.
function _planar_charge_stencil(kind::UInt8, element::Int, grid::CellGrid)
    if _is_via_kind(kind)
        layer = _via_elem_layer(element)
        lower = kind == _BASIS_VIA_T ? _vol_elem(layer) : layer - 1
        return ((layer, _CHARGE_CELL, 0, 0, 1.0), (lower, _CHARGE_CELL, 0, 0, -1.0))
    end
    k, x = _sheet_kind(kind), _is_xdir(kind)
    q = 1 / (x ? grid.dx : grid.dy)
    line = x ? _CHARGE_X_LINE : _CHARGE_Y_LINE
    high = (element, _CHARGE_CELL, 0, 0, q)
    low = (element, _CHARGE_CELL, x ? -1 : 0, x ? 0 : -1, -q)
    k in (_BASIS_X_LO, _BASIS_Y_LO) && return (high, (element, line, 0, 0, -1.0))
    k in (_BASIS_X_HI, _BASIS_Y_HI) && return (low, (element, line, 0, 0, 1.0))
    return (high, low)
end

function _planar_charge_family(grid, mg, level, kind, indices, lattice)
    pec = grid.walls === WALL_PEC
    side(transform, n, line) = [_ufft_trig_coefficient(pec, true) *
        (line ? 1.0 : transform[m] * cispi((m - 1) / 2n)) for m in eachindex(transform)]
    xplus = side(mg.tx_rect_sin, grid.nx, kind == _CHARGE_X_LINE)
    yplus = side(mg.ty_rect_sin, grid.ny, kind == _CHARGE_Y_LINE)
    return _PlanarUFFTFamily(level, kind, indices, lattice, xplus, conj(xplus), yplus, conj(yplus))
end

# The matrix D and the families of its rows. Charges on grounded covers and
# walls have no potential and are left out.
function _planar_charges(prob::PlanarProblem, families, modes, elements, n::Int)
    grid, px, nlayer = prob.grid, 2prob.grid.nx, length(prob.stack.layers)
    pec = grid.walls === WALL_PEC
    grounded(level) = level == 0 && prob.stack.bottom.kind === TERM_PEC ||
        level == nlayer && prob.stack.top.kind === TERM_PEC
    node = Dict{Tuple{Int,UInt8,Int},Int}()
    rows, cols, values = Int[], Int[], Float64[]
    for (family, element) in zip(families, elements)
        for (level, kind, sx, sy, charge) in _planar_charge_stencil(family.kind, element, grid)
            grounded(level) && continue
            for (b, z) in zip(family.indices, family.lattice)
                x, y = rem(z - 1, px) + sx, (z - 1) ÷ px + sy
                pec && (kind == _CHARGE_X_LINE && x in (0, grid.nx) ||
                    kind == _CHARGE_Y_LINE && y in (0, grid.ny)) && continue
                push!(rows, get!(node, (level, kind, x + 1 + px * y), length(node) + 1))
                push!(cols, b); push!(values, charge)
            end
        end
    end
    groups = Dict{Tuple{Int,UInt8},NTuple{2,Vector{Int}}}()
    for ((level, kind, lattice), k) in node
        members = get!(() -> (Int[], Int[]), groups, (level, kind))
        push!(members[1], k); push!(members[2], lattice)
    end
    charges = [_planar_charge_family(grid, modes, level, kind, groups[(level, kind)]...)
        for (level, kind) in sort!(collect(keys(groups)))]
    return sparse(rows, cols, values, length(node), n), charges
end

# A product of two modal shapes is a sum of a term in the difference and one in
# the sum of their lattice places. Columns -reach:reach of the first half hold
# the difference, those of the second half the sum, which is small only for two
# places near one wall.
function _planar_near_modes(f, s, n, reach)
    width = 2reach + 1
    M = Matrix{Float64}(undef, length(f), 2width)
    for u in -reach:reach, m in eachindex(f)
        phase = cispi((m - 1) * u / n)
        M[m, u+reach+1] = 2real(f[m] * conj(s[m]) * phase)
        M[m, width+u+reach+1] = 2real(f[m] * s[m] * phase)
    end
    return M
end

@inline function _planar_near_value(table, grid, a, b, reach)
    px, py, width = 2grid.nx, 2grid.ny, 2reach + 1
    xa, ya, xb, yb = rem(a - 1, px), (a - 1) ÷ px, rem(b - 1, px), (b - 1) ÷ px
    value = zero(ComplexF64)
    for (iy, v) in ((0, ya - yb), (width, ya + yb))
        v = mod(v + grid.ny, py) - grid.ny
        abs(v) <= reach || continue
        for (ix, u) in ((0, xa - xb), (width, xa + xb))
            u = mod(u + grid.nx, px) - grid.nx
            abs(u) <= reach && (value += table[ix+u+reach+1, iy+v+reach+1])
        end
    end
    return value
end

_planar_parallel(f, s) = _is_via_kind(f.kind) == _is_via_kind(s.kind) &&
    _is_xdir(f.kind) == _is_xdir(s.kind)

# Tables of P for all pairs of charge families and of R for all pairs of
# parallel current families, summed over the modes of the operator, and the
# matrix U for the vertical elements in ascending order.
function _planar_near_tables(prob::PlanarProblem, A::PlanarUFFTOperator, omega,
        elements, charges, available=typemax(Int); reach::Int=2)
    grid, mg, stack = prob.grid, A.modes, prob.stack
    via = [_is_via_kind(f.kind) for f in A.families]
    levels = sort!(unique([[f.element for f in charges]; elements[.!via]]))
    columns = sort!(unique(elements[via]))
    nl, nv = length(levels), length(columns)
    mx, my, size2 = mg.mx, mg.my, 2(2reach + 1)
    # Rows of modes per block: about 64 MB for the kernels of all pairs.
    nrow = clamp(2^21 ÷ (mx * (nl^2 + nv^2)), 1, my)
    count2 = BigInt(length(charges))^2 + BigInt(length(A.families))^2
    pec = grid.walls === WALL_PEC
    16size2^2 * count2 + (pec ? 32 : 48) * BigInt(mx) * nrow * (nl^2 + nv^2) +
        8BigInt(size2) * (mx + my) * min(count2, 81) + 48BigInt(mx) * (nrow + size2) <= available || return nothing
    pairs = [[(a, b) for b in levels for a in levels]; [(a, b) for b in columns for a in columns]]
    column = Dict(e => k for (k, e) in enumerate(levels))
    # Ends of each vertical element among the levels.
    ends = [[(column[level], charge) for (level, _, _, _, charge) in
        _planar_charge_stencil(_via_elem_kind(e), e, grid) if haskey(column, level)] for e in columns]
    # Families of one kind share their transforms.
    xmodes, ymodes = Dict{NTuple{2,UInt8},Matrix{Float64}}(), Dict{NTuple{2,UInt8},Matrix{Float64}}()
    for set in (charges, A.families), f in set, s in set
        set === charges || _planar_parallel(f, s) || continue
        get!(() -> _planar_near_modes(f.xplus, s.xplus, grid.nx, reach), xmodes, (f.kind, s.kind))
        get!(() -> _planar_near_modes(f.yplus, s.yplus, grid.ny, reach), ymodes, (f.kind, s.kind))
    end
    P = [zeros(ComplexF64, size2, size2) for _ in charges, _ in charges]
    R = [zeros(ComplexF64, (_planar_parallel(f, s) ? (size2, size2) : (0, 0))...)
        for f in A.families, s in A.families]
    U = zeros(ComplexF64, nv, nv)
    vlay = sort!(unique(Int[_via_elem_layer(e) for e in columns]))
    volay = sort!(unique(Int[_vol_elem_layer(e) for e in levels if _is_vol_elem(e)]))
    cte, ctm, scratch, vsts, volsts = _planar_mode_workspace(length(stack.layers), !isempty(vlay), !isempty(volay))
    te = Matrix{ComplexF64}(undef, mx * nrow, length(pairs)); tm = similar(te)
    # Between magnetic walls no TE mode has an index zero. The split takes the
    # values that these modes have between electric walls, to vary smoothly.
    unused = pec ? te : similar(te)
    electric = pec ? mg : planar_mode_grid(CellGrid(grid.a, grid.b, grid.nx, grid.ny), mx, my)
    mlist = repeat(1:mx, nrow); nlist = similar(mlist)
    kernel = Matrix{Float64}(undef, 2mx, nrow)
    partial = Matrix{Float64}(undef, 2mx, size2)
    function add!(T, f, s, rows)
        Y, X = view(ymodes[(f.kind, s.kind)], rows, :), xmodes[(f.kind, s.kind)]
        mul!(partial, view(kernel, :, 1:length(rows)), Y)
        for v in axes(T, 2), u in axes(T, 1)
            re = im = 0.0
            for m in 1:mx
                re += X[m, u] * partial[2m-1, v]; im += X[m, u] * partial[2m, v]
            end
            T[u, v] += complex(re, im)
        end
    end
    for row in 1:nrow:my
        rows = row:min(my, row + nrow - 1)
        count = mx * length(rows)
        for c in 1:count
            nlist[c] = row + (c - 1) ÷ mx
        end
        voltages!(te, tm, modes) = _planar_mode_voltages!(view(te, 1:count, :), view(tm, 1:count, :), cte, ctm,
            scratch, stack, omega, modes, view(mlist, 1:count), view(nlist, 1:count), pairs, vsts, vlay, volsts, volay)
        voltages!(te, tm, electric)
        pec || voltages!(unused, tm, mg)
        potential(c, pair) = te[c, pair] - tm[c, pair]  # of a charge
        fill_kernel!(value) = for c in 1:count
            z = value(c)
            kernel[2c-1], kernel[2c] = real(z), imag(z)
        end
        for (pair, (a, b)) in enumerate(view(pairs, 1:nl*nl))
            fill_kernel!(c -> potential(c, pair))
            for (i, f) in enumerate(charges), (j, s) in enumerate(charges)
                f.element == a && s.element == b && add!(P[i, j], f, s, rows)
            end
            fill_kernel!(c -> -te[c, pair] * (mg.kx[mlist[c]]^2 + mg.ky[nlist[c]]^2))
            for (i, f) in enumerate(A.families), (j, s) in enumerate(A.families)
                elements[i] == a && elements[j] == b && !via[i] && !isempty(R[i, j]) && add!(R[i, j], f, s, rows)
            end
        end
        for a in 1:nv, b in 1:nv
            pair = nl * nl + a + nv * (b - 1)
            fill_kernel!() do c
                z = -tm[c, pair]
                if mlist[c] == nlist[c] == 1
                    U[a, b] = z
                    return zero(z)
                end
                for (i, p) in ends[a], (j, q) in ends[b]
                    z -= p * q * potential(c, i + nl * (j - 1))
                end
                z
            end
            for (i, f) in enumerate(A.families), (j, s) in enumerate(A.families)
                elements[i] == columns[a] && elements[j] == columns[b] && via[i] && via[j] && add!(R[i, j], f, s, rows)
            end
        end
    end
    return P, R, U
end

# Members of families by place, counted in half cells with a margin of two
# cells. The neighbours of a member are those within one cell, at its own place
# or an earlier one, for `step` 2 only with the same parity: of the currents,
# parallel ones. Members up to two cells apart in x can have one in common;
# `colptr` counts them for the columns of the approximate inverse.
function _planar_places(families, n::Int, grid::CellGrid, step::Int)
    px = 2grid.nx
    owner, lattice, next = zeros(Int, n), zeros(Int, n), zeros(Int, n)
    last = zeros(Int, 2grid.nx + 9, 2grid.ny + 9)
    for (f, family) in enumerate(families)
        k = family.kind
        xedge = k == _CHARGE_X_LINE || _is_xdir(k)
        yedge = k == _CHARGE_Y_LINE || !(xedge || _is_via_kind(k))
        for (b, z) in zip(family.indices, family.lattice)
            place = CartesianIndex(2rem(z - 1, px) + !xedge + 5, 2((z - 1) ÷ px) + !yedge + 5)
            owner[b], lattice[b], next[b] = f, z, last[place]
            last[place] = b
        end
    end
    before = [CartesianIndex(x, y) for y in -2:step:0 for x in -2:step:2 if y < 0 || x <= 0]
    around = CartesianIndex(-4, -2):CartesianIndex(step, step):CartesianIndex(4, 2)
    places = (; owner, lattice, next, last, before, around, occupied=findall(!iszero, last), colptr=ones(Int, n + 1))
    members = Int[]
    for place in places.occupied
        count = length(_planar_members!(members, places, place .+ around))
        for b in _planar_members!(members, places, (place,))
            places.colptr[b+1] = count
        end
    end
    cumsum!(places.colptr, places.colptr)
    return places
end

function _planar_members!(members, places, where)
    empty!(members)
    for place in where
        b = places.last[place]
        while b != 0
            push!(members, b)
            b = places.next[b]
        end
    end
    return sort!(members)
end

# Sparse approximate inverse of the matrix given by `tables` and `loss`: an
# incomplete elimination place by place. The columns X of the inverse of the
# matrix of all neighbours, for the members at one place with the block B among
# themselves, contribute X*inv(B)*transpose(X). The sum is positive definite as
# the matrix is, also for metal on several close levels, where inverses of
# single neighbourhoods put together are not.
function _planar_local_inverse(places, tables, grid::CellGrid, loss=nothing; reach::Int=2)
    (; owner, lattice, occupied, before, around) = places
    n, colptr = length(owner), copy(places.colptr)
    rows, values = Vector{Int}(undef, colptr[end] - 1), zeros(ComplexF64, colptr[end] - 1)
    here, near, slot = Int[], Int[], zeros(Int, n)
    for place in occupied
        _planar_members!(near, places, place .+ around)
        for b in _planar_members!(here, places, (place,))
            rows[colptr[b]:colptr[b+1]-1] = near
        end
    end
    for place in occupied
        _planar_members!(here, places, (place,))
        _planar_members!(near, places, place .+ before)
        slot[near] = eachindex(near)
        matrix = [_planar_near_value(tables[owner[a], owner[b]], grid, lattice[a], lattice[b], reach)
            for a in near, b in near]
        if loss !== nothing
            for (j, b) in enumerate(near), r in nzrange(loss, b)
                i = slot[rowvals(loss)[r]]
                i == 0 || (matrix[i, j] += nonzeros(loss)[r])
            end
        end
        columns = zeros(ComplexF64, length(near), length(here))
        for (j, b) in enumerate(here)
            columns[slot[b], j] = 1
        end
        factor = lu!(matrix; check=false)
        issuccess(factor) || return nothing
        ldiv!(factor, columns)
        block = lu!(columns[slot[here], :]; check=false)
        issuccess(block) || return nothing
        slot[near] .= 0
        part = (columns / block) * transpose(columns)
        for (j, b) in enumerate(near)
            r = colptr[b]
            for (i, a) in enumerate(near)
                while rows[r] < a  # both ascend
                    r += 1
                end
                values[r] += part[i, j]
            end
        end
    end
    return dropzeros!(SparseMatrixCSC(n, n, colptr, rows, values))
end

_planar_family_elements(prob::PlanarProblem, families) = [_basis_elem(prob.basis, first(f.indices),
    prob.sheets, prob.vias, prob.vols, prob.bricks) for f in families]

# The preconditioner and the bytes that it keeps, or nothing where `available`
# bytes do not suffice or a local matrix or the nodal matrix is singular.
function _planar_nodal_preconditioner(prob::PlanarProblem, A::PlanarUFFTOperator, omega,
        weights::Vector{Float64}, available::Integer=typemax(Int))
    grid = prob.grid
    elements = _planar_family_elements(prob, A.families)
    columns = grid.walls === WALL_PEC ? Int[] :
        sort!(unique(e for (f, e) in zip(A.families, elements) if _is_via_kind(f.kind)))
    # Lists of charges and places, and the uniform field
    lists = 384BigInt(A.n) + 32BigInt(2grid.nx + 9) * (2grid.ny + 9) + 40BigInt(A.n) * length(columns)
    available -= lists
    available >= 0 || return nothing
    D, charges = _planar_charges(prob, A.families, A.modes, elements, A.n)
    isempty(charges) && return nothing
    tables = _planar_near_tables(prob, A, omega, elements, charges, available)
    tables === nothing && return nothing
    currents = _planar_places(A.families, A.n, grid, 2)
    nodes = _planar_places(charges, size(D, 1), grid, 1)
    # A sparse entry has 24 bytes. Each current has at most two charges, and a
    # sparse product takes space for all its multiplications.
    nk, nc = BigInt(currents.colptr[end]), BigInt(nodes.colptr[end])
    24(12nk + 2nc) <= available || return nothing
    C = _planar_local_inverse(nodes, tables[1], grid)
    K = _planar_local_inverse(currents, tables[2], grid, A.local_loss)
    (C === nothing || K === nothing) && return nothing
    nodal = C + D * K * transpose(D)
    # On square grids of up to 160 x 160 cells the factors have n^(1/4) times
    # the entries of the matrix. Twice that covers the work of the elimination.
    fill = 48BigInt(nnz(nodal)) * ceil(Int, size(D, 1)^0.25)
    # The factors keep a copy of the matrix.
    kept = 24(nk + nc + nnz(nodal))
    kept + 24nnz(nodal) + fill <= available || return nothing
    factor = lu(nodal; check=false)
    issuccess(factor) && 24BigInt(nnz(factor)) <= fill || return nothing
    V, W = zeros(A.n, length(columns)), zeros(ComplexF64, A.n, length(columns))
    P = _PlanarNodalPreconditioner(weights, K, C, D, factor, V, W, ComplexF64[],
        zeros(ComplexF64, A.n), zeros(ComplexF64, size(D, 1)), zeros(ComplexF64, size(D, 1)))
    if !isempty(columns)
        for (family, element) in zip(A.families, elements)
            _is_via_kind(family.kind) || continue
            V[family.indices, searchsortedfirst(columns, element)] .= 4real(family.xplus[1] * family.yplus[1])
        end
        for k in axes(V, 2)
            mul!(view(W, :, k), P, view(V, :, k) ./ weights)
        end
        small = lu!(I + tables[3] * (transpose(V) * W); check=false)
        issuccess(small) || return nothing
        copyto!(W, W * (small \ tables[3]))
        resize!(P.total, length(columns))
    end
    return P, kept + 24nnz(factor) + lists
end

# Right preconditioner for equations divided by `weights`, and the bytes that
# it keeps. The diagonal is part of the solver's own estimate.
function _planar_ufft_preconditioner(prob::PlanarProblem, A::PlanarUFFTOperator, omega,
        weights::Vector{Float64}, available::Integer)
    nodal = _planar_nodal_preconditioner(prob, A, omega, weights, available)
    nodal === nothing || return nodal
    inverse_diagonal = _planar_ufft_diagonal(A)
    for (p, v) in enumerate(inverse_diagonal)
        isfinite(v) && !iszero(v) || throw(ArgumentError("FFT preconditioner has invalid diagonal at $p"))
        inverse_diagonal[p] = weights[p] / v
    end
    return Diagonal(inverse_diagonal), 0
end
