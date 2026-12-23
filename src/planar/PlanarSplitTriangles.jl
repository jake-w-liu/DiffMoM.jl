# Separate parts of the reactions (see PlanarSplitReactions.jl) for currents on
# triangles, alone and together with vias and thick metal. Each triangle holds one
# charge, spread evenly, and each edge at a magnetic wall another one.

# The matrix D and the places of its charges: (level, triangle, 0) or (level, 0, edge)
function _planar_triangle_charges(prob::PlanarConformalProblem)
    (; basis, mesh) = prob
    nodes = [(level, t, 0) for (t, level) in enumerate(mesh.interfaces)]
    prob.sidewalls === WALL_PEC || append!(nodes,
        [(basis.interfaces[b], 0, b) for b in eachindex(basis.width) if iszero(basis.triangles[2, b])])
    sort!(nodes)
    place = Dict((t, b) => k for (k, (_, t, b)) in enumerate(nodes))
    rows, cols, values = Int[], Int[], Float64[]
    for (b, width) in enumerate(basis.width)
        # The current flows from the first triangle to the second, or from the wall.
        t, u = basis.triangles[1, b], basis.triangles[2, b]
        from, to = iszero(u) ? ((0, b), (t, 0)) : ((t, 0), (u, 0))
        for (node, charge) in ((from, -width), (to, width))
            haskey(place, node) || continue
            push!(rows, place[node]); push!(cols, b); push!(values, charge)
        end
    end
    return sparse(rows, cols, values, length(nodes), length(basis.width)), nodes
end

# Mean of the potential of a mode over each charge: sin(kx*x)*sin(ky*y) between
# electric walls, cos(kx*x)*cos(ky*y) between magnetic walls
function _planar_triangle_potentials!(means, prob, nodes, kx, ky)
    (; basis, mesh) = prob
    for (k, (_, t, b)) in enumerate(nodes)
        plus, minus = map((ky, -ky)) do ky
            if iszero(t)
                (x, y), (u, v) = eachcol(view(mesh.vertices, :, view(basis.edges, :, b)))
                cos((kx * (x + u) + ky * (y + v)) / 2) * _sinc0((kx * (x - u) + ky * (y - v)) / 2)
            else
                center, offsets = _planar_triangle_offsets(view(mesh.vertices, :, view(mesh.triangles, :, t)))
                real(first(_planar_triangle_centroid_moments(center, offsets, 2.0, kx, ky)))
            end
        end
        means[k] = (prob.sidewalls === WALL_PEC ? minus - plus : plus + minus) / 2
    end
    return means
end

# Weights of the currents on triangles in each mode, first all TE, then all TM, and
# those of their charges
function _planar_triangle_mode_weights(prob, nodes, modes, mlist, nlist, cache)
    n, count = length(prob.basis.width), length(mlist)
    currents, charges = Matrix{Float64}(undef, n, 2count), Matrix{Float64}(undef, length(nodes), count)
    for (k, (m, l)) in enumerate(zip(mlist, nlist))
        kx, ky = modes.kx[m], modes.ky[l]
        _planar_conformal_cached_weights!(view(currents, :, k), view(currents, :, count + k), prob, kx, ky, cache)
        _planar_triangle_potentials!(view(charges, :, k), prob, nodes, kx, ky)
    end
    return currents, charges
end

# Adds left*transpose(right) to a block of Z, of a block on the diagonal the lower half
function _planar_add_modes!(Z, rows, cols, left::Matrix{ComplexF64}, right)
    target, real_left = reinterpret(Float64, Z), reinterpret(Float64, left)
    for strip in Iterators.partition(eachindex(cols), 64)
        start = rows == cols ? first(strip) : 1
        mul!(view(target, 2(first(rows) + start)-3:2last(rows), cols[strip]),
            view(real_left, 2start-1:2length(rows), :), transpose(view(right, strip, :)), 1.0, 1.0)
    end
    return nothing
end

function _planar_symmetric!(Z)
    for q in axes(Z, 2), p in q+1:size(Z, 1)
        Z[q, p] = Z[p, q]
    end
    all(isfinite, Z) || throw(ArgumentError("planar modal kernel is non-finite: frequency is at a box resonance"))
    return Z
end

const _PLANAR_SPLIT_MODES = 128  # summed at once
_planar_mode_blocks(mx, my) = Iterators.partition(CartesianIndices((Int(mx), Int(my))), _PLANAR_SPLIT_MODES)

function _planar_split_reactions(prob::PlanarConformalProblem, omega::ComplexF64;
        mx::Integer=_planar_conformal_mode_counts(prob)[1], my::Integer=_planar_conformal_mode_counts(prob)[2],
        surface_zs=0.0, max_bytes::Integer, reserved::Integer)
    (; basis, mesh, stack) = prob
    D, nodes = _planar_triangle_charges(prob)
    n, nq, levels = length(basis.width), length(nodes), unique(basis.interfaces)
    _enforce_payload_limit(_checked_payload_sum("planar split solve", reserved,
        _checked_array_payload_bytes(ComplexF64, n, n, 2), # R and the factors
        _checked_array_payload_bytes(ComplexF64, nq, nq),
        _checked_array_payload_bytes(Float64, 6n + 3nq + 4length(mesh.interfaces), _PLANAR_SPLIT_MODES),
        _checked_array_payload_bytes(ComplexF64, 2length(levels)^2, _PLANAR_SPLIT_MODES)),
        max_bytes, "planar split solve", "max_bytes")
    R, P = zeros(ComplexF64, n, n), zeros(ComplexF64, nq, nq)
    _planar_conformal_loss_entries((p, q, value) -> (R[p, q] += value; nothing), prob, surface_zs)
    modes = planar_mode_grid(CellGrid(stack.a, stack.b, 1, 1; walls=prob.sidewalls), mx, my)
    cte, ctm, scratch, _, _ = _planar_mode_workspace(length(stack.layers), false, false)
    cache = _planar_conformal_triangle_cache(prob)
    pairs = [(a, b) for a in levels for b in levels]
    rows = [searchsorted(basis.interfaces, level) for level in levels]
    places = [searchsorted(nodes, level; by=first) for level in levels]
    for block in _planar_mode_blocks(mx, my)
        mlist, nlist = [i[1] for i in block], [i[2] for i in block]
        te = Matrix{ComplexF64}(undef, length(block), length(pairs)); tm = similar(te)
        _planar_mode_voltages!(te, tm, cte, ctm, scratch, stack, omega, modes, mlist, nlist, pairs)
        W, Q = _planar_triangle_mode_weights(prob, nodes, modes, mlist, nlist, cache)
        for i in eachindex(levels), j in 1:i
            a, b = view(te, :, (i - 1) * length(levels) + j), view(tm, :, (i - 1) * length(levels) + j)
            # The TE voltage acts on both weights, whose products add up to k^2 times
            # that of the currents.
            _planar_add_modes!(R, rows[i], rows[j], .-view(W, rows[i], :) .* transpose([a; a]), view(W, rows[j], :))
            _planar_add_modes!(P, places[i], places[j], view(Q, places[i], :) .* transpose(a .- b), view(Q, places[j], :))
        end
    end
    return _PlanarSplitReactions(D, _planar_symmetric!(P), sparse(Int[], Int[], ComplexF64[], n, n), _planar_symmetric!(R))
end

# Moves the charge of each cell that is made up of triangles onto these. Otherwise a
# loop through triangles and vias would leave charges, of which only rounded
# potentials cancel. The parts of the triangles add up to the area of the cell exactly.
function _planar_cells_to_triangles(mesh, grid, nodes, charges, n)
    area = grid.dx * grid.dy
    units = Int(area / eps(area))
    inside = _planar_triangles_in_cells(mesh, grid)
    place = Dict(t => k for (k, (_, t, _)) in enumerate(nodes))
    moved = sparse(1.0LinearAlgebra.I, n, n)
    for f in charges, (node, z) in zip(f.indices, f.lattice)
        parts = get(inside, (f.element, rem(z - 1, 2grid.nx), (z - 1) ÷ 2grid.nx), nothing)
        parts === nothing && continue
        _planar_cell_filled(parts) || continue
        shares = round.(Int, units .* last.(parts))
        shares[argmax(shares)] += units - sum(shares)
        moved[length(nodes)+node, length(nodes)+node] = 0
        for ((t, _), share) in zip(parts, shares)
            moved[place[t], length(nodes)+node] = share * eps(area)
        end
    end
    return dropzeros!(moved)
end

function _planar_split_reactions(prob::PlanarHybridProblem, omega::ComplexF64;
        mx::Integer=_planar_hybrid_modes(prob)[1], my::Integer=_planar_hybrid_modes(prob)[2],
        surface_zs=0.0, via_sigma=Inf, volume_sigma=Inf, max_bytes::Integer, reserved::Integer)
    (; conformal, bulk, stack) = prob
    grid, basis = bulk.grid, bulk.basis
    nc, nr = length(conformal.basis.width), planar_basis_count(basis)
    of_triangles(reserved) = _planar_split_reactions(conformal, omega; mx, my, surface_zs, max_bytes, reserved)
    of_bulk(reserved) = _planar_split_reactions(bulk, omega; mx, my, via_sigma, volume_sigma, max_bytes, reserved)
    nr == 0 && return of_triangles(reserved)
    nc == 0 && return of_bulk(reserved)
    first_part = of_triangles(reserved)
    second_part = of_bulk(_checked_payload_sum("planar split solve", reserved,
        _checked_array_payload_bytes(ComplexF64, nc, nc), sizeof(first_part.potentials)))
    (; modes, families, elements, charges) = _planar_split_families(bulk; mx, my)
    _, nodes = _planar_triangle_charges(conformal)
    n, nq, ns = nc + nr, length(nodes), size(second_part.potentials, 1)
    _enforce_payload_limit(_checked_payload_sum("planar split solve", reserved,
        _checked_array_payload_bytes(ComplexF64, n, n, 2),
        _checked_array_payload_bytes(ComplexF64, nq + ns, nq + ns, 2),
        _checked_array_payload_bytes(Float64, 2nc + nq + 8nr + 3ns, _PLANAR_SPLIT_MODES),
        _checked_array_payload_bytes(Float64, mx + my, nr)), max_bytes, "planar split solve", "max_bytes")
    join(a, b) = (Z = zeros(ComplexF64, size(a) .+ size(b));
        Z[axes(a)...] = a; Z[size(a, 1)+1:end, size(a, 2)+1:end] = b; Z)
    R, P = join(first_part.remainder, second_part.remainder), join(first_part.potentials, second_part.potentials)

    pec = grid.walls === WALL_PEC
    levels = unique(conformal.basis.interfaces)
    members = unique([elements; [f.element for f in charges]])
    pairs = [(level, member) for level in levels for member in members]
    column = Dict(pair => k for (k, pair) in enumerate(pairs))
    vlay = sort!(unique(Int[_via_elem_layer(e) for e in members if _is_via_elem(e)]))
    volay = sort!(unique(Int[_vol_elem_layer(e) for e in members if _is_vol_elem(e)]))
    cte, ctm, scratch, vsts, volsts = _planar_mode_workspace(length(stack.layers), !isempty(vlay), !isempty(volay))
    cache = _planar_conformal_triangle_cache(conformal)
    fx, fy = Matrix{Float64}(undef, modes.mx, nr), Matrix{Float64}(undef, modes.my, nr)
    for b in 1:nr
        _basis_fx!(view(fx, :, b), basis, b, modes, grid)
        _basis_fy!(view(fy, :, b), basis, b, modes, grid)
    end
    shape(side, m, place, cells) = 2real(side[m] * cispi((m - 1) * place / cells))
    for block in _planar_mode_blocks(mx, my)
        mlist, nlist = [i[1] for i in block], [i[2] for i in block]
        count = length(block)
        te = Matrix{ComplexF64}(undef, count, length(pairs)); tm = similar(te)
        _planar_mode_voltages!(te, tm, cte, ctm, scratch, stack, omega, modes, mlist, nlist, pairs, vsts, vlay, volsts, volay)
        W, Q = _planar_triangle_mode_weights(conformal, nodes, modes, mlist, nlist, cache)
        wte, wtm = Matrix{Float64}(undef, count, nr), Matrix{Float64}(undef, count, nr)
        _planar_weight_block!(wte, wtm, mlist, nlist, modes, fx, fy, basis)
        for level in levels
            left = zeros(ComplexF64, nr, 2count)
            for (family, element) in zip(families, elements)
                voltage = te[:, column[(level, element)]]
                kernel = -voltage
                if _is_via_kind(family.kind)
                    layer = stack.layers[_via_elem_layer(element)]
                    kernel .= .-view(tm, :, column[(level, element)]) .* (_planar_field_ratio(layer, omega,
                        modes.kx[m]^2 + modes.ky[l]^2) for (m, l) in zip(mlist, nlist))
                    for (other, _, _, _, charge) in _planar_charge_stencil(_via_elem_kind(element), element, grid)
                        haskey(column, (level, other)) || continue
                        kernel .-= (pec ? charge : -charge) .* view(te, :, column[(level, other)])
                    end
                end
                for b in family.indices, k in 1:count
                    left[b, k] = -voltage[k] * wte[k, b]
                    left[b, count+k] = kernel[k] * wtm[k, b]
                end
            end
            cols = searchsorted(conformal.basis.interfaces, level)
            _planar_add_modes!(R, nc+1:n, cols, left, view(W, cols, :))
            left = zeros(ComplexF64, ns, count)
            for f in charges, (node, z) in zip(f.indices, f.lattice)
                x, y = rem(z - 1, 2grid.nx), (z - 1) ÷ 2grid.nx
                k = column[(level, f.element)]
                for (q, (m, l)) in enumerate(zip(mlist, nlist))
                    left[node, q] = (te[q, k] - tm[q, k]) * shape(f.xplus, m, x, grid.nx) * shape(f.yplus, l, y, grid.ny)
                end
            end
            cols = searchsorted(nodes, level; by=first)
            _planar_add_modes!(P, nq+1:nq+ns, cols, left, view(Q, cols, :))
        end
    end
    D = _planar_cells_to_triangles(conformal.mesh, grid, nodes, charges, nq + ns) *
        SparseArrays.blockdiag(first_part.charges, second_part.charges)
    used = sort!(unique(rowvals(D)))
    return _PlanarSplitReactions(D[used, :], _planar_symmetric!(P)[used, used],
        SparseArrays.blockdiag(first_part.capacitive, second_part.capacitive), _planar_symmetric!(R))
end

# Currents from the separate parts and the residuals of their voltages, relative to `rhs`
function _planar_separate_currents(prob, omega, rhs, weights; max_bytes, reserved, options...)
    parts = _planar_split_reactions(prob, omega; max_bytes, options...,
        reserved=_checked_payload_sum("planar split solve", reserved, _planar_split_solve_bytes(size(rhs)...)))
    X, left = _planar_split_currents(parts, rhs, weights, _PLANAR_DENSE_VOLTAGE_RTOL,
        _planar_dense_current_precision(length(weights)))
    return ComplexF64.(X), [norm(view(left, :, p) ./ weights) / norm(view(rhs, :, p) ./ weights) for p in axes(rhs, 2)]
end
