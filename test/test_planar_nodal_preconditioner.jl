module PlanarNodalPreconditionerTests
using DiffMoM, Test, LinearAlgebra, SparseArrays
const G = DiffMoM

# Two metal levels with vias, a volume conductor and a dielectric brick
function circuit(walls)
    grid = CellGrid(0.6e-3, 0.5e-3, 6, 5; walls)
    stack = PlanarStackup([PlanarLayer(4.0 - 0.1im, 1.0, 0.1e-3), PlanarLayer(2.2, 1.0, 0.2e-3),
        PlanarLayer(1.0, 1.0, 0.5e-3)], TERM_GND, TERM_GND, grid.a, grid.b)
    upper, lower = sheet_level(2, 6, 5), sheet_level(1, 6, 5)
    upper.mask[1:4, 2:4] .= true
    lower.mask[2:5, 2:3] .= true
    walls === WALL_PEC && (upper.connect_west[2:4] .= true)
    vias = [via_level(2, 6, 5), via_level(1, 6, 5)]
    vias[1].uni[3:4, 2:3] .= true
    vias[1].tap[3, 2:3] .= true
    vias[2].uni[5, 2] = true
    post = vol_level(3, 6, 5)
    post.mask[1:3, 3] .= true
    brick = brick_level(1, 6, 5, 6.0 - 0.1im)
    brick.mask[2:3, 4:5] .= true
    return build_planar_problem(stack, grid, [upper, lower], [PlanarPort(1, :x, 2, 2:4, 50.0)];
        vias, vols=[post], bricks=[brick])
end

# Plates of `len` x `w` cells of size `d`, one cell apart, joined by vias at
# the end. If `grounded`, vias at both ends close the loop through the ground.
function plates(levels, len, w; d=1e-4, grounded=false, walls=WALL_PEC)
    nx, ny, rows = len + 4, w + 4, 3:w+2
    stack = PlanarStackup([[PlanarLayer(4.0 - 0.01im, 1.0, d) for _ in 1:levels]; PlanarLayer(1.0, 1.0, 10d)],
        TERM_GND, TERM_GND, nx * d, ny * d)
    sheets = [sheet_level(l, nx, ny) for l in 1:levels]
    vias = [via_level(l, nx, ny) for l in (grounded ? 1 : 2):levels]
    foreach(s -> s.mask[1:len, rows] .= true, sheets)
    foreach(v -> v.uni[len, rows] .= true, vias)
    grounded && (vias[1].uni[1, rows] .= true)
    return build_planar_problem(stack, CellGrid(stack.a, stack.b, nx, ny; walls), sheets,
        [PlanarPort(1, :x, 2, rows, 50.0)]; vias)
end

@testset "Reactions split into those of charges and a small remainder" begin
    for walls in (WALL_PEC, WALL_PMC)
        problem, f, reach = circuit(walls), 5e9, 6
        options = (; surface_zs=0.1 + 0.2im, via_sigma=4e5, volume_sigma=4e5)
        A = planar_ufft_operator(problem, f; options...)
        elements = G._planar_family_elements(problem, A.families)
        D, charges = G._planar_charges(problem, A.families, A.modes, elements, A.n)
        P, R, U = G._planar_near_tables(problem, A, 2pi * complex(f), elements, charges; reach)
        function full(families, tables, n)
            M = zeros(ComplexF64, n, n)
            for (i, a) in enumerate(families), (j, b) in enumerate(families)
                isempty(tables[i, j]) && continue
                for (x, p) in zip(a.indices, a.lattice), (y, q) in zip(b.indices, b.lattice)
                    M[x, y] = G._planar_near_value(tables[i, j], problem.grid, p, q, reach)
                end
            end
            return M
        end
        Z = assemble_planar_z(problem.stack, problem.grid, problem.sheets, problem.basis, 2pi * f;
            vias=problem.vias, vols=problem.vols, bricks=problem.bricks, options...)
        split = transpose(D) * full(charges, P, size(D, 1)) * D + full(A.families, R, A.n) + A.local_loss
        preconditioner, _ = G._planar_nodal_preconditioner(problem, A, 2pi * complex(f), ones(A.n))
        V = preconditioner.uniform
        walls === WALL_PMC && (split += V * U * transpose(V))
        vertical = falses(A.n)
        for family in A.families
            vertical[family.indices] .= G._is_via_kind(family.kind)
        end
        self = sqrt.(abs.(diag(Z)))
        error = abs.(Z - split) ./ (self * self')
        @test maximum(error[vertical .== vertical']) < 1e-12
        # The magnetic coupling of vertical with horizontal currents is left out.
        @test maximum(error) < 1e-3
    end
end

@testset "The iterations hardly depend on size, levels, walls and frequency" begin
    for (levels, len, w) in ((1, 10, 6), (4, 10, 6), (4, 20, 16)), walls in (WALL_PEC, WALL_PMC),
            grounded in (false, true), f in (1e7, 3e10)
        problem = plates(levels, len, w; walls, grounded)
        result = solve_planar(problem, f; method=:ufft)
        @test maximum(result.iterations) <= 32
        planar_basis_count(problem.basis) < 1000 || continue
        @test maximum(abs, result.s - solve_planar(problem, f; method=:dense_fft).s) < 1e-9
    end
end

@testset "Rounding limits the voltages of short loops at low frequencies" begin
    problem = plates(1, 6, 3; d=1e-5, grounded=true)
    result = solve_planar(problem, 1e8; method=:ufft)
    @test 1e-9 < maximum(result.relative_residuals) < 1e-6
    @test maximum(abs, result.s - solve_planar(problem, 1e8; method=:dense).s) < 1e-9
    for (f, options) in ((1e8, (; rtol=1e-9)), (1e5, (;)))
        error = try solve_planar(problem, f; method=:ufft, options...) catch exception; exception end
        @test error isa ErrorException && occursin("use method=:dense_fft", error.msg)
    end
end

@testset "The diagonal takes over where the factors do not fit" begin
    problem, f = plates(2, 10, 6), 3e9
    exact = solve_planar(problem, f; method=:dense_fft).s
    for (max_bytes, iterations) in ((1_200_000, 50:1000), (4_000_000, 1:25))
        result = solve_planar(problem, f; method=:ufft, max_bytes)
        @test only(result.iterations) in iterations
        @test maximum(abs, result.s - exact) < 1e-9
    end
    A = planar_ufft_operator(problem, f)
    weights = [G._planar_port_weight(problem.basis, b) for b in 1:A.n]
    preconditioner(available) = G._planar_ufft_preconditioner(problem, A, 2pi * complex(f), weights, available)
    nodal, bytes = preconditioner(typemax(Int))
    @test nodal isa G._PlanarNodalPreconditioner
    @test Base.summarysize(nodal) + 24nnz(nodal.nodal) - sizeof(weights) <= bytes
    @test preconditioner(bytes)[1] isa Diagonal
end
end
