using DiffMoM, Test, LinearAlgebra, Random

@testset "planar FFT: complete modal operator equivalence" begin
    G = DiffMoM
    rng = MersenneTwister(3271)
    for walls in (WALL_PEC, WALL_PMC)
        grid = CellGrid(8e-3, 6e-3, 5, 4; walls)
        stack = PlanarStackup([PlanarLayer(2.2 - .02im, 1.0, .4e-3),
            PlanarLayer(3.0, 1.1, .6e-3; epsr_z=4.0),
            PlanarLayer(1.0, 1.0, .3e-3)], TERM_GND, TERM_GND, grid.a, grid.b)
        sheets = [sheet_level(1, 5, 4), sheet_level(2, 5, 4)]
        for sh in sheets
            sh.mask .= true
            sh.connect_west .= true; sh.connect_east .= true
            sh.connect_south .= true; sh.connect_north .= true
        end
        vl = via_level(2, 5, 4)
        vl.uni[2, 2] = vl.tap[2, 2] = true
        vl.uni[4, 3] = true
        vol = vol_level(3, 5, 4)
        vol.mask .= true
        vol.connect_west .= true; vol.connect_east .= true
        vol.connect_south .= true; vol.connect_north .= true
        ports = [PlanarPort(1, :west, 2:3, 50.0), PlanarPort(2, :north, 2:4, 75.0)]
        prob = build_planar_problem(stack, grid, sheets, ports; vias=[vl], vols=[vol])
        nb = planar_basis_count(prob.basis)
        xs = [randn(rng, ComplexF64, nb) for _ in 1:2]
        # Modes above 2nx/2ny verify analytic high-mode folding.  All
        # basis families including both kinds of wall half are present.
        for (mx, my) in ((7, 6), (17, 13))
            kw = (; mx, my, surface_zs=[.3+.2im, .5+.1im],
                via_sigma=5.8e7, volume_sigma=4e7)
            Z = assemble_planar_z(stack, grid, sheets, prob.basis, 2pi * 8e9;
                vias=prob.vias, vols=prob.vols, kw...)
            A = G.planar_ufft_operator(prob, 8e9; kw...)
            @test size(A) == size(Z)
            @test G._planar_ufft_diagonal(A) ≈ diag(Z) rtol=2e-12
            for x in xs
                y = A * x
                @test norm(y - Z*x) / norm(Z*x) < 2e-12
                # Complex-symmetric Galerkin reaction uses transpose,
                # including complex excitation coefficients.
                @test sum(xs[2] .* (A * xs[1])) ≈
                    sum(xs[1] .* (A * xs[2])) rtol=2e-11
                z = copy(x)
                mul!(z, A, z)  # source/output alias is safe
                @test z ≈ y rtol=2e-12
                z = copy(y)
                mul!(z, A, x, 2+.3im, -.2+.1im)
                @test z ≈ (1.8+.4im) .* y rtol=2e-12
            end
            A * xs[1]  # warm repeated matvec specialization
            @test @allocated(mul!(zeros(ComplexF64, nb), A, xs[1])) < 3000
            @test_throws DimensionMismatch mul!(zeros(ComplexF64, nb+1), A, xs[1])
        end
    end
end

@testset "planar FFT: port solve and residual gate" begin
    G = DiffMoM
    grid = CellGrid(4e-3, 3e-3, 6, 5)
    stack = PlanarStackup([PlanarLayer(2.0-.02im, 1., .4e-3),
        PlanarLayer(1.0, 1., .4e-3)], TERM_GND, TERM_GND, grid.a, grid.b)
    sheet = sheet_level(1, 6, 5)
    rasterize_rect!(sheet, grid, 0., grid.a, .6e-3, 2.4e-3)
    rows = findall(sheet.mask[1, :])
    sheet.connect_west[rows] .= true; sheet.connect_east[rows] .= true
    prob = build_planar_problem(stack, grid, [sheet],
        [PlanarPort(1,:west,first(rows):last(rows),50.),
         PlanarPort(1,:east,first(rows):last(rows),75.)])
    kw = (; mx=20, my=18, surface_zs=.1+.1im)
    dense = solve_planar(prob, 5e9; method=:dense, kw...)
    fast = G.solve_planar_ufft(prob, 5e9; rtol=1e-10, memory=100, kw...)
    @test fast.y ≈ dense.y rtol=1e-9
    @test fast.s ≈ dense.s rtol=1e-9
    @test fast.currents ≈ dense.currents rtol=1e-8
    @test maximum(fast.relative_residuals) < 1e-10
    @test_throws ErrorException G.solve_planar_ufft(prob, 5e9;
        maxiter=1, memory=1, rtol=1e-13, kw...)
    @test_throws ArgumentError G.planar_ufft_operator(prob,5e9; max_bytes=1)
    @test_throws ArgumentError G.planar_ufft_operator(prob,5e9; mx=typemax(Int))
    @test_throws ArgumentError size(fast.operator, 0)
    @test_throws ArgumentError G.solve_planar_ufft(prob,5e9; max_bytes=1)
end

@testset "planar FFT: adaptive restart escalation" begin
    G = DiffMoM
    grid = CellGrid(4e-3, 3e-3, 6, 5)
    stack = PlanarStackup([PlanarLayer(2.0-.02im, 1., .4e-3),
        PlanarLayer(1.0, 1., .4e-3)], TERM_GND, TERM_GND, grid.a, grid.b)
    sheet = sheet_level(1, 6, 5)
    rasterize_rect!(sheet, grid, 0., grid.a, .6e-3, 2.4e-3)
    rows = findall(sheet.mask[1, :])
    sheet.connect_west[rows] .= true; sheet.connect_east[rows] .= true
    prob = build_planar_problem(stack, grid, [sheet],
        [PlanarPort(1,:west,first(rows):last(rows),50.),
         PlanarPort(1,:east,first(rows):last(rows),75.)])
    # The restarts are those of a solve without preconditioner, which needs many.
    kw = (; mx=20, my=18, surface_zs=.1+.1im, precondition=false)
    nb = planar_basis_count(prob.basis)
    # Fixed tiny subspace fails the residual gate; escalation to nb converges,
    # by default as well.
    @test_throws ErrorException G.solve_planar_ufft(prob, 5e9;
        rtol=1e-10, memory=1, max_memory=0, maxiter=40, kw...)
    @test maximum(G.solve_planar_ufft(prob, 5e9;
        rtol=1e-10, memory=1, kw...).relative_residuals) < 1e-10
    fast = G.solve_planar_ufft(prob, 5e9;
        rtol=1e-10, memory=1, max_memory=nb, kw...)
    dense = solve_planar(prob, 5e9; method=:dense, mx=20, my=18, surface_zs=.1+.1im)
    @test fast.y ≈ dense.y rtol=1e-9
    @test fast.s ≈ dense.s rtol=1e-9
    @test maximum(fast.relative_residuals) < 1e-10
    # A ceiling below the converged subspace still fails loudly.
    @test_throws ErrorException G.solve_planar_ufft(prob, 5e9;
        rtol=1e-10, memory=1, max_memory=2, maxiter=40, kw...)
    @test_throws ArgumentError G.solve_planar_ufft(prob, 5e9; max_memory=-1, kw...)
    @test_throws ArgumentError G.solve_planar_ufft(prob, 5e9; rtol=1, kw...)
    # The escalated ceiling is reserved at preflight: a budget fitting the
    # declared subspace but not the ceiling rejects up front.
    fits(b;mm)=try G.solve_planar_ufft(prob,5e9;rtol=1e-10,memory=1,
        max_memory=mm,maxiter=40,max_bytes=b,kw...);true catch e
        !(e isa ArgumentError) end
    lo,hi=0,1<<30
    while lo+1<hi; mid=(lo+hi)>>>1; fits(mid;mm=0) ? hi=mid : lo=mid; end
    fixed=hi
    lo,hi=0,1<<30
    while lo+1<hi; mid=(lo+hi)>>>1; fits(mid;mm=nb) ? hi=mid : lo=mid; end
    @test hi>fixed
end

@testset "planar FFT: accuracy does not depend on the unit of length" begin
    # The same strip with a via, drawn with cells of 1 mm and, at 1000 times
    # the frequency, of 1 um. Maxwell's equations give the same S matrix.
    function strip(d)
        grid = CellGrid(16d, 8d, 16, 8)
        stack = PlanarStackup([PlanarLayer(4, 1, d), PlanarLayer(1, 1, 6d)],
            TERM_GND, TERM_GND, grid.a, grid.b)
        metal = sheet_level(1, 16, 8)
        metal.mask[:, 4:5] .= true
        metal.connect_west[4:5] .= true; metal.connect_east[4:5] .= true
        via = via_level(1, 16, 8)
        via.uni[8, 4:5] .= true; via.tap[8, 4:5] .= true
        return build_planar_problem(stack, grid, [metal],
            [PlanarPort(1, :west, 4:5, 50.), PlanarPort(1, :east, 4:5, 50.)]; vias=[via])
    end
    exact = solve_planar(strip(1e-3), 3e9; method=:dense).s
    for (d, f) in ((1e-3, 3e9), (1e-6, 3e12))
        fast = solve_planar(strip(d), f; method=:ufft)
        @test maximum(abs, fast.s - exact) < 1e-9
        @test maximum(fast.relative_residuals) <= 1e-9
    end
end
