# At low frequencies the reaction between charges exceeds that of the vector
# potential by the square of the cell size in wavelengths. The sum of both,
# stored with 16 digits, then loses the inductance of loops: without the separate
# parts it was wrong by 0.3 % at a cell of 1e-7/k0 and useless at 1e-8/k0.
module PlanarLowFrequencyTests

using DiffMoM, LinearAlgebra, Test
const G = DiffMoM

# Circuits with closed paths through vias, walls and thick metal. `d` is the cell size.
function circuits(d, walls)
    nx, ny, strip = 12, 7, 3:5
    a, b = nx * d, 1.1ny * d
    grid = CellGrid(a, b, nx, ny; walls)
    layers(heights...; er=4.0, top=TERM_GND) = PlanarStackup(
        [PlanarLayer(k == 1 ? er : 1.0 + 0.5k, 1.0, h) for (k, h) in enumerate(heights)], TERM_GND, top, a, b)
    function sheet(level, columns; connected=false)
        s = sheet_level(level, nx, ny)
        s.mask[columns, strip] .= true
        connected && (s.connect_west[strip] .= true; s.connect_east[strip] .= true)
        return s
    end
    function vias(layer, columns; tapered=false)
        v = via_level(layer, nx, ny)
        v.uni[columns, strip] .= true
        tapered && (v.tap[columns, strip] .= true)
        return v
    end
    gap = [PlanarPort(1, :x, 5, strip, 50.0)]
    bridge = (sheet(1, 2:9),)
    out = Dict{String,Any}()
    add!(name, stack, sheets, ports, options=(;); levels...) =
        (out[name] = (build_planar_problem(stack, grid, collect(sheets), ports; levels...), options))
    add!("bridge", layers(d, 9d), bridge, gap; vias=[vias(1, [2, 9])])
    add!("lossy", layers(d, 9d; er=4.0 - 0.1im), bridge, gap, (surface_zs=1e-3 + 0.0im, via_sigma=5.8e7); vias=[vias(1, [2, 9])])
    add!("open top", layers(d, 9d; top=TERM_SPACE), bridge, gap; vias=[vias(1, [2, 9])])
    add!("tapered vias", layers(d, 1.7d, 9d), (sheet(1, 2:9), sheet(2, 4:8)), gap;
        vias=[vias(1, [2, 9]; tapered=true), vias(2, [4, 8]; tapered=true)])
    brick = brick_level(1, nx, ny, (9.0 - 0.01im, 8.0, 12.0))
    brick.mask[4:7, 2:6] .= true
    add!("brick", layers(d, 9d), bridge, gap; vias=[vias(1, [2, 9])], bricks=[brick])
    add!("open strip", layers(d, 9d), bridge, gap)
    if walls === WALL_PEC
        add!("through line", layers(d, 9d), (sheet(1, 1:nx; connected=true),),
            [PlanarPort(1, :west, strip, 50.0), PlanarPort(1, :east, strip, 50.0)])
        thick = vol_level(2, nx, ny)
        thick.mask[:, strip] .= true
        thick.connect_west[strip] .= true
        thick.connect_east[strip] .= true
        ends = [PlanarPort(1, :west, strip, 50.0), PlanarPort(2, :west, strip, 50.0), PlanarPort(1, :volume_west, strip, 50.0)]
        add!("thick line", layers(d, 0.5d, 9d), (sheet(1, 1:nx; connected=true), sheet(2, 1:nx; connected=true)), ends;
            vias=[vias(2, 1:nx; tapered=true)], vols=[thick])
    end
    return out
end

# Sheets of triangles, alone and with vias or thick metal. Some cells are divided into
# four triangles of different size.
function triangle_circuits(d, walls)
    nx, ny = 9, 6
    grid = CellGrid(nx * d, ny * d, nx, ny; walls)
    stack = PlanarStackup([PlanarLayer(3.0, 1.0, 2d), PlanarLayer(1.0, 1.0, 1.5d), PlanarLayer(2.0, 1.0, 6d)],
        TERM_GND, TERM_GND, grid.a, grid.b)
    function sheets(ports, levels...)
        vertices, triangles, interfaces = Vector{Float64}[], Vector{Int}[], Int[]
        for (level, cells) in enumerate(levels)
            numbers = Dict{NTuple{2,Int},Int}()
            corner(i, j) = get!(numbers, (i, j)) do
                push!(vertices, [i * grid.dx, j * grid.dy])
                length(vertices)
            end
            for (i, j) in cells
                around = [corner(i - 1, j - 1), corner(i, j - 1), corner(i, j), corner(i - 1, j)]
                if i % 3 == 2
                    push!(vertices, [(i - 0.4) * grid.dx, (j - 0.7) * grid.dy])
                    append!(triangles, [[around[k], around[mod1(k + 1, 4)], length(vertices)] for k in 1:4])
                else
                    append!(triangles, [around[1:3], around[[1, 3, 4]]])
                end
                append!(interfaces, fill(level, length(triangles) - length(interfaces)))
            end
        end
        mesh = PlanarConformalMesh(reduce(hcat, vertices), reduce(hcat, triangles); interfaces)
        return PlanarConformalProblem(stack, mesh, ports; sidewalls=walls)
    end
    gap(level, y1, y2) = PlanarConformalPort(level, :internal, ((4grid.dx, y1 * grid.dy), (4grid.dx, y2 * grid.dy)))
    function vias(layer, columns; tapered=false)
        v = via_level(layer, nx, ny)
        v.uni[columns, 3:4] .= true
        tapered && (v.tap[columns, 3:4] .= true)
        return v
    end
    strip = [(i, j) for i in 2:8 for j in 3:4]
    ring = [(i, j) for i in 2:8 for j in 2:5 if !(i in 4:6 && j in 3:4)]
    port = [gap(1, 2, 4)]
    metal = vol_level(2, nx, ny)
    metal.mask[2:8, 3:4] .= true
    bridge = PlanarHybridProblem(sheets(port, strip), grid; vias=[vias(1, [2, 8])])
    lossless = (;)
    # The first number tells how many ports drive a closed path.
    return Dict{String,Any}(
        "ring" => (1, sheets([gap(1, 1, 2)], ring), lossless),
        "bridge" => (1, bridge, lossless),
        "copper bridge" => (1, bridge, (surface_zs=0.01, via_sigma=5.8e7)),
        "two strips" => (1, PlanarHybridProblem(sheets(port, strip, strip), grid; vias=[vias(2, [2, 8]; tapered=true)]), lossless),
        "thick strip" => (2, PlanarHybridProblem(sheets([port; gap(2, 2, 4)], strip, strip), grid;
            vias=[vias(1, [2, 8]), vias(2, 2:8; tapered=true)], vols=[metal]), lossless),
        "open strip" => (0, sheets(port, strip), lossless),
        "strip with one via" => (0, PlanarHybridProblem(sheets(port, strip), grid; vias=[vias(1, 2)]), lossless))
end

solve_triangles(p::PlanarConformalProblem, f; options...) = solve_planar_conformal(p, f; options...)
solve_triangles(p::PlanarHybridProblem, f; options...) = solve_planar_hybrid(p, f; options...)

frequency(ratio, d) = ratio * 299792458 / (2pi * d) # of the cell size to the wavelength / 2pi
split_matrices(p, f; options...) =
    G._planar_split_reactions(p, 2pi * f + 0im; max_bytes=2^30, reserved=0, options...)

@testset "Both parts add up to the assembled matrix" begin
    d = 1e-4
    for walls in (WALL_PEC, WALL_PMC), (name, (p, options)) in circuits(d, walls)
        f = frequency(3e-3, d)
        S = split_matrices(p, f; options...)
        Z = assemble_planar_z(p.stack, p.grid, p.sheets, p.basis, 2pi * f + 0im;
            vias=p.vias, vols=p.vols, bricks=p.bricks, options...)
        w = [G._planar_port_weight(p.basis, b) for b in axes(Z, 1)]
        balance(M) = M ./ (w .* transpose(w))
        sum_of_parts = transpose(S.charges) * S.potentials * S.charges + S.capacitive + S.remainder
        @test norm(balance(sum_of_parts - Z)) <= 1e-13 * norm(balance(Z))
        # The part without charges is far below the last digit that this sum keeps at low frequencies.
        @test norm(balance(S.remainder)) <= 1e-3 * norm(balance(Z)) || name == "lossy"
    end
end

@testset "Both parts of triangles add up to the assembled matrix" begin
    d = 1e-4
    f, modes = frequency(3e-2, d), (mx=20, my=18)
    for walls in (WALL_PEC, WALL_PMC), (name, (_, p, options)) in triangle_circuits(d, walls)
        S = split_matrices(p, f; modes..., options...)
        mixed = p isa PlanarHybridProblem
        Z = (mixed ? assemble_planar_hybrid_z : assemble_planar_conformal_z)(p, f; modes..., options...)
        w = mixed ? first(G._planar_hybrid_traces(p)) : p.basis.width
        balance(M) = M ./ (w .* transpose(w))
        sum_of_parts = transpose(S.charges) * S.potentials * S.charges + S.capacitive + S.remainder
        @test norm(balance(sum_of_parts - Z)) <= 1e-13 * norm(balance(Z))
        @test norm(balance(S.remainder)) <= 0.02 * norm(balance(Z)) || name == "copper bridge"
    end
end

@testset "The inductance does not depend on low frequencies" begin
    d = 1e-6
    for walls in (WALL_PEC, WALL_PMC), (name, (p, options)) in circuits(d, walls)
        name == "open strip" && continue
        values = map((1e-6, 1e-7, 1e-9, 1e-10)) do ratio
            f = frequency(ratio, d)
            r = solve_planar(p, f; options...)
            @test eltype(r.currents) === Complex{BigFloat}
            @test maximum(r.relative_residuals) <= 1e-9
            @test r.y ≈ transpose(r.y) rtol = 1e-10
            z = inv(r.y[1, 1])
            name == "lossy" ? real(z) : imag(z) / (2pi * f)
        end
        # The skin effect in the plane changes the resistance until about 1e-7.
        @test all(v -> isapprox(v, values[end]; rtol=1e-9), name == "lossy" ? values[3:end] : values)
        @test values[end] > 0
    end
end

# Between magnetic walls a strip and two vias of the full width have the field
# of a flat coil: H = I/b inside, zero outside and linear in the vias.
@testset "The inductance of a flat loop between magnetic walls" begin
    d, height = 1e-6, 2.5e-6
    nx, ny, first_via, last_via = 24, 3, 4, 19
    grid = CellGrid(nx * d, ny * d, nx, ny; walls=WALL_PMC)
    s = sheet_level(1, nx, ny); s.mask[first_via:last_via, :] .= true
    v = via_level(1, nx, ny); v.uni[[first_via, last_via], :] .= true
    flat(h, mur) = build_planar_problem(
        PlanarStackup([PlanarLayer(4.0, mur, h), PlanarLayer(1.0, 1.0, 9d)], TERM_GND, TERM_GND, grid.a, grid.b),
        grid, [s], [PlanarPort(1, :x, 10, 1:ny, 50.0)]; vias=[v])
    exact = 4e-7pi * 1.3 * height * (last_via - first_via - 1 + 2 / 3) / ny
    p = flat(height, 1.3)
    for ratio in (1e-6, 1e-9), method in (:dense, :dense_fft)
        f = frequency(ratio, d)
        errors = map((2, 8)) do factor
            r = solve_planar(p, f; method, mx=factor * nx)
            imag(1 / r.y[1, 1]) / (2pi * f) / exact - 1
        end
        @test abs(errors[1]) < 1e-3
        @test abs(errors[2]) < abs(errors[1]) / 20 # only the sum over modes ends too early

        omega = 2pi * f
        inductance(y) = imag(1 / y[1, 1]) / omega
        params = [PlanarParam(1, :thickness, :re), PlanarParam(1, :mur, :re), PlanarParam(1, :epsr, :re)]
        value, slopes = planar_objective_gradient(p, f, inductance; params, method,
            gY=y -> fill(1im / y[1, 1]^2 / omega, 1, 1))
        # It is proportional to the height and the permeability of the layer.
        @test slopes[1] * height ≈ value rtol = 1e-9
        @test slopes[2] * 1.3 ≈ value rtol = 1e-9
        @test abs(slopes[3]) * 4 <= 1e-9 * value
    end
end

@testset "The derivative of the inductance does not depend on low frequencies" begin
    d = 1e-6
    params = [PlanarParam(1, :thickness, :re), PlanarParam(1, :mur, :re)]
    for (name, (p, options)) in circuits(d, WALL_PEC)
        name in ("lossy", "open strip") && continue
        slopes = map((1e-5, 1e-8)) do ratio
            omega = 2pi * frequency(ratio, d)
            function slope_of_y(y)
                g = zeros(ComplexF64, size(y))
                g[1, 1] = 1im / y[1, 1]^2 / omega
                return g
            end
            last(planar_objective_gradient(p, omega / 2pi, y -> imag(1 / y[1, 1]) / omega; params, gY=slope_of_y, options...))
        end
        @test slopes[1] ≈ slopes[2] rtol = 1e-7
        moved = map((-1e-4, 1e-4)) do step
            layers = copy(p.stack.layers)
            layers[1] = PlanarLayer(layers[1].epsr, layers[1].mur, layers[1].thickness * (1 + step))
            stack = PlanarStackup(layers, p.stack.bottom, p.stack.top, p.stack.a, p.stack.b)
            q = PlanarProblem(stack, p.grid, p.sheets, p.ports, p.vias, p.basis, p.vols, p.bricks)
            f = frequency(1e-8, d)
            imag(1 / solve_planar(q, f; options...).y[1, 1]) / (2pi * f)
        end
        @test slopes[2][1] ≈ (moved[2] - moved[1]) / 2e-4 / p.stack.layers[1].thickness rtol = 1e-6
    end
end

# The ports of an open strip carry only the current of its capacitance, which the
# stored matrix keeps at any frequency. Its loops carry a much smaller one.
@testset "Currents of an open strip" begin
    d = 1e-6
    for walls in (WALL_PEC, WALL_PMC)
        p, _ = circuits(d, walls)["open strip"]
        w = [G._planar_port_weight(p.basis, b) for b in eachindex(p.basis.kind)]
        maps = map((1e-4, 1e-7, 1e-9)) do ratio
            r = solve_planar(p, frequency(ratio, d))
            @test eltype(r.currents) === (ratio > 1e-5 ? ComplexF64 : Complex{BigFloat})
            ComplexF64.(r.currents[:, 1]) .* w ./ ratio
        end
        @test maps[2] ≈ maps[1] rtol = 1e-6
        @test maps[3] ≈ maps[2] rtol = 1e-9
    end
end

@testset "Balanced factors of thick metal" begin
    d = 1e-6
    p, options = circuits(d, WALL_PEC)["thick line"]
    f = frequency(1e-3, d)
    Z = assemble_planar_z(p.stack, p.grid, p.sheets, p.basis, 2pi * f + 0im; vias=p.vias, vols=p.vols)
    w = [G._planar_port_weight(p.basis, b) for b in axes(Z, 1)]
    F = G._planar_balanced_lu!(copy(Z), w)
    @test norm((F.L * F.U - Z[F.p, :]) ./ (w[F.p] .* transpose(w))) <= 1e-13 * norm(Z ./ (w .* transpose(w)))
    rhs = G._planar_dense_source_rhs!(zeros(ComplexF64, length(w), 3), p)
    exact = ComplexF64.(first(G._planar_split_currents(split_matrices(p, f), rhs, w, 1e-9, 128)))
    current_error(x) = norm((x - exact) .* w) / norm(exact .* w)
    @test current_error(F \ rhs) < 1e-7 < current_error(lu(Z) \ rhs) / 10
    # The estimate decides whether the parts are computed separately.
    estimate = G._planar_rounding_error(F, F \ rhs; weights=w)
    @test current_error(F \ rhs) / 30 < estimate < 30current_error(F \ rhs)
    scale = inv.(w)
    balanced = G._planar_rounding_error(lu(Z .* scale .* transpose(scale)), F \ rhs; weights=w, scale)
    @test estimate / 10 < balanced < 10estimate
    @test solve_planar(p, f; method=:dense).lu_fact.factors == F.factors
    uniform = copy(Z)
    @test G._planar_balanced_lu!(uniform, fill(0.3, length(w))).factors == lu(Z).factors
end

@testset "Residual of the split equation" begin
    d = 1e-6
    for (name, (p, options)) in circuits(d, WALL_PMC)
        name == "open strip" && continue
        f = frequency(1e-7, d)
        S = split_matrices(p, f; options...)
        currents = solve_planar(p, f; options...).currents
        rhs = G._planar_dense_source_rhs!(similar(S.remainder, size(currents)), p)
        w = [G._planar_port_weight(p.basis, b) for b in axes(rhs, 1)]
        exact = setprecision(BigFloat, 512) do
            B(M) = Complex{BigFloat}.(Matrix(M))
            x = B(currents) .* (1 + big(1e-12)) # with a small error, as during the iteration
            ComplexF64.(B(rhs) - transpose(B(S.charges)) * (B(S.potentials) * (B(S.charges) * x)) -
                        B(S.capacitive) * x - B(S.remainder) * x), x
        end
        computed = setprecision(BigFloat, 128) do
            G._planar_split_residual!(similar(rhs), S, Complex{BigFloat}.(exact[2]), rhs)
        end
        @test norm((computed - exact[1]) ./ w) <= 1e-6 * norm(exact[1] ./ w)
    end
end

@testset "Limits of the separate solution" begin
    d = 1e-6
    p, _ = circuits(d, WALL_PEC)["bridge"]
    @test eltype(solve_planar(p, frequency(1e-2, d)).currents) === ComplexF64
    @test_throws "planar split solve" G._planar_split_reactions(p, 1e7 + 0im; max_bytes=10^5, reserved=0)
    @test_throws "planar split solve" G._planar_split_reactions(p, 1e7 + 0im; max_bytes=10^6, reserved=9 * 10^5)
    @test_throws "planar currents do not converge" solve_planar(p, frequency(1e-15, d))
    for name in ("ring", "bridge")
        _, triangles, _ = triangle_circuits(d, WALL_PEC)[name]
        @test_throws "planar split solve" G._planar_split_reactions(triangles, 1e7 + 0im; max_bytes=10^5, reserved=0)
        @test_throws "planar currents do not converge" solve_triangles(triangles, frequency(1e-15, d))
    end
end

# The iteration uses the sum of both parts.
@testset "Other solvers report the lost digits" begin
    d = 1e-6
    lost = (:warn, r"rounding errors change the currents")
    p, _ = circuits(d, WALL_PEC)["open strip"]
    for contracted in (false, true)
        solve(ratio; options...) = contracted ?
            solve_planar_contracted(p, frequency(ratio, d), ones(1, 1); options...).raw :
            solve_planar(p, frequency(ratio, d); options...)
        for ratio in (1e-2, 1e-6)
            r = @test_logs solve(ratio; method=:ufft)
            @test r.currents ≈ solve(ratio).currents rtol = 1e-3
        end
        r = @test_logs lost solve(1e-7; method=:ufft)
        @test 1e-3 < norm(r.currents - solve(1e-7).currents) / norm(r.currents) < 1e-1
        @test r.y ≈ solve(1e-7).y rtol = 1e-9 # The port does not show it.
    end

end

# The last pivots are rounding noise. For some of these frequencies one of them is exactly
# zero, for others on another processor.
@testset "Pivots that are exactly zero" begin
    F, separate = G._planar_dense_currents!(ones(ComplexF64, 2, 2), ones(ComplexF64, 2, 1))
    @test !issuccess(F) && separate
    X = ones(ComplexF64, 2, 1)
    F, separate = G._planar_dense_currents!(ComplexF64[2 0; 0 4], X)
    @test issuccess(F) && !separate && X == [0.5; 0.25;;]
    d = 1e-6
    p, _ = circuits(d, WALL_PEC)["open strip"]
    _, triangles, options = triangle_circuits(d, WALL_PEC)["open strip"]
    capacitance(r) = -1 / (imag(inv(r.y)[1, 1]) * real(r.freq))
    for solve in (f -> solve_planar(p, f), f -> solve_planar_contracted(p, f, ones(1, 1)).raw,
                  f -> solve_triangles(triangles, f; options...))
        reference = capacitance(solve(frequency(1e-6, d)))
        for ratio in [exp10.(range(-8.5, -12, 12)); 2.705224984927535e-10; 6.7687500094585415e-12]
            @test capacitance(solve(frequency(ratio, d))) ≈ reference rtol = 1e-6
        end
    end
end

@testset "Triangles at low frequencies" begin
    d = 1e-6
    for walls in (WALL_PEC, WALL_PMC), (name, (closed, p, options)) in triangle_circuits(d, walls)
        results = map((1e-4, 1e-6, 1e-7, 1e-9)) do ratio
            f = frequency(ratio, d)
            r = @test_logs solve_triangles(p, f; retain_matrix=ratio > 1e-8, options...)
            @test r.y ≈ transpose(r.y) rtol = 1e-10
            ratio > 1e-5 || @test maximum(r.relative_residuals) <= 1e-9
            z = inv(r.y)
            reactance = closed > 0 ? imag(z[1, 1]) / f : -1 / (imag(z[1, 1]) * f)
            (reactance, r.currents * z, real(z[1, 1]))
        end
        last_one = results[end]
        @test last_one[1] > 0
        if name == "copper bridge"
            # The distribution of the current changes until the resistance prevails.
            @test results[3][1] ≈ last_one[1] rtol = 1e-6
            @test results[3][3] ≈ last_one[3] rtol = 1e-8
            continue
        end
        @test all(r -> isapprox(r[1], last_one[1]; rtol=1e-6), results)
        @test all(r -> isapprox(r[1], last_one[1]; rtol=1e-10), results[2:end])
        # Currents of one ampere at a port, also around loops within an open strip
        @test all(r -> isapprox(r[2], last_one[2]; rtol=1e-5), results)
        @test all(r -> isapprox(r[2], last_one[2]; rtol=1e-9), results[2:end])
    end
end

# The flat loop from above with a strip of triangles
@testset "A flat loop with triangles" begin
    d, height = 1e-6, 2.5e-6
    nx, ny, first_via, last_via = 24, 3, 4, 19
    grid = CellGrid(nx * d, ny * d, nx, ny; walls=WALL_PMC)
    stack = PlanarStackup([PlanarLayer(4.0, 1.3, height), PlanarLayer(1.0, 1.0, 9d)], TERM_GND, TERM_GND, grid.a, grid.b)
    v = via_level(1, nx, ny); v.uni[[first_via, last_via], :] .= true
    exact = 4e-7pi * 1.3 * height * (last_via - first_via - 1 + 2 / 3) / ny
    errors = map((1, 3)) do parts # of each cell in x and in y
        columns, rows = parts * (last_via - first_via + 1), parts * ny
        corner(i, j) = i + 1 + (columns + 1) * j
        mesh = PlanarConformalMesh(
            reduce(hcat, [[(first_via - 1 + i / parts) * grid.dx, j / parts * grid.dy] for j in 0:rows for i in 0:columns]),
            reduce(hcat, [half for j in 0:rows-1 for i in 0:columns-1 for half in
                ([corner(i, j), corner(i + 1, j), corner(i, j + 1)], [corner(i + 1, j + 1), corner(i, j + 1), corner(i + 1, j)])]))
        gap = PlanarConformalPort(1, :internal, ((10grid.dx, 0.0), (10grid.dx, grid.b)))
        p = PlanarHybridProblem(PlanarConformalProblem(stack, mesh, [gap]; sidewalls=WALL_PMC), grid; vias=[v])
        found = [imag(1 / solve_planar_hybrid(p, frequency(ratio, d); mx=8nx, my=8ny).y[1, 1]) / (2pi * frequency(ratio, d))
            for ratio in (1e-5, 1e-8)]
        @test found[1] ≈ found[2] rtol = 1e-6
        found[2] / exact - 1
    end
    @test abs(errors[1]) < 1e-3
    @test abs(errors[2]) < abs(errors[1]) / 20
end

@testset "A complex step of the frequency" begin
    d = 1e-6
    p, _ = circuits(d, WALL_PEC)["through line"]
    _, triangles, _ = triangle_circuits(d, WALL_PEC)["ring"]
    _, mixed, _ = triangle_circuits(d, WALL_PEC)["bridge"]
    for ratio in (1e-2, 1e-5, 1e-7), (solve, p) in ((solve_planar, p), (solve_triangles, triangles), (solve_triangles, mixed))
        f = frequency(ratio, d)
        susceptance(f) = -1im .* solve(p, f).y
        derivative = imag.(susceptance(f * (1 + 1e-30im))) ./ 1e-30
        difference = real.(susceptance(f * (1 + 1e-4)) - susceptance(f * (1 - 1e-4))) ./ 2e-4
        @test derivative ≈ difference rtol = 1e-7
    end
end

end
