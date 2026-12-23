module GapSourceTests

using Test
using LinearAlgebra
using DiffMoM

# Strip of 0.5 m by 10 mm along y, with edges across it at every 1/24 of its
# length. `triangle_order` renumbers the triangles and so changes which
# triangle of an edge is T+.
function make_strip(triangle_order=1:96)
    plate = make_rect_plate(0.01, 0.5, 2, 24)
    mesh = TriMesh(plate.xyz, plate.tri[:, triangle_order])
    return mesh, build_rwg(mesh)
end

edges_at(mesh, rwg, y) = findall(1:rwg.nedges) do edge
    all(vertex -> abs(mesh.xyz[2, vertex] - y) < 1e-9, rwg.evert[:, edge])
end

# +1 if T- lies ahead of T+ along the coordinate axis, -1 if it lies behind.
heading(mesh, rwg, edge, axis) =
    sign(triangle_center(mesh, rwg.tminus[edge])[axis] -
         triangle_center(mesh, rwg.tplus[edge])[axis])

# Direction along the axis in which the source drives current through an edge.
drive(mesh, rwg, v, edge, axis) = -sign(real(v[edge])) * heading(mesh, rwg, edge, axis)

@testset "Gap voltages and port currents" begin
    mesh, rwg = make_strip()
    feed = edges_at(mesh, rwg, 0.0)
    voltage = 2.0 - 1.0im
    port = PortExcitation(feed, voltage, 50.0)
    v = assemble_excitation(mesh, rwg, port)

    @testset "A voltage enters as -V times the edge length" begin
        @test length(feed) == 2
        @test v[feed] ≈ -voltage .* rwg.len[feed]
        @test count(!iszero, v) == 2
        # Independent value: -V times the flux of the RWG function through the
        # edge, sampled just inside T+.
        for edge in feed
            first_end, last_end = (Vec3(mesh.xyz[:, vertex]) for vertex in rwg.evert[:, edge])
            across = Vec3(0, heading(mesh, rwg, edge, 2), 0)
            samples = 0.05:0.1:0.95
            flux = norm(last_end - first_end) / length(samples) * sum(samples) do s
                point = first_end + s * (last_end - first_end) - 1e-9 * across
                dot(eval_rwg(rwg, edge, point, rwg.tplus[edge]), across)
            end
            @test v[edge] ≈ -voltage * flux rtol=1e-6
        end
        for gap_length in (1e-4, 1e-3)
            gap = make_delta_gap(feed[1], voltage, gap_length)
            @test assemble_excitation(mesh, rwg, gap)[feed[1]] ≈ -voltage * rwg.len[feed[1]]
        end
        weighted = make_multi_excitation([port, make_delta_gap(1, 1.0, 1e-3)], [0.5, 2.0im])
        expected = 0.5 .* v
        expected[1] -= 2.0im * rwg.len[1]
        @test assemble_excitation(mesh, rwg, weighted) ≈ expected
    end

    @testset "Opposite gap voltages cancel up to the rounding error" begin
        gaps = [make_delta_gap(1, value, 1e-3) for value in (1e16, 1.0, -1e16)]
        remainder = assemble_excitation(mesh, rwg, make_multi_excitation(gaps))
        @test abs(remainder[1] + rwg.len[1]) <= eps(1e16 * rwg.len[1])
        @test all(iszero, remainder[2:end])
    end

    # With the triangle above the first feed edge listed first, T+ and T- of
    # this edge change places. The other feed edge keeps its orientation.
    moved = rwg.tminus[feed[1]]
    mixed_mesh, mixed_rwg = make_strip([moved; setdiff(1:96, moved)])

    @testset "Edge orientation does not change a port" begin
        @test edges_at(mixed_mesh, mixed_rwg, 0.0) == feed
        @test [heading(mesh, rwg, edge, 2) for edge in feed] == [1, 1]
        @test [heading(mixed_mesh, mixed_rwg, edge, 2) for edge in feed] == [-1, 1]
        for edges in (feed, reverse(feed))
            mixed = assemble_excitation(mixed_mesh, mixed_rwg, PortExcitation(edges, 1.0, 50.0))
            @test allequal(drive(mixed_mesh, mixed_rwg, mixed, edge, 2) for edge in edges)
            # Positive voltage drives current from T+ to T- of the first listed edge.
            @test drive(mixed_mesh, mixed_rwg, mixed, edges[1], 2) ==
                  heading(mixed_mesh, mixed_rwg, edges[1], 2)
        end
    end

    @testset "A port can close around a tube" begin
        corners = ((1.0, 1.0), (-1.0, 1.0), (-1.0, -1.0), (1.0, -1.0))
        xyz = reduce(hcat, [[x, y, z] for z in (-1.0, 0.0, 1.0) for (x, y) in corners])
        quads = [(4r + c, 4r + mod1(c + 1, 4), 4r + 4 + mod1(c + 1, 4), 4r + 4 + c)
                 for r in 0:1 for c in 1:4]
        tri = reduce(hcat, [[a a; b c; c d] for (a, b, c, d) in quads])
        middle(rwg) = findall(edge -> all(in(5:8), rwg.evert[:, edge]), 1:rwg.nedges)
        tube = TriMesh(xyz, tri)
        tube_rwg = build_rwg(tube)
        ring = middle(tube_rwg)
        @test length(ring) == 4
        above = tube_rwg.tminus[ring[[1, 3]]]
        mixed_tube = TriMesh(xyz, tri[:, [above; setdiff(1:16, above)]])
        mixed_tube_rwg = build_rwg(mixed_tube)
        @test middle(mixed_tube_rwg) == ring
        @test sort([heading(mixed_tube, mixed_tube_rwg, edge, 3) for edge in ring]) == [-1, -1, 1, 1]
        port_edges = ring[[3, 1, 4, 2]]
        driven = assemble_excitation(mixed_tube, mixed_tube_rwg, PortExcitation(port_edges, 1.0, 50.0))
        @test allequal(drive(mixed_tube, mixed_tube_rwg, driven, edge, 3) for edge in port_edges)
    end

    @testset "Input impedance of a strip dipole" begin
        grid = make_sph_grid(24, 48)
        # Length in wavelengths and ranges of resistance and reactance around the
        # known impedance of a dipole whose wire radius is a quarter of the strip width.
        cases = ((0.5, (65, 110), (20, 75)), (0.44, (40, 75), (-80, 0)))
        for (wavelengths, resistance, reactance) in cases
            k = 2pi * wavelengths / 0.5
            matrix = assemble_Z_efie(mesh, rwg, k)
            coefficients = solve_forward(matrix, v)
            impedance = input_impedance(rwg, coefficients, port)
            @test resistance[1] < real(impedance) < resistance[2]
            @test reactance[1] < imag(impedance) < reactance[2]

            current = port_current(rwg, coefficients, port)
            power = real(voltage * conj(current)) / 2
            @test power ≈ input_power(coefficients, v) rtol=1e-10
            field = compute_farfield(
                radiation_vectors(mesh, rwg, grid, k), coefficients, length(grid.w))
            @test power ≈ radiated_power(field, grid) rtol=2e-2

            available = abs2(voltage + port.impedance * current) / (8 * real(port.impedance))
            reflection = port_reflection(rwg, coefficients, port)
            @test (1 - abs2(reflection)) * available ≈ power rtol=1e-10
            matched = PortExcitation(feed, voltage, conj(impedance))
            @test abs(port_reflection(rwg, coefficients, matched)) < 1e-10

            mixed_port = PortExcitation(feed, voltage, 50.0)
            mixed_coefficients = solve_forward(
                assemble_Z_efie(mixed_mesh, mixed_rwg, k),
                assemble_excitation(mixed_mesh, mixed_rwg, mixed_port))
            @test input_impedance(mixed_rwg, mixed_coefficients, mixed_port) ≈ impedance rtol=1e-2
        end
    end

    @testset "The one-call workflow accepts a port" begin
        frequency = 299792458.0                         # wavelength of 1 m
        result = solve_scattering(mesh, frequency, port;
            method=:dense_direct, check_resolution=false, verbose=false)
        coefficients = solve_forward(assemble_Z_efie(mesh, rwg, 2pi), v)
        @test input_impedance(rwg, result.I_coeffs, port) ≈
              input_impedance(rwg, coefficients, port) rtol=1e-8
    end

    @testset "Two ports are reciprocal" begin
        ports = [PortExcitation(edges_at(mixed_mesh, mixed_rwg, y), 1.0, 50.0) for y in (0.0, 0.125)]
        matrix = assemble_Z_efie(mixed_mesh, mixed_rwg, 2pi)
        admittance = zeros(ComplexF64, 2, 2)
        for (column, driven) in enumerate(ports)
            coefficients = solve_forward(matrix, assemble_excitation(mixed_mesh, mixed_rwg, driven))
            for (row, observed) in enumerate(ports)
                admittance[row, column] = port_current(mixed_rwg, coefficients, observed)
            end
        end
        @test admittance[1, 2] ≈ admittance[2, 1] rtol=1e-8
        @test abs(admittance[1, 2]) > 1e-4
        @test all(real(admittance[i, i]) > 0 for i in 1:2)
    end

    @testset "A port that ends inside the metal gives a warning" begin
        wide = make_rect_plate(0.03, 0.12, 3, 12)
        wide_rwg = build_rwg(wide)
        across = sort(edges_at(wide, wide_rwg, 0.0);
                      by=edge -> sum(wide.xyz[1, wide_rwg.evert[:, edge]]))
        source(edges) = PortExcitation(edges, 1.0, 50.0)
        @test length(across) == 3
        @test_logs assemble_excitation(wide, wide_rwg, source(across))
        @test_logs (:warn, r"ends inside the metal") assemble_excitation(
            wide, wide_rwg, source(across[1:2]))
        # The gap that the metal bypasses has a much smaller resistance.
        k = 2π / 0.24
        Z = assemble_Z_efie(wide, wide_rwg, k)
        resistance(edges) = real(input_impedance(
            wide_rwg, Z \ assemble_excitation(wide, wide_rwg, source(edges)), source(edges)))
        full = resistance(across)
        bypassed = @test_logs (:warn,) resistance(across[1:2])
        @test full > 5 * bypassed > 0

        # A closed line around a tube has no end.
        n = 6
        points = [Vec3(0.01cospi(2i / n), 0.01sinpi(2i / n), 0.02j) for j in 0:2 for i in 0:n-1]
        at(i, j) = mod(i, n) + 1 + n * j
        faces = [face for j in 0:1 for i in 0:n-1 for face in
                 ((at(i, j), at(i + 1, j), at(i + 1, j + 1)), (at(i, j), at(i + 1, j + 1), at(i, j + 1)))]
        tube = TriMesh(reduce(hcat, points), reduce(hcat, collect.(faces)))
        tube_rwg = build_rwg(tube)
        ring = findall(e -> all(v -> tube.xyz[3, v] ≈ 0.02, tube_rwg.evert[:, e]), 1:tube_rwg.nedges)
        @test length(ring) == n
        @test_logs assemble_excitation(tube, tube_rwg, source(ring))
        @test_logs (:warn, r"ends inside the metal") assemble_excitation(tube, tube_rwg, source(ring[1:1]))
    end

    @testset "Fast multipole solution of a body much smaller than the wavelength" begin
        plate = make_rect_plate(0.02, 0.02, 9, 9)
        wave = make_plane_wave(Vec3(0, 0, -2π), 1.0, Vec3(1, 0, 0))
        frequency = 299792458.0
        solutions = map((:dense_direct, :mlfma)) do method
            solve_scattering(plate, frequency, wave; method=method, verbose=false).I_coeffs
        end
        @test solutions[2] ≈ solutions[1] rtol=1e-3
    end

    @testset "Invalid ports fail closed" begin
        plate = make_rect_plate(1.0, 1.0, 2, 2)
        plate_rwg = build_rwg(plate)
        at_center = findall(edge -> 5 in plate_rwg.evert[:, edge], 1:plate_rwg.nedges)
        away = setdiff(1:plate_rwg.nedges, at_center)
        @test (length(at_center), length(away)) == (6, 2)
        rhs(edges) = assemble_excitation(plate, plate_rwg, PortExcitation(edges, 1.0, 50.0))
        @test_throws ArgumentError rhs(at_center[1:3])      # three edges meet at the center
        @test_throws ArgumentError rhs(away)                # two edges without a common vertex
        @test_throws ArgumentError rhs([1, plate_rwg.nedges + 1])
        @test_throws ArgumentError assemble_excitation(
            plate, plate_rwg, make_delta_gap(plate_rwg.nedges + 1, 1.0, 1e-3))

        none = zeros(ComplexF64, rwg.nedges)
        @test_throws DimensionMismatch port_current(rwg, none[2:end], port)
        @test_throws DomainError input_impedance(rwg, none, port)
        @test_throws ArgumentError port_reflection(rwg, none, PortExcitation(feed, 1.0, 0.0))
    end
end

end
