module EdgeDiffraction
using Test, LinearAlgebra, SpecialFunctions, DiffMoM

const C0 = 299792458.0
const K = 2π                    # the wavelength is 1

# Closed cube of side `a` with `n` cells per side and outward normals.
function cube(a, n)
    points, triangles = Vector{Float64}[], Vector{Int}[]
    index = Dict{NTuple{3,Int},Int}()
    function node(p)
        get!(index, p) do
            push!(points, [a * (p[i] / n - 0.5) for i in 1:3])
            length(points)
        end
    end
    for axis in 1:3, side in (0, n), i in 0:n-1, j in 0:n-1
        corner(u, v) = node(ntuple(
            d -> d == axis ? side : d == mod1(axis + 1, 3) ? u : v, 3))
        a1, a2, a3, a4 = corner(i, j), corner(i + 1, j), corner(i + 1, j + 1), corner(i, j + 1)
        append!(triangles, side == n ? [[a1, a2, a3], [a1, a3, a4]] :
                                       [[a1, a3, a2], [a1, a4, a3]])
    end
    return TriMesh(reduce(hcat, points), reduce(hcat, triangles))
end

flipped(mesh) = TriMesh(mesh.xyz, mesh.tri[[1, 3, 2], :])
direction(theta, phi) = Vec3(sin(theta) * cos(phi), sin(theta) * sin(phi), cos(theta))
function directions(list)
    return SphGrid(reduce(hcat, (Vector(d) for d in list)),
                   [acos(clamp(d[3], -1, 1)) for d in list],
                   [mod(atan(d[2], d[1]), 2π) for d in list], ones(length(list)))
end

# Integrals of the exact wedge currents, given by their Bessel series, minus the
# physical-optics currents. A complex mu makes them converge.
function direct_strip_integrals(n, lit, azimuth, mu)
    count = 700
    step = [m / sqrt(4m^2 - 1) for m in 1:count-1]
    nodes, vectors = eigen(SymTridiagonal(zeros(count), step))
    top = sqrt(34 / imag(mu))
    t = (nodes .+ 1) .* (top / 2)
    x = t .^ 2
    weights = vectors[1, :] .^ 2 .* top .* 2 .* t .* cis.(mu .* x)
    hard, soft = zeros(ComplexF64, count), zeros(ComplexF64, count)
    for m in 0:ceil(Int, n * (1.25 * top^2 + 30))
        order = m / n
        bessel = besselj.(order, x) .* (2 / n * cispi(order / 2))
        hard .+= (m == 0 ? 1 : 2) * cos(order * azimuth) .* bessel
        soft .+= 2 * order * sin(order * azimuth) .* bessel ./ x
    end
    if lit
        wave = cis.(x .* cos(azimuth))
        hard .-= 2 .* wave
        soft .-= 2im * sin(azimuth) .* wave
    end
    return sum(weights .* hard), sum(weights .* soft)
end

@testset "Edge currents of a wedge" begin
    @testset "Closed forms agree with the exact wedge currents" begin
        for n in (2.0, 1.5), azimuth in deg2rad.((25, 100, 150, 200)),
            mu in (-1.3 + 0.2im, -0.2 + 0.2im, 0.9 + 0.2im)
            lit = azimuth < π
            closed = DiffMoM._ptd_strip_integrals(n, lit, azimuth, acos(mu))
            direct = direct_strip_integrals(n, lit, azimuth, mu)
            @test closed[1] ≈ direct[1] rtol=1e-5
            @test closed[2] ≈ direct[2] rtol=1e-5
        end
        for mu in (-3.0, -1.2, 1.2, 3.0)
            @test DiffMoM._ptd_strip_angle(mu) ≈ acos(complex(mu, 1e-12)) atol=1e-10
        end
        # Next to the reflected ray two large terms cancel.
        for azimuth in (0.6, 1.4)
            ray = complex(π - azimuth)
            at(shift) = collect(DiffMoM._ptd_regular_strip_integrals(1.5, true, azimuth, ray + shift))
            @test at(0) ≈ (at(1e-3) + at(-1e-3)) / 2 rtol=1e-5
            @test at(2e-5) ≈ at(0.5e-5) rtol=1e-4
        end
    end

    @testset "Exterior angle of an edge" begin
        body = cube(1.0, 2)
        edges = extract_diffraction_edges(body)
        @test length(edges) == 24
        @test all(edge -> edge.alpha ≈ 3π / 2, edges)
        @test all(edge -> edge.alpha ≈ π / 2, extract_diffraction_edges(flipped(body)))
        @test all(edge -> edge.alpha == 2π, extract_diffraction_edges(make_rect_plate(1.0, 1.0, 2, 2)))
        wave = make_plane_wave(Vec3(0, 0, -K), 1.0, Vec3(1, 0, 0))
        @test_throws ArgumentError solve_ptd(flipped(body), C0, wave)
    end

    @testset "A sheet radiates equally to both sides" begin
        plate = make_rect_plate(2.0, 1.5, 4, 3)
        incidence = direction(0.5, 0.4)
        wave = make_plane_wave(-K * incidence, 1.0, normalize(cross(incidence, Vec3(0.3, 1.0, 0.2))))
        above = [direction(theta, phi) for theta in (0.2, 0.7, 1.3) for phi in (0.0, 1.0, 2.5, 4.0)]
        below = [Vec3(d[1], d[2], -d[3]) for d in above]
        upper = solve_ptd(plate, C0, wave; grid=directions(above)).E_ff_ptd
        lower = solve_ptd(plate, C0, wave; grid=directions(below)).E_ff_ptd
        @test lower ≈ Diagonal([1, 1, -1]) * upper rtol=1e-10
        # The back of a sheet carries no current in either part.
        dark = @test_logs (:warn, r"no triangle faces the source") solve_ptd(
            flipped(plate), C0, wave; grid=directions(above))
        @test iszero(dark.E_ff)
    end

    @testset "Turning the whole problem turns the result" begin
        rotation = Matrix(qr([0.3 -0.8 0.4; 0.9 0.2 -0.5; 0.1 0.6 0.7]).Q)
        rotation .*= sign(det(rotation))
        grid = make_sph_grid(60, 72)
        views = [Vec3(column) for column in eachcol(grid.rhat)]
        # Four sides of the cube are edge-on. The edges of the plate run along
        # the electric field and across it.
        for (mesh, incidence, polarization, lit) in (
                (cube(1.0, 2), Vec3(1, 0, 0), Vec3(0, 1, 0), 40),
                (make_rect_plate(1.0, 1.0, 2, 2), Vec3(0, 0, -1), Vec3(1, 0, 0), 8))
            fields(turn) = solve_ptd(
                TriMesh(turn * mesh.xyz, mesh.tri), C0,
                make_plane_wave(Vec3(K * turn * incidence), 1.0, Vec3(turn * polarization));
                grid=directions([Vec3(turn * view) for view in views]))
            original, turned = fields(Matrix(1.0I, 3, 3)), fields(rotation)
            @test count(original.illuminated) == count(turned.illuminated) == lit
            @test turned.E_ff_po ≈ rotation * original.E_ff_po rtol=1e-10
            @test turned.E_ff ≈ rotation * original.E_ff rtol=1e-10
        end
        # A direction rounded by the caller lights opposite sides alike.
        body = cube(1.0, 2)
        wave = make_plane_wave(K * Vec3(1, 0, cos(pi / 2)), 1.0, Vec3(0, 1, 0))
        @test count(solve_po(body, C0, wave; grid=make_sph_grid(4, 8)).illuminated) == 40
    end

    @testset "Edge currents bring physical optics closer to the full solution" begin
        # Error of the optics field and of the complete field, relative to the
        # largest value, on the source side and on the other side. The narrow
        # cones around the reflected and the transmitted beam are left out.
        function errors(mesh, rwg, solve, incidence, polarization)
            wave = make_plane_wave(-K * incidence, 1.0, polarization)
            views = [direction(theta, phi) for theta in deg2rad.(4:8:180)
                     for phi in deg2rad.(20:40:340)]
            beams = (-incidence, Vec3(-incidence[1], -incidence[2], incidence[3]))
            filter!(d -> all(beam -> norm(d - beam) > 0.25, beams), views)
            grid = directions(views)
            full = compute_farfield(
                radiation_vectors(mesh, rwg, grid, K), solve(wave), length(views))
            edges = solve_ptd(mesh, C0, wave; grid)
            return map((d -> d[3] > 0.05, d -> d[3] < -0.05)) do side
                some = findall(side, views)
                deviation(field) = norm(field[:, some] - full[:, some])
                deviation(edges.E_ff) / deviation(edges.E_ff_po)
            end
        end

        plate = make_rect_plate(2.0, 2.0, 18, 18)
        rwg = build_rwg(plate)
        factors = lu(assemble_Z_efie(plate, rwg, K))
        solve_plate(wave) = factors \ assemble_excitation(plate, rwg, wave)
        body = cube(1.2, 9)
        body_rwg = build_rwg(body)
        body_factors = lu(assemble_Z_cfie(body, body_rwg, K))
        solve_body(wave) = body_factors \
            assemble_excitation(body, body_rwg, wave; formulation=:cfie)
        for (theta, phi) in ((0.0, 0.0), (0.6, 0.4)), electric in (true, false)
            incidence = direction(theta, phi)
            across = Vec3(-sin(phi), cos(phi), 0.0)
            polarization = electric ? across : cross(across, incidence)
            source_side, other_side = errors(
                plate, rwg, solve_plate, incidence, polarization)
            @test source_side < 0.65
            @test other_side < 0.65
            # At normal incidence the side faces of the body are at grazing.
            # Waves that cross its dark faces are not included, so only the
            # source side is compared.
            iszero(theta) && continue
            source_side, _ = errors(
                body, body_rwg, solve_body, incidence, polarization)
            @test source_side < 0.75
        end
    end
end
end
