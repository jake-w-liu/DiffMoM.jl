module SurfaceFieldTests

using Test
using LinearAlgebra
using Random
using DiffMoM

const ETA0 = 376.730313668

# Sphere of the given radius with the volume of the true sphere.
function sphere(radius, subdivisions)
    p = (1 + sqrt(5)) / 2
    vertices = [normalize(collect(v)) for v in (
        (-1.0, p, 0.0), (1.0, p, 0.0), (-1.0, -p, 0.0), (1.0, -p, 0.0),
        (0.0, -1.0, p), (0.0, 1.0, p), (0.0, -1.0, -p), (0.0, 1.0, -p),
        (p, 0.0, -1.0), (p, 0.0, 1.0), (-p, 0.0, -1.0), (-p, 0.0, 1.0))]
    faces = [(1, 12, 6), (1, 6, 2), (1, 2, 8), (1, 8, 11), (1, 11, 12),
             (2, 6, 10), (6, 12, 5), (12, 11, 3), (11, 8, 7), (8, 2, 9),
             (4, 10, 5), (4, 5, 3), (4, 3, 7), (4, 7, 9), (4, 9, 10),
             (5, 10, 6), (3, 5, 12), (7, 3, 11), (9, 7, 8), (10, 9, 2)]
    for _ in 1:subdivisions
        middle = Dict{Tuple{Int,Int},Int}()
        midpoint(i, j) = get!(middle, minmax(i, j)) do
            push!(vertices, normalize(vertices[i] + vertices[j]))
            length(vertices)
        end
        next = NTuple{3,Int}[]
        for (i, j, k) in faces
            a, b, c = midpoint(i, j), midpoint(j, k), midpoint(k, i)
            push!(next, (i, a, c), (j, b, a), (k, c, b), (a, b, c))
        end
        faces = next
    end
    xyz = reduce(hcat, vertices)
    tri = [faces[t][i] for i in 1:3, t in eachindex(faces)]
    volume = sum(dot(xyz[:, tri[1, t]], cross(xyz[:, tri[2, t]], xyz[:, tri[3, t]]))
                 for t in axes(tri, 2)) / 6
    return TriMesh(radius * cbrt(4pi / 3 / volume) * xyz, tri)
end

# Curl of a field by central differences.
function curl(field, r, h)
    d(axis) = (field(r + h * axis) - field(r - h * axis)) / (2h)
    dx, dy, dz = d(Vec3(1, 0, 0)), d(Vec3(0, 1, 0)), d(Vec3(0, 0, 1))
    return [dy[3] - dz[2], dz[1] - dx[3], dx[2] - dy[1]]
end

# Fields of a surface current by plain quadrature on triangles that are split
# until each piece is smaller than a quarter of its distance from the point and
# than 1/|k|.
function reference_fields(mesh, rwg, current, r, k)
    E, H = zeros(ComplexF64, 3), zeros(ComplexF64, 3)
    nodes, weights = tri_quad_rule(7)
    on = [Int[] for _ in 1:ntriangles(mesh)]
    for n in 1:rwg.nedges
        push!(on[rwg.tplus[n]], n)
        push!(on[rwg.tminus[n]], n)
    end
    function add(t, a, b, c)
        center = (a + b + c) / 3
        size = maximum(norm(v - center) for v in (a, b, c))
        if size > 0.25 * (norm(r - center) - size) || abs(k) * size > 1
            ab, bc, ca = (a + b) / 2, (b + c) / 2, (c + a) / 2
            add(t, a, ab, ca), add(t, ab, b, bc), add(t, ca, bc, c), add(t, ab, bc, ca)
            return
        end
        area = norm(cross(b - a, c - a))
        charge = sum(current[n] * div_rwg(rwg, n, t) for n in on[t])
        for (x, w) in zip(nodes, weights)
            source = a + x[1] * (b - a) + x[2] * (c - a)
            J = sum(current[n] * eval_rwg(rwg, n, source, t) for n in on[t])
            R = norm(r - source)
            G = cis(-k * R) / (4pi * R)
            gradient = -(1 + im * k * R) * G / R^2 * (r - source)
            E .-= (w * area) * im * ETA0 * (k * G * J + charge / k * gradient)
            H .+= (w * area) * cross(gradient, J)
        end
    end
    for t in 1:ntriangles(mesh)
        add(t, (Vec3(mesh.xyz[:, mesh.tri[i, t]]) for i in 1:3)...)
    end
    return E, H
end

@testset "Fields of electric and magnetic surface currents" begin
    @testset "Both near fields stay accurate at any distance" begin
        mesh = make_rect_plate(1.0, 1.0, 4, 4)
        rwg = build_rwg(mesh)
        current = [cis(1.7n) / n for n in 1:rwg.nedges]
        k = 1.0
        size = sqrt(2 * triangle_area(mesh, 12))
        corner = Vec3(mesh.xyz[:, mesh.tri[1, 12]])
        for base in (triangle_center(mesh, 12), corner), height in (0.02, 0.2, 0.5, 1.0, 2.0, 3.9, 4.1)
            r = base + size * Vec3(0.013, 0.007, height)
            E, H = reference_fields(mesh, rwg, current, r, k)
            for (order, tolerance) in ((3, 2e-3), (7, 1e-5))
                @test norm(compute_nearfield(mesh, rwg, current, r, k; quad_order=order) - E) < tolerance * norm(E)
                @test norm(compute_nearfield_h(mesh, rwg, current, r, k; quad_order=order) - H) < tolerance * norm(H)
            end
        end
    end

    # A wave that decays within a triangle, as in a strongly lossy body, needs the
    # integral of the whole wave. Without it the errors were 30 to 100 %.
    @testset "Near fields of a wave that decays within a triangle" begin
        mesh = make_rect_plate(1.0, 1.0, 4, 4)
        rwg = build_rwg(mesh)
        current = [cis(1.7n) / n for n in 1:rwg.nedges]
        size = sqrt(2 * triangle_area(mesh, 12))
        for kh in (0.6 - 0.6im, 2.0 - 2.0im, 5.0 - 5.0im, 9.0 - 10.0im), height in (0.1, 0.7, 2.0, 3.5)
            k = kh / size
            r = triangle_center(mesh, 12) + size * Vec3(0.013, 0.007, height)
            E, H = reference_fields(mesh, rwg, current, r, k)
            # At the greatest height some triangles need the ordinary rule.
            quad_order = height < 3 ? 3 : 7
            @test norm(compute_nearfield(mesh, rwg, current, r, k; quad_order) - E) < 1e-3 * norm(E)
            @test norm(compute_nearfield_h(mesh, rwg, current, r, k; quad_order) - H) < 1e-3 * norm(H)
        end
        # The repetition in extended precision uses the same integrals.
        r = triangle_center(mesh, 12) + size * Vec3(0.013, 0.007, 0.4)
        k = (5.0 - 5.0im) / size
        @test DiffMoM._compute_total_field_point_exact(mesh, rwg, current, nothing, r,
            zero(CVec3), k, ETA0, 3, 1) ≈ compute_nearfield(mesh, rwg, current, r, k) rtol=1e-12
    end

    @testset "Shortcuts for distant triangles change no digit" begin
        rng = MersenneTwister(31)
        body = sphere(0.4, 1)
        # Lengths whose squares leave the number range must not mislead them either.
        for scale in (1e-160, 1e-3, 1.0, 1e160)
            triangles = DiffMoM._nearfield_triangles(TriMesh(scale * body.xyz, body.tri))
            size = 0.2 * scale
            for _ in 1:100
                r = scale * 5 * rand(rng)^2 * normalize(Vec3(randn(rng, 3)))
                distances = [DiffMoM._point_triangle_distance(r, t.V1, t.V2, t.V3) for t in triangles]
                @test DiffMoM._surface_distance(triangles, r) === minimum(distances)
                @test DiffMoM._in_static_zone.(Ref(r), triangles, size) == (distances .< 4 * size)
            end
        end
        for k in (2.0, 2.0 - 0.3im, 3f0, 5.0 - 20im), distance in (1e-150, 1e-3, 0.1, 0.4, 30.0, 1e200)
            r, source = distance * normalize(Vec3(randn(rng, 3))), Vec3(0, 0, 0.1distance)
            @test DiffMoM._nearfield_weighted_green_and_gradient(r, source, k, 0.02, 0.3) ===
                (DiffMoM._nearfield_weighted_green(r, source, k, 0.02, 0.3),
                 DiffMoM._nearfield_weighted_grad_green(r, source, k, 0.02, 0.3))
        end
    end

    @testset "Near fields of a strip whose cells are 100 times longer than wide" begin
        mesh = make_rect_plate(0.5, 0.001, 5, 1)
        rwg = build_rwg(mesh)
        # Smooth current along the strip. The diagonals carry it through a cell.
        current = [cospi(sum(mesh.xyz[1, rwg.evert[:, n]]) / 1.2) for n in 1:rwg.nedges]
        size = sqrt(2 * triangle_area(mesh, 5))
        for height in (0.5, 2.0, 4.01, 6.0, 8.0)
            r = triangle_center(mesh, 5) + Vec3(0, 0, height * size)
            E, H = reference_fields(mesh, rwg, current, r, 2pi)
            @test norm(compute_nearfield(mesh, rwg, current, r, 2pi) - E) < 3e-3 * norm(E)
            @test norm(compute_nearfield_h(mesh, rwg, current, r, 2pi) - H) < 1e-3 * norm(H)
        end
    end

    @testset "The magnetic near field is the curl of the electric one" begin
        mesh = make_rect_plate(1.0, 0.8, 4, 3)
        rwg = build_rwg(mesh)
        current = [cis(1.7n) / n for n in 1:rwg.nedges]
        for k in (2.0 + 0im, 1.5 - 0.4im)
            E(r) = compute_nearfield(mesh, rwg, current, r, k; quad_order=7)
            for r in (Vec3(0.1, 0.05, 0.9), Vec3(-0.7, 0.4, -0.6), Vec3(2.0, 1.0, 0.3))
                H = compute_nearfield_h(mesh, rwg, current, r, k; quad_order=7)
                @test norm(H - 1im / (k * ETA0) * curl(E, r, 1e-3)) < 2e-3 * norm(H)
            end
        end
    end

    @testset "Close to the surface the field jumps by the current" begin
        mesh = make_rect_plate(1.0, 0.8, 4, 3)
        rwg = build_rwg(mesh)
        current = [cis(1.7n) / n for n in 1:rwg.nedges]
        t = 7
        r = triangle_center(mesh, t) + 0.1 * (Vec3(mesh.xyz[:, mesh.tri[1, t]]) - triangle_center(mesh, t))
        J = sum(current[n] * eval_rwg(rwg, n, r, t)
                for n in 1:rwg.nedges if t in (rwg.tplus[n], rwg.tminus[n]))
        z = Vec3(0, 0, 1)
        for d in (1e-3, 1e-6)
            above = compute_nearfield_h(mesh, rwg, current, r + d * z, 2.0)
            below = compute_nearfield_h(mesh, rwg, current, r - d * z, 2.0)
            @test norm(cross(z, above - below) - J) < 20d * norm(J) + 1e-9
        end
    end

    mesh = sphere(1.0, 2)
    rwg = build_rwg(mesh; allow_boundary=false, require_closed=true)
    k = 1.0
    wave = make_plane_wave(Vec3(0, 0, k), 1.0, Vec3(1, 0, 0))
    incident(r) = (CVec3(cis(-k * r[3]), 0, 0), CVec3(0, cis(-k * r[3]) / ETA0, 0))
    grid = make_sph_grid(18, 24)

    @testset "Dielectric sphere with $name, $form" for
            (name, eps_r) in (("no loss", 4.0 + 0im), ("loss", 2.56 - 0.5im)),
            form in (:pmchwt, :muller)
        result = solve_dielectric_sie_3d(mesh, rwg, k, eps_r, wave; formulation=form)
        far = farfield_dielectric_sie_3d(mesh, rwg, result, grid)

        # Mie series, incidence along +z and polarization along x.
        exact = map(eachindex(grid.theta)) do i
            S1, S2 = mie_s1s2_dielectric(k, cos(grid.theta[i]), eps_r)
            abs2(S2) * cos(grid.phi[i])^2 + abs2(S1) * sin(grid.phi[i])^2
        end ./ k^2
        computed = [sum(abs2, far[:, i]) for i in axes(far, 2)]
        @test maximum(abs.(sqrt.(computed) - sqrt.(exact))) < 0.03 * sqrt(maximum(exact))

        # Power balance: extinction equals scattering plus absorption.
        forward = farfield_dielectric_sie_3d(
            mesh, rwg, result, SphGrid([0.0; 0.0; 1.0;;], [0.0], [0.0], [1.0]))
        extinction = 2pi / (k * ETA0) * abs(imag(forward[1, 1]))
        scattering = radiated_power(far, grid)
        absorption = absorbed_power_dielectric_sie_3d(mesh, rwg, result)
        @test abs(extinction - scattering - absorption) < 0.02 * extinction
        iszero(imag(eps_r)) || @test absorption > 0.1 * extinction

        # The equivalent currents cancel the incident field inside the body and
        # radiate nothing outside it in the interior medium.
        inside, outside = Vec3(0.2, -0.3, 0.25), Vec3(1.1, 0.9, -0.8)
        E, H = scattered_fields_dielectric_sie_3d(mesh, rwg, result, inside)
        E0, H0 = incident(inside)
        @test norm(E + E0) < 0.03
        @test norm(H + H0) * ETA0 < 0.03
        E, H = interior_fields_dielectric_sie_3d(mesh, rwg, result, outside)
        @test norm(E) < 0.03
        @test norm(H) * ETA0 < 0.03

        # Far from the body the near field follows the far field.
        i = 100
        rhat = Vec3(grid.rhat[:, i])
        distance = 400.0
        E, H = scattered_fields_dielectric_sie_3d(mesh, rwg, result, distance * rhat)
        @test norm(E * distance * cis(k * distance) - far[:, i]) < 0.01 * norm(far[:, i])
        @test norm(H * ETA0 - cross(rhat, E)) < 0.01 * norm(E)
    end

    @testset "Input forms and rejected input" begin
        result = solve_dielectric_sie_3d(mesh, rwg, k, 2.0 + 0im, wave)
        points = [Vec3(2, 0, 0), Vec3(0, 3, 1)]
        E, H = scattered_fields_dielectric_sie_3d(mesh, rwg, result, points)
        @test size(E) == size(H) == (3, 2)
        E1, H1 = scattered_fields_dielectric_sie_3d(mesh, rwg, result, points[2])
        @test E1 ≈ E[:, 2] && H1 ≈ H[:, 2]
        @test compute_nearfield_h(mesh, rwg, result.J, reduce(hcat, points), k) ≈
              compute_nearfield_h(mesh, rwg, result.J, points, k)
        @test_throws DimensionMismatch compute_nearfield_h(mesh, rwg, result.J[1:3], points, k)
        @test_throws ArgumentError compute_nearfield_h(mesh, rwg, result.J, points, 0.0)
        @test_throws ErrorException compute_nearfield_h(
            mesh, rwg, result.J, triangle_center(mesh, 1), k)
        @test_throws ArgumentError farfield_dielectric_sie_3d(
            mesh, rwg, result, grid; max_output_bytes=1)
        coarse = sphere(1.0, 1)
        coarse_rwg = build_rwg(coarse; allow_boundary=false, require_closed=true)
        @test_throws DimensionMismatch farfield_dielectric_sie_3d(
            coarse, coarse_rwg, result, grid)
    end
end

# On a symmetric mesh whole field components vanish, and a loop current has no
# charge. Such sums cancel to rounding level. This must neither stop the
# calculation on a larger mesh nor change its result.
@testset "Fields that vanish by symmetry" begin
    k = 2pi
    # Coefficients of a uniform current along x and of the loop current with
    # the stream function cos(pi x) cos(pi y) on a unit plate.
    function currents(mesh, rwg)
        point(i) = Vec3(mesh.xyz[:, i]...)
        stream(p) = cospi(p[1]) * cospi(p[2])
        uniform, loop = zeros(ComplexF64, rwg.nedges), zeros(ComplexF64, rwg.nedges)
        for n in 1:rwg.nedges
            a, b = point(rwg.evert[1, n]), point(rwg.evert[2, n])
            normal = cross(b - a, Vec3(0, 0, 1))
            forward = dot(normal, a - triangle_center(mesh, rwg.tplus[n])) > 0
            sign = forward ? 1 : -1
            uniform[n] = sign * normal[1] / norm(b - a)
            loop[n] = sign * (stream(b) - stream(a)) / norm(b - a)
        end
        return uniform, loop
    end
    points = [Vec3(0.13, 0.07, z) for z in (0.5, 1.2, 3.0)]
    # Directions in the plane of the plate, tilted by a small angle.
    function cut(tilt)
        theta, phi = fill(pi / 2 - tilt, 8), [n * pi / 4 + tilt for n in 0:7]
        rhat = permutedims([sin.(theta) .* cos.(phi) sin.(theta) .* sin.(phi) cos.(theta)])
        return SphGrid(rhat, theta, phi, fill(1.0, 8))
    end

    small = make_rect_plate(1.0, 1.0, 4, 4)
    small_rwg = build_rwg(small)
    for current in currents(small, small_rwg)
        exact = compute_nearfield(small, small_rwg, current, points, k;
                                  max_exact_work=typemax(Int))
        rounded = compute_nearfield(small, small_rwg, current, points, k;
                                    max_exact_work=1)
        # the charge term is 1/k² of a divergence with this rounding error
        @test norm(rounded - exact) < 1e-11 * norm(exact)
    end
    exact = radiation_vectors(
        small, small_rwg, cut(0.0), k; max_exact_work=typemax(Int))
    rounded = radiation_vectors(small, small_rwg, cut(0.0), k; max_exact_work=1)
    @test norm(rounded - exact) < 1e-14 * norm(exact)

    large = make_rect_plate(1.0, 1.0, 16, 16)
    large_rwg = build_rwg(large)
    for current in currents(large, large_rwg)
        field = compute_nearfield(large, large_rwg, current, points, k)
        moved = compute_nearfield(
            large, large_rwg, current, [p + Vec3(1e-9, 1e-9, 0) for p in points], k)
        @test norm(field) > 0
        @test norm(field - moved) < 1e-6 * norm(field)
    end
    pattern(grid) = compute_farfield(
        radiation_vectors(large, large_rwg, grid, k), currents(large, large_rwg)[1], 8)
    @test norm(pattern(cut(0.0))) > 0
    @test norm(pattern(cut(0.0)) - pattern(cut(1e-9))) < 1e-6 * norm(pattern(cut(0.0)))

    # Points on the symmetry planes of a sphere in a plane wave.
    ball = sphere(0.4, 2)
    ball_rwg = build_rwg(ball; allow_boundary=false, require_closed=true)
    wave = make_plane_wave(Vec3(0, 0, -k), 1.0, Vec3(1, 0, 0))
    solved = assemble_Z_efie(ball, ball_rwg, k) \ assemble_excitation(ball, ball_rwg, wave)
    axis = [Vec3(0, 0, z) for z in (0.6, 1.0, 2.0)]
    on_axis = compute_total_field(ball, ball_rwg, solved, wave, axis, k)
    @test all(n -> abs(on_axis[2, n]) + abs(on_axis[3, n]) < 1e-2 * abs(on_axis[1, n]), 1:3)
end

end
