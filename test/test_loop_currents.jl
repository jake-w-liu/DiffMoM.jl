module LoopCurrents
using Test, LinearAlgebra, DiffMoM

# A square plate whose interior vertices are moved, so that neighboring
# triangles differ in size and shape.
function uneven_plate(n; size=1.0, shift=0.3)
    mesh = make_rect_plate(size, size, n, n)
    xyz = copy(mesh.xyz)
    h = size / n
    for v in axes(xyz, 2)
        any(abs(abs(xyz[i, v]) - size / 2) < 1e-9 for i in 1:2) && continue
        xyz[1, v] += shift * h * sin(7.0 * v)
        xyz[2, v] += shift * h * cos(11.0 * v)
    end
    return TriMesh(xyz, mesh.tri)
end

join_meshes(a, b) = TriMesh(hcat(a.xyz, b.xyz), hcat(a.tri, b.tri .+ size(a.xyz, 2)))

# Currents without charge on any triangle.
function loops(mesh, rwg)
    charge = zeros(ComplexF64, ntriangles(mesh), rwg.nedges)
    for n in 1:rwg.nedges, t in (rwg.tplus[n], rwg.tminus[n])
        charge[t, n] += div_rwg(rwg, n, t) * triangle_area(mesh, t)
    end
    return nullspace(charge; atol=1e-10)
end

# Reactance over k of the charge-free currents. `problem(k)` returns the basis
# functions and the matrix. The reactance is the anti-Hermitian part of the
# matrix. Its real part holds the power radiated into the Floquet modes.
function inductances(problem, mesh, k)
    rwg, Z = problem(k)
    N = loops(mesh, rwg)
    M = N' * Z * N
    return eigvals(Hermitian((M - M') / (2im * k)))
end

# At small k these are static inductances and do not depend on k.
function inductance_change(problem, mesh, k1, k2)
    L1, L2 = inductances(problem, mesh, k1), inductances(problem, mesh, k2)
    @assert length(L1) == length(L2) > 0
    return maximum(abs, L1 - L2) / maximum(abs, L1)
end

@testset "Currents without charge see an inductance" begin
    flat = uneven_plate(3)
    stacked = join_meshes(flat, TriMesh(uneven_plate(3; shift=-0.2).xyz .+ [0.0, 0.0, 0.05], flat.tri))
    # The right half folded back over the left half.
    hinge = make_rect_plate(1.0, 1.0, 4, 4)
    folded = let xyz = copy(uneven_plate(4; shift=0.2).xyz)
        for v in axes(xyz, 2)
            abs(hinge.xyz[1, v]) < 1e-9 && (xyz[1, v] = 0.0)
            x = xyz[1, v]
            x > 0 && (xyz[1, v] = -x * cos(0.1); xyz[3, v] = x * sin(0.1))
        end
        TriMesh(xyz, hinge.tri)
    end
    for mesh in (flat, stacked, folded), quad_order in (3, 7)
        rwg = build_rwg(mesh; precheck=false)
        problem(k) = rwg, assemble_Z_efie(mesh, rwg, k; quad_order=quad_order, mesh_precheck=false)
        @test inductance_change(problem, mesh, 1e-2, 1e-4) < 1e-3
        _, Z = problem(1e-2)
        @test Z == transpose(Z)
    end
    # The matrix is -jωL for these currents, so every value is negative. The
    # default rule comes close to the finest one.
    rwg = build_rwg(flat)
    low, high = (inductances(k -> (rwg, assemble_Z_efie(flat, rwg, k; quad_order=order)), flat, 1e-2)
                 for order in (3, 112))
    @test all(<(0), low)
    @test maximum(abs, low - high) < 2e-3 * maximum(abs, high)
end

@testset "The error on a sphere falls quickly with the triangle size" begin
    # Radar cross section of a conducting sphere with ka = 1 against the Mie
    # series, for a flat-faceted sphere of the same volume.
    function error_on_sphere(subdivisions)
        p = (1 + sqrt(5)) / 2
        points = [normalize(collect(Float64, v)) for v in (
            (-1, p, 0), (1, p, 0), (-1, -p, 0), (1, -p, 0), (0, -1, p), (0, 1, p),
            (0, -1, -p), (0, 1, -p), (p, 0, -1), (p, 0, 1), (-p, 0, -1), (-p, 0, 1))]
        faces = [(1, 12, 6), (1, 6, 2), (1, 2, 8), (1, 8, 11), (1, 11, 12), (2, 6, 10), (6, 12, 5),
                 (12, 11, 3), (11, 8, 7), (8, 2, 9), (4, 10, 5), (4, 5, 3), (4, 3, 7), (4, 7, 9),
                 (4, 9, 10), (5, 10, 6), (3, 5, 12), (7, 3, 11), (9, 7, 8), (10, 9, 2)]
        for _ in 1:subdivisions
            middle = Dict{Tuple{Int,Int},Int}()
            between(i, j) = get!(middle, minmax(i, j)) do
                push!(points, normalize(points[i] + points[j]))
                length(points)
            end
            faces = [f for (i, j, l) in faces for (a, b, c) in ((between(i, j), between(j, l), between(l, i)),)
                     for f in ((i, a, c), (j, b, a), (l, c, b), (a, b, c))]
        end
        xyz = reduce(hcat, points)
        tri = [f[i] for i in 1:3, f in faces]
        volume = sum(dot(xyz[:, f[1]], cross(xyz[:, f[2]], xyz[:, f[3]])) for f in faces) / 6
        mesh = TriMesh(cbrt(4π / 3 / volume) * xyz, tri)
        rwg = build_rwg(mesh; allow_boundary=false, require_closed=true)
        wave = make_plane_wave(Vec3(0, 0, -1), 1.0, Vec3(1, 0, 0))
        current = assemble_Z_efie(mesh, rwg, 1.0) \ assemble_excitation(mesh, rwg, wave; quad_order=7)
        grid = make_sph_grid(20, 16)
        field = compute_farfield(radiation_vectors(mesh, rwg, grid, 1.0), current, length(grid.w))
        exact = [mie_bistatic_rcs_pec(1.0, 1.0, Vec3(0, 0, -1), Vec3(1, 0, 0), Vec3(grid.rhat[:, q]))
                 for q in axes(grid.rhat, 2)]
        return norm(bistatic_rcs(field; E0=1.0) - exact) / norm(exact)
    end
    coarse, fine = error_on_sphere(1), error_on_sphere(2)
    @test fine < 5e-4
    @test coarse > 4 * fine
end

@testset "The same in periodic and grounded cells" begin
    full = uneven_plate(4)
    # Remove the triangles around the center. The metal crosses the cell edges.
    keep = [t for t in 1:ntriangles(full) if norm(triangle_center(full, t)) > 0.3]
    used = sort(unique(vec(full.tri[:, keep])))
    new = Dict(v => i for (i, v) in enumerate(used))
    mesh = TriMesh(full.xyz[:, used], [new[full.tri[i, t]] for i in 1:3, t in keep])
    for (theta, phi) in ((0.0, 0.0), (0.4, 0.3)), height in (nothing, 0.03)
        problem(k) = begin
            lattice = PeriodicLattice(1.0, 1.0, theta, phi, k)
            rwg = build_rwg_periodic(mesh, lattice)
            rwg, height === nothing ?
                assemble_Z_efie_periodic(mesh, rwg, k, lattice) :
                assemble_Z_efie_grounded(mesh, rwg, k, lattice; height=height)
        end
        @test inductance_change(problem, mesh, 1e-2, 1e-3) < 1e-3
    end
end

@testset "The capacitance of a small antenna does not depend on frequency" begin
    base = uneven_plate(8)
    mesh = TriMesh(base.xyz .* [1.0, 0.2, 1.0], base.tri)
    middle = [v for v in axes(mesh.xyz, 2) if abs(make_rect_plate(1.0, 1.0, 8, 8).xyz[1, v]) < 1e-9]
    xyz = copy(mesh.xyz)
    xyz[1, middle] .= 0.0
    mesh = TriMesh(xyz, mesh.tri)
    rwg = build_rwg(mesh)
    feed = [n for n in 1:rwg.nedges if all(v -> v in middle, rwg.evert[:, n])]
    capacitance(k) = begin
        v = zeros(ComplexF64, rwg.nedges)
        for n in feed
            v[n] = rwg.len[n] * sign(triangle_center(mesh, rwg.tminus[n])[1])
        end
        current = transpose(v) * (assemble_Z_efie(mesh, rwg, k) \ v)
        imag(current) * 376.730313668 / k          # C/ε₀ in meters
    end
    C1, C2, C3 = capacitance(1e-1), capacitance(1e-2), capacitance(1e-3)
    @test isapprox(C1, C2; rtol=0.01)
    @test isapprox(C2, C3; rtol=1e-4)
end
end
