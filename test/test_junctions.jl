module Junctions
using Test, LinearAlgebra, DiffMoM

const C0 = 299792458.0

# Rectangular patches with common vertices. The normal of a patch is ea x eb.
struct Patches
    ids::Dict{NTuple{3,Int},Int}
    xyz::Vector{Vec3}
    tri::Vector{NTuple{3,Int}}
end
Patches() = Patches(Dict{NTuple{3,Int},Int}(), Vec3[], NTuple{3,Int}[])

function patch!(b, o, ea, eb, us, vs; skip=(i, j) -> false)
    id(p) = get!(b.ids, ntuple(i -> round(Int, 1e9p[i]), 3)) do
        push!(b.xyz, p)
        length(b.xyz)
    end
    for i in 1:length(us)-1, j in 1:length(vs)-1
        skip(i, j) && continue
        c(x, y) = id(Vec3(o) + us[x] * Vec3(ea) + vs[y] * Vec3(eb))
        push!(b.tri, (c(i, j), c(i + 1, j), c(i + 1, j + 1)), (c(i, j), c(i + 1, j + 1), c(i, j + 1)))
    end
    return b
end

to_mesh(b) = TriMesh(reduce(hcat, b.xyz), reduce(hcat, [collect(t) for t in b.tri]))
join_meshes(a, b) = TriMesh(hcat(a.xyz, b.xyz), hcat(a.tri, b.tri .+ size(a.xyz, 2)))

const X, Y, Z = (1, 0, 0), (0, 1, 0), (0, 0, 1)

# A closed box 0.6 x 0.4 x 0.1 m with a tab of width 0.1 m and height 0.5 m on
# its top face, two cells wide. The tab is a sheet, or closed with thickness t.
function box_with_tab(t=0.0; tab_first=false, separate=false)
    xs, zs = [-0.3, -0.2, -0.1, 0.0, 0.05, 0.1, 0.2, 0.3], [-0.1, 0.0]
    ys = t == 0 ? [-0.2, -0.1, 0.0, 0.1, 0.2] : [-0.2, -0.1, -t / 2, t / 2, 0.1, 0.2]
    foot, height = [0.0, 0.05, 0.1], collect(0:0.05:0.5)
    b = Patches()
    tab_first && patch!(b, (0, 0, 0), X, Z, foot, height)
    patch!(b, (0, 0, 0), X, Y, xs, ys; skip=(i, j) -> t > 0 && i in (4, 5) && j == 3)
    patch!(b, (0, 0, -0.1), Y, X, ys, xs)
    patch!(b, (0, -0.2, 0), X, Z, xs, zs)
    patch!(b, (0, 0.2, 0), Z, X, zs, xs)
    patch!(b, (-0.3, 0, 0), Z, Y, zs, ys)
    patch!(b, (0.3, 0, 0), Y, Z, ys, zs)
    separate && return join_meshes(to_mesh(b), to_mesh(patch!(Patches(), (0, 0, 0), X, Z, foot, height)))
    if t > 0
        w = [-t / 2, t / 2]
        patch!(b, (0, -t / 2, 0), X, Z, foot, height)
        patch!(b, (0, t / 2, 0), Z, X, height, foot)
        patch!(b, (0, 0, 0), Z, Y, height, w)
        patch!(b, (0.1, 0, 0), Y, Z, w, height)
        patch!(b, (0, 0, 0.5), X, Y, foot, w)
    elseif !tab_first
        patch!(b, (0, 0, 0), X, Z, foot, height)
    end
    return to_mesh(b)
end

const GRID = make_sph_grid(16, 24)

function far_field(mesh, rwg, excitation, k; Z=assemble_Z_efie(mesh, rwg, k))
    v = assemble_excitation(mesh, rwg, excitation)
    I = Z \ v
    return compute_farfield(radiation_vectors(mesh, rwg, GRID, k), I, length(GRID.w)), I, v
end

difference(E, reference) = norm(E - reference) / norm(reference)

@testset "Current crosses an edge where three surfaces meet" begin
    k = 2pi * 100e6 / C0
    wave = make_plane_wave(Vec3(-k, 0, 0), 1.0, Vec3(0, 0, 1))
    mesh = box_with_tab()
    report = mesh_quality_report(mesh)
    @test report.n_nonmanifold_edges == 2 && report.n_unconnected_edges == 0
    @test !mesh_quality_ok(report) && mesh_quality_ok(report; allow_junctions=true)
    @test_throws "allow_junctions" build_rwg(mesh)
    rwg = build_rwg(mesh; allow_junctions=true)
    @test rwg.nedges == report.n_interior_edges + 2 * report.n_nonmanifold_edges
    E, I, v = far_field(mesh, rwg, wave, k)
    @test radiated_power(E, GRID) ≈ input_power(I, v) rtol=1e-3

    # Which triangle comes first must not matter.
    renumbered = TriMesh(mesh.xyz, reverse(mesh.tri; dims=2))
    @test difference(first(far_field(renumbered, build_rwg(renumbered; allow_junctions=true), wave, k)), E) < 1e-4

    # A closed tab approaches the sheet as its thickness goes to zero.
    thick(t) = (closed = box_with_tab(t); first(far_field(closed, build_rwg(closed; require_closed=true), wave, k)))
    @test difference(E, thick(1e-3)) < 0.75 * difference(E, thick(4e-3)) < 0.06

    # Without a common edge there is no such current, and a warning says so.
    apart = box_with_tab(; separate=true)
    apart_rwg = @test_logs (:warn, r"touch") build_rwg(apart)
    @test difference(first(far_field(apart, apart_rwg, wave, k)), E) > 0.5

    kept = repair_mesh_for_simulation(mesh; auto_drop_nonmanifold=false, strict_nonmanifold=false).mesh
    @test ntriangles(kept) == ntriangles(mesh)
    @test_throws ErrorException repair_mesh_for_simulation(mesh; auto_drop_nonmanifold=false)
end

@testset "Every EFIE solver accepts junctions" begin
    frequency = 600e6
    k = 2pi * frequency / C0
    wave = make_plane_wave(Vec3(0, 0, -k), 1.0, Vec3(1, 0, 0))
    mesh = box_with_tab()
    solve(; options...) = solve_scattering(
        mesh, frequency, wave; allow_junctions=true, check_resolution=false, verbose=false, options...)
    direct = solve(; method=:dense_direct).I_coeffs
    @test norm(solve(; method=:aca_gmres, aca_leaf_size=16, aca_tol=1e-8, gmres_tol=1e-8).I_coeffs - direct) < 1e-5 * norm(direct)
    @test norm(solve(; method=:mlfma, gmres_tol=1e-8).I_coeffs - direct) < 3e-2 * norm(direct)
    @test_throws "allow_junctions" solve_scattering(mesh, frequency, wave; verbose=false)
    @test_throws ArgumentError solve(; formulation=:cfie)
    @test_throws ErrorException assemble_Z_mfie(mesh, build_rwg(mesh; allow_junctions=true), k)
end

@testset "A port can feed the foot of a tab" begin
    k = 2pi * 150e6 / C0
    impedances = map((false, true)) do tab_first
        mesh = box_with_tab(; tab_first)
        rwg = build_rwg(mesh; allow_junctions=true)
        in_tab(t) = maximum(mesh.xyz[3, mesh.tri[:, t]]) > 1e-9
        at_foot = findall(1:rwg.nedges) do n
            all(v -> abs(mesh.xyz[3, v]) < 1e-9 && abs(mesh.xyz[2, v]) < 1e-9 && -1e-9 < mesh.xyz[1, v] < 0.1 + 1e-9,
                rwg.evert[:, n])
        end
        @test length(at_foot) == 4
        # The gap lies between the tab and the box, so list the functions of the tab.
        feed = filter(n -> in_tab(rwg.tplus[n]) || in_tab(rwg.tminus[n]), at_foot)
        @test length(feed) == (tab_first ? 4 : 2)
        port = PortExcitation(feed, 1.0, 50.0)
        E, I, v = far_field(mesh, rwg, port, k)
        @test radiated_power(E, GRID) ≈ real(port_current(rwg, I, port)) / 2 rtol=1e-3
        if tab_first
            # One function at each edge, one toward either side of the box
            sides = [sum(mesh.xyz[2, mesh.tri[:, rwg.tminus[n]]]) > 0 for n in feed]
            mixed = [feed[findfirst(sides)], feed[findlast(.!sides)]]
            @test rwg.evert[:, mixed[1]] != rwg.evert[:, mixed[2]]
            @test_throws "one side" assemble_excitation(mesh, rwg, PortExcitation(mixed, 1.0, 50.0))
        end
        input_impedance(rwg, I, port)
    end
    @test impedances[1] ≈ impedances[2] rtol=1e-4
end

@testset "Surfaces that touch without a common edge are found" begin
    count_edges(mesh) = mesh_quality_report(mesh).n_unconnected_edges
    strip(x; cells=6, across=1) = to_mesh(patch!(
        Patches(), (0, 0, 0), X, Y, collect(range(x...; length=cells + 1)), collect(range(0, 0.02; length=across + 1))))
    shifted(mesh, d) = TriMesh(mesh.xyz .+ d, mesh.tri)
    left, right = strip((-0.24, 0.0)), strip((0.0, 0.24))
    whole = to_mesh(patch!(patch!(Patches(), (0, 0, 0), X, Y, collect(-0.24:0.04:0.0), [0, 0.02]),
                           (0, 0, 0), X, Y, collect(0.0:0.04:0.24), [0, 0.02]))
    doubled = join_meshes(left, right)
    @test count_edges(whole) == 0
    @test count_edges(doubled) == 2
    @test mesh_quality_report(doubled; check_contacts=false).n_unconnected_edges == 0
    @test count_edges(cluster_mesh_vertices(doubled, 1e-4)) == 0
    # One edge against two shorter ones
    @test count_edges(join_meshes(left, strip((0.0, 0.24); across=2))) == 3
    # A gap is no contact, a rounding error in single precision is one.
    @test count_edges(join_meshes(left, shifted(right, [1e-4, 0, 0]))) == 0
    @test count_edges(join_meshes(left, shifted(right, [1e-8, 0, 0]))) == 2
    # A tab inside a triangle, and two coincident plates
    plate = make_rect_plate(1.0, 1.0, 3, 3)
    tab = to_mesh(patch!(Patches(), (0.1, 0.05, 0), X, Z, [0.0, 0.05], [0.0, 0.05]))
    @test count_edges(join_meshes(plate, tab)) == 1
    @test count_edges(join_meshes(plate, plate)) == 2 * 12
    @test count_edges(make_rect_plate(1.0, 1.0, 20, 20)) == 0

    frequency = 0.3e9
    wave = make_plane_wave(Vec3(0, 0, -2pi * frequency / C0), 1.0, Vec3(1, 0, 0))
    @test only(solve_scattering(doubled, frequency, wave; verbose=false).warnings) |> contains("touch")
    @test isempty(solve_scattering(whole, frequency, wave; verbose=false).warnings)
    @test_logs (:warn, r"touch") extract_diffraction_edges(doubled)
end

end
