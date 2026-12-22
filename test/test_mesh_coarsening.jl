module MeshCoarsening
using Test, LinearAlgebra, DiffMoM

# Outward surface of a set of unit cubes, every square cut into two triangles.
function voxel_surface(voxels)
    ids = Dict{NTuple{3,Int},Int}()
    points, triangles = NTuple{3,Int}[], NTuple{3,Int}[]
    function vertex(point)
        get!(ids, point) do
            push!(points, point)
            length(points)
        end
    end
    unit(axis) = ntuple(==(axis), 3)
    for voxel in sort!(collect(voxels)), axis in 1:3, side in 0:1
        voxel .+ (2side - 1) .* unit(axis) in voxels && continue
        u, v = unit(mod1(axis + 1, 3)), unit(mod1(axis + 2, 3))
        corner = voxel .+ side .* unit(axis)
        a, b, c, d = vertex.((corner, corner .+ u, corner .+ u .+ v, corner .+ v))
        append!(triangles, side == 1 ? [(a, b, c), (a, c, d)] : [(a, c, b), (a, d, c)])
    end
    return Float64[p[i] for i in 1:3, p in points], [t[i] for i in 1:3, t in triangles]
end
box(i, j, k) = Set(Iterators.product(i, j, k))

# No axis of the bodies is parallel to the edges of the clustering cells.
about_z(a) = [cos(a) -sin(a) 0; sin(a) cos(a) 0; 0 0 1]
about_x(a) = [1 0 0; 0 cos(a) -sin(a); 0 sin(a) cos(a)]
const ROTATION = about_z(0.4) * about_x(1.1) * about_z(2.3)

function open_edges(mesh)
    counts = Dict{NTuple{2,Int},Int}()
    for t in axes(mesh.tri, 2), (i, j) in ((1, 2), (2, 3), (3, 1))
        edge = minmax(mesh.tri[i, t], mesh.tri[j, t])
        counts[edge] = get(counts, edge, 0) + 1
    end
    return count(==(1), values(counts))
end
corners(mesh, t) = (mesh.xyz[:, mesh.tri[i, t]] for i in 1:3)
area(mesh) = sum(norm(cross(b - a, c - a)) / 2 for (a, b, c) in (corners(mesh, t) for t in axes(mesh.tri, 2)))
volume(mesh) = sum(dot(a, cross(b, c)) / 6 for (a, b, c) in (corners(mesh, t) for t in axes(mesh.tri, 2)))

@testset "Coarsening keeps closed bodies closed" begin
    cube, faces = voxel_surface(box(0:15, 0:15, 0:15))
    cube .-= 8
    sphere = cube ./ sqrt.(sum(abs2, cube; dims=1))
    winged = voxel_surface(union(box(0:39, 16:23, 0:7), box(14:25, 0:39, 2:3)))
    plate = voxel_surface(box(0:29, 0:29, 0:1))
    # The two sides of the wing and of the plate are closer than the cells.
    for (xyz, tri) in ((cube, faces), (sphere, faces), (sphere .* [2, 1, 0.4], faces), winged, plate),
            fraction in (4, 10, 20)
        body = TriMesh(ROTATION * xyz, tri)
        @test open_edges(body) == 0
        target = 3ntriangles(body) ÷ 2 ÷ fraction
        coarse = coarsen_mesh_to_target_rwg(body, target)
        @test open_edges(coarse.mesh) == 0
        @test mesh_quality_ok(mesh_quality_report(coarse.mesh); require_closed=true)
        @test coarse.rwg_count == 3ntriangles(coarse.mesh) ÷ 2
        @test 0.85target <= coarse.rwg_count <= 1.15target
        @test 0.7 < area(coarse.mesh) / area(body) < 1
        @test 0.6 < volume(coarse.mesh) / volume(body) < 1.02
    end
end

@testset "A wing with vertices on its rim only does not vanish" begin
    # Box 2 x 1 x 1 with a wing 0.8 x 3 and 0.1 thick, 26 triangles in the wing.
    xyz, tri = voxel_surface(box(0:19, 0:9, 0:9))
    xyz ./= 10
    find(p) = findfirst(i -> xyz[:, i] ≈ p, axes(xyz, 2))
    keep = [t for t in axes(tri, 2) if !(all(xyz[2, tri[:, t]] .≈ 1) &&
        0.6 < sum(xyz[1, tri[:, t]]) / 3 < 1.4 && 0.5 < sum(xyz[3, tri[:, t]]) / 3 < 0.6)]
    lower = [find([x, 1, 0.5]) for x in 0.6:0.1:1.4]
    upper = [find([x, 1, 0.6]) for x in 1.4:-0.1:0.6]
    ring = vcat(lower, upper)
    tip = size(xyz, 2) .+ (1:4)
    xyz = hcat(xyz, [0.6, 4, 0.5], [1.4, 4, 0.5], [1.4, 4, 0.6], [0.6, 4, 0.6])
    owner = vcat(fill(1, 5), fill(2, 4), fill(3, 5), fill(4, 4))
    wing = NTuple{3,Int}[]
    for i in eachindex(ring)
        j = mod1(i + 1, length(ring))
        push!(wing, (ring[j], ring[i], tip[owner[i]]))
        owner[i] == owner[j] || push!(wing, (ring[j], tip[owner[i]], tip[owner[j]]))
    end
    push!(wing, (tip[1], tip[3], tip[2]), (tip[1], tip[4], tip[3]))
    body = TriMesh(ROTATION * xyz, hcat(tri[:, keep], [t[i] for i in 1:3, t in wing]))
    @test mesh_quality_ok(mesh_quality_report(body); require_closed=true)
    span(mesh) = maximum(ROTATION[:, 2]' * mesh.xyz)
    for target in (400, 150)
        coarse = coarsen_mesh_to_target_rwg(body, target).mesh
        @test open_edges(coarse) == 0
        @test span(coarse) > 3.5
    end
end

@testset "Clustering connects plates that touch" begin
    # Turned plates meet up to rounding errors, at multiples of the cell size.
    face = make_rect_plate(0.1, 0.1, 5, 5)
    top = face.xyz .+ [0, 0, 0.05]
    turns = (about_x(0), about_x(pi / 2), about_x(pi), about_x(3pi / 2),
             about_z(pi / 2) * about_x(pi / 2), about_z(-pi / 2) * about_x(pi / 2))
    plates = TriMesh(reduce(hcat, [turn * top for turn in turns]),
                     reduce(hcat, [face.tri .+ 36i for i in 0:5]))
    @test open_edges(plates) == 6 * 20
    for h in (1e-6, 1e-4, 1e-3)
        cube = cluster_mesh_vertices(plates, h)
        @test nvertices(cube) == 152
        @test open_edges(cube) == 0
    end
end

@testset "Coarsening closes the seams between separate surfaces" begin
    half(x) = make_rect_plate(1.0, 1.0, 20, 20).xyz .+ [x, 0, 0]
    tri = make_rect_plate(1.0, 1.0, 20, 20).tri
    both = TriMesh(ROTATION * hcat(half(-0.5), half(0.5)), hcat(tri, tri .+ 441))
    coarse = coarsen_mesh_to_target_rwg(both, 200).mesh
    @test mesh_quality_report(coarse).n_unconnected_edges == 0
    @test area(coarse) ≈ 2 rtol = 0.15
end
end
