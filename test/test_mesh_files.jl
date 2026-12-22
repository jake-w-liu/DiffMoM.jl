module MeshFiles
using Test, LinearAlgebra, Random, DiffMoM

const FOLDER = mktempdir()
function read_text(reader, name, text)
    path = joinpath(FOLDER, name)
    write(path, text)
    return reader(path)
end
obj_vertices(xyz) = join("v $(join(point, ' '))\n" for point in eachcol(xyz))

@testset "OBJ faces of any shape are covered once" begin
    c, s = cos(0.7), sin(0.7)
    plane = [c -s 0; s c 0; 0 0 1] * [1 0 0; 0 c -s; 0 s c]
    function check(corners)
        xyz = plane * [i == 3 ? 0.0 : Float64(p[i]) for i in 1:3, p in corners]
        n = length(corners)
        mesh = read_text(read_obj_mesh, "face.obj", obj_vertices(xyz) * "f $(join(1:n, ' '))\n")
        area = sum(p[1] * q[2] - q[1] * p[2] for (p, q) in zip(corners, circshift(corners, -1))) / 2
        @test ntriangles(mesh) == n - 2
        @test sum(triangle_area(mesh, t) for t in 1:n-2) ≈ abs(area)
        @test all(t -> triangle_normal(mesh, t) ≈ sign(area) * plane[:, 3], 1:n-2)
    end

    angle = [(0, 0), (2, 0), (2, 1), (1, 1), (1, 2), (0, 2)]
    comb = vcat([(21, 0)], [p for i in 10:-1:0 for p in ((2i + 1, 9), (2i, 9), (2i, 1), (2i - 1, 1))][1:end-2], [(0, 0)])
    # A corner of the neighbor in the middle of a side, and a hole joined by a bridge
    split_side = [(0, 0), (1, 0), (2, 0), (2, 2), (0, 2)]
    holed = [(0, 0), (6, 0), (6, 6), (0, 6), (0, 0), (2, 2), (2, 4), (4, 4), (4, 2), (2, 2)]
    star = [(0.3 + sin(5i)^2) .* (cospi(i / 11), sinpi(i / 11)) for i in 0:21]
    for corners in (angle, [(0, 0), (2, 1), (0, 2), (1, 1)], split_side, comb, star, holed),
            shift in 0:3, turned in (false, true)
        shifted = circshift(corners, shift)
        check(turned ? reverse(shifted) : shifted)
    end

    square = "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\n"
    @test read_text(read_obj_mesh, "convex.obj", square * "v -1 0.5 0\nf 1 2 3 4 5\n").tri ==
        [1 1 1; 2 3 4; 3 4 5]
    @test_throws r"crosses itself at .*:5" read_text(read_obj_mesh, "crossed.obj", square * "f 1 2 4 3\n")
    # A doubled corner gives a triangle without area for the mesh repair.
    doubled = read_text(read_obj_mesh, "doubled.obj", square * "f 1 2 2 3 4\n")
    repaired = repair_mesh_for_simulation(doubled).mesh
    @test sum(triangle_area(repaired, t) for t in 1:ntriangles(repaired)) ≈ 1
end

@testset "A text STL file that was cut off is an error" begin
    facet(a, b, c) = "facet normal 0 0 1\nouter loop\nvertex $a\nvertex $b\nvertex $c\nendloop\nendfacet\n"
    first_solid = "solid a\n" * facet("0 0 0", "1 0 0", "1 1 0")
    text = first_solid * facet("0 0 0", "1 1 0", "0 1 0") * "endsolid a\n"
    @test ntriangles(read_text(read_stl_mesh, "whole.stl", text)) == 2
    two_words = replace(text, "endsolid" => "end solid")
    @test ntriangles(read_text(read_stl_mesh, "whole.stl", two_words)) == 2
    for stop in 1:length(text)-1
        part = text[1:stop]
        any(startswith("endsolid"), split(part, '\n')) && continue
        @test_throws ErrorException read_text(read_stl_mesh, "part.stl", part)
    end
    @test_throws "may be cut off" read_text(read_stl_mesh, "part.stl", first_solid)

    second_solid = "solid b\n" * facet("1 0 0", "2 0 0", "1 1 0")
    both = read_text(read_stl_mesh, "two.stl", text * second_solid * "endsolid b\n")
    @test ntriangles(both) == 3
    for part in (text * "solid b\n", text * second_solid)
        @test_throws "may be cut off" read_text(read_stl_mesh, "part.stl", part)
    end
end

@testset "Every writer keeps edges where three surfaces meet" begin
    # Three plates at one edge, as for build_rwg(...; allow_junctions=true)
    plates = TriMesh(Float64[0 0 1 1 -1 -1 0 0; 0 1 0 1 0 1 0 1; 0 0 0 0 0 0 1 1],
                     [1 3 1 2 1 7; 3 4 2 6 7 8; 2 2 5 5 2 2])
    unknowns = build_rwg(plates; allow_junctions=true).nedges
    for (name, writer) in (("a.obj", write_obj_mesh), ("a.stl", write_stl_mesh),
            ("b.stl", (path, mesh) -> write_stl_mesh(path, mesh; ascii=true)),
            ("c.stl", write_mesh))
        copied = read_mesh(writer(joinpath(FOLDER, name), plates))
        @test nvertices(copied) == 8
        @test ntriangles(copied) == 6
        @test build_rwg(copied; allow_junctions=true).nedges == unknowns
    end
end

@testset "A merge tolerance close to the rounding of the coordinates" begin
    # 22 steps of a coordinate near 1, and 4e14 cells across the body
    tolerance = 1.37 * 2.0^-49
    random = Xoshiro(3)
    merger = DiffMoM._new_stl_vertex_merger(tolerance)
    DiffMoM._merge_stl_vertex!(merger, (1e-3 / 3, 0.0, 1 / 7))
    together(p, q) = sum(abs2, big.(p) .- big.(q)) <= big(tolerance)^2 # exact
    merged = wrong = 0
    for _ in 1:400
        center = ntuple(_ -> 0.5 + rand(random) / 2, 3)
        kept = Dict{Int,NTuple{3,Float64}}()
        for _ in 1:10
            point = center .+ ntuple(_ -> rand(random, -20:20) * 2.0^-53, 3)
            vertex = DiffMoM._merge_stl_vertex!(merger, point)
            partners = [k for (k, q) in kept if together(point, q)]
            merged += !isempty(partners)
            wrong += isempty(partners) ? haskey(kept, vertex) : !(vertex in partners)
            isempty(partners) && (kept[vertex] = point)
        end
    end
    @test merged > 500
    @test wrong == 0

    # The time and the memory do not depend on the tolerance.
    path = write_stl_mesh(joinpath(FOLDER, "plate.stl"),
                          make_rect_plate(3.0, 3.0, 20, 20); ascii=true)
    bytes = map((1e-6, 1e-6, 1e-12)) do merge_tol
        @test nvertices(read_stl_mesh(path; merge_tol)) == 21^2
        @allocated read_stl_mesh(path; merge_tol)
    end
    @test bytes[3] < 1.5 * bytes[2]
end

@testset "The layout of MSH 4.0 is not taken for 4.1" begin
    # The same square in both layouts, as in the Gmsh manual
    new = "\$MeshFormat\n4.1 0 8\n\$EndMeshFormat\n\$Nodes\n1 4 1 4\n2 1 0 4\n1\n2\n3\n4\n" *
          "0 0 0\n1 0 0\n1 1 0\n0 1 0\n\$EndNodes\n" *
          "\$Elements\n1 2 1 2\n2 1 2 2\n1 1 2 3\n2 1 3 4\n\$EndElements\n"
    old = "\$MeshFormat\n4 0 8\n\$EndMeshFormat\n\$Nodes\n1 4\n1 2 0 4\n" *
          "1 0 0 0\n2 1 0 0\n3 1 1 0\n4 0 1 0\n\$EndNodes\n" *
          "\$Elements\n1 2\n1 2 2 2\n1 1 2 3\n2 1 3 4\n\$EndElements\n"
    @test read_text(read_msh_mesh, "new.msh", new).tri == [1 1; 2 3; 3 4]
    @test_throws "Unsupported MSH version 4.0" read_text(read_msh_mesh, "old.msh", old)
end

@testset "An MSH file without 3-node triangles is an error" begin
    start(version) = "\$MeshFormat\n$version 0 8\n\$EndMeshFormat\n\$Nodes\n"
    nodes = join("$i $x $y 0\n" for (i, (x, y)) in enumerate(((0, 0), (1, 0), (1, 1), (0, 1))))
    v2 = start(2.2) * "4\n$nodes\$EndNodes\n"
    v4 = start(4.1) * "1 4 1 4\n2 1 0 4\n1\n2\n3\n4\n0 0 0\n1 0 0\n1 1 0\n0 1 0\n\$EndNodes\n"
    elements(lines) = "\$Elements\n$lines\$EndElements\n"
    @test ntriangles(read_text(read_msh_mesh, "a.msh",
                               v2 * elements("2\n1 2 0 1 2 3\n2 2 0 1 3 4\n"))) == 2
    @test ntriangles(read_text(read_msh_mesh, "a.msh",
                               v4 * elements("1 2 1 2\n2 1 2 2\n1 1 2 3\n2 1 3 4\n"))) == 2
    for text in (v2, v4, # cut off in front of the elements
                 v2 * elements("1\n1 3 0 1 2 3 4\n"), # one quadrilateral
                 v4 * elements("1 1 1 1\n2 1 3 1\n1 1 2 3 4\n"))
        @test_throws "no 3-node triangles" read_text(read_msh_mesh, "a.msh", text)
    end

    # Beside triangles, lines may be left out without a word. A rectangle leaves a hole.
    line, rectangle = "1 1 0 1 2\n", "3 3 0 1 2 3 4\n"
    triangle = "2 2 0 1 2 3\n"
    @test_logs read_text(read_msh_mesh, "a.msh", v2 * elements("2\n$line$triangle"))
    @test_logs read_text(read_msh_mesh, "a.msh", v4 * elements(
        "2 2 1 2\n1 1 1 1\n1 1 2\n2 1 2 1\n2 1 2 3\n"))
    for text in (v2 * elements("3\n$line$triangle$rectangle"),
                 v4 * elements("2 2 1 2\n2 1 2 1\n1 1 2 3\n2 1 3 1\n2 1 2 3 4\n"))
        mesh = @test_logs (:warn, r"contains 1 surface elements") read_text(
            read_msh_mesh, "a.msh", text)
        @test ntriangles(mesh) == 1
    end
end

@testset "A binary STL file says why it refuses a triangle" begin
    square = make_rect_plate(1.0, 1.0, 1, 1)
    twice = TriMesh(square.xyz, square.tri[:, [1, 2, 1]])
    @test_throws "same three corners" write_stl_mesh(joinpath(FOLDER, "b.stl"), twice)
    path = write_stl_mesh(joinpath(FOLDER, "b.stl"), twice; ascii=true)
    @test ntriangles(read_stl_mesh(path)) == 3
    thin = TriMesh([0 1 1; 0 1 1; 1 1 1.0], [1; 2; 3;;])
    @test_throws "two corners in the same place" write_stl_mesh(joinpath(FOLDER, "b.stl"), thin)
end

@testset "A byte-order mark does not hide the first record" begin
    # The last vertex is not used, so a lost first vertex would shift all faces.
    obj = "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nv 5 5 5\nf 1 2 3\nf 1 3 4\n"
    stl = "solid a\nfacet normal 0 0 1\nouter loop\nvertex 0 0 0\nvertex 1 0 0\n" *
          "vertex 0 1 0\nendloop\nendfacet\nendsolid a\n"
    msh = "\$MeshFormat\n2.2 0 8\n\$EndMeshFormat\n\$Nodes\n3\n1 0 0 0\n2 1 0 0\n3 0 1 0\n" *
          "\$EndNodes\n\$Elements\n1\n1 2 0 1 2 3\n\$EndElements\n"
    for (name, text) in (("a.obj", obj), ("a.stl", stl), ("a.msh", msh))
        plain = read_text(read_mesh, name, text)
        marked = read_text(read_mesh, name, "\ufeff" * text)
        @test marked.xyz == plain.xyz
        @test marked.tri == plain.tri
    end
    @test_throws "no vertices" read_text(read_obj_mesh, "empty.obj", "\ufeff")
end
end
