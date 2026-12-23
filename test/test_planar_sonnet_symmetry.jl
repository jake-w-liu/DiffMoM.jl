module PlanarSonnetSymmetryTests

using Test
using DiffMoM

# Projects in a 10 mm box with 20 cells (or `rows`) per side, the metal between 1 mm
# of air and 1 mm of a dielectric. The y axis points down: the centre line is y = 5.
outline(points...) = [points...]
box(x0, x1, y0, y1) = outline((x0, y0), (x0, y1), (x1, y1), (x1, y0))
function polygon(id, points; metal=-1, head="", target="")
    ring = [points; points[1:1]]
    return "$(head)0 $(length(ring)) $metal N $id 1 1 100 100 0 0 0 Y\n$target" *
        join("$x $y\n" for (x, y) in ring) * "END\n"
end
via(id, points) = polygon(id, points; head="VIA POLYGON\n", target="TOLEVEL GND RING NOCOVERS\n")
film(id, points) = polygon(id, points; metal=0)

# `ports` holds (number, polygon, edge).
function project(ports, polygons; symmetric=true, rows=20, options="", planes=(), more="")
    return mktempdir() do directory
        path = joinpath(directory, "project.son")
        write(path, "FTYP SONPROJ 19\nDIM\nFREQ GHZ\nLNG MM\nEND DIM\nCONTROL\nOPTIONS $options\nEND CONTROL\nGEO\n" *
            (symmetric ? "SYM\n" : "") * "TMET \"PEC\" 0 SUP 0 0 0 0\nBMET \"PEC\" 0 SUP 0 0 0 0\n" *
            "MET \"Film\" 1 RES 5\nBOX 1 10 10 40 $(2rows) 20 0\n1 1 1 0 0 0 0 \"Air\"\n1 2 1 0 0 0 0 \"Sub\"\n" *
            join("DRP1 $plane\n" for plane in planes) *
            join("POR1 STD\nPOLY $id 1\n$edge\n$number 50 0 0 0 0 0\n" for (number, id, edge) in ports) * more *
            "NUM $(length(polygons))\n" * join(polygons) * "END GEO\n")
        read_sonnet_project(path)
    end
end
solution(project; raw=true) = solve_sonnet_project(project, 5e9; raw).s
triangles(project) = solve_sonnet_conformal(project, 5e9; raw=true, edge_size=1e-3, interior_size=1e-3).s
completed(project) = DiffMoM._sonnet_symmetric_geometry(project, 5e9, Dict{String,Float64}())
raster(project) = sonnet_planar_problem(project; freq=5e9, _materials=true, _details=true, max_bytes=2^32).problem
difference(a, b) = maximum(abs, a - b)

line = polygon(1, box(0, 10, 4.5, 5.5))
upper = [polygon(2, box(4, 5, 2, 4.5)), via(3, box(4, 5, 2, 2.5)), film(4, box(6, 8, 3, 4))]
lower = [polygon(5, box(4, 5, 5.5, 8)), via(6, box(4, 5, 7.5, 8)), film(7, box(6, 8, 6, 7))]
ends = ((1, 1, 0), (2, 1, 2))
strip(id) = polygon(id, id == 1 ? box(0, 10, 3, 3.5) : box(0, 10, 6.5, 7))

# Results of the native program, em 18.53-Lite, for the projects of this file.
circuit = [0.439589+0.850318im 0.239736-0.161639im; 0.239736-0.161639im 0.623108+0.724195im]
two_strips = [0.148948+0.030502im 0.198621-0.968212im; 0.198621-0.968212im 0.148927+0.030605im]

@testset "Native projects with symmetry" begin
    @testset "Only what lies above the centre line counts" begin
        full = solution(project(ends, [line; upper; lower]; symmetric=false))
        @test difference(full, circuit) < 0.003
        for polygons in (
                [line; upper; lower],                                       # both halves
                [line; upper],                                              # the upper half
                [line; upper; polygon(8, box(2, 5, 5.5, 6.5))],             # another lower half
                [polygon(1, box(0, 10, 4.5, 5)); upper],                    # half a line, too
                [polygon(1, box(0, 10, 4.5, 6)); upper],                    # a line that is cut
                [polygon(1, box(0, 10, 4.5, 5.25)); upper])
            symmetric = project(ends, polygons)
            @test solution(symmetric) ≈ full rtol=1e-10
            both = completed(symmetric)
            @test completed(both) === both
        end
        @test difference(solution(project(ends, [line; upper])), solution(project(ends, [line; upper]; symmetric=false))) > 0.2
        @test difference(solution(project(ends, [line; lower])), solution(project(ends, [line]; symmetric=false))) < 1e-10
    end

    @testset "A complete project stays as it is" begin
        for (ports, polygons) in ((ends, [line; upper; lower]), (((1, 1, 0), (2, 1, 2), (1, 2, 0), (2, 2, 2)), strip.(1:2)),
                # Points within an edge and the order of the points do not matter.
                (((1, 1, 0),), [polygon(1, outline((0, 4), (0, 6), (3, 6), (7, 6), (7, 4), (5, 4), (4, 4)))]))
            complete = project(ports, polygons)
            @test completed(complete) === complete
        end
        off = project(ends, [line; upper]; symmetric=false)
        @test completed(off) === off
    end

    @testset "Ports" begin
        pair = solution(project(((1, 1, 0), (2, 1, 2), (1, 2, 0), (2, 2, 2)), strip.(1:2); symmetric=false))
        @test difference(pair, two_strips) < 0.008
        # A port without a counterpart gets one with the same number.
        @test solution(project(ends, [strip(1)])) ≈ pair rtol=1e-10
        @test solution(project(ends, strip.(1:2))) ≈ pair rtol=1e-10
        # Its image may lie on the opposite wall.
        @test difference(solution(project(((1, 1, 3),), [polygon(1, box(5, 6, 0, 10))])), [0.009306-0.999957im;;]) < 0.009
        stub = project(((1, 1, 3),), [polygon(1, box(5, 6, 0, 4))])
        @test difference(solution(stub), [0.183146-0.983086im;;]) < 0.01
        @test [(port.number, port.polygon) for port in completed(stub).ports] == [(1, 1), (1, 2)]
        # A port on a via polygon belongs to the whole polygon.
        source = [polygon(1, box(2, 8, 4, 6)), via(2, box(4, 5, 4, 6))]
        @test length(completed(project(((1, 2, 0),), source)).ports) == 1
        @test length(completed(project(((1, 2, 0),), [polygon(1, box(2, 8, 2, 4)), via(2, box(4, 5, 2, 4))])).ports) == 2

        # Below the line a port needs a counterpart above.
        for ports in (((1, 2, 0), (2, 2, 2)), ((1, 1, 0), (2, 1, 2), (3, 2, 0), (4, 2, 2)),
                ((1, 1, 0), (2, 1, 2), (-1, 2, 0), (-2, 2, 2)))
            @test_throws "below the centre line of the box and has no counterpart" solution(project(ports, strip.(1:2)))
        end
        @test_throws "port 2 lies below the centre line" solution(project(((1, 1, 3), (2, 1, 1)), [polygon(1, box(5, 6, 0, 10))]))
        @test_throws "port 1 lies along the centre line" solution(project(((1, 1, 1),), [polygon(1, box(2, 8, 4, 5)), polygon(2, box(2, 8, 5, 7))]))
    end

    @testset "Shapes that meet the centre line several times" begin
        # Three fingers above a common bar below the line.
        comb = outline((0, 4), (2, 4), (2, 7), (4, 7), (4, 3), (6, 3), (6, 7), (8, 7), (8, 2), (9, 2), (9, 8), (0, 8))
        fingers = [polygon(1, box(0, 2, 4, 6)), polygon(2, box(4, 6, 3, 7)), polygon(3, box(8, 9, 2, 8))]
        symmetric, full = project(((1, 1, 11),), [polygon(1, comb)]), project(((1, 1, 0),), fingers; symmetric=false)
        @test difference(solution(symmetric), [0.723438-0.690389im;;]) < 0.009
        @test solution(symmetric) ≈ solution(full) rtol=1e-10
        @test triangles(symmetric) ≈ triangles(full) rtol=1e-8
        # Two legs with a bar above them become a ring.
        legs = outline((0, 2), (7, 2), (7, 7), (5, 7), (5, 3), (3, 3), (3, 6), (1, 6), (1, 3), (0, 3))
        ring = project(((1, 1, 9),), [polygon(1, legs)])
        @test difference(solution(ring), [-0.882479-0.470353im;;]) < 0.003
        mask = only(raster(ring).sheets).mask
        @test mask == reverse(mask; dims=2)
        @test count(mask) == 2 * (2 * 14 + 2 * 4 * 4)
    end

    @testset "An odd number of rows" begin
        h = 10 / 19
        half = [polygon(1, box(0, 10, 9h, 10h)), polygon(2, box(4, 5, 4h, 9h))]
        reference = [0.379926-0.109525im -0.134694-0.908580im; -0.134694-0.908580im 0.395361-0.005408im]
        @test difference(solution(project(ends, half; rows=19)), reference) < 0.006
        full = project(ends, [half; polygon(3, box(4, 5, 10h, 15h))]; rows=19, symmetric=false)
        @test solution(project(ends, half; rows=19)) ≈ solution(full) rtol=1e-10
        # The middle row belongs to a line of which only the upper half is drawn.
        @test solution(project(ends, [polygon(1, box(0, 10, 9h, 9.5h)); half[2:2]]; rows=19)) ≈ solution(full) rtol=1e-10
    end

    @testset "De-embedding" begin
        native = [0.365725+0.889156im 0.241195-0.131789im; 0.241195-0.131789im 0.550572+0.786011im]
        full = solution(project(ends, [line; upper; lower]; symmetric=false, options="-d"); raw=false)
        @test difference(full, native) < 0.004
        @test solution(project(ends, [polygon(1, box(0, 10, 4.5, 5)); upper]; options="-d"); raw=false) ≈ full rtol=1e-10
        # Without symmetry, a line of two halves with a port on each has one feed, too.
        halves = [polygon(1, box(0, 10, 4.5, 5)); polygon(12, box(0, 10, 5, 5.5)); upper; lower]
        joined = project(((1, 1, 0), (2, 1, 2), (1, 12, 0), (2, 12, 2)), halves; symmetric=false, options="-d")
        @test solution(joined; raw=false) ≈ full rtol=1e-10
        @test length(raster(joined).ports) == 2

        # The plane of the top wall holds for both walls, the one of the bottom wall is ignored.
        stub(planes...) = solution(project(((1, 1, 3),), [polygon(1, box(5, 6, 0, 4))]; options="-d", planes); raw=false)
        shifted, plain = [0.785755-0.618537im;;], [0.334387-0.942436im;;]
        @test difference(stub("TOP FIX 2"), shifted) < 0.004
        @test stub("TOP FIX 2", "BOTTOM FIX 3") == stub("BOTTOM FIX 2", "TOP FIX 2") == stub("TOP FIX 2")
        @test difference(stub("BOTTOM FIX 2"), plain) < 0.004
        # A linked plane follows its polygon.
        step = [polygon(1, outline((0, 4.5), (0, 5), (10, 5), (10, 4.5), (8, 4.5), (8, 4), (2, 4), (2, 4.5)))]
        fixed = solution(project(ends, step; options="-d", planes=("LEFT FIX 2", "RIGHT FIX 2")); raw=false)
        linked = solution(project(ends, step; options="-d", planes=("LEFT LINK\nPOLY 1 1\n7", "RIGHT LINK\nPOLY 1 1\n4")); raw=false)
        @test difference(fixed, [0.054850+0.052998im 0.692836-0.717050im; 0.692836-0.717050im 0.054850+0.052998im]) < 0.003
        @test linked ≈ fixed rtol=1e-12
    end

    @testset "Triangles and installed examples" begin
        half = project(ends, [polygon(1, box(0, 10, 4.5, 5)); upper])
        @test triangles(half) ≈ triangles(project(ends, [line; upper; lower]; symmetric=false)) rtol=1e-8
        # The lower half of this example is drawn differently.
        example = read_sonnet_project(joinpath(@__DIR__, "fixtures", "native_sonnet_geometry_variables",
            "compatibility", "uwb_ringres_filter.son"))
        for sheet in raster(example).sheets
            @test sheet.mask == reverse(sheet.mask; dims=2)
        end
    end

    @testset "Components" begin
        component(y) = "SMD 0 2 1 \"R1\"\nID 9\nTYPE RES 50\nSMDP 0 4 $y L 1 1\nSMDP 0 6 $y R 2 2\nEND\n"
        pads = [polygon(1, box(2, 4, 4, 6)), polygon(2, box(6, 8, 4, 6))]
        ports = ((1, 1, 0),)
        middle = project(ports, pads; more=component(5))
        @test completed(middle) === middle
        @test_throws "a component lies beside the centre line" completed(project(ports, pads; more=component(4.5)))
        @test_throws "one with components must hold both" completed(project(ports, [pads; polygon(3, box(2, 4, 2, 3))]; more=component(5)))
    end
end

end
