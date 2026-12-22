module PlanarRasterWidthTests
using DiffMoM, Test, Random

# Lines whose edges run through cell centres or along cell edges. The rounding
# of `centre - width/2` puts the edge on either side of them.
@testset "A line covers as many cells as its width" begin
    for (n, d) in ((100, 0.1e-3), (48, 0.15e-3), (80, 0.05e-3), (96, 0.0254e-3)), cells in (1, 2, 5)
        grid = CellGrid(n * d, n * d, n, n)
        full = [0.0, grid.b, grid.b, 0.0]
        wrong = 0
        for first in 2:n-cells
            centre, width = (first - 1 + cells / 2) * d, cells * d
            lo, hi = centre - width / 2, centre + width / 2
            across = [lo, lo, hi, hi]
            expected = falses(n)
            expected[first:first+cells-1] .= true
            rectangle, vertical, horizontal = (sheet_level(1, n, n) for _ in 1:3)
            rasterize_rect!(rectangle, grid, lo, hi, 0.0, grid.b; connected=true)
            rasterize_poly!(vertical, grid, across, full)
            rasterize_poly!(horizontal, grid, full, across)
            wrong += !(rectangle.mask == vertical.mask == repeat(expected, 1, n) &&
                horizontal.mask == permutedims(vertical.mask) &&
                rectangle.connect_south == rectangle.connect_north == expected &&
                !any(rectangle.connect_west) && !any(rectangle.connect_east))
            # Half a cell further its edges are on centres, and the lower one counts.
            shifted = sheet_level(1, n, n)
            rasterize_rect!(shifted, grid, lo + d / 2, hi + d / 2, 0.0, grid.b)
            wrong += shifted.mask != rectangle.mask
        end
        @test wrong == 0
    end
end

@testset "Outlines with a common edge share out the cells" begin
    n, rng = 24, MersenneTwister(3)
    # Vertices on half cells: many edges pass exactly through cell centres.
    for d in (1.0, 0.1e-3, 1 / 3)
        grid, wrong = CellGrid(n * d, n * d, n, n), 0
        cover(points) = (sheet = sheet_level(1, n, n);
            rasterize_poly!(sheet, grid, [p[1] * d / 2 for p in points], [p[2] * d / 2 for p in points]);
            sheet.mask)
        for _ in 1:500
            p, q, r = ((rand(rng, 0:2n), rand(rng, 0:2n)) for _ in 1:3)
            s = p .+ r .- q
            all(0 .<= s .<= 2n) && (q[1] - p[1]) * (r[2] - p[2]) != (q[2] - p[2]) * (r[1] - p[1]) || continue
            one, two = cover([p, q, r]), cover([p, r, s])
            wrong += any(one .& two) || (one .| two) != cover([p, q, r, s])
        end
        @test wrong == 0
    end
end

@testset "Metal, wall contacts and ports of a layout take the same cells" begin
    stack(b) = PlanarStackup([PlanarLayer(4.4, 1.0, 0.5e-3), PlanarLayer(1.0, 1.0, 1e-3)],
        TERM_GND, TERM_GND, 3e-3, b)
    wrong = 0
    for b in (2e-3, 3e-3, 5e-3, 7.2e-3), ny in (20, 24, 48, 50), cells in (1, 3, 4, 7)
        width = cells * b / ny
        y1, y2 = b / 2 - width / 2, b / 2 + width / 2
        corners = [[0.0, y1], [3e-3, y1], [3e-3, y2], [0.0, y2]]
        line = PlanarShape("line", [PlanarShapePolygon("line", 1, "pec", "", corners)], PlanarShapeVia[],
            [PlanarPin("in", "line", 4, 1, [0.0, b / 2], [-1.0, 0.0], width),
             PlanarPin("out", "line", 2, 1, [3e-3, b / 2], [1.0, 0.0], width)], Dict{String,Float64}())
        problem = build_planar_layout(stack(b), CellGrid(3e-3, b, 4, ny), [line], line.pins).problem
        sheet, metal = only(problem.sheets), only(problem.sheets).mask[1, :]
        wrong += !(count(metal) == cells && metal == sheet.mask[4, :] == sheet.connect_west ==
            sheet.connect_east && all(collect(p.cells) == findall(metal) for p in problem.ports))
    end
    @test wrong == 0
end
end
