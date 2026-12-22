module PlanarOpenCoverTests
using DiffMoM, Test

@testset "Complex frequency steps keep the outgoing wave of an open cover" begin
    # Box modes radiate into the half-space above 7.5, 9.4, 12.0 and 15.0 GHz.
    grid = CellGrid(20e-3, 16e-3, 10, 8)
    stack = PlanarStackup([PlanarLayer(2.2, 1.0, 1e-3), PlanarLayer(1.0, 1.0, 2e-3)],
        TERM_GND, TERM_SPACE, grid.a, grid.b)
    strip = sheet_level(1, 10, 8)
    strip.mask[1:7, 4:5] .= true
    strip.connect_west[4:5] .= true
    problem = build_planar_problem(stack, grid, [strip], [PlanarPort(1, :west, 4:5, 50.0)])
    admittance(f) = solve_planar(problem, f).y[1, 1]
    for f in (6e9, 8.5e9, 10.5e9, 16.5e9)
        step = 1e-5 * f
        slope = (admittance(f + step) - admittance(f - step)) / 2step
        @test (admittance(f + 1im * step) - admittance(f - 1im * step)) / 2im / step ≈ slope rtol = 1e-5
    end
    @test abs(solve_planar(problem, 10.5e9 + 1e-3im).s[1, 1]) < 1 - 1e-3
end
end
