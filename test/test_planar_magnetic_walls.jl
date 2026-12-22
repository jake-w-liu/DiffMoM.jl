module PlanarMagneticWallTests
using DiffMoM, Test

const EPS0, C0, ETA0 = 8.8541878128e-12, 299792458.0, 376.730313668
const METHODS = (:dense, :dense_fft, :ufft)

# Between magnetic sidewalls the box is a parallel-plate guide of width b.
function guide(layers; nx=20, ny=2)
    stack = PlanarStackup(layers, TERM_GND, TERM_GND, 20e-3, 4e-3)
    grid = CellGrid(stack.a, stack.b, nx, ny; walls=WALL_PMC)
    strip = sheet_level(1, nx, ny)
    strip.mask .= true
    return stack, grid, strip
end

@testset "A column filling the box charges its plate capacitor" begin
    stack, grid, _ = guide([PlanarLayer(2.2 - 0.02im, 1.0, 0.5e-3; epsr_z=3.0),
        PlanarLayer(1.0, 1.0, 2e-3)]; nx=6, ny=2)
    column = via_level(1, 6, 2)
    column.uni .= true
    column.tap .= true
    problem = build_planar_problem(stack, grid, SheetLevel[],
        [PlanarPort(1, :via, 1:12, 50.0)]; vias=[column])
    f, sigma, area, h = 3e9, 0.5, grid.a * grid.b, 0.5e-3
    # Conductor and displacement current of the uniform field are in series.
    expected = inv(h / (sigma * area) + h / (2im * pi * f * 3.0 * EPS0 * area))
    for method in METHODS
        @test solve_planar(problem, f; method, via_sigma=sigma).y[1, 1] ≈ expected rtol = 1e-6
    end
end

@testset "A via row shorts the lower half of a parallel-plate guide" begin
    h, hu, f = 0.5e-3, 2e-3, 0.1e9
    stack, grid, strip = guide([PlanarLayer(1.0, 1.0, h), PlanarLayer(1.0, 1.0, hu)])
    row = via_level(1, grid.nx, grid.ny)
    row.uni[15, :] .= true
    port = PlanarPort(1, :x, 5, 1:grid.ny, 50.0)
    without = build_planar_problem(stack, grid, [strip], [port])
    with = build_planar_problem(stack, grid, [strip], [port]; vias=[row])
    k, xp, xv = 2pi * f / C0, 5 * grid.dx, 14.5 * grid.dx
    line(right) = 1im * ETA0 * h / grid.b * (right - cot(k * xp))
    expected = inv(line(tan(k * (xv - xp)))) - inv(line(-cot(k * (grid.a - xp))))
    # The gap capacitance is part of both admittances and cancels.
    for method in METHODS
        change = solve_planar(with, f; method).y[1, 1] - solve_planar(without, f; method).y[1, 1]
        @test change ≈ expected rtol = 2e-3
    end

    # Derivatives of the vertical reactions, uniform mode included.
    objective(Y) = imag(Y[1, 1])
    params = [PlanarParam(1, :epsr, :re), PlanarParam(1, :thickness, :re)]
    theta = planar_param_values(stack, params)
    _, gradient = planar_objective_gradient(with, 5e9, objective; params)
    for j in eachindex(params)
        step = 1e-4 * theta[j]
        value(s) = objective(solve_planar(build_planar_problem(planar_with_params(stack,
            params, [theta[i] + (i == j) * s for i in eachindex(theta)]), grid, [strip],
            [port]; vias=[row]), 5e9).y)
        @test gradient[j] ≈ (value(step) - value(-step)) / 2step rtol = 1e-5
    end
end

@testset "A dielectric brick under one end of a wide strip" begin
    h, hu, f, eps = 0.5e-3, 2e-3, 0.1e9, 4.0
    stack, grid, strip = guide([PlanarLayer(1.0, 1.0, h), PlanarLayer(1.0, 1.0, hu)])
    brick = brick_level(1, grid.nx, grid.ny, eps)
    brick.mask[1:5, :] .= true
    port = PlanarPort(1, :x, 5, 1:grid.ny, 50.0)
    capacitance(; kw...) = imag(solve_planar(build_planar_problem(stack, grid, [strip],
        [port]; kw...), f; method=:dense).y[1, 1]) / (2pi * f)
    left, right = EPS0 * 5e-3 * grid.b / h, EPS0 * 15e-3 * grid.b / h
    series(a, b) = a * b / (a + b)
    @test capacitance(; bricks=[brick]) - capacitance() ≈
        series(eps * left, right) - series(left, right) rtol = 0.03
end
end
