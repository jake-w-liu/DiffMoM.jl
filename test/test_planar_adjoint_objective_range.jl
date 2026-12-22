using Test, DiffMoM

@testset "planar adjoint objective remains finite after storage conversion" begin
    Y = zeros(ComplexF64, 1, 1)
    for value in (big"1e500", -big"1e500", Inf, NaN)
        @test_throws ArgumentError DiffMoM._checked_objective(_ -> value, Y)
    end
    for value in (1, 1.25f0, 5//4, big"1.25")
        @test DiffMoM._checked_objective(_ -> value, Y) == Float64(value)
    end

    grid = CellGrid(.004, .003, 2, 1)
    stack = PlanarStackup([PlanarLayer(2., 1., .0004),
        PlanarLayer(1., 1., .0004)], TERM_GND, TERM_GND, grid.a, grid.b)
    sheet = sheet_level(1, 2, 1)
    sheet.mask .= true
    sheet.connect_west .= true
    sheet.connect_east .= true
    problem = build_planar_problem(stack, grid, [sheet],
        [PlanarPort(1, :west, 1:1, 50.), PlanarPort(1, :east, 1:1, 50.)])
    params = [PlanarParam(1, :epsr, :re)]
    calls, derivatives = Ref(0), Ref(0)
    objective(Y) = (calls[] += 1; big"1e500")
    pullback(Y) = (derivatives[] += 1; zeros(ComplexF64, size(Y)))
    for gY in (nothing, pullback)
        @test_throws ArgumentError planar_objective_gradient(problem, 5e9,
            objective; params, gY, mx=4, my=2)
    end
    @test calls[] == 2
    @test derivatives[] == 0
    value, gradient = planar_objective_gradient(problem, 5e9, _ -> big"1.25";
        params, gY=Y -> zeros(ComplexF64, size(Y)), mx=4, my=2)
    @test value == 1.25
    @test gradient == [0.]
end

# A line of three cells width from wall to wall over a grounded substrate.
function _adjoint_line(substrate, nx; gap=1:0, brick=nothing)
    stack = PlanarStackup([substrate, PlanarLayer(1., 1., 3e-3)],
        TERM_GND, TERM_GND, 5e-3, 4e-3)
    grid = CellGrid(stack.a, stack.b, nx, 16)
    strip = sheet_level(1, nx, 16)
    strip.mask[setdiff(1:nx, gap), 7:9] .= true
    strip.connect_west[7:9] .= true
    strip.connect_east[7:9] .= true
    bricks = BrickLevel[]
    if brick !== nothing
        push!(bricks, brick_level(1, nx, 16, brick))
        bricks[1].mask[4:7, 6:10] .= true
    end
    build_planar_problem(stack, grid, [strip],
        [PlanarPort(1, :west, 7:9, 50.), PlanarPort(1, :east, 7:9, 50.)];
        bricks)
end

@testset "planar gradient of an isotropic layer moves its axial constant" begin
    f, er, h = 10e9, 9.8 - .0098im, 1e-3
    objective(Y) = imag(planar_y_to_s(Y, [50., 50.])[2, 1])
    difference(J, x) = (J(x + h) - J(x - h)) / 2h
    for (mu, brick) in ((1.3, nothing), (1., 20.))
        # Finite difference of the problem built again with other constants
        rebuilt(e, m) = objective(solve_planar(_adjoint_line(
            PlanarLayer(e, m, .635e-3), 10; brick), f).y)
        problem = _adjoint_line(PlanarLayer(er, mu, .635e-3), 10; brick)
        params = planar_default_params(problem.stack)
        _, gradient = planar_objective_gradient(problem, f, objective; params)
        entry(field) = gradient[findfirst(==(PlanarParam(1, field, :re)), params)]
        @test entry(:epsr) ≈ difference(e -> rebuilt(e, mu), er) rtol=1e-5
        @test entry(:mur) ≈ difference(m -> rebuilt(er, m), mu) rtol=1e-5

        # An axial constant in the list keeps a derivative of its own.
        axial(e, ez) = objective(solve_planar(_adjoint_line(
            PlanarLayer(e, mu, .635e-3; epsr_z=ez), 10; brick), f).y)
        _, separate = planar_objective_gradient(problem, f, objective;
            params=[PlanarParam(1, :epsr, :re), PlanarParam(1, :epsr_z, :re)])
        @test separate[1] ≈ difference(e -> axial(e, er), er) rtol=1e-5
        @test separate[2] ≈ difference(e -> axial(er, e), er) rtol=1e-5
        @test sum(separate) ≈ entry(:epsr) rtol=1e-10
    end
end

@testset "planar objective differences resolve weak admittances" begin
    # J = 20log10|Y21| has dJ/dRe(Y21) - i*dJ/dIm(Y21) = 20/(log(10)*Y21).
    for y21 in (3e-3 - 4e-3im, 3e-6 - 4e-6im, -8e-10im)
        Y = [.02im y21; y21 1e-3 + .03im]
        G = DiffMoM._planar_wirtinger_fd(Y -> 20log10(abs(Y[2, 1])), Y, 1e-6)
        @test G[2, 1] ≈ 20 / (log(10) * y21) rtol=1e-4
        @test G[1, 1] == G[1, 2] == G[2, 2] == 0
    end
    @test DiffMoM._planar_wirtinger_fd(Y -> imag(Y[1, 1]),
        zeros(ComplexF64, 1, 1), 1e-6) ≈ [-1im;;]

    # Two open stubs that couple by about -102 dB
    f, objective = 1e9, Y -> 20log10(abs(planar_y_to_s(Y, [50., 50.])[2, 1]))
    stubs(h) = _adjoint_line(PlanarLayer(9.8 - .0098im, 1., h), 20; gap=4:17)
    solved(h) = objective(solve_planar(stubs(h), f).y)
    h, dh = .635e-3, .635e-7
    J, gradient = planar_objective_gradient(stubs(h), f, objective;
        params=[PlanarParam(1, :thickness, :re)])
    @test J < -100
    @test gradient[1] ≈ (solved(h + dh) - solved(h - dh)) / 2dh rtol=1e-5
end
