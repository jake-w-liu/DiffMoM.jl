module FocusedOptimizationTests

using Test
using LinearAlgebra
using SparseArrays: sparse
using DiffMoM

@testset "Two bounded optimizer steps reduce the normalized scattering objective" begin
    mesh = make_rect_plate(0.1, 0.08, 2, 2)
    rwg = build_rwg(mesh)
    k = 2pi * 3e8 / 299792458.0
    base = assemble_Z_efie(mesh, rwg, k)
    mass = [Matrix(assemble_rwg_gram(mesh, rwg))]
    initial = [35.0]
    angles = [(theta_inc=0.0, phi_inc=0.0, pol=Vec3(1, 0, 0), weight=1.0),
              (theta_inc=pi/4, phi_inc=0.0, pol=Vec3(0, 1, 0), weight=1.0)]
    configs = build_multiangle_configs(mesh, rwg, k, angles;
        grid=make_sph_grid(3, 4), backscatter_cone=90.0)
    function angular_powers(theta)
        factor = lu(base - only(theta)*only(mass))
        return map(configs) do config
            current = factor \ config.v
            real(dot(current, config.Q*current))
        end
    end
    references = angular_powers(initial)
    theta, trace = optimize_multiangle_rcs(base, mass, configs, initial;
        maxiter=2, tol=0.0, alpha0=10.0, lb=[0.0], ub=[1000.0],
        objective=:smoothmax_log, reference_objectives=references,
        smooth_beta=6.0, verbose=false)
    @test length(trace) == 3
    @test all(state -> isfinite(state.J) && isfinite(state.gnorm), trace)
    @test 0.0 <= only(theta) <= 1000.0
    @test all(diff([state.J for state in trace]) .<= 1e-12)
    @test last(trace).J < first(trace).J - 1e-8
    # Recompute the completed objective from explicit linear solves and
    # log-sum-exp of the per-angle power ratios, independently of the helper.
    scaled = 6 .* log.(angular_powers(theta) ./ references)
    peak = maximum(scaled)
    expected = (peak + log(sum(exp.(scaled .- peak)))) / 6
    @test last(trace).J ≈ expected atol=1e-12 rtol=1e-10
    @test initial == [35.0]
end

# The gradient per ohm is tiny, so a step of a fixed multiple of it stays at the
# starting point wherever the objective has no usable curvature.
@testset "The default step suits objectives of any scale" begin
    k = 2pi
    mesh = make_rect_plate(1.0, 1.0, 8, 8)
    rwg = build_rwg(mesh)
    masses = precompute_patch_mass(
        mesh, rwg, PatchPartition([1 + t % 3 for t in 1:ntriangles(mesh)], 3))
    Z = assemble_Z_efie(mesh, rwg, k)
    v = assemble_excitation(mesh, rwg, make_plane_wave(Vec3(0, 0, -k), 1.0, Vec3(1, 0, 0)))
    grid = make_sph_grid(16, 24)
    fields = radiation_vectors(mesh, rwg, grid, k)
    beam = Vec3(sin(0.6), 0, cos(0.6))
    Q = Matrix(build_Q(fields, grid, pol_linear_x(grid); mask=direction_mask(grid, beam; half_angle=0.3)))
    start = fill(100.0, 3)
    objective(theta, A) = (I = assemble_full_Z(Z, masses, theta) \ v; real(dot(I, A * I)))
    options = (verbose=false, lb=zeros(3), ub=fill(500.0, 3))

    # The largest value in the box is at zero resistance.
    highest = objective(zeros(3), Q)
    @test highest > 2 * objective(start, Q)
    for scale in (1.0, 1e6, 1e-6)
        theta, trace = optimize_lbfgs(Z, masses, v, scale * Q, start; maximize=true, tol=0.0, maxiter=40, options...)
        @test objective(theta, Q) ≈ highest rtol=1e-3
        @test length(trace) < 40
    end
    low, _ = optimize_lbfgs(Z, masses, v, Q, start; maxiter=40, options...)
    @test objective(low, Q) < 0.2 * objective(start, Q)

    towards(half_angle) = Matrix(build_Q(fields, grid, pol_linear_x(grid); mask=cap_mask(grid; theta_max=half_angle)))
    _, trace = optimize_directivity(Z, masses, v, towards(0.5), towards(pi), start;
        maxiter=40, verbose=false, reactive=true, lb=fill(-500.0, 3), ub=fill(500.0, 3))
    @test last(trace).J > 1.7 * first(trace).J

    configs = build_multiangle_configs(mesh, rwg, k, [(theta_inc=0.5, phi_inc=0.0)]; grid, backscatter_cone=20.0)
    _, trace = optimize_multiangle_rcs(Z, masses, configs, start; maxiter=20, options...)
    @test last(trace).J < 0.2 * first(trace).J
    @test_throws ArgumentError optimize_lbfgs(Z, masses, v, Q, start; alpha0=0.0, options...)
end

# Bounds are active on the way to this optimum. A quasi-Newton step that ignores
# them points uphill after the projection, and the search ended at less than half
# of the largest value.
@testset "Active bounds do not end the search early" begin
    impedance = ComplexF64[16-60im -53im 11im; -53im 11-6im 37im; 11im 37im 18-42im]
    v = ComplexF64[-3, -2, -3]
    q = ComplexF64[-2, -2, -1]
    Q = q * q'
    # The loaded matrix is -(impedance + Diagonal(theta)).
    masses = [Matrix{Float64}([row == column == p for row in 1:3, column in 1:3]) for p in 1:3]
    objective(theta) = abs2(q' * ((impedance + Diagonal(theta)) \ v))
    largest = maximum(objective([a, b, c]) for a in 0:20:400, b in 0:20:400, c in 0:20:400)
    options = (maxiter=60, tol=1e-9, lb=zeros(3), ub=fill(400.0, 3), verbose=false)
    theta, trace = optimize_lbfgs(-impedance, masses, v, Q, fill(100.0, 3); maximize=true, options...)
    @test objective(theta) >= largest * (1 - 1e-9)
    @test last(trace).gnorm <= 1e-9
    # The same network with a ratio of two powers.
    total = Matrix{ComplexF64}(I, 3, 3)
    ratio(theta) = (I_theta = (impedance + Diagonal(theta)) \ v; abs2(q' * I_theta) / real(dot(I_theta, I_theta)))
    theta, trace = optimize_directivity(-impedance, masses, v, Q, total, fill(100.0, 3); options...)
    @test last(trace).J ≈ ratio(theta) rtol=1e-10
    @test last(trace).gnorm <= 1e-6 * first(trace).gnorm
end

# The gradient has the unit of the objective, which contains the square of the
# wavelength. A fixed tolerance ended designs at short wavelengths at once.
@testset "The default tolerance suits objectives of any scale" begin
    impedance = ComplexF64[30-60im -20im; -20im 40+50im]
    v = ComplexF64[-3, -2]
    q = ComplexF64[-2, -1]
    masses = [ComplexF64[1 0; 0 0], ComplexF64[0 0; 0 1]]
    power(theta) = abs2(q' * ((impedance + Diagonal(theta)) \ v))
    largest = maximum(power([a, b]) for a in 0:5:400, b in 0:5:400)
    options = (lb=zeros(2), ub=fill(400.0, 2), verbose=false)
    for scale in (1.0, 1e-20)
        Q = scale * q * q'
        theta, _ = optimize_lbfgs(-impedance, masses, v, Q, fill(100.0, 2); maximize=true, options...)
        @test power(theta) >= largest * (1 - 1e-9)
        config = AngleConfig(Vec3(0, 0, 1), Vec3(1, 0, 0), v, Q, -1.0)
        theta, _ = optimize_multiangle_rcs(-impedance, masses, [config], fill(100.0, 2); options...)
        @test power(theta) >= largest * (1 - 1e-9)
    end
end

# GMRES makes no progress on a cyclic shift. The first step leads there, to zero
# resistance, and must be shortened or solved with a new preconditioner.
@testset "A step that GMRES cannot solve does not end the search" begin
    count = 40
    unit = Matrix{ComplexF64}(I, count, count)
    shift = unit[:, circshift(1:count, 1)]
    v = unit[:, 1]
    power(theta) = sum(abs2, (shift - only(theta) * unit) \ v)
    @test_throws GMRESConvergenceError solve_gmres(shift, v; maxiter=20)
    options = (gmres_maxiter=20, maxiter=5, verbose=false)
    theta, trace = optimize_lbfgs(shift, [unit], v, unit, [10.0];
        maximize=true, solver=:gmres, options...)
    @test last(trace).J ≈ power(theta) rtol=1e-6
    @test last(trace).J > 10 * first(trace).J

    config = AngleConfig(Vec3(0, 0, 1), Vec3(1, 0, 0), v, unit, -1.0)
    renewals = Ref(0)
    function renew(theta)
        renewals[] += 1
        return build_nearfield_preconditioner(sparse(shift - only(theta) * unit))
    end
    theta, trace = optimize_multiangle_rcs(sparse(shift), [unit], [config], [10.0];
        preconditioner_builder=renew, trial_preconditioner_mode=:current_then_rebuild, options...)
    @test theta == [0.0]
    @test -last(trace).J ≈ power(theta) rtol=1e-6
    @test renewals[] == 2
end

# All eigenvalues are equal at zero resistance and differ elsewhere. The excitation
# excites few of them, so GMRES solves every forward system in one or two iterations.
# The adjoint system of the second design needs more iterations than it gets.
@testset "A failed adjoint solve ends the search with the best design" begin
    count = 12
    unit = Matrix{ComplexF64}(I, count, count)
    masses = [Matrix(Diagonal(1.0:count))]
    objective = ones(ComplexF64, count, count)
    first_mode, second_mode = unit[:, 1], unit[:, 2]
    power(theta) = 1 / (1 - only(theta))^2
    options = (gmres_maxiter=3, verbose=false)
    ending = (:warn, r"best one so far")
    function check(theta, trace, expected)
        @test length(trace) == 2
        @test theta != [0.0]
        @test last(trace).J ≈ expected(theta) rtol=1e-7
        @test isnan(last(trace).gnorm)
    end

    search(start) = optimize_lbfgs(unit, masses, first_mode, objective, start; solver=:gmres, options...)
    check((@test_logs ending search([0.0]))..., power)
    @test_throws GMRESConvergenceError search([-10.0])

    weights = first_mode + ones(count)
    function ratio(theta)
        first_current, second_current = 1 / (1 - only(theta)), 1 / (1 - 2only(theta))
        return (2first_current + second_current)^2 / (first_current^2 + second_current^2)
    end
    check((@test_logs ending optimize_directivity(unit, masses, first_mode + second_mode,
        weights * weights', unit, [0.0]; solver=:gmres, options...))..., ratio)

    config = AngleConfig(Vec3(0, 0, 1), Vec3(1, 0, 0), first_mode, objective, 1.0)
    renew(theta) = iszero(theta) ? build_nearfield_preconditioner(sparse(unit)) : throw(SingularException(1))
    for variant in ((;), (preconditioner_builder=renew, trial_preconditioner_mode=:current))
        check((@test_logs ending optimize_multiangle_rcs(sparse(unit), masses, [config], [0.0];
            options..., variant...))..., power)
    end
end

# GMRES solves a scaled copy of a matrix with small entries, as for a geometry in
# millimetres. The limit named in the error message has to include this copy.
@testset "The announced memory of an iterative search suffices" begin
    system = ComplexF64[30-60im -20im; -20im 40+50im]
    unit = Matrix{ComplexF64}(I, 2, 2)
    first_mode = ComplexF64[1 0; 0 0]
    for scale in (1.0, 2.0^-30)
        problem = (scale * system, [scale * unit], scale * ComplexF64[1, 2im])
        options = (solver=:gmres, maxiter=1, verbose=false)
        for search in (limit -> optimize_lbfgs(problem..., unit, [1.0]; max_workspace_bytes=limit, options...),
                       limit -> optimize_directivity(problem..., first_mode, unit, [1.0]; max_workspace_bytes=limit, options...))
            refusal = try search(1) catch err; sprint(showerror, err) end
            announced = parse(Int, match(r"requires (\d+) raw bytes", refusal)[1])
            @test_throws ArgumentError search(announced - 1)
            @test length(last(search(announced))) == 2
        end
    end
end

# The trial that a line search accepts is the next iterate. Its solutions also
# give the gradient there, so a design needs one solve for every angle.
@testset "Every design of a search is solved once" begin
    mesh = make_rect_plate(1.0, 1.0, 3, 3)
    rwg = build_rwg(mesh)
    k = 2pi
    base = Matrix{ComplexF64}(assemble_Z_efie(mesh, rwg, k))
    masses = precompute_patch_mass(mesh, rwg, PatchPartition(mod1.(1:ntriangles(mesh), 3), 3))
    system(theta) = base - im * sum(theta[p] * Matrix(masses[p]) for p in 1:3)
    v = assemble_v_plane_wave(mesh, rwg, Vec3(0, 0, -k), 1.0, Vec3(1, 0, 0))
    grid = make_sph_grid(6, 8)
    radiation = radiation_vectors(mesh, rwg, grid, k)
    total = build_Q(radiation, grid, pol_linear_x(grid)) + build_Q(radiation, grid, pol_linear_y(grid))
    back = build_Q(radiation, grid, pol_linear_x(grid); mask=cap_mask(grid; theta_max=pi/3))
    power(theta, Q, rhs=v) = (I = system(theta) \ rhs; real(dot(I, Q * I)))
    function check_last_record(objective, theta, trace)
        gradient = map(1:3) do p
            step = 0.01 * (1:3 .== p)
            (objective(theta + step) - objective(theta - step)) / 0.02
        end
        @test last(trace).J ≈ objective(theta) rtol=1e-6
        @test last(trace).gnorm ≈ norm(gradient) rtol=1e-4
    end
    initial = fill(200.0, 3)
    options = (reactive=true, maxiter=4, verbose=false)
    for variant in ((;), (solver=:gmres,), (preconditioning=:on,))
        theta, trace = optimize_lbfgs(base, masses, v, back, initial; options..., variant...)
        check_last_record(theta -> power(theta, back), theta, trace)
        theta, trace = optimize_directivity(base, masses, v, back, total, initial; options..., variant...)
        check_last_record(theta -> power(theta, back) / power(theta, total), theta, trace)
    end
    slanted = v .* cis.((1:rwg.nedges) ./ 5)
    configs = [AngleConfig(Vec3(0, 0, -k), Vec3(1, 0, 0), rhs, back, 1.0) for rhs in (v, slanted)]
    both(theta) = power(theta, back) + power(theta, back, slanted)
    theta, trace = optimize_multiangle_rcs(base, masses, configs, initial; options...)
    check_last_record(both, theta, trace)
    designs = Vector{Float64}[]
    function renew(theta)
        push!(designs, copy(theta))
        return build_nearfield_preconditioner(sparse(system(theta)))
    end
    theta, trace = optimize_multiangle_rcs(sparse(base), masses, configs, initial;
        preconditioner_builder=renew, alpha0=1e5, options...)
    check_last_record(both, theta, trace)
    # Some trials were rejected.
    @test length(trace) < length(designs)
    @test allunique(designs)
    @test last(trace).n_fwd == 2 * length(designs)
end

# The direction of the grid next to the pole is 5.6 degrees away from it. An empty
# cone gives Q = 0, and its angle would drop out of the design unnoticed.
@testset "A backscatter cone without a grid direction is refused" begin
    mesh = make_rect_plate(1.0, 1.0, 2, 2)
    rwg = build_rwg(mesh)
    configs(cone) = build_multiangle_configs(mesh, rwg, 2pi,
        [(theta_inc=0.0, phi_inc=0.0)]; grid=make_sph_grid(16, 32), backscatter_cone=cone)
    @test_throws ArgumentError configs(5.0)
    @test norm(only(configs(6.0)).Q) > 0
end

# The radiation vectors of the whole grid would take 5 MB. Those of the two cones,
# which are all that the objectives need, fit into the limit.
@testset "Only directions inside the backscatter cones are computed" begin
    mesh = make_rect_plate(1.0, 1.0, 4, 4)
    rwg = build_rwg(mesh)
    grid = make_sph_grid(36, 72)
    radiation = radiation_vectors(mesh, rwg, grid, 2pi; eta0=376.730313668)
    angles = [(theta_inc=0.3, phi_inc=0.4, pol=Vec3(0, 1, 0)), (theta_inc=0.4, phi_inc=0.9, pol=Vec3(1, 0, 0))]
    @test sizeof(radiation) > 4_000_000
    for matrix_free_Q in (false, true), rcs_component in (:copol, :crosspol, :total)
        configs = build_multiangle_configs(mesh, rwg, 2pi, angles;
            grid, matrix_free_Q, rcs_component, backscatter_cone=10.0, max_work_bytes=1_000_000)
        for config in configs
            back = -config.k_vec
            mask = direction_mask(grid, back; half_angle=deg2rad(10))
            full(vector) = build_Q(radiation, grid, pol_copolar(grid, back, vector); mask)
            expected = rcs_component == :copol ? full(config.pol) :
                rcs_component == :crosspol ? full(cross(back, config.pol)) :
                full(config.pol) + full(cross(back, config.pol))
            @test config.Q * config.v ≈ expected * config.v
        end
    end
end

@testset "A masked objective operator leaves out the other directions" begin
    grid = make_sph_grid(4, 6)
    count = length(grid.w)
    radiation = [cis(m * n) / (m + n) for m in 1:3count, n in 1:5]
    pol = pol_linear_x(grid)
    input = ComplexF64[1, 2im, -1, 3, 1-im]
    masks = [1:count .== 1, 1:count .== count, isodd.(1:count), 5 .< (1:count) .< 11, trues(count), falses(count)]
    for mask in masks
        amplitudes = [mask[q] * dot(pol[:, q], radiation[3q-2:3q, :] * input) for q in 1:count]
        expected = sum(grid.w[q] * amplitudes[q] * radiation[3q-2:3q, :]' * pol[:, q] for q in 1:count)
        @test build_Q_operator(radiation, grid, pol; mask=BitVector(mask)) * input ≈ expected
    end
end

# Each patch has a small part of the current. The range check used to read all of
# it for every patch, and one extreme entry sent all patches through exact sums.
@testset "The gradient of a patch depends only on the current it carries" begin
    mesh = make_rect_plate(1.0, 1.0, 4, 4)
    rwg = build_rwg(mesh)
    count = ntriangles(mesh)
    masses = precompute_patch_mass(mesh, rwg, PatchPartition(collect(1:count), count))
    current, adjoint_current = cis.(1:rwg.nedges), cis.((1:rwg.nedges).^2)
    with_outlier = copy(current)
    with_outlier[1] = 1e-300
    others = [iszero(M[:, 1]) for M in masses]
    @test sum(others) == count - 2
    config = DensityConfig(3.0, 1000.0 + 20im, 0.5)
    gradients = (I -> gradient_impedance(masses, I, adjoint_current),
                 I -> gradient_density(masses, I, adjoint_current, fill(0.5, count), config))
    for gradient in gradients
        @test gradient(with_outlier)[others] == gradient(current)[others]
    end
end

# References only shift a logarithmic objective by a constant, so they must not
# decide when the search ends. Each step lowers the power by about 0.1 %.
@testset "Reference values do not end a logarithmic design" begin
    config = AngleConfig(Vec3(0, 0, 1), Vec3(1, 0, 0), ComplexF64[1], ones(ComplexF64, 1, 1), 1.0)
    run(objective, reference, alpha0) = optimize_multiangle_rcs(
        ones(ComplexF64, 1, 1), [ones(1, 1)], [config], [0.0]; objective, alpha0,
        reference_objectives=[reference], m_lbfgs=0, maxiter=20, verbose=false)
    for objective in (:sum_log, :smoothmax_log)
        theta, trace = run(objective, 1.0, 2.5e-4)
        shifted_theta, shifted_trace = run(objective, 1e-9, 2.5e-4)
        @test length(trace) == length(shifted_trace) == 21
        @test shifted_theta ≈ theta
        # Ten steps of 0.004 % end the search.
        @test length(last(run(objective, 1e-9, 1e-5))) == 11
    end
end

end # module
