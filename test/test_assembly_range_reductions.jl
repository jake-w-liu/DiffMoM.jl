using Test, DiffMoM, LinearAlgebra, Random, SparseArrays

function _assembly_range_mul_allocation(y, operator, x)
    mul!(y, operator, x)
    return @allocated mul!(y, operator, x)
end

@testset "Composite impedance retains joint products" begin
    small = 2.0^-538
    exact = ComplexF64(-ldexp(1., -1073))
    for make_mass in (a -> fill(ComplexF64(a), 1, 1),
                      a -> sparse(fill(ComplexF64(a), 1, 1)),
                      a -> DiffMoM.LocalMassMatrix(1, [1], [1], [a]))
        masses = [make_mass(small) for _ in 1:8]
        operator = ImpedanceLoadedOperator(zeros(ComplexF64, 1, 1), masses, fill(small, 8))
        @test operator[1, 1] == exact
        @test operator * ComplexF64[1] == [exact]
        @test adjoint(operator) * ComplexF64[1] == [conj(exact)]
        @test assemble_Z_impedance(masses, fill(small, 8))[1, 1] == exact
    end

    # A child matvec itself may round to zero before another patch/alpha
    # restores its range. Matrices and parameters remain borrowed and mutable.
    minimum_value = nextfloat(0.)
    masses = [fill(ComplexF64(minimum_value), 1, 1) for _ in 1:8]
    operator = ImpedanceLoadedOperator(zeros(ComplexF64, 1, 1), masses, ones(8), true)
    @test operator * ComplexF64[.25] == ComplexF64[-2im * minimum_value]
    @test adjoint(operator) * ComplexF64[.25] == ComplexF64[2im * minimum_value]
    base = ones(ComplexF64, 1, 1)
    mutable_operator = ImpedanceLoadedOperator(base, Matrix{Float64}[], Float64[])
    x, y = ComplexF64[.25], ComplexF64[0]
    mul!(y, mutable_operator, x)
    base[1, 1] = minimum_value
    mul!(y, mutable_operator, x, 4., 0.)
    @test y == ComplexF64[minimum_value]
    mul!(y, mutable_operator, x, minimum_value, minimum_value)
    @test y == ComplexF64[0]
    @test DiffMoM._composite_scaled_output(ComplexF64(.25), ComplexF64(.75),
        minimum_value, minimum_value, false, 1) == minimum_value

    ordinary = ImpedanceLoadedOperator(ComplexF64[2 1; 1 3], [Matrix{Float64}(I, 2, 2)], [.1])
    @test _assembly_range_mul_allocation(zeros(ComplexF64, 2), ordinary, ones(ComplexF64, 2)) == 0
    previous = ComplexF64[7]
    overflowing = ImpedanceLoadedOperator(fill(ComplexF64(floatmax(Float64)), 1, 1),
                                         Matrix{Float64}[], Float64[])
    @test_throws OverflowError mul!(previous, overflowing, ComplexF64[2])
    @test previous == ComplexF64[7]
end

@testset "Static potential and gradient near a triangle edge" begin
    a, b, c = Vec3(0, 0, 0), Vec3(1, 0, 0), Vec3(0, 1, 0)
    # Integrate over y first. The y derivative leaves the difference
    # of line integrals along y=0 and y=1-x, both with asinh primitives.
    for x in (0.5, -0.25, 1.25), h in (1e-6, 1e-10, 1e-200), y in (0., h, -h)
        r = hypot(y, h)
        t = hypot(1-x-y, sqrt(2.)*h)
        dy = asinh((1-x)/r) + asinh(x/r) -
             (asinh((1-x+y)/t) + asinh((1+x-y)/t))/sqrt(2.)
        p = Vec3(x, y, h)
        for v in ((a,b,c), (b,a,c))
            g = grad_analytical_integral_1overR(p, v...)
            @test g[2] ≈ dy rtol=8eps() atol=4e-13
        end
    end

    # For P=(1/2,-d,0), split at x=1/2. F integrates
    # asinh((q+m*u)/u) from u=0 to 1/2 on each half.
    F(q,m) = 0.5asinh(2q+m) + q/sqrt(1+m^2) *
             (asinh((1+m^2)/(2q)+m) - asinh(m))
    for d in (1e-7, 1e-10)
        value = F(0.5+d,1) + F(0.5+d,-1) - 2F(d,0)
        for v in ((a,b,c), (b,a,c))
            @test analytical_integral_1overR(Vec3(0.5,-d,0), v...) ≈ value rtol=16eps()
        end
    end
end

@testset "Static potential remains positive at far observations" begin
    vertices = (Vec3(0, 0, 0), Vec3(1, 0, 0), Vec3(0, 1, 0))
    # For this unit right triangle and observation (0,0,d), area/d is the
    # leading potential, with a relative correction bounded by 1/(2d²).
    for distance in (1e20, 1e150)
        point = Vec3(0, 0, distance)
        value = analytical_integral_1overR(point, vertices...)
        gradient = grad_analytical_integral_1overR(point, vertices...)
        @test value > 0
        @test value ≈ .5 / distance rtol=4eps(Float64)
        @test gradient[3] ≈ -(.5 / distance) / distance rtol=4eps(Float64)
    end
    thin_triangle = (Vec3(0, 0, 0), Vec3(1, 0, 0), Vec3(1, 1e-20, 0))
    # In the thin limit, integrate y first: epsilon*integral_0^1 x/sqrt(1+x²) dx.
    @test analytical_integral_1overR(Vec3(0, 0, 1), thin_triangle...) ≈
        1e-20 * (sqrt(2.) - 1) rtol=4eps(Float64)
end

@testset "Periodic Green scaling avoids intermediate overflow" begin
    origin = Vec3(0, 0, 0)
    lattice = PeriodicLattice(1., 1., 0., 0., 1., 1., 0, 0)
    scale = 1e-308
    scaled_lattice = PeriodicLattice(scale, scale, 0., 0., 1 / scale, 1 / scale, 0, 0)
    for separation in (0., .3)
        expected = greens_periodic_correction(Vec3(0, 0, separation), origin, 1., lattice)
        point = Vec3(0, 0, separation * scale)
        actual = greens_periodic_correction(point, origin, 1 / scale, scaled_lattice)
        @test actual * scale ≈ expected rtol=8eps(Float64)
    end
    wave_number, distance = 1e308, 1e308
    saturated = PeriodicLattice(1., 1., 0., 0., wave_number, wave_number, 0, 0)
    expected = setprecision(BigFloat, 4352) do
        phase = exp(-im * BigFloat(wave_number) * BigFloat(distance))
        ComplexF64(-phase / (4big(pi) * distance) + phase / (2im * BigFloat(wave_number)))
    end
    @test greens_periodic_correction(Vec3(0, 0, distance), origin, wave_number, saturated) ≈
        expected rtol=32eps(Float64) atol=2nextfloat(0.)
end

@testset "Weighted multi-angle gradients round after weighting" begin
    for (mass, weight, rhs, tolerance) in ((1e308, .01, 1., 3e306),
                                         (nextfloat(0.), 8., .25, 1.))
        configuration = AngleConfig(Vec3(0, 0, 1), Vec3(1, 0, 0), ComplexF64[rhs],
                                    ones(ComplexF64, 1, 1), weight)
        _, trace = optimize_multiangle_rcs(ones(ComplexF64, 1, 1),
            [fill(ComplexF64(mass), 1, 1)], [configuration], [0.];
            maxiter=1, tol=tolerance, verbose=false)
        expected = setprecision(BigFloat, 8704) do
            Float64(2BigFloat(weight) * BigFloat(mass) * BigFloat(rhs)^2)
        end
        @test trace[1].gnorm == expected
    end
    configurations = [AngleConfig(Vec3(0, 0, 1), Vec3(1, 0, 0), ComplexF64[1],
        fill(ComplexF64(q), 1, 1), weight) for (q, weight) in ((1e30, 1.), (1., 1.), (1e30, -1.))]
    _, trace = optimize_multiangle_rcs(ones(ComplexF64, 1, 1), [ones(1, 1)],
        configurations, [0.]; maxiter=1, tol=3., verbose=false)
    @test trace[1].J == 1.
    @test trace[1].gnorm == 2.
    reactive_configuration = AngleConfig(Vec3(0, 0, 1), Vec3(1, 0, 0), ComplexF64[2],
                                         ones(ComplexF64, 1, 1), .01)
    _, trace = optimize_multiangle_rcs(fill(1. + 1im, 1, 1), [fill(1e308, 1, 1)],
        [reactive_configuration], [0.]; reactive=true, maxiter=1, tol=3e306, verbose=false)
    @test trace[1].gnorm ≈ 2e306 rtol=4eps(Float64)
end

@testset "Filter hashing retains close centroids with a large offset" begin
    coordinates = hcat([Vec3(x, y, z) for x in (-1e16, 1., nextfloat(1.))
        for (y, z) in ((0., 0.), (1., 0.), (0., 1.))]...)
    mesh = TriMesh(coordinates, reshape(collect(1:9), 3, 3))
    weights, sums = build_filter_weights(mesh, .01)
    @test weights[2, 3] == .01 - eps(Float64)
    @test weights[3, 2] == weights[2, 3]
    @test sums[2] == .01 + weights[2, 3]
    @test DiffMoM._filter_integer_cell_coordinate(1., 0., .01, 100.) == 99
end

@testset "Analytic dipole patterns preserve complex phase" begin
    direction = Vec3(1, 0, 0)
    for kind in (:electric, :magnetic), convention in (:exp_plus_iwt, :exp_minus_iwt)
        dipole = make_dipole(Vec3(0, 0, 0), CVec3(0, 0, 1 + 2im), Vec3(0, 0, 1),
                             kind, DiffMoM._C0 / (2pi))
        pattern = make_analytic_dipole_pattern_feed(dipole, [0., pi / 2, pi], [0., pi];
                                                   convention=convention)
        @test incident_farfield(pattern, direction, 1.) ≈ incident_farfield(dipole, direction, 1.) rtol=4eps(Float64)
    end
end

@testset "Impedance signs, scalar types and overlapping destinations" begin
    zero_base = zeros(ComplexF64, 1, 1)
    @test assemble_full_Z(zeros(1, 1), [fill(.25, 1, 1)], [2]; reactive=true)[1,1] == -.5im
    @test assemble_full_Z(zeros(Int, 1, 1), [fill(.25, 1, 1)], [2])[1,1] == -.5
    @test_throws ArgumentError assemble_full_Z(zeros(1, 1), [fill(.25, 1, 1)], [2];
                                               reactive=true, max_output_bytes=15)
    for make in (x -> fill(x, 1, 1), x -> sparse(fill(x, 1, 1)),
                 x -> LocalMassMatrix(1, [1], [1], [x]))
        masses = [make(.25)]
        for x in (UInt8(1), typemin(Int8), typemin(Int), UInt64(3), 1+im)
            ref = -.25 * ComplexF64(x)
            @test assemble_Z_impedance(masses, [x])[1,1] == ref
            @test assemble_full_Z(zero_base, masses, [x])[1,1] == ref
            @test assemble_full_Z(zero_base, masses, [x]; reactive=true)[1,1] == im*ref
        end
        for x in (UInt8(1), typemin(Int8))
            @test assemble_dZ_dtheta([make(x)], 1)[1,1] == -Int(x)
        end
        for CT in (ComplexF32, ComplexF64)
            loaded = assemble_Z_impedance(masses, CT[.5+im])
            @test eltype(loaded) == CT
            @test loaded[1,1] == -.125 - .25im
        end
        # The second patch forces an exact retry after the first write.
        base = fill(ComplexF64(3), 1, 1)
        @test assemble_full_Z!(base, base, [make(2.), make(1e-150)], ones(2)) === base
        @test base[1,1] == 1
    end
    # A destination that supplies a matrix or coefficient must survive
    # the initial copy of the unmodified system into that destination.
    out = fill(ComplexF64(.25), 1, 1)
    @test assemble_full_Z!(out, zero_base, [out], [2.])[1,1] == -.5
    out[1,1] = 2
    @test assemble_full_Z!(out, zero_base, [fill(.25, 1, 1)], view(out, :, 1))[1,1] == -.5
    @test_throws ArgumentError assemble_Z_impedance([fill(.25, 1, 1)], [1+im]; max_output_bytes=15)
end


@testset "Smooth Green function for small lossless phases" begin
    a = Vec3(0, 0, 0)
    for k in (-1.25, 1.25, 1.25+0im, 1.25-0.1im), x in (1e-31, 0.0125, 0.4, 0.40001)
        value = greens_smooth(a, Vec3(x, 0, 0), k)
        reference = setprecision(384) do
            ComplexF64((exp(-im * Complex{BigFloat}(k) * BigFloat(x)) - 1) /
                       (4big(π) * BigFloat(x)))
        end
        @test real(value) ≈ real(reference) rtol=6eps(Float64)
        @test imag(value) ≈ imag(reference) rtol=6eps(Float64)
    end
end

@testset "Green functions against high precision, also for strong decay" begin
    # Between two triangles of a good conductor the wave falls by hundreds of
    # orders of magnitude. This must not cost more than an ordinary value.
    allocations(f, args...) = (f(args...); @allocated f(args...))
    rng = MersenneTwister(3)
    a = Vec3(0.3, 0.2, 0.1)
    cases = [(a + Vec3(randn(rng, 3)) * 10.0^i, 10.0^j - im * loss)
             for i in -5:2 for j in -2:1 for loss in (0.0, 0.1)]
    append!(cases, [(Vec3(-0.5, 0.2, 0.7), 3.0 - im * loss) for loss in (150, 600, 5000)])
    for (b, k) in cases
        exact = setprecision(384) do
            separation = BigFloat.(a) - BigFloat.(b)
            R = sqrt(sum(abs2, separation))
            z = -im * Complex{BigFloat}(k) * R
            ComplexF64(exp(z) / (4big(π) * R)),
            ComplexF64((exp(z) - 1) / (4big(π) * R)),
            ComplexF64.(exp(z) * (z - 1) / (4big(π) * R^3) * separation)
        end
        tolerance = 4eps(Float64) * (1 + abs(k) * norm(a - b))
        for (f, value) in zip((greens, greens_smooth, grad_greens), exact)
            @test f(a, b, k) ≈ value rtol=tolerance
            @test allocations(f, a, b, k) == 0
        end
    end
end

@testset "Loaded matrices retain inputs nested in output views" begin
    base = ComplexF64[1+im 2; 3 4-im]
    for make in (z -> Diagonal(view(z,1:2,1)),
                 z -> Symmetric(Diagonal(view(z,1:2,1))),
                 z -> LowerTriangular(Diagonal(view(z,1:2,1))),
                 z -> Bidiagonal(view(z,1:2,1), view(z,1:1,2), :U),
                 z -> Tridiagonal(view(z,1:1,2), view(z,1:2,1), view(z,2:2,2)),
                 z -> SymTridiagonal(view(z,1:2,1), view(z,1:1,2)),
                 z -> SparseMatrixCSC(2,2,[1,3,5],[1,2,1,2],vec(z)),
                 z -> DiffMoM.LocalMassMatrix{ComplexF64}(2,[1,2,1,2],[1,1,2,2],vec(z)))
        out = ComplexF64[1 2; 3 4]
        load = make(out)
        expected = base - 2im * Matrix(load)
        @test assemble_full_Z!(out,base,[load],[2.];reactive=true) === out
        @test out == expected
    end
end
