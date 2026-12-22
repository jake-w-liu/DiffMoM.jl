module MonopoleFieldTests

using DiffMoM, LinearAlgebra, StaticArrays, Test

const FREQUENCY = 299792458.0    # wavelength 1 m
const K = 2π

# Gauss-Legendre rule with 12 points on [-1, 1].
const NODES, WEIGHTS = let F = eigen(SymTridiagonal(
        zeros(12), [i / sqrt(4i^2 - 1) for i in 1:11]))
    F.values, 2 .* F.vectors[1, :] .^ 2
end

# Independent reference: the wire as a chain of electric dipoles. The two sources take
# the speed of light from different constants, so the dipoles get the frequency that
# gives them the wavenumber of the wire.
function dipole_chain(r, source, k; panels)
    c = 1 / sqrt(DiffMoM._EPS0 * DiffMoM._MU0)
    frequency = k * c / 2π
    current = -2im * π * source.amplitude / sqrt(DiffMoM._MU0 / DiffMoM._EPS0)
    h = source.height
    E = zero(CVec3)
    for side in (source.include_image ? (-1, 1) : (1,)), panel in 1:panels, q in 1:12
        z = side * h * (panel - 0.5 + NODES[q] / 2) / panels
        moment = current * sin(k * (h - abs(z))) * h / 2panels * WEIGHTS[q] /
                 (2im * π * frequency)
        E += DiffMoM.dipole_incident_field(r, make_dipole(
            source.position + z * source.axis, CVec3(moment * source.axis),
            source.axis, :electric, frequency))
    end
    return E
end

@testset "The wire field is the field of its current elements" begin
    axis = normalize(Vec3(0.3, -0.5, 0.8))
    side = normalize(cross(axis, Vec3(1, 0, 0)))
    foot = Vec3(0.4, -1.2, 0.7)
    for h in (0.05, 0.25, 1.2), include_image in (true, false)
        source = make_monopole(foot, axis, h, 1.3 - 0.4im, FREQUENCY; include_image)
        for rho in (0.005, 0.3), z in (0.0, 0.4h, h, h + 0.1, 3.0, -0.2)
            r = foot + rho * side + z * axis
            E = monopole_incident_field(r, source)
            if include_image && z < 0
                @test iszero(E)
            else
                @test E ≈ dipole_chain(r, source, K; panels=200) rtol=1e-8
            end
        end
        # Beyond the tip, the field on the axis is axial. On the wire it is zero, as
        # inside a conductor.
        beyond = monopole_incident_field(foot + (h + 0.1) * axis, source)
        @test norm(beyond - dot(axis, beyond) * axis) <= 1e-12 * norm(beyond)
        @test beyond ≈ dipole_chain(foot + (h + 0.1) * axis, source, K; panels=20) rtol=1e-8
    end
    upright = make_monopole(Vec3(0, 0, 0), Vec3(0, 0, 1), 0.25, 1.0, FREQUENCY)
    @test all(z -> iszero(monopole_incident_field(Vec3(0, 0, z), upright)), (0.0, 0.1, 0.25))
    # The image makes the ground plane an equipotential.
    for x in (0.001, 0.1, 5.0)
        E = monopole_incident_field(Vec3(x, 0, 0), upright)
        @test abs(E[1]) <= 1e-12 * abs(E[3])
    end
    point = Vec3(0.1, 0.02, 0.2)
    monopole_incident_field(point, upright)
    @test (@allocated monopole_incident_field(point, upright)) == 0
end

@testset "Short wires, distant points and points next to the axis keep their digits" begin
    # A wire this short is an electric dipole. Its waves cancel to nine digits.
    short = make_monopole(Vec3(0, 0, 0), Vec3(0, 0, 1), 5e-6, 1.0, FREQUENCY)
    for r in (Vec3(0.3, 0, 0.2), Vec3(1e-3, 0, 1e-3), Vec3(1e6, 0, 1e6))
        @test monopole_incident_field(r, short) ≈
            dipole_chain(r, short, K; panels=1) rtol=1e-9
    end

    # The transverse part of a field next to the axis is small, but not zero.
    k = ldexp(1.0, 28)
    source = make_monopole(Vec3(0, 0, 0), Vec3(0, 0, 1), 1e-9, 1.0, k * FREQUENCY / 2π)
    r = Vec3(5e-13, 0, 5.0)
    E, reference = monopole_incident_field(r, source), dipole_chain(r, source, k; panels=4)
    # At kr = 1.3e9 the common phase of the reference has only seven correct digits.
    @test abs(E[1]) > 1e-5 * abs(E[3])
    @test E[1] / E[3] ≈ reference[1] / reference[3] rtol=1e-7
    @test abs(E[3]) ≈ abs(reference[3]) rtol=1e-7

    # Broadside at kr = 1.1e20: -(1 - cos kh)/2 exp(-ikr)/r, computed with 80 digits.
    half = make_monopole(Vec3(0, 0, 0), Vec3(0, 0, 1), 0.1, 1.0, 1.1 * FREQUENCY / 2π;
                         include_image=false)
    @test monopole_incident_field(Vec3(1e20, 0, 0), half)[3] ≈
        complex(-1.6659000403244556e-23, 2.5213022494155632e-23) rtol=4eps() atol=0
    @test_throws ArgumentError monopole_incident_field(
        Vec3(1e20, 0, 0), half; max_exact_work=1_000)

    # The closed form needs no more work for an electrically huge wire.
    huge = make_monopole(Vec3(0, 0, 0), Vec3(0, 0, 1), 1e220, 1.0, 1e100)
    @test all(isfinite, monopole_incident_field(Vec3(1, 0, 1), huge))
    @test all(isfinite, incident_farfield(huge, Vec3(1, 0, 0), 2π * 1e100 / FREQUENCY))
end

@testset "Far field of the wire" begin
    for h in (0.33, 0.51, 1.01), θ in (0.2, 0.7, 1.2)
        direction = Vec3(sin(θ), 0, cos(θ))
        θ_hat = Vec3(cos(θ), 0, -sin(θ))
        F = map((true, false)) do include_image
            source = make_monopole(
                Vec3(0, 0, 0), Vec3(0, 0, 1), h, 1.0, FREQUENCY; include_image)
            field = incident_farfield(source, direction, K)
            distance = 1e8
            near = monopole_incident_field(distance * direction, source)
            @test distance * cis(K * distance) * near ≈ field atol=1e-7
            dot(θ_hat, field)
        end
        @test F[1] ≈ (cos(K * h * cos(θ)) - cos(K * h)) / sin(θ) rtol=1e-12
        integral = (cis(K * h * cos(θ)) - cos(K * h) - im * cos(θ) * sin(K * h)) / sin(θ)
        @test F[2] ≈ integral / 2 rtol=1e-12
    end
    # Rounding puts one of these two directions along the ground plane just below it.
    wire = make_monopole(Vec3(0, 0, 0), Vec3(1, 0, 0), 0.25, 1.0, FREQUENCY)
    horizon = [Vec3(cos(φ), sin(φ), 0) for φ in (π / 2, 3π / 2)]
    @test horizon[1][1] > 0 > horizon[2][1]
    for direction in horizon
        @test abs(incident_farfield(wire, direction, K)[1]) ≈ 1 rtol=1e-12
        @test abs(DiffMoM._monopole_farfield_exact(wire, direction, K)[1]) ≈ 1 rtol=1e-12
    end
    @test iszero(incident_farfield(wire, Vec3(-1e-6, sqrt(1 - 1e-12), 0), K))
end

@testset "Pattern of a dipole for another phase center" begin
    position = Vec3(0.2, -0.1, 0.05)
    direction = Vec3(sin(1) * cos(2), sin(1) * sin(2), cos(1))
    theta, phi = range(0, π, length=91), range(0, 2π, length=73)[1:72]
    for type in (:electric, :magnetic), convention in (:exp_plus_iwt, :exp_minus_iwt)
        dipole = make_dipole(
            position, CVec3(1e-9, 0, 2e-9im), Vec3(0, 0, 1), type, FREQUENCY)
        exact = incident_farfield(dipole, direction, K)
        for phase_center in (position, Vec3(0, 0, 0), Vec3(0.1, 0.2, -0.3))
            feed = make_analytic_dipole_pattern_feed(
                dipole, theta, phi; phase_center, convention)
            @test incident_farfield(feed, direction, K) ≈ exact rtol=5e-3
            r = 1e3 * direction
            @test pattern_feed_field(r, feed) ≈
                DiffMoM.dipole_incident_field(r, dipole) rtol=5e-3
        end
    end
end

@testset "Pattern grids that leave part of the sphere open" begin
    feed(theta, phi) = make_pattern_feed(
        theta, phi, ones(length(theta), length(phi)), zeros(length(theta), length(phi)), 1e9)
    full_phi = range(0, 2π, length=13)[1:12]
    @test_logs feed(range(0, π, length=7), full_phi)
    @test_logs feed([0.0, π], [0.0, π])
    # Grids at the centers of the angular cells cover the sphere as well.
    @test_logs feed((0.5:1:5.5) * π / 6, full_phi)
    @test_logs (:warn, r"theta grid covers only 0.0 to 90.0 degrees") feed(
        range(0, π / 2, length=4), full_phi)
    @test_logs (:warn, r"sector of 270.0 degrees") feed(range(0, π, length=7), [0.0, π / 2])
end

end
