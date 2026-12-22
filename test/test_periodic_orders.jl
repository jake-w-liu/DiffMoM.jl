module PeriodicOrders
using Test, LinearAlgebra, StaticArrays, DiffMoM

const ETA = 376.730313668

specular(modes) = findfirst(mode -> mode.m == 0 && mode.n == 0, modes)

# Incident wave with angle theta to the normal, in the plane at azimuth phi.
function incidence(k, theta, phi, polarization)
    s, c = sincos(theta)
    kvec = k * Vec3(s * cos(phi), s * sin(phi), -c)
    p = polarization === :te ? Vec3(-sin(phi), cos(phi), 0.0) :
        Vec3(c * cos(phi), c * sin(phi), s)
    return kvec, p
end

@testset "Uniform sheets at oblique incidence" begin
    d, k, h = 0.4, 2pi, 0.17
    mesh = make_rect_plate(d, d, 6, 6)
    for (theta, phi) in ((0.0, 0.0), (pi / 6, 0.4), (pi / 4, 0.0), (pi / 3, 0.4))
      lattice = PeriodicLattice(d, d, theta, phi, k)
      rwg = build_rwg_periodic(mesh, lattice)
      patch = precompute_patch_mass(mesh, rwg, PatchPartition(ones(Int, ntriangles(mesh)), 1))
      Z = assemble_Z_efie_periodic(mesh, rwg, k, lattice)
      Z_grounded = assemble_Z_efie_grounded(mesh, rwg, k, lattice; height=h)
      for polarization in (:te, :tm), Zs in (0.0, 100.0 + 50.0im)
        kvec, p = incidence(k, theta, phi, polarization)
        sheet = Matrix(assemble_Z_impedance(patch, [Zs]))
        wave = make_plane_wave(kvec, 1.0, p)
        eta_sheet = polarization === :te ? ETA / cos(theta) : ETA * cos(theta)
        exact = -eta_sheet / (eta_sheet + 2Zs)

        I = (Z + sheet) \ assemble_excitation(mesh, rwg, wave)
        modes, R = reflection_coefficients(mesh, rwg, I, k, lattice; pol=p)
        _, R_vecs = reflection_coefficient_vectors(mesh, rwg, I, k, lattice)
        s = specular(modes)
        @test R[s] ≈ exact atol=6e-3
        @test transmission_coefficients(modes, R)[s] ≈ 1 + exact atol=6e-3
        # The reflected and transmitted fields of a flat sheet.
        mirror = Vec3(p[1], p[2], -p[3])
        T_vecs = transmission_coefficient_vectors(modes, R_vecs, k; pol=p)
        @test norm(R_vecs[s] - exact * mirror) < 6e-3
        @test norm(T_vecs[s] - (1 + exact) * p) < 6e-3
        @test sum(reflected_power_fractions(modes, R_vecs, k)) ≈ abs2(exact) atol=1e-2
        for amplitudes in (R, R_vecs)
            balance = power_balance(I, sheet, d^2, k, modes, amplitudes; transmission=:floquet, pol=p)
            @test balance.refl_frac ≈ abs2(exact) atol=1e-2
            @test balance.trans_frac ≈ abs2(1 + exact) atol=1e-2
            @test balance.resid_frac ≈ 0 atol=1e-3
        end

        # The same sheet above a ground plane.
        I = (Z_grounded + sheet) \
            assemble_excitation_grounded(mesh, rwg, wave, k, lattice; height=h)
        modes, R = reflection_coefficients_grounded(mesh, rwg, I, k, lattice; height=h, pol=p)
        _, R_vecs = reflection_coefficient_vectors_grounded(mesh, rwg, I, k, lattice; height=h, pol=p)
        below = im * eta_sheet * tan(k * cos(theta) * h)
        load = iszero(Zs) ? 0.0 : inv(1 / Zs + 1 / below)
        grounded = (load - eta_sheet) / (load + eta_sheet)
        @test R[s] ≈ grounded atol=6e-3
        @test norm(R_vecs[s] - grounded * mirror) < 6e-3
        @test sum(reflected_power_fractions(modes, R_vecs, k)) ≈ abs2(grounded) atol=1e-2
        empty = reflection_coefficients_grounded(mesh, rwg, zero(I), k, lattice; height=h, pol=p)[2][s]
        @test empty ≈ -cis(-2k * cos(theta) * h) atol=1e-12
      end
    end
end

@testset "The polarization must fit the incident wave" begin
    d, k = 0.4, 2pi
    mesh = make_rect_plate(d, d, 2, 2)
    lattice = PeriodicLattice(d, d, pi / 3, 0.0, k)
    rwg = build_rwg_periodic(mesh, lattice)
    I = ones(ComplexF64, rwg.nedges)
    kvec, p = incidence(k, pi / 3, 0.0, :tm)
    _, R = reflection_coefficients(mesh, rwg, I, k, lattice; pol=p)
    # Only the part across the direction of incidence counts, not the length.
    _, longer = reflection_coefficients(mesh, rwg, I, k, lattice; pol=3p + kvec)
    @test longer ≈ R
    @test_throws ArgumentError reflection_coefficients(mesh, rwg, I, k, lattice; pol=kvec)
end

# A strip that lies at an angle to the field turns the polarization.
@testset "Power of both polarizations" begin
    k = 2pi
    plate = make_rect_plate(0.9, 0.12, 18, 3)
    turn = [cosd(35) -sind(35) 0; sind(35) cosd(35) 0; 0 0 1]
    mesh = TriMesh(turn * plate.xyz, plate.tri)
    rwg = build_rwg(mesh)
    for (theta, polarization) in ((0.0, :te), (0.7, :te), (0.7, :tm))
        kvec, p = incidence(k, theta, 0.3, polarization)
        lattice = PeriodicLattice(1.3, 1.1, theta, 0.3, k)
        I = assemble_Z_efie_periodic(mesh, rwg, k, lattice) \
            assemble_excitation(mesh, rwg, make_plane_wave(kvec, 1.0, p))
        modes, R = reflection_coefficients(mesh, rwg, I, k, lattice; pol=p)
        _, R_vecs = reflection_coefficient_vectors(mesh, rwg, I, k, lattice)
        none = zeros(rwg.nedges, rwg.nedges)
        balance(amplitudes; options...) =
            power_balance(I, none, 1.3 * 1.1, k, modes, amplitudes; pol=p, options...)
        complete = balance(R_vecs; transmission=:floquet)
        @test complete.resid_frac ≈ 0 atol=2e-4
        @test balance(R_vecs; transmission=:closure).trans_frac ≈ complete.trans_frac atol=2e-4
        T_vecs = transmission_coefficient_vectors(modes, R_vecs, k; pol=p)
        @test balance(R_vecs; transmission=:floquet, T_coeffs=T_vecs) == complete
        # The scalars leave out the cross-polarized power on both sides.
        missing_part = 2 * sum(eachindex(modes)) do i
            modes[i].propagating || return 0.0
            (sum(abs2, R_vecs[i]) - abs2(R[i])) * real(modes[i].kz) / (k * cos(theta))
        end
        @test missing_part > 0.01
        @test balance(R; transmission=:floquet).resid_frac ≈ missing_part atol=2e-4
        @test_throws ArgumentError balance(R_vecs; transmission=:floquet, T_coeffs=R)
        # The co-polar amplitude is the projection of the vector.
        s = specular(modes)
        @test R[s] ≈ dot(Vec3(p[1], p[2], -p[3]), R_vecs[s])
    end
end

# Strips of 0.45 x 0.05 wavelengths, field along the strips. A period of one
# wavelength puts an order at grazing. The reference values come from a spectral
# solution with the edge behaviour of the current built in.
@testset "Orders at grazing" begin
    k = 2pi
    plate = make_rect_plate(0.45, 0.05, 16, 3)
    graded(x, half) = half * sinpi(x / 2half)
    points = [Vec3(0.5x + 0.5graded(x, 0.225), graded(y, 0.025), 0.0) for (x, y) in eachcol(plate.xyz[1:2, :])]
    mesh = TriMesh(reduce(hcat, points), plate.tri)
    rwg = build_rwg(mesh)
    wave = make_plane_wave(Vec3(0, 0, -k), 1.0, Vec3(1, 0, 0))
    h = 0.2
    function solve(dx, dy, grounded)
        lattice = PeriodicLattice(dx, dy, 0.0, 0.0, k)
        if grounded
            I = assemble_Z_efie_grounded(mesh, rwg, k, lattice; height=h) \
                assemble_excitation_grounded(mesh, rwg, wave, k, lattice; height=h)
            modes, R = reflection_coefficients_grounded(mesh, rwg, I, k, lattice; height=h)
        else
            I = assemble_Z_efie_periodic(mesh, rwg, k, lattice) \ assemble_excitation(mesh, rwg, wave)
            modes, R = reflection_coefficients(mesh, rwg, I, k, lattice)
        end
        return modes, R[specular(modes)]
    end
    for (cell, grounded, reference) in (
            (d -> (d, 0.6), false, -0.90231 - 0.29689im),
            (d -> (0.6, d), false, 0.0im),
            (d -> (d, 0.6), true, -0.92437 - 0.38150im),
            (d -> (0.6, d), true, -0.00567 + 0.99998im))
        modes, R = solve(cell(1.0)..., grounded)
        @test R ≈ reference atol=2e-2
        for delta in (-1e-9, -1e-12, 1e-12, 1e-9)
            @test solve(cell(1 + delta)..., grounded)[2] ≈ R atol=1e-4
        end
        # The orders that travel along the array carry no power.
        @test [(mode.m, mode.n) for mode in modes if mode.propagating] == [(0, 0)]
    end
end

@testset "Co-polar vectors of a beam" begin
    grid = make_sph_grid(20, 40)
    theta_hat, phi_hat = pol_linear_x(grid), pol_linear_y(grid)
    for (direction, p) in ((Vec3(0, 0, 1), Vec3(1, 0, 0)), (Vec3(0.3, -0.5, 0.2), Vec3(1, 2, 3)),
                           (Vec3(0, 0, -2), SVector(1, 1im, 0)))
        co = pol_copolar(grid, direction, p)
        cross_polar = pol_copolar(grid, direction, cross(direction, p))
        for q in axes(co, 2)
            r = grid.rhat[:, q]
            @test norm(co[:, q]) ≈ 1
            @test abs(dot(r, co[:, q])) < 1e-12
        end
        # Both vectors together span all fields across the direction.
        if isreal(p)
            @test maximum(abs, sum(conj(co) .* cross_polar; dims=1)) < 1e-12
        end
    end
    # Along the xz plane, an x-polarized beam has the direction of theta-hat.
    co = pol_copolar(grid, Vec3(0, 0, 1), Vec3(1, 0, 0))
    for q in axes(co, 2)
        phi, theta = grid.phi[q], grid.theta[q]
        @test co[:, q] ≈ cos(phi) * theta_hat[:, q] - sin(phi) * phi_hat[:, q] atol=1e-12
    end
    @test_throws ArgumentError pol_copolar(grid, Vec3(0, 0, 0), Vec3(1, 0, 0))
    @test_throws ArgumentError pol_copolar(grid, Vec3(0, 0, 1), Vec3(0, 0, 1))
    @test_throws ArgumentError pol_copolar(grid, Vec3(0, 0, 1), Vec3(NaN, 0, 0))
end

# A square plate reflects a broadside wave without a change of polarization.
@testset "Objectives separate the polarizations" begin
    k = 2pi
    mesh = make_rect_plate(1.0, 1.0, 8, 8)
    rwg = build_rwg(mesh)
    grid = make_sph_grid(90, 72)
    Z = assemble_Z_efie(mesh, rwg, k)
    solve(p) = Z \ assemble_excitation(mesh, rwg, make_plane_wave(Vec3(0, 0, -k), 1.0, p))
    I_x, I_y = solve(Vec3(1, 0, 0)), solve(Vec3(0, 1, 0))
    lattice = PeriodicLattice(1.5, 1.5, 0.0, 0.0, k)
    objective(I, polarization) = real(dot(I, specular_rcs_objective(
        mesh, rwg, grid, k, lattice; polarization) * I))
    E = compute_farfield(radiation_vectors(mesh, rwg, grid, k), I_x, length(grid.w))
    cone = [q for q in eachindex(grid.w) if grid.theta[q] <= pi / 18]
    power = sum(grid.w[q] * sum(abs2, E[:, q]) for q in cone)
    @test objective(I_x, :x) ≈ power rtol=2e-2
    @test objective(I_y, :y) ≈ objective(I_x, :x) rtol=1e-2
    @test objective(I_x, :y) < 1e-3 * power
    @test objective(I_y, :x) < 1e-3 * power

    # Backscatter objectives follow the polarization of each incident wave.
    s, c = sincos(0.5)
    angles = [(theta_inc=pi - 0.5, phi_inc=0.0, pol=p) for p in (Vec3(0, 1, 0), Vec3(c, 0, s))]
    build(component, matrix_free_Q=false) = build_multiangle_configs(
        mesh, rwg, k, angles; grid, backscatter_cone=10.0, rcs_component=component, matrix_free_Q)
    co, across, total = build(:copol), build(:crosspol), build(:total)
    for i in eachindex(angles)
        I = Z \ co[i].v
        value(config) = real(dot(I, config.Q * I))
        @test value(co[i]) + value(across[i]) ≈ value(total[i])
        @test value(across[i]) < 0.02 * value(co[i])
    end
    for component in (:copol, :crosspol, :total), (dense, free) in zip(build(component), build(component, true))
        @test free.Q * co[1].v ≈ dense.Q * co[1].v
    end
end

end
