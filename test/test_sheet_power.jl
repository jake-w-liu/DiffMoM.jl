module SheetPower
using Test, LinearAlgebra, DiffMoM

const ETA = 376.730313668

# A sheet of impedance Zs reflects R = -eta / (eta + 2 Zs) at normal incidence.
@testset "A uniform density is a sheet with the stated impedance" begin
    d, k = 0.4, 2pi
    mesh = make_rect_plate(d, d, 4, 4)
    lattice = PeriodicLattice(d, d, 0.0, 0.0, k)
    rwg = build_rwg_periodic(mesh, lattice)
    Z = assemble_Z_efie_periodic(mesh, rwg, k, lattice)
    v = assemble_excitation(mesh, rwg, make_plane_wave(Vec3(0, 0, -k), 1.0, Vec3(1, 0, 0)))
    Nt = ntriangles(mesh)
    masses = precompute_triangle_mass(mesh, rwg)
    patch = precompute_patch_mass(mesh, rwg, PatchPartition(ones(Int, Nt), 1))
    for (factor, reactive) in ((0.1, false), (0.499, false), (1.0, false), (0.25, true), (2.0, true))
        config = DensityConfig(; p=3.0, Z_max_factor=2factor, reactive)
        Zs = config.Z_max / 2
        R = -ETA / (ETA + 2Zs)
        for sheet in (assemble_Z_penalty(masses, fill(cbrt(0.5), Nt), config), assemble_Z_impedance(patch, [Zs]))
            I = (Z + sheet) \ v
            modes, computed = reflection_coefficients(mesh, rwg, I, k, lattice)
            @test computed[findfirst(m -> m.m == 0 && m.n == 0, modes)] ≈ R atol=1e-4
            balance = power_balance(I, sheet, d^2, k, modes, computed; transmission=:floquet)
            @test balance.abs_frac ≈ 1 - abs2(R) - abs2(1 + R) atol=1e-4
            @test balance.resid_frac ≈ 0 atol=1e-4
        end
    end
end

@testset "Intermediate density absorbs what the wave loses" begin
    k = 2pi
    mesh = make_rect_plate(1.0, 1.0, 10, 10)
    rwg = build_rwg(mesh)
    v = assemble_excitation(mesh, rwg, make_plane_wave(Vec3(0, 0, -k), 1.0, Vec3(1, 0, 0)))
    density = [isodd(t) ? 0.8 : 1.0 for t in 1:ntriangles(mesh)]
    grid = make_sph_grid(60, 40)
    for reactive in (false, true)
        config = DensityConfig(; p=3.0, Z_max_factor=1.0, reactive)
        sheet = assemble_Z_penalty(precompute_triangle_mass(mesh, rwg), density, config)
        I = (assemble_Z_efie(mesh, rwg, k) + sheet) \ v
        absorbed = -real(dot(I, sheet * I)) / 2
        E = compute_farfield(radiation_vectors(mesh, rwg, grid, k), I, length(grid.w))
        @test input_power(I, v) ≈ radiated_power(E, grid) + absorbed rtol=1e-3
        @test reactive ? abs(absorbed) < 1e-12 * input_power(I, v) : absorbed > 0.05 * input_power(I, v)
    end
end

end
