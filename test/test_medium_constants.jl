# Wavenumber and wave impedance of media whose permittivity or permeability has
# a negative real part, and the scattering of spheres made of them.

module MediumConstantTests

using Test
using LinearAlgebra
using DiffMoM

# Icosahedron with every face divided into four `divisions` times, scaled to the
# volume of the unit sphere.
function sphere_mesh(divisions)
    g = (1 + sqrt(5)) / 2
    corners = [Vec3(v...) / hypot(1, g) for v in (
        (-1, g, 0), (1, g, 0), (-1, -g, 0), (1, -g, 0), (0, -1, g), (0, 1, g),
        (0, -1, -g), (0, 1, -g), (g, 0, -1), (g, 0, 1), (-g, 0, -1), (-g, 0, 1))]
    faces = [(1, 12, 6), (1, 6, 2), (1, 2, 8), (1, 8, 11), (1, 11, 12), (2, 6, 10),
             (6, 12, 5), (12, 11, 3), (11, 8, 7), (8, 2, 9), (4, 10, 5), (4, 5, 3),
             (4, 3, 7), (4, 7, 9), (4, 9, 10), (5, 10, 6), (3, 5, 12), (7, 3, 11),
             (9, 7, 8), (10, 9, 2)]
    middles = Dict{Tuple{Int,Int},Int}()
    middle(a, b) = get!(middles, minmax(a, b)) do
        push!(corners, normalize(corners[a] + corners[b]))
        length(corners)
    end
    for _ in 1:divisions
        faces = reduce(vcat, map(faces) do (a, b, c)
            ab, bc, ca = middle(a, b), middle(b, c), middle(c, a)
            [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        end)
    end
    volume = sum(dot(corners[a], cross(corners[b], corners[c])) for (a, b, c) in faces) / 6
    scale = cbrt(4π / 3 / abs(volume))
    xyz = reduce(hcat, [collect(scale * v) for v in corners])
    order = volume > 0 ? (1, 2, 3) : (1, 3, 2)
    return TriMesh(xyz, [t[i] for i in order, t in faces])
end

@testset "Medium constants belong together" begin
    k0, eta0 = 2.0, 376.730313668
    values = (4.0, 4.0 - 0.5im, 1 - 100im, -3.0, complex(-3.0, -0.0), -10 - 0.1im,
              -0.5 - 4im, 2 + 0.1im)
    for eps_r in values, mu_r in values
        medium = dielectric_medium_3d(k0, eps_r, mu_r; eta0)
        @test medium.k * medium.eta ≈ k0 * eta0 * mu_r rtol=1e-13
        @test medium.k / medium.eta ≈ k0 / eta0 * eps_r rtol=1e-13
        if imag(eps_r) <= 0 && imag(mu_r) <= 0
            # Outgoing waves decay, and they carry power away from the source.
            @test imag(medium.k) <= 0
            @test real(medium.eta) >= -1e-12 * abs(medium.eta)
        end
    end
    # Ordinary media keep the usual roots.
    medium = dielectric_medium_3d(k0, 4 - 0.5im, 2 - 0.1im; eta0)
    @test medium.k ≈ k0 * sqrt((4 - 0.5im) * (2 - 0.1im)) rtol=1e-14
    @test medium.eta ≈ eta0 * sqrt((2 - 0.1im) / (4 - 0.5im)) rtol=1e-14
    # Values far outside the usual range.
    for scale in (1e-200, 1e200)
        medium = dielectric_medium_3d(k0, -2scale, (-3 - 0.1im) * scale; eta0)
        @test medium.k ≈ scale * dielectric_medium_3d(k0, -2, -3 - 0.1im).k rtol=1e-12
    end
end

@testset "Spheres with negative parameters" begin
    bodies = map(sphere_mesh, (pmchwt=1, muller=2))
    k = 1.0
    wave = make_plane_wave(Vec3(0, 0, k), 1.0, Vec3(1, 0, 0))
    grid = make_sph_grid(9, 8)
    # The Müller equations need a finer mesh, and one still finer near the resonances
    # of small spheres, for example at a permeability of -2.
    both = (:pmchwt, :muller)
    for (eps_r, mu_r, formulations) in (
            (-10 - 0.1im, 1 - 0.1im, both), (3 - 0.1im, -2 - 0.05im, (:pmchwt,)),
            (-2 - 0.1im, -1.5 - 0.1im, (:pmchwt,)), (-1 - 3im, -0.5 - 4im, both))
        exact = [mie_bistatic_rcs_dielectric(
            k, 1.0, Vec3(0, 0, 1), Vec3(1, 0, 0), Vec3(grid.rhat[:, q]), eps_r; mu_r)
            for q in eachindex(grid.w)]
        for formulation in formulations
            mesh = bodies[formulation]
            rwg = build_rwg(mesh; allow_boundary=false, require_closed=true)
            result = solve_dielectric_sie_3d(
                mesh, rwg, k, eps_r, wave; mur_in=mu_r, formulation)
            field = farfield_dielectric_sie_3d(mesh, rwg, result, grid)
            rcs = 4π .* vec(sum(abs2, field; dims=1))
            @test maximum(abs.(rcs .- exact)) < 0.03 * maximum(exact)
            @test absorbed_power_dielectric_sie_3d(mesh, rwg, result) > 0
        end
    end
end

end
