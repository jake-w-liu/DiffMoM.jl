module PeriodicCloseImages
using Test, LinearAlgebra, DiffMoM

# Part of a uniform cell mesh. `offset` moves the pattern by whole mesh steps
# within the cell, so every position has the same triangulation.
function cell_part(n, inside; offset=(0, 0))
    full = make_rect_plate(1.0, 1.0, n, n)
    wrap(x) = mod(x + 0.5, 1.0) - 0.5
    keep = [t for t in 1:ntriangles(full) if begin
        c = triangle_center(full, t)
        inside(wrap(c[1] - offset[1] / n), wrap(c[2] - offset[2] / n))
    end]
    used = sort(unique(vec(full.tri[:, keep])))
    new = Dict(v => i for (i, v) in enumerate(used))
    return TriMesh(full.xyz[:, used], [new[full.tri[i, t]] for i in 1:3, t in keep])
end

patch(x, y) = abs(x) < 0.25 && abs(y) < 0.25
strip(x, y) = abs(x) < 0.25

function specular(mesh, k, lattice; height=nothing, quad_order=3)
    rwg = build_rwg_periodic(mesh, lattice)
    kz = sqrt(k^2 - lattice.kx_bloch^2 - lattice.ky_bloch^2)
    direction = Vec3(lattice.kx_bloch, lattice.ky_bloch, -kz)
    wave = make_plane_wave(direction, 1.0, normalize(cross(direction, Vec3(0, 1, 0))))
    if height === nothing
        Z = assemble_Z_efie_periodic(mesh, rwg, k, lattice; quad_order=quad_order)
        I = Z \ assemble_excitation(mesh, rwg, wave; quad_order=quad_order)
        modes, R = reflection_coefficients(mesh, rwg, I, k, lattice; quad_order=quad_order)
    else
        Z = assemble_Z_efie_grounded(mesh, rwg, k, lattice; height=height, quad_order=quad_order)
        I = Z \ assemble_excitation_grounded(mesh, rwg, wave, k, lattice; height=height, quad_order=quad_order)
        modes, R = reflection_coefficients_grounded(mesh, rwg, I, k, lattice; height=height, quad_order=quad_order)
    end
    return R[findfirst(mode -> mode.m == 0 && mode.n == 0, modes)]
end

@testset "A pattern may be moved across the cell edge" begin
    # Specular reflection does not depend on where the cell boundary cuts the
    # metal. The triangulation is the same, so at oblique incidence the results
    # agree to rounding error. At normal incidence only one half of the
    # symmetric matrix is integrated. Which triangle of a pair carries the
    # closed-form integral then follows from the numbering, and that changes
    # with the position.
    k = 2π * 0.45
    for (theta, phi, limit) in ((0.0, 0.0, 1e-5), (0.4, 0.0, 1e-12)), shape in (patch, strip)
        lattice = PeriodicLattice(1.0, 1.0, theta, phi, k)
        centered = specular(cell_part(4, shape), k, lattice)
        for offset in ((2, 0), (2, 2))
            moved = specular(cell_part(4, shape; offset=offset), k, lattice)
            @test abs(moved - centered) < limit
        end
        centered = specular(cell_part(4, shape), k, lattice; height=0.03)
        moved = specular(cell_part(4, shape; offset=(2, 0)), k, lattice; height=0.03)
        @test abs(moved - centered) < limit
    end
end

@testset "A patch screen and its complement obey Babinet's principle" begin
    # For normal incidence on a cell with fourfold symmetry the reflection
    # coefficients of a thin screen and of its complement add up to -1. The
    # complement is joined to its neighbors across all four cell edges.
    k = 2π * 0.45
    lattice = PeriodicLattice(1.0, 1.0, 0.0, 0.0, k)
    residual(n) = 1 + specular(cell_part(n, patch), k, lattice) +
                  specular(cell_part(n, (x, y) -> !patch(x, y)), k, lattice)
    coarse, fine = residual(8), residual(12)
    @test abs(coarse) < 0.1
    # The current is singular at the metal edges, so the error falls linearly
    # with the mesh step. Its extrapolation to zero step vanishes.
    @test abs(3 * fine - 2 * coarse) < 0.01
end

@testset "A mirror layer close to the metal is integrated accurately" begin
    # A finer rule for the regular pairs must not change the result much, also
    # when the ground lies closer than one triangle size.
    k = 2π * 0.45
    lattice = PeriodicLattice(1.0, 1.0, 0.0, 0.0, k)
    mesh = cell_part(8, patch)
    for height in (0.005, 0.02, 0.08)
        coarse = specular(mesh, k, lattice; height=height)
        fine = specular(mesh, k, lattice; height=height, quad_order=28)
        @test abs(abs(coarse) - 1) < 1e-5
        @test abs(coarse - fine) < 0.02
    end
end
end
