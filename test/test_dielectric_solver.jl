# Solutions of the dielectric surface equations for a sphere.

module DielectricSolverTests

using Test
using LinearAlgebra
using DiffMoM

# Unit sphere from an octahedron with n divisions per edge, scaled to the volume
# of the true sphere. It has 12n² edges.
function sphere(n)
    points = Dict{NTuple{3,Int},Int}()
    xyz = Vector{Float64}[]
    index(p) = get!(points, p) do
        push!(xyz, normalize(collect(Float64, p)))
        length(xyz)
    end
    triangles = Vector{Int}[]
    for sx in (-1, 1), sy in (-1, 1), sz in (-1, 1), i in 0:(n - 1), j in 0:(n - 1 - i)
        l = n - 1 - i - j
        corner(a, b, c) = index((sx * (i + a), sy * (j + b), sz * (l + c)))
        faces = [[corner(1, 0, 0), corner(0, 1, 0), corner(0, 0, 1)]]
        l > 0 && push!(faces, [corner(1, 1, -1), corner(0, 1, 0), corner(1, 0, 0)])
        append!(triangles, sx * sy * sz > 0 ? faces : reverse.(faces))
    end
    volume = sum(det(reduce(hcat, xyz[t])) for t in triangles) / 6
    return TriMesh(cbrt(4pi / 3 / volume) * reduce(hcat, xyz), reduce(hcat, triangles))
end

closed_rwg(mesh) = build_rwg(mesh; allow_boundary=false, require_closed=true)
relative(a, b) = norm(a - b) / norm(b)

# The interior wave of the lossy sphere falls to 1e-190 between distant triangles.
# Extended precision for such numbers would allocate far more.
@testset "A vanished wave costs no more than any other" begin
    mesh = sphere(2)
    rwg = closed_rwg(mesh)
    allocations(eps_r) = @allocated assemble_dielectric_sie_3d(mesh, rwg, 1.0, eps_r)
    foreach(allocations, (4.0 + 0im, 1.0 - 1e5im))
    @test allocations(1.0 - 1e5im) < 2 * allocations(4.0 + 0im)
end

# A product that repeats the integrals over close triangles takes longer than the
# assembly of the matrix.
@testset "A product uses the integrals over close triangles again" begin
    mesh = sphere(3)
    rwg = closed_rwg(mesh)
    N = rwg.nedges
    x = [cis(n) * (n <= N ? 1.0 : 377.0) for n in 1:2N]
    for (eps_r, mu_r, formulation) in ((4.0 + 0im, 1.0 + 0im, :pmchwt),
                                       (2.5 - 0.5im, 2.0 + 0im, :muller),
                                       (1.0 - 1e5im, 1.0 + 0im, :pmchwt))
        options = (mur_in=mu_r, formulation=formulation)
        dense() = assemble_dielectric_sie_3d(mesh, rwg, 1.0, eps_r; options...)
        expected = dense() * x
        operator = matrixfree_dielectric_sie_operator_3d(mesh, rwg, 1.0, eps_r; options...)
        product = operator * x
        @test product[1:N] ≈ expected[1:N] rtol = 1e-13
        @test product[(N + 1):end] ≈ expected[(N + 1):end] rtol = 1e-13
        @test minimum(@elapsed(operator * x) for _ in 1:5) < @elapsed(dense()) / 5
    end
end

@testset "GMRES solves for both surface currents" begin
    k = 1.0
    mesh = sphere(2)
    rwg = closed_rwg(mesh)
    wave = make_plane_wave(Vec3(0, 0, k), 1.0, Vec3(1, 0, 0))
    solve(eps_r, mu_r; options...) = solve_dielectric_sie_3d(
        mesh, rwg, k, eps_r, wave; mur_in=mu_r, options...)
    iterations = map(((4.0 + 0im, 1.0 + 0im), (1.0 + 0im, 4.0 + 0im))) do medium
        direct = solve(medium...)
        loose = solve(medium...; solver=:gmres, tol=1e-4)
        @test relative(loose.J, direct.J) < 1e-3
        @test relative(loose.M, direct.M) < 1e-3
        tight = solve(medium...; solver=:gmres)
        @test relative(tight.J, direct.J) < 1e-7
        @test relative(tight.M, direct.M) < 1e-7
        @test tight.A * [tight.J; tight.M] ≈ tight.rhs rtol=1e-6
        tight.stats.niter
    end
    # Exchanging electric and magnetic quantities does not change the effort.
    @test iterations[1] == iterations[2]
end

# ∫ g(r') dS' over a triangle for g singular at ξ in its plane: signed triangles
# with one corner at ξ, where the area element removes the singularity.
function singular_integral(g, xi, corners, normal)
    nodes, weights = DiffMoM.gauss_legendre(48)
    total = 0.0im
    for (a, b) in zip(corners, circshift(corners, -1))
        area2 = dot(cross(a - xi, b - xi), normal)
        for (x, wx) in zip(nodes, weights), (y, wy) in zip(nodes, weights)
            t, s = (1 + x) / 2, (1 + y) / 2
            total += wx * wy / 4 * area2 * t * g(xi + t * ((1 - s) * (a - xi) + s * (b - xi)))
        end
    end
    return total
end

@testset "Integrals of a decaying wave over a triangle" begin
    corners = [Vec3(0, 0, 0), Vec3(1, 0.1, 0), Vec3(0.3, 0.9, 0.2)]
    normal = normalize(cross(corners[2] - corners[1], corners[3] - corners[1]))
    inside = sum(corners) / 3 + 0.15 * (corners[1] - corners[3])
    beside = 0.6 * (corners[1] + corners[2]) - 0.2 * corners[3]
    for k in (1.5 - 1.0im, 4.0 - 9.0im), xi in (inside, beside), h in (0.0, 0.4, -0.4)
        P = xi + h * normal
        wave(r) = cis(-k * norm(P - r)) / norm(P - r)
        potential, moment, height =
            DiffMoM._decaying_source_integrals(P, corners..., k)
        @test height ≈ h * normal atol=1e-15
        @test potential ≈ singular_integral(wave, xi, corners, normal) rtol=1e-5
        expected = [singular_integral(r -> (r - xi)[i] * wave(r), xi, corners, normal) for i in 1:3]
        @test norm(moment - expected) < 1e-5 * abs(potential)

        # The same integrals with the factor 1/4π, the second one about P itself
        integrals(r) = DiffMoM._triangle_wave_integrals_3d(r, Tuple(corners), normal, k)
        potential_P, moment_P, gradient = integrals(P)
        @test 4pi * potential_P ≈ potential rtol=1e-4
        @test norm(4pi * moment_P + h * potential * normal - expected) < 1e-4 * abs(potential)
        for direction in (corners[2] - corners[1], corners[3] - corners[1], h * normal)
            step = 1e-3 * direction
            difference = integrals(P + step)[1] - integrals(P - step)[1]
            @test abs(dot(2step, gradient) - difference) < 1e-5 * abs(potential_P)
        end
    end
end

# The matrix of such an equation is the identity plus the matrix of a smoothing
# operator. Its condition number stays small on a finer mesh and at low frequency.
# That of the PMCHWT equations grows by a factor of three to seven between the two
# meshes, and GMRES needs 90 to 150 iterations on the finer one.
@testset "The Müller equations are of the second kind" begin
    grid = make_sph_grid(6, 8)
    meshes = sphere.((2, 4))
    # Permittivity, permeability, size, and the error limit on the finer mesh
    for (eps_r, mu_r, k, limit) in ((4.0 + 0im, 1.0 + 0im, 1.0, 0.01),
                                    (4.0 + 0im, 1.0 + 0im, 0.01, 0.01),
                                    (2.5 - 0.5im, 2.0 + 0im, 1.0, 0.01),
                                    (1.0 - 1e3im, 1.0 + 0im, 1.0, 0.05))
        wave = make_plane_wave(Vec3(0, 0, k), 1.0, Vec3(1, 0, 0))
        exact = [mie_bistatic_rcs_dielectric(
                     k, 1.0, Vec3(0, 0, 1), Vec3(1, 0, 0), Vec3(grid.rhat[:, q]), eps_r; mu_r)
                 for q in eachindex(grid.w)]
        conditions, iterations, errors = map(1:3) do quantity
            map(meshes) do mesh
                rwg = closed_rwg(mesh)
                result = solve_dielectric_sie_3d(
                    mesh, rwg, k, eps_r, wave; mur_in=mu_r, formulation=:muller,
                    solver=quantity == 2 ? :gmres : :direct)
                quantity == 2 && return result.stats.niter
                unit = Diagonal([ones(rwg.nedges); fill(376.73, rwg.nedges)])
                quantity == 1 && return cond(unit * result.A * unit)
                far = farfield_dielectric_sie_3d(mesh, rwg, result, grid)
                maximum(abs, 4pi .* vec(sum(abs2, far; dims=1)) .- exact) / maximum(exact)
            end
        end
        @test conditions[2] < 2 * conditions[1]
        @test iterations[2] < 30
        @test errors[2] < limit
        @test errors[2] < errors[1] / 1.8
    end
end

# Extinction and absorption cross section and amplitudes of the Mie series.
function mie_reference(k, eps_r)
    nodes, weights = DiffMoM.gauss_legendre(24)
    amplitudes = [mie_s1s2_dielectric(k, x, eps_r) for x in nodes]
    scattering = 2pi / k^2 * sum(weights .* [(abs2(a) + abs2(b)) / 2 for (a, b) in amplitudes])
    forward, _ = mie_s1s2_dielectric(k, 1.0, eps_r)
    extinction = 4pi / k^2 * abs(real(forward))
    return extinction, extinction - scattering
end

@testset "The skin depth may be much smaller than a triangle" begin
    k = 1.0
    mesh = sphere(2)
    rwg = closed_rwg(mesh)
    wave = make_plane_wave(Vec3(0, 0, k), 1.0, Vec3(1, 0, 0))
    ahead = SphGrid([0.0; 0.0; 1.0;;], [0.0], [0.0], [1.0])
    for eps_r in (1.0 - 1e3im, 1.0 - 1e5im)
        result = solve_dielectric_sie_3d(mesh, rwg, k, eps_r, wave)
        extinction, absorption = mie_reference(k, eps_r)
        far = farfield_dielectric_sie_3d(mesh, rwg, result, ahead)
        @test 4pi / k * abs(imag(far[1, 1])) ≈ extinction rtol=0.01
        power = absorbed_power_dielectric_sie_3d(mesh, rwg, result)
        @test 2 * 376.730313668 * power ≈ absorption rtol=0.08
    end
end

end # module DielectricSolverTests
