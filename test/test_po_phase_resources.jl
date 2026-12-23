module POPhaseResourceTests
using DiffMoM, LinearAlgebra, Test

function phase_integral(k, direction, vertices, area)
    phases = map(vertex -> k * dot(direction, vertex), vertices)
    return area * DiffMoM._triangle_phase_mean(phases..., map(phase -> cis(phase / 2), phases)...)
end

function phase_allocations(k, direction, vertices, area)
    phase_integral(k, direction, vertices, area)
    return @allocated phase_integral(k, direction, vertices, area)
end

@testset "PO phase integrals agree with a quadrature and need no storage" begin
    vertices = (Vec3(-.03, .01, .02), Vec3(.08, .02, .02), Vec3(.01, .09, .02))
    area = norm(cross(vertices[2]-vertices[1], vertices[3]-vertices[1]))/2
    nodes, weights = DiffMoM.gauss_legendre(24)
    permutations = ((1,2,3), (2,3,1), (3,1,2), (1,3,2), (3,2,1), (2,1,3))
    k = 7.0
    for direction in (Vec3(0,0,1), Vec3(1,0,.4), Vec3(.2,-.7,.3))
        # Independent product quadrature on the unit simplex.
        reference = sum(Iterators.product(eachindex(nodes), eachindex(nodes))) do (i, j)
            u, v = (nodes[i]+1)/2, (nodes[j]+1)/2
            point = vertices[1] + u*(vertices[2]-vertices[1]) +
                    (1-u)*v*(vertices[3]-vertices[1])
            (area/2)*weights[i]*weights[j]*(1-u)*exp(im*k*dot(direction,point))
        end
        for permutation in permutations
            ordered = ntuple(i -> vertices[permutation[i]], 3)
            @test phase_integral(k, direction, ordered, area) ≈ reference rtol=1e-13 atol=1e-17
        end
        @test phase_allocations(k, direction, vertices, area) == 0
    end
end

# Many directions are divided among the threads, and few run without them.
@testset "PO directions do not depend on each other" begin
    k = 2pi
    mesh = make_rect_plate(2.0, 2.0, 20, 20)
    incident = k * normalize(Vec3(0.3, 0.2, -1))
    wave = make_plane_wave(incident, 1.0, normalize(cross(incident, Vec3(0.2, 1, 0.1))))
    frequency = 299792458.0
    grid = make_sph_grid(24, 48)
    few = 5:37:length(grid.w)
    part = SphGrid(grid.rhat[:, few], grid.theta[few], grid.phi[few], grid.w[few])
    @test length(grid.w) * ntriangles(mesh) > 100_000 > length(few) * ntriangles(mesh)
    for solve in (solve_po, solve_ptd)
        all_directions = solve(mesh, frequency, wave; grid).E_ff
        @test all_directions[:, few] ≈ solve(mesh, frequency, wave; grid=part).E_ff rtol=1e-14
        @test solve(mesh, frequency, wave; grid).E_ff == all_directions
    end
    # Directions that are no directions stay an ordinary error with threads, too.
    wrong = SphGrid(copy(grid.rhat), grid.theta, grid.phi, grid.w)
    wrong.rhat[:, 7] .= 0
    @test_throws ArgumentError solve_po(mesh, frequency, wave; grid=wrong)
end
end
