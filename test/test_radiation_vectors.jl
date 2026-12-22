module RadiationVectorTests
using DiffMoM, LinearAlgebra, Random, Test

const ETA = 376.730313668

# The radiation integral of one basis function, sample by sample.
function direct_radiation_vector(mesh, rwg, basis, direction, k, quad_order)
    xi, weights = tri_quad_rule(quad_order)
    integral = zero(CVec3)
    for triangle in (rwg.tplus[basis], rwg.tminus[basis])
        points = tri_quad_points(mesh, triangle, xi)
        for q in eachindex(weights)
            integral += 2 * triangle_area(mesh, triangle) * weights[q] *
                exp(im * k * dot(direction, points[q])) *
                eval_rwg(rwg, basis, points[q], triangle)
        end
    end
    return im * k * ETA / 4π * cross(direction, cross(direction, integral))
end

function random_directions(rng, count)
    theta, phi = π * rand(rng, count), 2π * rand(rng, count)
    rhat = permutedims([sin.(theta) .* cos.(phi) sin.(theta) .* sin.(phi) cos.(theta)])
    return SphGrid(rhat, theta, phi, fill(4π / count, count))
end

@testset "Radiation vectors" begin
    rng = MersenneTwister(2718)
    # A bent plate away from the origin, so that no two triangles are alike.
    plate = make_rect_plate(0.9, 0.7, 4, 3)
    bent = TriMesh(mapslices(plate.xyz; dims=1) do p
        [p[1] + 0.3, p[2] - 0.1p[1], 0.4 + 0.5p[1]^2 - 0.3p[2]]
    end, plate.tri)
    rwg = build_rwg(bent)

    @testset "They are the sums over all samples" begin
        # The numbers of directions leave the last block full or short.
        for count in (1, 32, 45), k in (2π, 3.0 - 0.4im), quad_order in (1, 3, 7)
            grid = random_directions(rng, count)
            radiation = radiation_vectors(bent, rwg, grid, k; quad_order, eta0=ETA)
            direct = similar(radiation)
            for n in 1:rwg.nedges, q in 1:count
                direct[3q-2:3q, n] = direct_radiation_vector(
                    bent, rwg, n, Vec3(grid.rhat[:, q]), k, quad_order)
            end
            @test radiation ≈ direct rtol=1e-13
        end
    end

    @testset "The work estimate covers what is allocated" begin
        grid = make_sph_grid(12, 24)
        flat = build_rwg(plate)
        used() = @allocated radiation_vectors(plate, flat, grid, 2π; quad_order=7)
        used()
        output = sizeof(ComplexF64) * 3 * length(grid.w) * flat.nedges
        estimate = DiffMoM._radiation_vectors_work_bytes(
            ntriangles(plate), length(tri_quad_rule(7)[2]), length(grid.w), output)
        # Array headers and the start of the threads come on top.
        @test output < used() < estimate + 20_000 * Threads.nthreads()
    end
end

end
