module UnequalTriangles
using Test, LinearAlgebra, Random, DiffMoM

# A rectangle with these grid lines. Neighboring cells have different diagonals.
function graded_mesh(xs, ys)
    nx = length(xs)
    node(i, j) = (j - 1) * nx + i
    triangles = Vector{Int}[]
    for i in 1:nx-1, j in 1:length(ys)-1
        a, b, c, d = node(i, j), node(i + 1, j), node(i + 1, j + 1), node(i, j + 1)
        append!(triangles, isodd(i + j) ? [[a, b, d], [b, c, d]] : [[a, b, c], [a, c, d]])
    end
    return TriMesh(reduce(hcat, [[x, y, 0.0] for y in ys for x in xs]), reduce(hcat, triangles))
end

function entry(Z, rwg, mesh, first_edge, second_edge)
    number(edge) = findfirst(1:rwg.nedges) do n
        points = [mesh.xyz[1:2, v] for v in rwg.evert[:, n]]
        all(p -> any(q -> q ≈ collect(p), points), edge)
    end
    return Z[number(first_edge), number(second_edge)]
end

# The reference values come from an adaptive integration in both orders. The
# old rule put its points on the triangle with the smaller number. It gave 0.977
# instead of 0.440 at the size ratio 100.
@testset "A large triangle next to a small one" begin
    for (ratio, reference, tolerance) in ((10, 6.528879, 0.015), (100, 0.439918, 0.05))
        s = 1 / ratio
        mesh = graded_mesh([-1.0, 0.0, s, 3s, 1.0], [0.0, s, 3s, 1.0])
        rwg = build_rwg(mesh)
        Z = assemble_Z_efie(mesh, rwg, 1.0)
        # Diagonal of the flat cell at the left end, and the shared short edge.
        value = entry(Z, rwg, mesh, ((-1.0, 0.0), (0.0, s)), ((0.0, 0.0), (0.0, s)))
        @test abs(imag(value)) ≈ reference rtol=tolerance
        @test Z == transpose(Z)
        fine = assemble_Z_efie(mesh, rwg, 1.0; quad_order=112)
        scale = sqrt.(abs.(diag(fine)))
        @test maximum(abs.(Z - fine) ./ (scale * scale')) < 1e-2
    end
end

# The closed form would need extended precision there, which takes 1 ms for each point.
@testset "Points far from a small triangle" begin
    rng = Xoshiro(7)
    error = 0.0
    for trial in 1:300
        a, b, c = (randn(rng, Vec3) for _ in 1:3)
        trial % 3 == 0 && (c = (a + b) / 2 + 1e-2 * (c - a))
        side = max(maximum(abs, b - a), maximum(abs, c - a))
        point = a + side * 10^(1.5 + 4rand(rng)) * normalize(randn(rng, Vec3))
        far = DiffMoM._far_static_integrals(point, a, b, c)
        potential = DiffMoM._analytical_integral_1overR_big(point, a, b, c)
        gradient = DiffMoM._grad_analytical_integral_1overR_big(point, a, b, c)
        error = max(error, abs(far.potential / potential - 1),
                    norm(far.gradient - gradient) / norm(gradient))
        @test analytical_integral_1overR(point, a, b, c) == far.potential
        @test grad_analytical_integral_1overR(point, a, b, c) == far.gradient
    end
    @test error < 1e-12
    a, b, c, point = Vec3(0, 0, 0), Vec3(1, 0, 0.2), Vec3(0, 1, 0.1), Vec3(30, 20, 10)
    @test (@allocated grad_analytical_integral_1overR(point, a, b, c)) == 0
end

@testset "Coincident plates are reported" begin
    plate = make_rect_plate(1.0, 1.0, 3, 3)
    double = TriMesh(hcat(plate.xyz, plate.xyz), hcat(plate.tri, plate.tri .+ nvertices(plate)))
    @test_logs (:warn, r"touch another triangle") match_mode=:any build_rwg(double)
    @test mesh_quality_report(double).n_unconnected_edges == 24
end

end
