using Test
using DiffMoM
using LinearAlgebra
using SparseArrays

@testset "Density filtering is invariant to weight units" begin
    for weight in (1e-320, 1e-200, 1.0, 1e200, 1e308)
        weights = sparse(reshape([weight], 1, 1))
        for input in ([0.3], [2.0], [1e-100], [1e100], [0.3 + 0.7im])
            @test apply_filter(weights, [weight], input) ≈ input rtol=8eps(Float64)
            @test apply_filter_transpose(weights, [weight], input) ≈ input rtol=8eps(Float64)
        end
    end

    weights = sparse([1.0 2.0; 3.0 1.0])
    sums = [3.0, 4.0]
    density = [0.3, 0.8]
    gradient = [0.7, -0.2]
    for scale in (1e-300, 1e300)
        scaled = scale * weights
        scaled_sums = scale * sums
        forward = apply_filter(scaled, scaled_sums, density)
        reverse = apply_filter_transpose(scaled, scaled_sums, gradient)
        @test forward ≈ apply_filter(weights, sums, density) rtol=8eps(Float64)
        @test reverse ≈ apply_filter_transpose(weights, sums, gradient) rtol=8eps(Float64)
        @test dot(gradient, forward) ≈ dot(reverse, density) rtol=8eps(Float64)
    end

    weights32 = sparse(reshape(Float32[1e-30], 1, 1))
    @test apply_filter(weights32, Float32[1e-30], Float32[1e-30]) ≈ Float32[1e-30]
    @test apply_filter_transpose(weights32, Float32[1e-30], Float32[1e30]) ≈ Float32[1e30]

    @test_throws OverflowError apply_filter(sparse(reshape([1e308], 1, 1)), [1.0], [2.0])
    @test_throws OverflowError apply_filter_transpose(sparse(reshape([1e308], 1, 1)), [1.0], [2.0])
end

@testset "Projection matches its formula outside the density interval" begin
    inputs = [-0.1, 0.0, 0.3, 1.0, 1.1]
    for beta in (1.0, 4.0), eta in (0.0, 0.5, 1.0)
        reference = Float64.(heaviside_project(BigFloat.(inputs), BigFloat(beta), BigFloat(eta)))
        @test heaviside_project(inputs, beta, eta) ≈ reference rtol=1e-13 atol=1e-15
        for value in (-0.1, 1.1)
            numerical = fd_grad(theta -> only(heaviside_project(theta, beta, eta)),
                                [value], 1; h=1e-5)
            @test only(heaviside_derivative([value], beta, eta)) ≈ numerical rtol=1e-7
        end
    end
end

# A sharp edge at x = 0 between cells of width 0.0125 on the left and 0.05 on the
# right. Without the triangle areas, the filter counted triangles and leaned
# towards the fine side.
@testset "The filtered density is an average over the surface" begin
    xs = [range(-0.5, 0.0; length=41); range(0.05, 0.5; length=10)]
    ys = range(-0.5, 0.5; length=21)
    vertex(i, j) = i + (j - 1) * length(xs)
    coordinates = reduce(hcat, [[x, y, 0.0] for y in ys for x in xs])
    triangles = reduce(hcat, [
        [vertex(i, j) vertex(i + 1, j + 1); vertex(i + 1, j) vertex(i, j + 1); vertex(i + 1, j + 1) vertex(i, j)]
        for j in 1:length(ys)-1 for i in 1:length(xs)-1])
    mesh = TriMesh(coordinates, triangles)
    centers = [triangle_center(mesh, t) for t in 1:ntriangles(mesh)]
    density = [Float64(center[1] < 0) for center in centers]
    radius = 0.25
    # Share of a cone of this radius beyond a line at the given distance.
    function share(distance)
        cosine = distance / radius
        tangent = sqrt(1 / cosine^2 - 1)
        cap = acos(cosine) / 3 - cosine^2 * tangent +
              cosine^3 / 3 * (tangent / cosine + log(1 / cosine + tangent))
        return 3 * cap / pi
    end
    W, w_sum = build_filter_weights(mesh, radius)
    filtered = apply_filter(W, w_sum, density)
    inside = [t for (t, center) in enumerate(centers) if maximum(abs, center) < 0.25]
    expected = [x < 0 ? 1 - share(-x) : share(x) for (x, _, _) in centers[inside]]
    @test maximum(abs, filtered[inside] - expected) < 0.02
    @test apply_filter(W, w_sum, ones(length(centers))) ≈ ones(length(centers))
    gradient = sin.(1:length(centers))
    @test dot(gradient, filtered) ≈ dot(apply_filter_transpose(W, w_sum, gradient), density)
end

# A vector of length one used to spread over all triangles.
@testset "The density chain rule checks the vector lengths" begin
    W, w_sum = build_filter_weights(make_rect_plate(1.0, 1.0, 2, 2), 0.6)
    gradient, density = ones(8), fill(0.4, 8)
    @test length(gradient_chain_rule(gradient, density, W, w_sum, 4.0)) == 8
    @test_throws DimensionMismatch gradient_chain_rule(gradient, density[1:1], W, w_sum, 4.0)
    @test_throws DimensionMismatch gradient_chain_rule(gradient[1:1], density, W, w_sum, 4.0)
end
