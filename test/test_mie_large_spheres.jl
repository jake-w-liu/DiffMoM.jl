module LargeMieSpheres

using DiffMoM, LinearAlgebra, Test

const X = 900.0                 # the extended sums reach up to about 830

# Gauss-Legendre rule that integrates the scattered power of all orders exactly.
const NODES, WEIGHTS = let count = ceil(Int, X + 4.05cbrt(X) + 12),
        F = eigen(SymTridiagonal(zeros(count), [i / sqrt(4i^2 - 1) for i in 1:count-1]))
    F.values, 2 .* F.vectors[1, :] .^ 2
end

amplitudes(cosine, eps_r, mu_r) = mie_s1s2_dielectric(X, cosine, eps_r; mu_r=mu_r)

@testset "Large dielectric spheres" begin
    # A lossless sphere scatters the power that the optical theorem takes from the
    # forward direction. The series of a weak sphere cancels in many directions.
    for (eps_r, mu_r) in ((1.001, 1.0), (1 + 1e-6, 1.0), (4.0, 4.0))
        values = [amplitudes(cosine, eps_r, mu_r) for cosine in NODES]
        scattered = sum(WEIGHTS .* (abs2.(first.(values)) .+ abs2.(last.(values)))) / X^2
        extinction = 4abs(real(amplitudes(1.0, eps_r, mu_r)[1])) / X^2
        @test scattered ≈ extinction rtol=1e-9
    end
    # A sphere with eps_r = mu_r sends nothing back to the source.
    @test maximum(abs, amplitudes(-1.0, 4.0, 4.0)) < 1e-9 * abs(amplitudes(1.0, 4.0, 4.0)[1])
    z = Vec3(0, 0, 1)
    @test mie_bistatic_rcs_dielectric(X, 1.0, z, Vec3(1, 0, 0), -z, 4.0; mu_r=4.0) < 1e-18
    # Coefficients that have lost most of their digits are refused.
    @test_throws ArgumentError amplitudes(0.3, 1 + 1e-12, 1.0)
end

end
