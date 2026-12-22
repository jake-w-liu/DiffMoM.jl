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

end # module DielectricSolverTests
