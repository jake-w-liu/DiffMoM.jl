module NearSourceTests

using DiffMoM, LinearAlgebra, StaticArrays, Test

const C0 = 299792458.0
const K = 2π    # wavelength 1 m
const OMEGA = K * C0
const MU0 = 4π * 1e-7

dipole(position, moment; type=:electric) =
    make_dipole(position, CVec3(moment), Vec3(1, 0, 0), type, C0)
wire(foot; axis=Vec3(0, 0, 1)) =
    make_monopole(foot, axis, 0.25, 1.0, C0; include_image=false)

# Gauss-Legendre rule with 12 points on [-1, 1].
const NODES, WEIGHTS = let F = eigen(SymTridiagonal(
        zeros(12), [i / sqrt(4i^2 - 1) for i in 1:11]))
    F.values, 2 .* F.vectors[1, :] .^ 2
end

# Reciprocity: the sum of I_n v_n is minus the reaction of the current sheet on the
# source. The field of the sheet at the source comes from the near-field functions,
# which integrate over the triangles in closed form.
function reaction(source::DipoleExcitation, E, H)
    source.type === :electric &&
        return -im * OMEGA * sum(source.moment .* E(source.position))
    return im * OMEGA * MU0 * sum(source.moment .* H(source.position))
end

function reaction(source::MonopoleExcitation, E, H)
    current(z) = -2im * π * source.amplitude / 376.730313668 *
                 sin(K * (source.height - z))
    ends = [0.0; source.height * 2.0 .^ (-12:0)]
    return -sum(zip(ends, Iterators.drop(ends, 1))) do (low, high)
        z = (low + high) / 2 .+ (high - low) / 2 .* NODES
        (high - low) / 2 * sum(WEIGHTS .* current.(z) .*
            [sum(source.axis .* E(source.position + s * source.axis)) for s in z])
    end
end

@testset "Sources at any distance from the metal obey reciprocity" begin
    mesh = make_rect_plate(0.4, 0.4, 4, 4)
    rwg = build_rwg(mesh)
    I = [cis(n^2) for n in 1:rwg.nedges]
    E(r) = compute_nearfield(mesh, rwg, I, [r], K; quad_order=7)[:, 1]
    H(r) = compute_nearfield_h(mesh, rwg, I, [r], K; quad_order=7)[:, 1]
    # Above the inside of a triangle, a vertex and an edge
    for foot in (Vec3(0.013, 0.027, 0), Vec3(0, 0, 0), Vec3(0.05, 0, 0)),
            height in (0.3, 0.02, 0.0005, 0.0)
        position = foot + Vec3(0, 0, height)
        dipoles = (dipole(position, (0.3 + 0.1im, -0.7, 0.5im)),
                   dipole(position, (0.6, -0.5im, 0.6); type=:magnetic))
        for source in (wire(position), (height > 0 ? dipoles : ())...)
            reference = reaction(source, E, H)
            for (quad_order, tolerance) in ((3, 1e-2), (7, 1e-3))
                v = assemble_excitation(mesh, rwg, source; quad_order)
                @test transpose(I) * v ≈ reference rtol=tolerance
            end
        end
    end
    # A wire that continues the plate from its edge
    beside = wire(Vec3(0.2, 0.05, 0); axis=Vec3(1, 0, 0))
    @test transpose(I) * assemble_excitation(mesh, rwg, beside; quad_order=7) ≈
        reaction(beside, E, H) rtol=1e-3
end

@testset "A distant source keeps the rule of the caller" begin
    mesh = make_rect_plate(0.4, 0.4, 2, 2)
    rwg = build_rwg(mesh)
    source = dipole(Vec3(0.1, 0, 0.8), (1, 0, 0))
    points, weights = tri_quad_rule(3)
    direct = map(1:rwg.nedges) do n
        -sum(basis_triangles(rwg, n)) do t
            2 * triangle_area(mesh, t) * sum(zip(tri_quad_points(mesh, t, points), weights)) do (r, w)
                w * dot(eval_rwg(rwg, n, r, t), DiffMoM.dipole_incident_field(r, source))
            end
        end
    end
    @test assemble_excitation(mesh, rwg, source; quad_order=3) ≈ direct rtol=1e-14
end

@testset "A source on the metal is an error" begin
    mesh = make_rect_plate(0.4, 0.4, 2, 2)
    rwg = build_rwg(mesh)
    for position in (Vec3(0.03, 0.05, 0), Vec3(0, 0, 0), Vec3(0.2, 0.1, 0))
        @test_throws "lies on the metal" assemble_excitation(mesh, rwg, dipole(position, (1, 0, 0)))
        @test_throws "lies on the metal" assemble_excitation(
            mesh, rwg, make_loop(position, Vec3(1, 0, 0), 1e-3, 1.0, C0))
    end
    @test_throws "lies on the metal" assemble_excitation(
        mesh, rwg, wire(Vec3(-0.1, 0.03, 0); axis=Vec3(1, 0, 0)))
    beside = dipole(Vec3(0.21, 0.1, 0), (1, 0, 0))
    @test all(isfinite, assemble_excitation(mesh, rwg, beside))
end

@testset "The magnetic field of near sources" begin
    # A dipole close to one face of an octahedron
    xyz = 0.2 .* Float64[1 -1 0 0 0 0; 0 0 1 -1 0 0; 0 0 0 0 1 -1]
    tri = [1 3 2 4 3 2 4 1; 3 2 4 1 1 3 2 4; 5 5 5 5 6 6 6 6]
    mesh = TriMesh(xyz, tri)
    rwg = build_rwg(mesh)
    normal = normalize(Vec3(1, 1, 1))
    sources = [dipole(0.15 * normal, (1, 0.2im, 0)),
               dipole(0.15 * normal, (1, 0.2im, 0); type=:magnetic)]
    both = make_multi_excitation(sources, [1.0, 2.0im])
    # Sum over 32 × 32 equal parts of every face
    parts = 32
    points, weights = tri_quad_rule(7)
    reference = zeros(ComplexF64, rwg.nedges)
    for n in 1:rwg.nedges, t in basis_triangles(rwg, n)
        a, b, c = (Vec3(mesh.xyz[:, vertex]) for vertex in mesh.tri[:, t])
        outward = normalize(cross(b - a, c - a))
        for i in 0:(parts - 1), j in 0:(parts - 1 - i), flip in (false, true)
            flip && i + j == parts - 1 && continue
            for (ξ, w) in zip(points, weights)
                u, v = flip ? (i + 1 - ξ[1], j + 1 - ξ[2]) : (i + ξ[1], j + ξ[2])
                r = a + u / parts * (b - a) + v / parts * (c - a)
                reference[n] -= 2w * triangle_area(mesh, t) / parts^2 * dot(
                    eval_rwg(rwg, n, r, t), cross(outward, incident_magnetic_field(both, r)))
            end
        end
    end
    v = assemble_excitation(mesh, rwg, both; formulation=:mfie, quad_order=7)
    @test v ≈ reference rtol=1e-4
end

@testset "Weights beyond the ordinary range use the same points" begin
    mesh = make_rect_plate(0.2, 0.1, 1, 1)
    rwg = build_rwg(mesh)
    small, large = 1e-250, 1e250
    position = Vec3(0.01, 0.02, 0.05)
    for (source, scaled) in (
            (dipole(position, (1, 0, 0)), dipole(position, (small, 0, 0))),
            (wire(position), make_monopole(
                position, Vec3(0, 0, 1), 0.25, small, C0; include_image=false)))
        v = assemble_excitation(mesh, rwg, source)
        @test assemble_excitation(
            mesh, rwg, make_multi_excitation([scaled], [large])) ≈ v rtol=1e-10
    end
end

@testset "The limits count the points close to a source" begin
    mesh = make_rect_plate(0.4, 0.4, 2, 2)
    rwg = build_rwg(mesh)
    near, far = (dipole(Vec3(0.03, 0.05, z), (1, 0, 0)) for z in (0.001, 2.0))
    terms = 2 * rwg.nedges * 3
    @test size(assemble_multiple_excitations(mesh, rwg, [far]; max_terms=terms)) ==
        (rwg.nedges, 1)
    @test_throws "max_terms" assemble_multiple_excitations(mesh, rwg, [near]; max_terms=terms)
    @test assemble_multiple_excitations(mesh, rwg, [near])[:, 1] ==
        assemble_excitation(mesh, rwg, near)
end

end
