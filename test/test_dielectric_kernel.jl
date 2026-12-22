# The magnetic-field operator of the dielectric equations on touching and close
# triangles, and the direction of its normals.

module DielectricKernelTests

using Test
using LinearAlgebra
using DiffMoM

const D = DiffMoM

# Box with outward triangles. Every face is a grid of squares or rectangles.
function box(size, cells)
    points = Dict{NTuple{3,Int},Int}()
    xyz = Vector{Float64}[]
    index(p) = get!(points, p) do
        push!(xyz, collect(p ./ cells .* size))
        length(xyz)
    end
    triangles = NTuple{3,Int}[]
    for axis in 1:3, side in (0, 1)
        u, v = mod1(axis + 1, 3), mod1(axis + 2, 3)
        for i in 0:(cells[u] - 1), j in 0:(cells[v] - 1)
            corner(a, b) = index(ntuple(c -> c == axis ? side * cells[axis] :
                                             c == u ? i + a : j + b, 3))
            a, b, c, d = corner(0, 0), corner(1, 0), corner(1, 1), corner(0, 1)
            faces = side == 1 ? ((a, b, c), (a, c, d)) : ((a, c, b), (a, d, c))
            append!(triangles, faces)
        end
    end
    return TriMesh(reduce(hcat, xyz), [t[i] for i in 1:3, t in triangles])
end

closed_rwg(mesh) = build_rwg(mesh; allow_boundary=false, require_closed=true)
inward(mesh) = TriMesh(copy(mesh.xyz), mesh.tri[[1, 3, 2], :])
together(a, b) = TriMesh(hcat(a.xyz, b.xyz), hcat(a.tri, b.tri .+ size(a.xyz, 2)))

# Gauss rule on [0, 1].
function gauss(n)
    x, V = eigen(SymTridiagonal(zeros(n), [i / sqrt(4i^2 - 1) for i in 1:(n - 1)]))
    return (x .+ 1) ./ 2, V[1, :] .^ 2
end

# Integral of g over a triangle whose integrand is singular at an edge or at a
# vertex of it. The points crowd towards every edge, so the rule needs no
# information about the other triangle.
function edge_graded(g, a, b, c, n)
    u, w = gauss(n)
    total = zero(g((a + b + c) / 3))
    centre = (a + b + c) / 3
    for (p, q) in ((a, b), (b, c), (c, a))
        area = norm(cross(p - centre, q - centre))
        for i in 1:n, j in 1:n
            # distance from the edge ~ y³, position along it graded at both ends
            y = u[i]^3
            s = u[j]^3 * (10 - 15u[j] + 6u[j]^2)
            weight = w[i] * 3u[i]^2 * w[j] * 30u[j]^2 * (1 - u[j])^2
            r = (1 - y) * ((1 - s) * p + s * q) + y * centre
            total += weight * (1 - y) * area * g(r)
        end
    end
    return total
end

# <f_m, ∫ ∇G × f_n dS'> for one pair of triangles. The inner integral is the
# product rule on a source triangle that is divided until its parts are small
# compared with their distance from the observation point.
function source_integral(r, a, b, c, p, k, depth)
    centre = (a + b + c) / 3
    diameter = max(norm(b - a), norm(c - b), norm(a - c))
    if depth > 0 && norm(r - centre) < 3diameter
        ab, bc, ca = (a + b) / 2, (b + c) / 2, (c + a) / 2
        return source_integral(r, a, ab, ca, p, k, depth - 1) +
               source_integral(r, b, bc, ab, p, k, depth - 1) +
               source_integral(r, c, ca, bc, p, k, depth - 1) +
               source_integral(r, ab, bc, ca, p, k, depth - 1)
    end
    points, weights = tri_quad_rule(7)
    total = zero(CVec3)
    for q in eachindex(weights)
        s = a + points[q][1] * (b - a) + points[q][2] * (c - a)
        R = r - s
        d = norm(R)
        gradient = -(1 + im * k * d) * cis(-k * d) / (4pi * d^3) * R
        total += weights[q] * cross(gradient, CVec3(s - p))
    end
    return total * norm(cross(b - a, c - a))
end

@testset "Magnetic-field operator of the dielectric equations" begin
    @testset "Touching triangles agree with adaptive integration" begin
        mesh = box((1.0, 1.0, 1.0), (1, 1, 1))
        rwg = closed_rwg(mesh)
        k = 1.5
        cache = D._build_magnetic_cache(mesh, rwg, complex(k))
        vertex(i, t) = Vec3(mesh.xyz[:, mesh.tri[i, t]]...)
        shared(t, s) = length(intersect(mesh.tri[:, t], mesh.tri[:, s]))
        for contact in (1, 2)
            tm, tn = first((t, s) for t in 1:12, s in 1:12 if t < s &&
                shared(t, s) == contact &&
                abs(dot(triangle_normal(mesh, t), triangle_normal(mesh, s))) < 0.5)
            block = D._magnetic_pair_block_3d(cache, tm, tn)
            # One entry of the block suffices: basis functions of vertices 1.
            m, n = cache.tri_bases[1, tm], cache.tri_bases[1, tn]
            a, b, c = vertex(1, tn), vertex(2, tn), vertex(3, tn)
            free(e, t) = first(v for v in mesh.tri[:, t]
                               if v != rwg.evert[1, e] && v != rwg.evert[2, e])
            pn = Vec3(mesh.xyz[:, free(n, tn)]...)
            test(r) = D.eval_rwg(rwg, m, r, tm)
            scale = dot(D.eval_rwg(rwg, n, a + 0.3(b - a) + 0.3(c - a), tn),
                        a + 0.3(b - a) + 0.3(c - a) - pn) /
                    norm(a + 0.3(b - a) + 0.3(c - a) - pn)^2
            reference = edge_graded(vertex(1, tm), vertex(2, tm), vertex(3, tm), 8) do r
                scale * dot(test(r), source_integral(r, a, b, c, pn, k, 9))
            end
            @test abs(block[1, 1] - reference) < 2e-4 * maximum(abs, block)
        end
    end

    @testset "The matrix is symmetric and equals its matrix-free form" begin
        for mesh in (box((1.0, 1.0, 1.0), (2, 2, 2)), box((1.0, 1.0, 0.05), (3, 3, 1)))
            rwg = closed_rwg(mesh)
            for k in (0.0, 1.5, 1.2 - 0.3im)
                K = assemble_magnetic_field_operator_3d(mesh, rwg, k)
                @test K == transpose(K)
                operator = matrixfree_magnetic_field_operator_3d(mesh, rwg, k)
                @test norm(Matrix(operator) - K) < 1e-13 * norm(K)
                x = [cis(0.7n) for n in 1:rwg.nedges]
                @test norm(operator * x - K * x) < 1e-13 * norm(K * x)
            end
        end
    end

    @testset "The default rules are accurate on a cube and on a thin plate" begin
        for (mesh, limit) in ((box((1.0, 1.0, 1.0), (2, 2, 2)), 2e-3),
                              (box((1.0, 1.0, 0.05), (3, 3, 1)), 2e-3))
            rwg = closed_rwg(mesh)
            K = assemble_magnetic_field_operator_3d(mesh, rwg, 1.5)
            fine = assemble_magnetic_field_operator_3d(
                mesh, rwg, 1.5; quad_order=28, singular_quad_order=28)
            @test opnorm(K - fine) < limit * opnorm(fine)
        end
    end
end

@testset "The direction of the triangles does not matter" begin
    k = 1.2
    grid = make_sph_grid(6, 8)
    wave = make_plane_wave(Vec3(0, 0, -k), 1.0, Vec3(1, 0, 0))
    solve(mesh, form, eps) = begin
        rwg = closed_rwg(mesh)
        result = solve_dielectric_sie_3d(mesh, rwg, k, eps, wave; formulation=form)
        field = farfield_dielectric_sie_3d(mesh, rwg, result, grid)
        (field, absorbed_power_dielectric_sie_3d(mesh, rwg, result))
    end
    cube = box((1.0, 1.0, 1.0), (2, 2, 2))
    shell_hole = let hole = box((0.4, 0.4, 0.4), (1, 1, 1))
        TriMesh(hole.xyz .+ 0.3, hole.tri)
    end
    for form in (:pmchwt, :muller), eps in (2.5 + 0im, 2.5 - 0.3im)
        field, power = solve(cube, form, eps)
        turned_field, turned_power = solve(inward(cube), form, eps)
        @test norm(turned_field - field) < 1e-10 * norm(field)
        @test abs(turned_power - power) <= 1e-10 * abs(power) + 1e-14
        eps == 2.5 - 0.3im && @test power > 0
    end
    # A surface inside another one is a cavity filled with the outer medium.
    # Its close triangles are integrated in an order that depends on the winding,
    # so the results differ by the small error of that rule.
    fields = [solve(together(a, b), :muller, 2.5 - 0.3im)
              for a in (cube, inward(cube)), b in (shell_hole, inward(shell_hole))]
    for (field, power) in fields
        @test norm(field - fields[1][1]) < 1e-4 * norm(fields[1][1])
        @test power ≈ fields[1][2] rtol=1e-4
    end
    reference, _ = solve(together(cube, shell_hole), :pmchwt, 2.5 - 0.3im)
    @test norm(fields[1][1] - reference) < 0.1 * norm(reference)

    normals(mesh) = D._dielectric_outward_normals_3d(mesh, closed_rwg(mesh))
    centre = Vec3(0.5, 0.5, 0.5)
    outside(mesh, t) = dot(normals(mesh)[t], triangle_center(mesh, t) - centre) > 0
    nested = together(inward(cube), shell_hole)
    @test all(t -> outside(nested, t), 1:ntriangles(cube))
    @test !any(t -> outside(nested, t), (ntriangles(cube) + 1):ntriangles(nested))
    # Two bodies side by side both point outwards.
    pair = together(cube, TriMesh(shell_hole.xyz .+ 2.0, shell_hole.tri))
    pair_normals = normals(pair)
    first_of_second = ntriangles(cube) + 1
    @test all(first_of_second:ntriangles(pair)) do t
        dot(pair_normals[t], triangle_center(pair, t) - (centre .+ 2.0)) > 0
    end
end

end # module DielectricKernelTests
