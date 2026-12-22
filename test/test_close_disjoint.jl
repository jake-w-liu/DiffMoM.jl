module CloseDisjointPanels
using Test, LinearAlgebra, DiffMoM
const D = DiffMoM
const k = 1.25

function pair(g; dx=0.0, dy=0.0, ratio=1.0)
    a = [0. 1. 0. 0.; 0. 0. 1. 0.; 0. 0. 0. 1.]
    t = [1 1 1 2; 3 2 4 3; 2 4 3 4]
    b = copy(a)
    b[1, :] .= ratio .* a[1, :] .+ dx
    b[2, :] .= ratio .* a[2, :] .+ dy
    b[3, :] .= .-a[3, :] .- g
    m = TriMesh(hcat(a, b), hcat(t, t .+ 4))
    return m, build_rwg(m)
end

function halfjump(c, g, pieces)
    # Gram integral over the exact overlapping footprint, using signed
    # right triangles. On a triangle of leg l the mean squared distance
    # from its centroid is l²/9. The lower source approaches the test
    # triangle from below, giving the negative magnetic half-jump.
    L = zeros(3, 3)
    for i in 1:3, j in 1:3
        a, b = c.tri_bases[i, 1], c.tri_bases[j, 5]
        s, t = c.tri_sides[i, 1], c.tri_sides[j, 5]
        p = c.half_vertex[s, a]
        q = c.half_vertex[t, b] + Vec3(0, 0, g)
        for (sign, x, y, l) in pieces
            center = Vec3(x + l / 3, y + l / 3, 0)
            L[i, j] -= sign * l^2 / 4 * c.half_scale[s, a] * c.half_scale[t, b] *
                       (l^2 / 9 + dot(center - p, center - q))
        end
    end
    return L
end

@testset "Close disjoint panels" begin
    g = 2.0^-26
    full = ((1., 0., 0., 1.),)
    hexagon = (full..., (-1., 0., 0., .5), (-1., .75, 0., .25), (-1., 0., .75, .25))
    for (ratio, dx, dy, pieces) in (
        (1., 0., 0., full), (.5, .125, .125, ((1., .125, .125, .5),)),
        (-1., .75, .75, hexagon), (1., .125, .25, ((1., .125, .25, .625),)),
        (1., 1., 0., ()))
        m, r = pair(g; dx=dx, dy=dy, ratio=ratio)
        c = D._build_mfie_cache(m, r, k)
        @test norm(D._mfie_pair_block(c, 1, 5) - halfjump(c, g, pieces)) < 4e-7
    end
    m, r = pair(g)
    e = D._build_efie_cache(m, r, k)
    @test D._near_panels(e, 1, 5)
    @test D._near_panels(e, 1, 2)
    @test !D._near_panels(D._build_efie_cache(pair(6.)..., k), 1, 5)
    E = assemble_Z_efie(m, r, k)
    M = assemble_Z_mfie(m, r, k)
    @test E == transpose(E)
    # The integral of 1/R over a triangle is bounded by that over a
    # same-area disk centered on the projected observation point.
    radius = sqrt((sqrt(3) / 2) / π)
    bound = 4k * 376.730313668 * (4 + 8 / k^2) * (sqrt(3) / 2) * radius / 2
    @test maximum(abs, E[1:6, 7:12]) < bound
    @test assemble_Z_cfie(m, r, k) ≈ 0.5 .* (E .+ 376.730313668 .* M)
    block = similar(E)
    ids = collect(axes(E, 1))
    D._fill_dense_block_batched!(block, e, ids, ids; max_green_cache_entries=0)
    @test block == E
    centers = D.rwg_centers(m, r)
    @test Matrix(D._nearfield_csc_batched(e, centers, 20.0)) == E
end

@testset "The pieces of a cut triangle cover it exactly once" begin
    # Two parallel sheets and a wall that stands on both. The wall lies in planes
    # along which the triangles of the sheets cut it.
    sheet = make_rect_plate(1.0, 1.0, 4, 4)
    wall = make_rect_plate(1.0, 0.25, 4, 1)
    standing = [1 0 0; 0 0 -1; 0 1 0] * wall.xyz .+ [0, 0.5, 0.125]
    n = size(sheet.xyz, 2)
    body = TriMesh(hcat(sheet.xyz, sheet.xyz .+ [0, 0, 0.25], standing),
                   hcat(sheet.tri, sheet.tri .+ n, wall.tri .+ 2n))
    matrix(mesh) = assemble_Z_efie(mesh, build_rwg(mesh; precheck=false), k)
    reference = matrix(body)
    for i in 1:6
        # After a turn and a shift by many edge lengths the wall is
        # perpendicular only up to the rounding errors of the coordinates.
        s, c = sincos(0.7i)
        u, v = sincos(1.1i)
        turn = [1 0 0; 0 v -u; 0 u v] * [c -s 0; s c 0; 0 0 1]
        mesh = TriMesh(turn * body.xyz .+ 100i * turn[:, 1], body.tri)
        corners = [ntuple(j -> D._mesh_vertex(mesh, mesh.tri[j, t]), 3)
                   for t in 1:ntriangles(mesh)]
        covered = [D._sum_close_panels(0.0, a, corners[t], triangle_normal(mesh, t)) do p, q, center, jac
                       jac / 2
                   end for a in corners, t in eachindex(corners)]
        @test all(area -> isapprox(area, 1 / 32; rtol=1e-10), covered)
        @test norm(matrix(mesh) - reference) < 1e-10 * norm(reference)
    end
end

@testset "Tilted panels and oblique edges keep the correct static jump" begin
    a, b = Vec3(2, 1, 1), Vec3(1, 3, 2)
    p = (a + b) / 4
    n = normalize(cross(a, b))
    z = Vec3(0, 0, 1)
    # The principal value on a face is tangent. A point one ulp
    # above or below the interior sees a signed hemisphere.
    for tri in ((zero(a), a, b), (b, a, zero(a)))
        for side in (-1, 0, 1)
            q = p + side * eps(p[3]) * z
            g = grad_analytical_integral_1overR(q, tri...)
            @test dot(n, g) ≈ -side * 2π atol=2e-14
        end
    end
    # The limiting solid angle at the midpoint of an edge is π.
    for e in (Vec3(7, 2, 0), Vec3(1, 5, 0)), h in (1e-20, -1e-75)
        g = grad_analytical_integral_1overR(e/2 + h*z, zero(e), e, Vec3(-1, 1, 0))
        @test g[3] ≈ -sign(h) * π atol=2e-14
    end
end

# Beside a tilted triangle, in its plane up to rounding, the side of a point is
# uncertain but does not matter. Faces of a turned box consist of such pairs.
@testset "Turned flat faces need no extended precision" begin
    a, b, c = Vec3(.1, .2, .3), Vec3(1., .4, .1), Vec3(.3, 1.2, .7)
    area = norm(cross(b - a, c - a)) / 2
    xi, w = tri_quad_rule(112)
    allocated(p) = @allocated grad_analytical_integral_1overR(p, a, b, c)
    # Sample 64 equal pieces of the triangle, upright and inverted ones.
    pieces = [(sign, (i + (sign < 0)) / 8, (j + (sign < 0)) / 8)
              for sign in (1, -1) for i in 0:7 for j in 0:7 if i + j + (sign < 0) < 8]
    for (u, v) in ((2.5, -.5), (-.9, .4), (1.3, 1.6))
        p = a + u * (b - a) + v * (c - a)
        reference = -sum(pieces) do (sign, x, y)
            sum(eachindex(w)) do q
                r = p - (a + (x + sign * xi[q][1] / 8) * (b - a) +
                             (y + sign * xi[q][2] / 8) * (c - a))
                2area / 64 * w[q] * r / norm(r)^3
            end
        end
        allocated(p)
        @test grad_analytical_integral_1overR(p, a, b, c) ≈ reference rtol=1e-10
        @test allocated(p) == 0
    end
    corners = [Float64(i >> d & 1) for d in 0:2, i in 0:7]
    faces = [1 1 1 1 1 1 5 5 3 3 2 2; 3 4 2 6 5 7 6 8 7 8 4 8; 4 2 6 5 7 3 8 7 8 4 8 6]
    turn = [2. -2. 1.; 1. 2. 2.; -2. -1. 2.] / 3
    straight, turned = TriMesh(corners, faces), TriMesh(turn * corners .+ [.1, .7, -.3], faces)
    matrix(mesh) = assemble_Z_mfie(mesh, build_rwg(mesh), k)
    matrix(turned)
    @test matrix(turned) ≈ matrix(straight) rtol=1e-12
    @test (@allocated matrix(turned)) < 2 * (@allocated matrix(straight))
end

@testset "A thin panel gives the same potential under cyclic reordering" begin
    # Divide by the short leg e and integrate in y first. As e tends
    # to zero, the remaining integral is ∫(1-x)/sqrt((x-u)^2+d^2) dx
    # from 0 to 1. Differentiate with respect to the unit height.
    e = 1e-20
    a, b, c = Vec3(0, 0, 0), Vec3(1, 0, 0), Vec3(0, e, 0)
    p = Vec3(.25, .5, 1)
    u, v, d = p[1], 1 - p[1], hypot(p[2], p[3])
    left, right = hypot(u, d), hypot(v, d)
    potential = v * (asinh(v/d) + asinh(u/d)) - (right - left)
    derivative = -(v * (v/right + u/left)/d^2 + inv(right) - inv(left))
    for tri in ((a,b,c), (b,c,a), (c,a,b))
        @test analytical_integral_1overR(p, tri...) / e ≈ potential rtol=8eps(Float64)
        @test grad_analytical_integral_1overR(p, tri...)[3] / e ≈ derivative rtol=8eps(Float64)
    end
end

@testset "EFIE on faces folding about an edge or vertex" begin
    g = 2.0^-26
    eta = 376.730313668
    # The two unit right triangles carry opposite limiting RWGs.
    # For local separation h=g*y, the plane integral of
    # (1/R - 1/sqrt(R²+h²))/(4π) is |h|/2. Counting both cross
    # terms gives the slope below since ∫y=1/6 and
    # ∫y*(x²+(1-y)²)=1/15 on the reference triangle.
    slope = im * k * eta * (2 / (3k^2) - 1/15)
    Q = [2. -2. 1.; 1. 2. 2.; -2. -1. 2.] / 3
    xyz = [0. 1. 0. 0.; 0. 0. 1. 1.; 0. 0. 0. g]
    for points in (xyz, Q * xyz)
        m = TriMesh(points, [1 2; 2 1; 3 4])
        r = build_rwg(m)
        @test mesh_quality_ok(mesh_quality_report(m))
        @test r.nedges == 1
        E = assemble_Z_efie(m, r, k)
        @test E[1, 1] / g ≈ slope rtol=0.02
        @test assemble_Z_efie(m, r, k; quad_order=112)[1, 1] / g ≈ slope rtol=0.0012
        @test matrixfree_efie_operator(m, r, k)[1, 1] == E[1, 1]
    end

    # Two sheets with only one shared vertex. Bounding each inner
    # integral by that of a disk of area one gives 1/(2sqrt(π)).
    # Each half-RWG has norm < 3, |div| < 3 and support area < 1.
    m = TriMesh([0. 1. 0. 1. 1. 0. 1.;
                 0. 0. 1. 1. 0. 1. 1.;
                 0. 0. 0. 0. g  g  2g], [1 2 1 5; 2 4 6 6; 3 3 5 7])
    r = build_rwg(m)
    @test mesh_quality_ok(mesh_quality_report(m))
    bound = 4k * eta * (9 + 9/k^2) / (2sqrt(π))
    E = assemble_Z_efie(m, r, k)
    @test abs(E[1, 2]) < bound
    @test E == transpose(E)
    block = similar(E)
    ids = collect(axes(E, 1))
    D._fill_dense_block_batched!(block, D._build_efie_cache(m, r, k), ids, ids)
    @test block == E
end

@testset "Magnetic half-jump on a folded partial footprint" begin
    # A tetrahedron with positive signed volume g/6. Face 2 approaches
    # face 1 from the interior over the triangle (0,0), (1,0), (0,l).
    # The three edge midpoints integrate the limiting Gram block exactly.
    g = 2.0^-26
    for l in (0.125, 0.5, 0.875)
        m = TriMesh([0. 1. 0. 0.; 0. 0. 1. l; 0. 0. 0. g],
                    [1 1 1 2; 3 2 4 3; 2 4 3 4])
        r = build_rwg(m; require_closed=true)
        @test mesh_quality_ok(mesh_quality_report(m); require_closed=true)
        c = D._build_mfie_cache(m, r, k)
        gram = zeros(3, 3)
        for x in (Vec3(.5, 0, 0), Vec3(0, l/2, 0), Vec3(.5, l/2, 0))
            for i in 1:3, j in 1:3
                a, b = c.tri_bases[i, 1], c.tri_bases[j, 2]
                gram[i, j] += (l / 12) * dot(eval_rwg(r, a, x, 1), eval_rwg(r, b, x, 2))
            end
        end
        @test norm(D._mfie_pair_block(c, 1, 2) - gram) < 1e-7
    end
end

@testset "Both CFIE caches share one budget" begin
    m = TriMesh([0. 1. 0. 0.; 0. 0. 1. 0.; 0. 0. 0. 1.],
                [1 1 1 2; 3 2 4 3; 2 4 3 4])
    r = build_rwg(m; require_closed=true)
    mfie = D._mfie_cache_fixed_payload_bytes(6, 4, 3, 7, 3, 8)
    fixed = D._efie_cache_fixed_payload_bytes(6, 4, 3, 7, Float64, Vec3)
    efie = D._efie_cache_work_bytes(fixed, 4, 6)
    @test_throws ArgumentError assemble_Z_cfie(m, r, k; max_cache_bytes=max(mfie, efie))
    @test_throws ArgumentError assemble_Z_cfie(m, r, k; max_cache_bytes=mfie + efie - 1)
    @test assemble_Z_cfie(m, r, k; max_cache_bytes=mfie + efie) == assemble_Z_cfie(m, r, k)
end
end
