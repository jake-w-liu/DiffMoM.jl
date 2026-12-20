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
    @test D._near_disjoint_panels(e, 1, 5)
    @test !D._near_disjoint_panels(e, 1, 2)
    @test !D._near_disjoint_panels(D._build_efie_cache(pair(6.)..., k), 1, 5)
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
end
