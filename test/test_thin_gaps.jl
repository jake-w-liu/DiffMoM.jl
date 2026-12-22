# Close triangles with a gap far below their size, and triangles of very
# different size.
module ThinGaps
using Test, LinearAlgebra, DiffMoM
const ETA = 376.730313668

# A square plate. `shift` moves the interior vertices, so that neighboring
# triangles differ in size and shape.
function plate(size, n; shift=0.0)
    mesh = make_rect_plate(size, size, n, n)
    xyz = copy(mesh.xyz)
    for v in axes(xyz, 2)
        maximum(abs, xyz[1:2, v]) > 0.499size && continue
        xyz[1, v] += shift * size / n * sin(7.0v)
        xyz[2, v] += shift * size / n * cos(11.0v)
    end
    return TriMesh(xyz, mesh.tri)
end

join_meshes(a, b) = TriMesh(hcat(a.xyz, b.xyz), hcat(a.tri, b.tri .+ size(a.xyz, 2)))
with_copy_below(mesh, g) = join_meshes(mesh, TriMesh(mesh.xyz .- [0.0, 0.0, g], mesh.tri))

# The kernel 1/(4πR) minus its copy 1/(4π√(R² + g²)) at the distance g
# integrates to g/2 over the plane. For a thin gap the difference acts like
# g/2 δ(r - r′), and only products of functions on the same triangle remain.
# They are the inductance and the capacitance of a parallel-plate line.
function thin_gap_matrix(mesh, rwg, k, g)
    xi, w = tri_quad_rule(3)          # exact for products of affine functions
    products = zeros(ComplexF64, rwg.nedges, rwg.nedges)
    for t in 1:ntriangles(mesh)
        points, area = tri_quad_points(mesh, t, xi), triangle_area(mesh, t)
        on_t = [n for n in 1:rwg.nedges if t in (rwg.tplus[n], rwg.tminus[n])]
        for n in on_t, m in on_t
            products[m, n] += 2area * sum(eachindex(w)) do q
                w[q] * dot(eval_rwg(rwg, m, points[q], t), eval_rwg(rwg, n, points[q], t))
            end
            products[m, n] -= area * conj(div_rwg(rwg, m, t)) * div_rwg(rwg, n, t) / k^2
        end
    end
    return -im * k * ETA * g / 2 * products
end
deviation(Z, limit) = norm(Z - limit) / norm(limit)

@testset "Opposite currents on two sheets see the field in a thin gap" begin
    # A small difference of large entries. It is accurate only if a pair of
    # triangles and its copy across the gap have the same quadrature error. The
    # gap itself causes a deviation from the limit below ten times gap/edge.
    k = 1.0
    for shift in (0.0, 0.2), gap in (1e-3, 1e-4)
        sheet = plate(1.0, 4; shift=shift)
        both = with_copy_below(sheet, gap / 4)
        one, rwg = build_rwg(sheet), build_rwg(both)
        N = one.nedges
        limit = thin_gap_matrix(sheet, one, k, gap / 4)
        for quad_order in (3, 7)
            Z = assemble_Z_efie(both, rwg, k; quad_order=quad_order)
            @test deviation(Z[1:N, 1:N] - Z[1:N, N+1:2N], limit) < 10gap
        end
    end
end

@testset "The order of the vertices does not matter" begin
    # The two faces of a closed thin box have opposite normals.
    k, gap = 1.0, 1e-4
    sheet = plate(1.0, 4; shift=0.2)
    one = build_rwg(sheet)
    N = one.nedges
    limit = thin_gap_matrix(sheet, one, k, gap / 4)
    for order in ([2, 3, 1], [1, 3, 2])
        lower = TriMesh(sheet.xyz .- [0.0, 0.0, gap / 4], sheet.tri[order, :])
        both = join_meshes(sheet, lower)
        rwg = build_rwg(both)
        # A copied function may flow in the opposite direction.
        direction = map(1:N) do n
            t = one.tplus[n]
            sign(div_rwg(rwg, n, t) * div_rwg(rwg, N + n, t + ntriangles(sheet)))
        end
        Z = assemble_Z_efie(both, rwg, k)
        @test deviation(Z[1:N, 1:N] - Z[1:N, N+1:2N] * Diagonal(direction), limit) < 10gap
    end
end

@testset "The matrix-free and MLFMA operators use the same entries" begin
    k = 1.0
    both = with_copy_below(plate(1.0, 2; shift=0.2), 1e-3)
    rwg = build_rwg(both)
    Z = assemble_Z_efie(both, rwg, k)
    @test Matrix(matrixfree_efie_operator(both, rwg, k)) == Z
    octree = build_octree(rwg_centers(both, rwg), k)
    @test Matrix(assemble_mlfma_nearfield(octree, both, rwg, k)) == Z
end

@testset "A sheet close to the ground sees the field below it" begin
    # The mirror layer lies at the distance 2h. The second sheet continues
    # across the cell, with Bloch functions on the cell edge.
    k, gap = 2π, 1e-3
    for (width, theta) in ((0.4, 0.0), (0.6, 0.4))
        sheet = plate(width, 3)
        lattice = PeriodicLattice(0.6, 0.6, theta, 0.0, k)
        rwg = build_rwg_periodic(sheet, lattice)
        g = gap * width / 3
        Z = assemble_Z_efie_grounded(sheet, rwg, k, lattice; height=g / 2)
        @test deviation(Z, thin_gap_matrix(sheet, rwg, k, g)) < 10gap
    end
end

@testset "A small triangle above a large one" begin
    # The potential of the small triangle varies rapidly over the large one, so
    # the numerical integral must run over the small one. The numbers of the
    # triangles must not matter.
    k = 1e-3
    large = plate(1.0, 1)
    turn = [cos(1) -sin(1) 0; sin(1) cos(1) 0; 0 0 1]
    small = TriMesh(turn * plate(0.125, 1).xyz .+ [0.15, -0.05, 0.025], large.tri)
    # The closed-form potential of the large triangle is smooth on the small one.
    xi, w = tri_quad_rule(112)
    corner(mesh, t, i) = Vec3(mesh.xyz[:, mesh.tri[i, t]])
    exact = 2triangle_area(small, 1) / 4π * sum(eachindex(w)) do q
        w[q] * analytical_integral_1overR(tri_quad_points(small, 1, xi)[q],
                                          (corner(large, 1, i) for i in 1:3)...)
    end
    xi, w = tri_quad_rule(7)
    entries = map(((large, small), (small, large))) do (first, second)
        mesh = join_meshes(first, second)
        rwg = build_rwg(mesh)
        points = [tri_quad_points(mesh, t, xi) for t in (1, 3)]
        values = [[eval_rwg(rwg, n, r, t) for r in points[n]] for (n, t) in ((1, 1), (2, 3))]
        div = [div_rwg(rwg, 1, 1), div_rwg(rwg, 2, 3)]
        area = [triangle_area(mesh, 1), triangle_area(mesh, 3)]
        pair = adjacent_cell_contribution(
            mesh, rwg, 1, 2, 1, 3, points..., values..., div..., area...,
            w, k, w, points...)
        # The charge term dominates at this wavenumber.
        @test -real(pair) * k^2 / prod(div) ≈ exact rtol=1e-3
        assemble_Z_efie(mesh, rwg, k)[1, 2]
    end
    @test abs(entries[1]) ≈ abs(entries[2]) rtol=1e-10
end
end
