module EFIEFillTests
using Test, LinearAlgebra, SparseArrays, Random, DiffMoM
const D = DiffMoM

shifted(mesh, offset) = TriMesh(mesh.xyz .+ offset, copy(mesh.tri))
together(first, second) = TriMesh(hcat(first.xyz, second.xyz),
                                  hcat(first.tri, second.tri .+ size(first.xyz, 2)))
box(a, b, c) = TriMesh(
    [0 a a 0 0 a a 0; 0 0 b b 0 0 b b; 0 0 0 0 c c c c],
    [1 1 5 5 1 1 2 2 3 3 4 4; 3 4 6 7 2 6 3 7 4 8 1 5; 2 3 7 8 6 5 7 6 8 7 5 8])

const plate = make_rect_plate(0.4, 0.4, 3, 3)
# Four plates meet at the z axis.
const junction = TriMesh([0 0 0.3 0.3 -0.3 -0.3 0 0 0 0;
                          0 0 0 0 0 0 0.3 0.3 -0.3 -0.3;
                          0 0.3 0 0.3 0 0.3 0 0.3 0 0.3],
                         [1 1 1 1 1 1 1 1; 3 4 6 5 7 8 10 9; 4 2 2 6 8 2 2 10])
# Pairs of triangles that coincide, share an edge or a vertex, or lie in one plane are on
# every plate. The other meshes add the pairs named here.
const cases = [
    "coplanar plates" => (together(plate, shifted(plate, [0.41, 0.0, 0.0])), 2pi),
    "a gap of 1/1000 edge" => (together(plate, shifted(plate, [0.013, 0.021, 1e-4])), 2pi),
    "a large sheet beside a small one" => (together(
        make_rect_plate(1.0, 1.0, 1, 2),
        shifted(make_rect_plate(0.05, 0.05, 3, 3), [0.1, 0.03, 0.004])), 2pi),
    "a closed box in a lossy medium" => (box(0.3, 0.2, 0.4), 2pi * (1 - 0.1im)),
    "a wave that decays within a triangle" => (box(0.3, 0.2, 0.4), 2pi * (1 - 2im)),
    "a junction" => (junction, 2pi),
    "a plate far from the origin" => (shifted(plate, [300.3, -200.1, 100.7]), 2pi),
    "a mesh in micrometers" => (TriMesh(1e-6plate.xyz, copy(plate.tri)), 2pi * 1e6),
    "a periodic cell with Bloch phases" => (plate, 2pi)]
basis(name, mesh) = occursin("Bloch", name) ?
    build_rwg_periodic(mesh, PeriodicLattice(0.4, 0.4, 0.3, 0.2, 2pi)) :
    build_rwg(mesh; allow_junctions=true)

# Entry (m, n) from the values of its own two functions at every quadrature point. The
# static part of a close pair, or the whole wave if it decays, is the mean of two orders,
# each with the exact integral over one of the triangles.
function direct_entry(c, m, n)
    vertices(t) = ntuple(i -> Vec3(c.mesh.xyz[:, c.mesh.tri[i, t]]), 3)
    # Apart from the phase of each side, all functions are real.
    phase(j, t) = t == c.rwg.tplus[j] ? c.rwg.coeff_plus[j] : c.rwg.coeff_minus[j]
    f(j, r, t) = real(eval_rwg(c.rwg, j, r, t) / phase(j, t))
    divergence(j, t) = real(div_rwg(c.rwg, j, t) / phase(j, t))
    # ∫ [f_i(r)⋅f_j(r') - charge] / |r - r'| dS' at each point r of an outer rule on `ti`
    function exact(wave, i, ti, j, tj, charge)
        a, b = vertices(ti), vertices(tj)
        nodes, weights = D._CLOSE_CELL_RULES[1]
        slope = divergence(j, tj) / 2
        D._sum_close_panels(0.0 + 0im, a, b, triangle_normal(c.mesh, tj)) do p, q, center, jac
            jac * sum(eachindex(weights)) do point
                r = p + nodes[point][1] * (q - p) + nodes[point][2] * (center - p)
                scalar, moment, height = D._source_integrals(wave, (b .- Ref(r))...)
                source = scalar * f(j, r - height, tj) + slope * moment
                weights[point] * (dot(f(i, r, ti), source) - charge * scalar)
            end
        end
    end
    total = 0.0 + 0im
    for tm in c.tri_ids[:, m], tn in c.tri_ids[:, n]
        charge = divergence(m, tm) * divergence(n, tn) / c.k^2
        close = D._near_panels(c, tm, tn)
        areas = c.areas[tm], c.areas[tn]
        decays = D._decays_on_panel(c.k, max(areas...))
        points, weights = close ? (c.quad_pts_hi, c.wq_hi) : (c.quad_pts, c.wq)
        kernel = close ? D._greens_smooth_unchecked : D._greens_unchecked
        part = close && decays ? 0.0im : 4prod(areas) * sum(
            weights[p] * weights[q] * kernel(r, s, c.k) * (dot(f(m, r, tm), f(n, s, tn)) - charge)
            for (p, r) in enumerate(points[tm]), (q, s) in enumerate(points[tn]))
        if close
            share = areas[2]^2 / (areas[1]^2 + areas[2]^2)
            wave = decays ? c.k : nothing
            part += (share * exact(wave, m, tm, n, tn, charge) +
                     (1 - share) * exact(wave, n, tn, m, tm, charge)) / 4pi
        end
        total += conj(phase(m, tm)) * phase(n, tn) * part
    end
    return -im * c.omega_mu0 * total
end

@testset "Every route to the EFIE matrix gives the same entries: $name" for
        (name, (mesh, k)) in cases
    rwg = basis(name, mesh)
    N = rwg.nedges
    c = D._build_efie_cache(mesh, rwg, k)
    Z = assemble_Z_efie(mesh, rwg, k)
    # Which pairs are close decides the rule. Each mesh has close pairs.
    @test any(D._near_panels(c, s, t) for t in axes(mesh.tri, 2) for s in 1:t-1)
    @test Z ≈ [direct_entry(c, m, n) for m in 1:N, n in 1:N] rtol=1e-13

    # The other routes repeat the bits of the dense matrix.
    @test rwg.has_periodic_bloch || Z == transpose(Z)
    @test Z == [D._efie_entry(c, m, n) for m in 1:N, n in 1:N]
    rng = Xoshiro(17)
    rows, columns = randperm(rng, N), randperm(rng, N)[1:cld(N, 2)]
    block = zeros(ComplexF64, N, length(columns))
    D._fill_dense_block_batched!(block, c, rows, columns)
    @test block == Z[rows, columns]
    centers = rwg_centers(mesh, rwg)
    cutoff = sum(norm(center - centers[1]) for center in centers) / N
    near = D._nearfield_csc_batched(c, centers, cutoff)
    @test near == D._nearfield_csc_batched(c, centers, cutoff; max_green_cache_entries=1)
    @test Matrix(near) == [norm(a - b) <= cutoff ? Z[m, n] : 0
                           for (m, a) in enumerate(centers), (n, b) in enumerate(centers)]
    @test N^2 > nnz(near) > N
    @test Matrix(D._nearfield_csc_batched(c, centers, Inf)) == Z

    # Products of the matrix-free, compressed and impedance-loaded operators
    x, y = randn(rng, ComplexF64, N), randn(rng, ComplexF64, N)
    free = matrixfree_efie_operator(mesh, rwg, k)
    compressed = build_aca_operator(mesh, rwg, k; leaf_size=4, aca_tol=1e-13, max_rank=N)
    sheet = precompute_patch_mass(mesh, rwg, PatchPartition(ones(Int, ntriangles(mesh)), 1))
    loaded_matrix = Z - 120.0 * Matrix(only(sheet))
    for A in (free, compressed)
        loaded = ImpedanceLoadedOperator(A, sheet, [120.0], false)
        for (operator, matrix) in ((A, Z), (loaded, loaded_matrix))
            @test operator * x ≈ matrix * x rtol=1e-11
            @test operator' * x ≈ matrix' * x rtol=1e-11
            # Several tasks may use one operator.
            inputs = [t * x + y for t in 1:4]
            @test fetch.([Threads.@spawn operator * input for input in inputs]) ≈
                  [operator * input for input in inputs] rtol=1e-14
        end
    end
    @test mul!(copy(y), free, x, 2.0, -1im) ≈ 2Z * x - im * y rtol=1e-12
    product = similar(x)
    @test mul!(product, free, x) ≈ Z * x rtol=1e-12
    # Bounds checks keep the small arrays of a close pair on the heap.
    Base.JLOptions().check_bounds == 1 || @test (@allocated mul!(product, free, x)) == 0
    @test Base.summarysize(free) - Base.summarysize((mesh, rwg)) <=
          D._efie_cache_retained_bytes(
              D._efie_cache_fixed_payload_bytes(
                  N, ntriangles(mesh), c.Nq, length(c.wq_hi),
                  eltype(c.div_vals), eltype(c.rwg_vals)),
              ntriangles(mesh), D._adjacent_pair_count(c.adjacent))
end

# Meshes of more than 200 triangles use all threads.
@testset "Near field and products of a larger mesh: $name" for (name, mesh, k) in (
        ("a junction", refine_mesh_to_target_edge(junction, 0.1).mesh, 2pi * (1 - 0.1im)),
        ("a periodic cell with Bloch phases", make_rect_plate(0.4, 0.4, 11, 11), 2pi))
    rwg = basis(name, mesh)
    @test ntriangles(mesh) > 200
    Z = assemble_Z_efie(mesh, rwg, k)
    centers = rwg_centers(mesh, rwg)
    near = D._nearfield_csc_batched(D._build_efie_cache(mesh, rwg, k), centers, 0.19)
    @test Matrix(near) == [norm(a - b) <= 0.19 ? Z[m, n] : 0
                           for (m, a) in enumerate(centers), (n, b) in enumerate(centers)]
    free = matrixfree_efie_operator(mesh, rwg, k)
    x = randn(Xoshiro(18), ComplexF64, rwg.nedges)
    @test free * x ≈ Z * x rtol=1e-12
    @test free' * x ≈ Z' * x rtol=1e-12
    @test allequal(free * x for _ in 1:5)
end

@testset "Two blocks of a compressed symmetric matrix are transposes" begin
    mesh = together(plate, shifted(plate, [0.1, 0.0, 1.0]))
    A = build_aca_operator(mesh, build_rwg(mesh), 2pi; leaf_size=8)
    blocks = Dict((block.row_range, block.col_range) => block for block in A.lowrank_blocks)
    @test !isempty(blocks)
    @test all(blocks) do ((rows, columns), block)
        partner = blocks[(columns, rows)]
        partner.U == conj(block.V) && partner.V == conj(block.U)
    end
end

@testset "CFIE matrices from all routes" begin
    mesh = box(0.3, 0.2, 0.4)
    rwg = build_rwg(mesh)
    N = rwg.nedges
    electric, magnetic = assemble_Z_efie(mesh, rwg, 2pi), assemble_Z_mfie(mesh, rwg, 2pi)
    Z = assemble_Z_cfie(mesh, rwg, 2pi; alpha=0.3)
    @test Z ≈ 0.3electric + 0.7 * 376.730313668 * magnetic rtol=1e-13
    A = build_aca_operator(mesh, rwg, 2pi; formulation=:cfie, cfie_alpha=0.3,
                           leaf_size=3, aca_tol=1e-13, max_rank=N)
    @test Matrix(A) ≈ Z rtol=1e-11
end
end
