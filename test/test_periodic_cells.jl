module PeriodicCellTests

using DiffMoM, LinearAlgebra, StaticArrays, Test

const ETA0 = 376.730313668
const K = 2π    # wavelength 1

# The matrix of the image interaction, summed directly with the point function.
function direct_image_matrix(mesh, rwg, lattice, depth)
    points, weights = tri_quad_rule(3)
    nodes = [tri_quad_points(mesh, t, points) for t in 1:ntriangles(mesh)]
    Z = zeros(ComplexF64, rwg.nedges, rwg.nedges)
    for m in 1:rwg.nedges, n in 1:rwg.nedges,
            tm in basis_triangles(rwg, m), tn in basis_triangles(rwg, n)
        charge = conj(div_rwg(rwg, m, tm)) * div_rwg(rwg, n, tn) / K^2
        area = 4 * triangle_area(mesh, tm) * triangle_area(mesh, tn)
        for (r, wm) in zip(nodes[tm], weights), (s, wn) in zip(nodes[tn], weights)
            source = s - Vec3(0, 0, depth)
            G = greens_periodic_correction(r, source, K, lattice)
            R = norm(r - source)
            depth > 0 && (G += cis(-K * R) / (4π * R))
            overlap = dot(eval_rwg(rwg, m, r, tm), eval_rwg(rwg, n, s, tn))
            Z[m, n] += area * wm * wn * (overlap - charge) * G
        end
    end
    return -im * K * ETA0 * Z
end

@testset "The assembled image interaction is the direct sum of the point function" begin
    for (dx, dy, theta, phi) in (
            (0.6, 0.6, 0.0, 0.0), (0.6, 0.45, 0.5, 0.3),
            (2.3, 1.7, 0.2, 1.0), (0.5, 0.05, 0.4, 0.0)), depth in (0.0, 0.03, 0.4)
        lattice = PeriodicLattice(dx, dy, theta, phi, K)
        mesh = make_rect_plate(dx, 0.7dy, 3, 2)
        rwg = build_rwg_periodic(mesh, lattice; precheck=false)
        Z = iszero(depth) ?
            DiffMoM._assemble_periodic_correction(mesh, rwg, K, lattice) :
            DiffMoM._assemble_periodic_image_block(mesh, rwg, K, lattice, depth)
        @test Z ≈ direct_image_matrix(mesh, rwg, lattice, depth) rtol=1e-13
    end
    # The table covers every split that leaves correct digits. Others are refused.
    coarse_split = PeriodicLattice(0.6, 0.6, 0.0, 0.0, K, K / 12, 4, 4)
    mesh = make_rect_plate(0.3, 0.3, 2, 2)
    @test_throws ArgumentError assemble_Z_efie_periodic(
        mesh, build_rwg(mesh), K, coarse_split)
end

# Reflection coefficient of the specular order and the sum of all power fractions.
function reflection(mesh, lattice; ground=nothing, pol=SVector(0.0, 1.0, 0.0),
                    rwg=build_rwg_periodic(mesh, lattice))
    kz = sqrt(K^2 - lattice.kx_bloch^2 - lattice.ky_bloch^2)
    wave = make_plane_wave(
        Vec3(lattice.kx_bloch, lattice.ky_bloch, -kz), 1.0, Vec3(pol))
    specular(modes, R) = R[findfirst(mode -> mode.m == mode.n == 0, modes)]
    if isnothing(ground)
        Z = assemble_Z_efie_periodic(mesh, rwg, K, lattice)
        I = Z \ Vector{ComplexF64}(assemble_excitation(mesh, rwg, wave))
        modes, R = reflection_coefficients(mesh, rwg, I, K, lattice; pol)
        _, vectors = reflection_coefficient_vectors(mesh, rwg, I, K, lattice)
        balance = power_balance(I, zeros(size(Z)), lattice.dx * lattice.dy, K,
                                modes, vectors; transmission=:floquet, pol)
        return specular(modes, R), balance.refl_frac + balance.trans_frac
    end
    Z = assemble_Z_efie_grounded(mesh, rwg, K, lattice; height=ground)
    I = Z \ Vector{ComplexF64}(assemble_excitation_grounded(
        mesh, rwg, wave, K, lattice; height=ground))
    modes, R = reflection_coefficients_grounded(
        mesh, rwg, I, K, lattice; height=ground, pol)
    _, vectors = reflection_coefficient_vectors_grounded(
        mesh, rwg, I, K, lattice; height=ground, pol)
    return specular(modes, R), sum(reflected_power_fractions(modes, vectors, K))
end

@testset "Reflection does not depend on where the cell is drawn" begin
    lattice = PeriodicLattice(0.4, 0.4, 0.4, 0.0, K)
    moved(mesh, shift) = TriMesh(mesh.xyz .+ shift, mesh.tri)
    for ground in (nothing, 0.2), width in (0.4, 0.2)
        mesh = make_rect_plate(0.4, width, 6, width == 0.4 ? 6 : 3)
        R, power = reflection(mesh, lattice; ground)
        @test power ≈ 1 atol=2e-3
        width == 0.4 && @test R ≈ -1 atol=1e-3
        for shift in ([0.0, 0.0, 0.1], [0.2, 0.2, 0.0], [0.13, -0.07, 0.25])
            moved_R, moved_power = reflection(moved(mesh, shift), lattice; ground)
            @test moved_R ≈ R atol=1e-10
            @test moved_power ≈ power atol=1e-10
        end
    end

    # A cell at 0:dx pairs its own edges. A patch that ends in the middle of such a
    # cell has none.
    sheet = moved(make_rect_plate(0.4, 0.4, 2, 2), [0.2, 0.2, 0.0])
    @test build_rwg_periodic(sheet, lattice).nedges == 12
    @test_throws ArgumentError assemble_Z_efie_periodic(
        sheet, build_rwg(sheet), K, lattice)
    patch = moved(make_rect_plate(0.2, 0.2, 2, 2), [0.1, 0.1, 0.0])
    @test build_rwg_periodic(patch, lattice).nedges == build_rwg(patch).nedges == 8

    # Coordinates in single precision miss the period by more than the tolerance, so that
    # no current crosses the cell edge. The periodic basis warns, another one is refused.
    rounded = TriMesh(Float64.(Float32.(sheet.xyz)), sheet.tri)
    open_basis = @test_logs (:warn, r"misses the period") match_mode=:any build_rwg_periodic(
        rounded, lattice)
    @test open_basis.nedges == 8
    @test_throws "boundary_atol_abs" assemble_Z_efie_periodic(
        rounded, build_rwg(rounded), K, lattice)
    paired = build_rwg_periodic(rounded, lattice; boundary_atol_abs=1e-7)
    @test paired.nedges == 12
    # The rounded triangles have other integration points.
    @test reflection(rounded, lattice; rwg=paired)[1] ≈ reflection(sheet, lattice)[1] atol=1e-4
end

@testset "Edges at the cell edge that meet no metal are free" begin
    moved(mesh, x, y) = TriMesh(mesh.xyz .+ [x, y, 0.0], mesh.tri)
    joined(a, b) = TriMesh(hcat(a.xyz, b.xyz), hcat(a.tri, b.tri .+ size(a.xyz, 2)))
    d = 0.8
    lattice = PeriodicLattice(d, d, 0.3, 0.0, K)
    # The two patches of a checkerboard are together as wide as the period. The second
    # one is drawn in one piece, and then cut by the cell edge.
    patch, half = make_rect_plate(d / 2, d / 2, 4, 4), make_rect_plate(d / 4, d / 2, 2, 4)
    whole = joined(patch, moved(patch, d / 2, d / 2))
    cut = joined(patch, joined(moved(half, 3d / 8, d / 2), moved(half, -3d / 8, d / 2)))
    @test build_rwg_periodic(whole, lattice).nedges == 2 * build_rwg(patch).nedges
    R, power = reflection(whole, lattice)
    @test R ≈ reflection(cut, lattice)[1] atol=1e-10
    @test power ≈ 1 atol=1e-3

    # Two strips that meet over half of their width share one edge there.
    left, right = moved(make_rect_plate(0.2, 0.2, 2, 2), -0.3, 0.1), make_rect_plate(0.2, 0.2, 2, 2)
    @test build_rwg_periodic(joined(left, moved(right, 0.3, 0.0)), lattice).nedges ==
        2 * build_rwg(right).nedges + 1
    # Edges that meet but do not match are an error.
    @test_throws ArgumentError build_rwg_periodic(
        joined(left, moved(make_rect_plate(0.2, 0.2, 2, 3), 0.3, 0.1)), lattice)
end

@testset "Metal wider than the period is paired where it meets its image" begin
    # Moving triangles by whole periods leaves the array of a perforated sheet as it is.
    lattice = PeriodicLattice(0.7, 0.5, 0.4, 0.7, K)
    pol = SVector(-sin(0.7), cos(0.7), 0.0)
    sheet = make_rect_plate(0.7, 0.5, 7, 5)
    cell = TriMesh(sheet.xyz, sheet.tri[:, setdiff(1:ntriangles(sheet), [24, 25, 26, 37, 38])])
    function redrawn(periods)
        vertices, index = Vec3[], Dict{SVector{3,Int},Int}()
        tri = map(CartesianIndices(cell.tri)) do i
            m, n = periods(i[2])
            r = Vec3(cell.xyz[:, cell.tri[i]]) + Vec3(0.7m, 0.5n, 0)
            get!(index, round.(Int, 1e6r)) do
                push!(vertices, r)
                length(vertices)
            end
        end
        return TriMesh(reduce(hcat, vertices), tri)
    end
    R, power = reflection(cell, lattice; pol)
    @test power ≈ 1 atol=2e-3
    unknowns = build_rwg_periodic(cell, lattice).nedges
    for periods in (t -> (Int(t > 30), 0), t -> (0, t % 2), t -> (t % 3 - 1, 2(t % 2)))
        mesh = redrawn(periods)
        @test build_rwg_periodic(mesh, lattice).nedges == unknowns
        # The rule for touching triangles depends slightly on their order.
        @test reflection(mesh, lattice; pol)[1] ≈ R atol=1e-6
        @test_throws ArgumentError assemble_Z_efie_periodic(mesh, build_rwg(mesh), K, lattice)
    end

    # Rounded coordinates need a larger tolerance.
    mesh = redrawn(t -> (t % 3 - 1, 2(t % 2)))
    rounded = TriMesh(Float64.(Float32.(mesh.xyz)), mesh.tri)
    @test (@test_logs (:warn, r"just miss the edges") match_mode=:any build_rwg_periodic(
        rounded, lattice)).nedges < unknowns
    @test build_rwg_periodic(rounded, lattice; boundary_atol_abs=1e-6).nedges == unknowns

    # Meshes that do not match inside the cell are an error, too.
    rows = [make_rect_plate(0.7, 0.1, columns, 1) for columns in (7, 6)]
    staggered = TriMesh(
        hcat(rows[1].xyz, rows[2].xyz .+ [0.35, 0.4, 0.0]),
        hcat(rows[1].tri, rows[2].tri .+ size(rows[1].xyz, 2)))
    @test_throws ArgumentError build_rwg_periodic(staggered, lattice)
end

@testset "Metal that overlaps its own image is an error" begin
    d = 0.4
    lattice = PeriodicLattice(d, d, 0.3, 0.0, K)
    patch = make_rect_plate(0.2, 0.2, 2, 2)
    two_patches = TriMesh(
        hcat(patch.xyz .- [d / 2, 0, 0], patch.xyz .+ [d / 2, 0, 0]),
        hcat(patch.tri, patch.tri .+ size(patch.xyz, 2)))
    # Only the tips of this patch overlap.
    side = 1.02d / sqrt(2)
    turned = make_rect_plate(side, side, 3, 3)
    turned = TriMesh([1 -1 0; 1 1 0; 0 0 1] ./ sqrt(2) * turned.xyz, turned.tri)
    # Two cells of an array, two cells of a sheet, and patches larger than the period
    for mesh in (two_patches, make_rect_plate(2d, d, 8, 4), make_rect_plate(2d, d, 7, 4),
                 turned, make_rect_plate(1.3d, 0.2, 1, 1), make_rect_plate(300d, 300d, 3, 3))
        @test_throws "overlaps its own periodic image" build_rwg_periodic(mesh, lattice)
        @test_throws "overlaps its own periodic image" assemble_Z_efie_periodic(
            mesh, build_rwg(mesh), K, lattice)
    end
end

@testset "Displacement along the plane turns the phase of the other orders" begin
    d, shift = 1.1, [0.21, 0.1, 0.4]
    lattice = PeriodicLattice(d, d, 0.5, 0.2, K)
    mesh = make_rect_plate(0.5, 0.3, 5, 3)
    wave = make_plane_wave(
        K * Vec3(sin(0.5) * cos(0.2), sin(0.5) * sin(0.2), -cos(0.5)), 1.0,
        Vec3(-sin(0.2), cos(0.2), 0))
    amplitudes = map((mesh, TriMesh(mesh.xyz .+ shift, mesh.tri))) do cell
        rwg = build_rwg(cell)
        I = assemble_Z_efie_periodic(cell, rwg, K, lattice) \
            assemble_excitation(cell, rwg, wave)
        reflection_coefficient_vectors(cell, rwg, I, K, lattice; N_orders=1)
    end
    (modes, R), (_, moved_R) = amplitudes
    @test count(mode -> mode.propagating, modes) == 4
    for i in eachindex(modes)
        phase = cispi(2 * (modes[i].m * shift[1] + modes[i].n * shift[2]) / d)
        @test moved_R[i] ≈ phase * R[i] atol=1e-12
    end
end

@testset "A warning reports propagating orders beyond N_orders" begin
    # A narrow strip in a cell of 4.2 wavelengths scatters into the orders -4 to 4.
    d, dy = 4.2, 0.1
    lattice = PeriodicLattice(d, dy, 0.0, 0.0, K)
    mesh = make_rect_plate(0.4, dy, 12, 1)
    rwg = build_rwg_periodic(mesh, lattice)
    pol = SVector(0.0, 1.0, 0.0)
    I = assemble_Z_efie_periodic(mesh, rwg, K, lattice) \
        assemble_excitation(mesh, rwg, make_plane_wave(Vec3(0, 0, -K), 1.0, Vec3(pol)))
    function power(N_orders)
        modes, R = reflection_coefficient_vectors(mesh, rwg, I, K, lattice; N_orders)
        balance = power_balance(I, zeros(length(I), length(I)), d * dy, K, modes, R;
                                transmission=:floquet, pol)
        return balance.refl_frac + balance.trans_frac
    end
    missing_power = @test_logs (:warn, r"N_orders=4 includes all of them") power(3)
    @test missing_power < 0.99
    @test (@test_logs power(4)) ≈ 1 atol=1e-3

    # The warning agrees with an enumeration of many orders.
    for (dx, dy, theta, phi) in ((2.9, 1.1, 0.9, 0.0), (0.7, 2.6, 0.7, 1.9), (3.9, 3.9, 0.0, 0.0),
                                 (1.3, 6.4, 0.5, 4.0), (4.0, 0.6, 0.0, 0.0)), N_orders in 0:6
        cell = PeriodicLattice(dx, dy, theta, phi, K)
        reached = maximum(max(abs(mode.m), abs(mode.n))
                          for mode in floquet_modes(K, cell; N_orders=20) if mode.propagating)
        messages, _ = Test.collect_test_logs() do
            DiffMoM._warn_missing_orders(K, cell, N_orders)
        end
        @test isempty(messages) == (N_orders >= reached)
        isempty(messages) && continue
        advised = parse(Int, match(r"N_orders=(\d+) includes", messages[1].message)[1])
        @test advised >= reached
    end
end

@testset "Elongated cells use enough spatial images" begin
    for (dx, dy) in ((2.0, 0.1), (0.05, 1.3))
        lattice = PeriodicLattice(dx, dy, 0.3, 0.2, K)
        reference = PeriodicLattice(dx, dy, 0.3, 0.2, K; N_spatial=60, N_spectral=40)
        for r in (Vec3(0.1dx, 0.2dy, 0), Vec3(0.95dx, 0.9dy, 0), Vec3(-0.4dx, 0.9dy, 0.02))
            @test greens_periodic_correction(r, Vec3(0, 0, 0), K, lattice) ≈
                greens_periodic_correction(r, Vec3(0, 0, 0), K, reference) rtol=1e-12
        end
    end
    @test PeriodicLattice(0.6, 0.6, 0.0, 0.0, K).N_spatial == 4
    # A strip grating described by cells of different length along the strips.
    period, width = 0.8, 0.4
    R = map((0.4, 0.08, 0.02)) do dy
        reflection(make_rect_plate(width, dy, 12, 1),
                   PeriodicLattice(period, dy, 0.0, 0.0, K))[1]
    end
    exact_split = PeriodicLattice(period, 0.02, 0.0, 0.0, K; N_spatial=60, N_spectral=40)
    @test R[3] ≈ reflection(make_rect_plate(width, 0.02, 12, 1), exact_split)[1] atol=1e-12
    @test R[2] ≈ R[3] atol=1e-3
end

end
