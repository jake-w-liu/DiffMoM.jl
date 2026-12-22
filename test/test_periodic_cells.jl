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
function reflection(mesh, lattice; ground=nothing, pol=SVector(0.0, 1.0, 0.0))
    rwg = build_rwg_periodic(mesh, lattice)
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

    # Coordinates in single precision miss the period by more than the tolerance.
    rounded = TriMesh(Float64.(Float32.(sheet.xyz)), sheet.tri)
    @test (@test_logs (:warn, r"misses the period") match_mode=:any build_rwg_periodic(
        rounded, lattice)).nedges == 8
    @test build_rwg_periodic(rounded, lattice; boundary_atol_abs=1e-7).nedges == 12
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
