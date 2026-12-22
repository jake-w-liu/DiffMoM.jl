using Test, LinearAlgebra

@testset "workflow ACA storage budget" begin
    mesh = make_rect_plate(0.06, 0.04, 2, 2)
    frequency = 1e9
    k = 2pi * frequency / 299792458.0
    wave = make_plane_wave(Vec3(0.0, 0.0, -k), 1.0, Vec3(1.0, 0.0, 0.0))
    @test_throws ArgumentError solve_scattering(mesh, frequency, wave;
        method=:aca_gmres, max_aca_storage_bytes=1,
        check_resolution=false, verbose=false)
    @test_throws ArgumentError solve_scattering(mesh, frequency, wave;
        max_aca_storage_bytes=0, check_resolution=false, verbose=false)
    dense = solve_scattering(mesh, frequency, wave;
        method=:dense_direct, check_resolution=false, verbose=false)
    compressed = solve_scattering(mesh, frequency, wave;
        method=:aca_gmres, aca_leaf_size=4, aca_tol=1e-10, aca_max_rank=32,
        max_aca_storage_bytes=1_000_000, gmres_tol=1e-11,
        check_resolution=false, verbose=false)
    @test isapprox(compressed.I_coeffs, dense.I_coeffs; rtol=1e-8, atol=0)
    @test compressed.gmres_residual <= 1e-9
end

@testset "Every operator reports blocks that reach the rank limit" begin
    # Two parallel plates of one wavelength and a rank that is far too small
    plate = make_rect_plate(1.0, 1.0, 8, 8)
    points = size(plate.xyz, 2)
    mesh = TriMesh(hcat(plate.xyz, plate.xyz .+ [0.0, 0.0, 1.0]),
                   hcat(plate.tri, plate.tri .+ points))
    rwg = build_rwg(mesh)
    dense = assemble_Z_efie(mesh, rwg, 2pi)
    build(; kwargs...) = build_aca_operator(mesh, rwg, 2pi; leaf_size=32, kwargs...)
    block_error(A, block) = let rows = A.tree.perm[block.row_range],
                                cols = A.tree.perm[block.col_range]
        norm(block.U * block.V' - dense[rows, cols]) / norm(dense[rows, cols])
    end
    message = r"^ACA reached max_rank=6 in \d+ of \d+ low-rank blocks"
    for repetition in 1:2
        A = @test_logs (:warn, message) build(max_rank=6)
        errors = [block_error(A, block) for block in A.lowrank_blocks]
        @test A.rank_limited_blocks >= count(>(1e-4), errors) > 0
        @test maximum(errors) / 10 < A.rank_limited_error < 10maximum(errors)
    end
    A = @test_logs build(max_rank=200)
    @test A.rank_limited_blocks == 0 && iszero(A.rank_limited_error)
    @test maximum(block -> block_error(A, block), A.lowrank_blocks) < 1e-4
    # A block of full rank is exact and gives no warning.
    @test_logs aca_lowrank(A.cache, 1:4, rwg.nedges .- (0:3); tol=1e-14, max_rank=4)
    @test_logs (:warn, r"^ACA reached max_rank=3 in 1 of 1") aca_lowrank(
        A.cache, 1:4, rwg.nedges .- (0:3); tol=1e-14, max_rank=3)

    wave = make_plane_wave(Vec3(0.0, 0.0, -2pi), 1.0, Vec3(1.0, 0.0, 0.0))
    solve(rank) = solve_scattering(mesh, 299792458.0, wave;
        method=:aca_gmres, aca_leaf_size=32, aca_max_rank=rank,
        check_resolution=false, verbose=false)
    limited = @test_logs (:warn, message) solve(6)
    @test occursin(message, only(limited.warnings))
    @test isempty(solve(200).warnings)
end

@testset "batched ACA canonical entry order" begin
    mesh = make_rect_plate(0.08, 0.06, 2, 2)
    rwg = build_rwg(mesh)
    k = 2pi * 1e9 / 299792458.0
    dense = assemble_Z_efie(mesh, rwg, k; quad_order=3)
    aca = build_aca_operator(mesh, rwg, k;
        leaf_size=rwg.nedges, quad_order=3, aca_tol=1e-12,
        max_rank=rwg.nedges)
    assembled = Matrix(aca)
    @test norm(assembled - dense) <= 1e-12 * norm(dense)
    @test norm(assembled - transpose(assembled)) <= 1e-12 * norm(assembled)

    panel = make_bent_slotted_panel(; panel_length=0.40, panel_width=0.30,
        flange_width=0.15, bend_angle=pi / 2, slot_length=0.12,
        slot_width=0.02, max_edge=0.15)
    panel_rwg = build_rwg(panel)
    panel_cache = DiffMoM._build_efie_cache(
        panel, panel_rwg, 2pi * 3e9 / 299792458.0; quad_order=7)
    block = zeros(ComplexF64, 1, 1)
    DiffMoM._fill_dense_block_batched!(block, panel_cache, [65], [17])
    @test block[1, 1] ≈ DiffMoM._efie_entry(panel_cache, 65, 17) rtol=1e-12
end
