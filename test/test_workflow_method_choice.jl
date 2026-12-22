module WorkflowMethodChoice
using Test, LinearAlgebra, DiffMoM

@testset "A full near field is solved directly" begin
    frequency = 1e9
    wavelength = 299792458.0 / frequency
    source = make_plane_wave(Vec3(0, 0, -2pi / wavelength), 1.0, Vec3(1, 0, 0))
    solve(mesh; kwargs...) = solve_scattering(
        mesh, frequency, source; dense_direct_limit=50, verbose=false, kwargs...)

    # The whole plate lies within the cutoff of one wavelength, but only about
    # a fifth of a strip that is ten wavelengths long.
    plate = make_rect_plate(0.6wavelength, 0.6wavelength, 7, 7)
    strip = make_rect_plate(10wavelength, 0.1wavelength, 100, 1)
    for (mesh, method, low, high) in (
            (plate, :dense_direct, 0.9, 1.0), (strip, :dense_gmres, 0.15, 0.25))
        rwg = build_rwg(mesh)
        fill = build_nearfield_preconditioner(
            zeros(ComplexF64, rwg.nedges, rwg.nedges) + I, mesh, rwg, wavelength).nnz_ratio
        @test low < fill <= high
        @test DiffMoM._sampled_nearfield_fill(mesh, rwg, wavelength) ≈ fill rtol=0.05
        @test solve(mesh).method == method
    end

    reference = solve(plate; method=:dense_gmres, gmres_tol=1e-10).I_coeffs
    @test solve(plate).I_coeffs ≈ reference rtol=1e-8

    # A smaller cutoff, another preconditioner or a tight limit keep GMRES.
    unknowns = build_rwg(plate).nedges
    @test solve(plate; nf_cutoff_lambda=0.2).method == :dense_gmres
    @test solve(plate; preconditioner=:diag).method == :dense_gmres
    @test solve(plate; max_dense_matrix_bytes=20unknowns^2).method == :dense_gmres
end
end
