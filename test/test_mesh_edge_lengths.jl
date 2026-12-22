module MeshEdgeLengths
using Test, DiffMoM

@testset "Refinement stops at the resolution that the report accepts" begin
    for frequency in range(1e9, 30e9; length=40), points in (10, 15)
        # The longest edge is the diagonal of a cell and has the target length.
        side = 6 * 299792458.0 / frequency / points / sqrt(2)
        fine = make_rect_plate(side, side, 6, 6)
        result = refine_mesh_for_mom(fine, frequency; points_per_wavelength=points)
        @test mesh_resolution_ok(result.report_before)
        @test result.converged && result.iterations == 0

        coarse = make_rect_plate(1.001side, side, 6, 6)
        result = refine_mesh_for_mom(coarse, frequency; points_per_wavelength=points)
        @test !mesh_resolution_ok(result.report_before)
        @test result.converged && result.iterations == 1
        @test mesh_resolution_ok(result.report_after)
    end
end
end
