module MeshEdgeLengths
using Test, DiffMoM

@testset "Grading gives the documented ratio of center and edge spacing" begin
    function ratio(factor, cells)
        mesh = make_rect_plate_graded(0.3, 0.1, cells, 1; grading_factor=factor)
        spacing = diff(sort(unique(mesh.xyz[1, :])))
        return maximum(spacing) / minimum(spacing)
    end
    for (factor, documented) in (
            (0.7, (1.5, 1.5)), (1.0, (2.1, 2.3)), (1.4, (3.7, 4.3)),
            (1.8, (7.0, 8.8)), (3.0, (55, 86)), (5.0, (1750, 4158)))
        @test ratio(factor, 12) ≈ documented[1] rtol=0.03
        @test ratio(factor, 40) ≈ documented[2] rtol=0.03
        @test ratio(factor, 10_000) ≈ cosh(factor)^2 rtol=0.01
    end
end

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
