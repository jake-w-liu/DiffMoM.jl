# Along its current a basis function does not radiate, and the parts of its two triangles
# cancel. Such directions must need no more memory than others.
@testset "Radiation vectors along the currents" begin
    mesh = make_rect_plate(2.0, 2.0, 10, 10)
    rwg = build_rwg(mesh)
    function memory(azimuth)
        grid = SphGrid(repeat([cos(azimuth), sin(azimuth), 0.0], 1, 40),
                       fill(π / 2, 40), fill(azimuth, 40), ones(40))
        radiation_vectors(mesh, rwg, grid, 2π)
        return @allocated radiation_vectors(mesh, rwg, grid, 2π)
    end
    usual = memory(0.3)
    for azimuth in (0.0, π / 4, π / 2, π)
        @test memory(azimuth) <= usual + 10_000
    end
end
