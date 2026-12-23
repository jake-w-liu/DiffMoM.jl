using Test
using DiffMoM

# Plotly draws an axis with the length given by `aspectratio`, whatever its limits are.
# A meter is equally long on every axis if the limits divided by these lengths agree.
function scene_ranges(scene)
    @test scene[:aspectmode] == "manual"
    ranges = [scene[axis][:range] for axis in (:xaxis, :yaxis, :zaxis)]
    lengths = [scene[:aspectratio][axis] for axis in (:x, :y, :z)]
    @test maximum(lengths) == 1
    meters = [(range[2] - range[1]) / length for (range, length) in zip(ranges, lengths)]
    @test meters ≈ fill(meters[1], 3)
    return ranges
end
encloses(ranges, mesh) =
    all(ranges[i][1] <= x <= ranges[i][2] for i in 1:3 for x in mesh.xyz[i, :])

@testset "Mesh figures preserve physical coordinate scale" begin
    mesh = make_bent_slotted_panel(; max_edge=0.05)
    @test encloses(scene_ranges(plot_mesh_wireframe(mesh).layout[:scene]), mesh)
    explicit = plot_mesh_wireframe(mesh;
        xlims=(-0.25, 0.25), ylims=(-0.2, 0.2), zlims=(0.0, 0.2))
    @test scene_ranges(explicit.layout[:scene]) == [[-0.25, 0.25], [-0.2, 0.2], [0.0, 0.2]]
    @test_throws ArgumentError plot_mesh_wireframe(mesh; zlims=(0.1, 0.1))

    # A flat plate of 3 mm had a z axis of 2 m.
    plate = make_rect_plate(3e-3, 1e-3, 3, 1)
    ranges = scene_ranges(plot_mesh_wireframe(plate).layout[:scene])
    @test encloses(ranges, plate)
    @test all(range -> 3e-3 < range[2] - range[1] < 3.2e-3, ranges)

    comparison = plot_mesh_comparison(mesh, plate)
    ranges = scene_ranges(comparison.layout[:scene])
    @test encloses(ranges, mesh) && encloses(ranges, plate)
    @test scene_ranges(comparison.layout[:scene2]) == ranges
end
