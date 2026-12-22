using DiffMoM, Test, LinearAlgebra

@testset "dense modal contractions: contiguous and repeated interfaces" begin
    for walls in (WALL_PEC, WALL_PMC), interfaces in ([1,2], [1,2,1])
        grid = CellGrid(.006,.003,6,3; walls)
        stack = PlanarStackup([PlanarLayer(2-.02im,1.,.0004),
            PlanarLayer(3.,1.,.0006),PlanarLayer(1.,1.,.0005)],
            TERM_GND,TERM_GND,grid.a,grid.b)
        sheets = [sheet_level(level,6,3) for level in interfaces]
        sheets[1].mask[1:2,:] .= true
        sheets[2].mask .= true
        length(sheets)==3 && (sheets[3].mask[5:6,:] .= true)
        basis = build_planar_basis(grid,sheets,PlanarPort[])
        prob = PlanarProblem(stack,grid,sheets,PlanarPort[],basis)
        kwargs = (; mx=17,my=11,surface_zs=.2+.1im)
        # The exact FFT signed-kernel fill is independent of the grouped
        # matrix contraction and preserves every supplied modal index.
        expected = assemble_planar_z_ufft(prob,4e9;kwargs...)
        for block in (1,7,512)
            actual = assemble_planar_z(stack,grid,sheets,basis,2pi*4e9;
                block,kwargs...)
            @test actual ≈ expected rtol=3e-12 atol=1e-15
            @test actual ≈ transpose(actual) rtol=3e-12 atol=1e-15
        end
    end
end

@testset "dense modal contractions: interleaved unknowns of vias, volumes and bricks" begin
    # Vias with both axial shapes put the unknowns of two elements in turn,
    # and a volume conductor and a brick of one layer share an element.
    grid = CellGrid(1.2e-3,1e-3,12,10)
    stack = PlanarStackup([PlanarLayer(4-.01im,1.,.1e-3),PlanarLayer(2.2,1.,.2e-3),
        PlanarLayer(1.,1.,.5e-3)],TERM_GND,TERM_GND,grid.a,grid.b)
    upper,lower = sheet_level(2,12,10),sheet_level(1,12,10)
    upper.mask[2:9,4:6] .= true
    lower.mask[5:11,5:8] .= true
    vias = [via_level(2,12,10),via_level(1,12,10)]
    vias[1].uni[5:7,5:6] .= true;vias[1].tap[5:6,5:6] .= true
    vias[2].uni[8:10,6:7] .= true;vias[2].tap[9:10,6:7] .= true
    metal = vol_level(2,12,10);metal.mask[2:4,2:3] .= true
    brick = brick_level(2,12,10,6.);brick.mask[8:11,2:4] .= true
    prob = build_planar_problem(stack,grid,[upper,lower],[PlanarPort(1,:x,5,4:6,50.)];
        vias,vols=[metal],bricks=[brick])
    kwargs = (; mx=17,my=13,surface_zs=.2+.1im,via_sigma=1e6)
    expected = assemble_planar_z_ufft(prob,20e9;kwargs...)
    scale = Diagonal(1 ./ sqrt.(abs.(diag(expected))))
    for block in (1,7,512)
        actual = assemble_planar_z(stack,grid,prob.sheets,prob.basis,2pi*20e9;
            vias,vols=prob.vols,bricks=prob.bricks,block,kwargs...)
        @test norm(scale*(actual-expected)*scale) < 1e-12
    end
end
