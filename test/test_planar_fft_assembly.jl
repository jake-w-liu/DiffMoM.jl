using DiffMoM,Test,LinearAlgebra

@testset "exact FFT retained dense fill versus independent modal assembly" begin
    for walls in (WALL_PEC,WALL_PMC)
        grid=CellGrid(.008,.006,5,4;walls)
        stack=PlanarStackup([PlanarLayer(2.2-.02im,1.,.0004),
            PlanarLayer(3.,1.1,.0006;epsr_z=4.),PlanarLayer(1.,1.,.0003)],TERM_GND,TERM_GND,grid.a,grid.b)
        sheets=[sheet_level(1,5,4),sheet_level(2,5,4)]
        for sh in sheets
            sh.mask.=true;sh.connect_west.=true;sh.connect_east.=true
            sh.connect_south.=true;sh.connect_north.=true
        end
        vl=via_level(2,5,4);vl.uni[2,2]=vl.tap[2,2]=true;vl.uni[4,3]=true
        vol=vol_level(3,5,4);vol.mask.=true
        vol.connect_west.=true;vol.connect_east.=true;vol.connect_south.=true;vol.connect_north.=true
        prob=build_planar_problem(stack,grid,sheets,[PlanarPort(1,:west,2:3,50.),
            PlanarPort(2,:north,2:4,75.)];vias=[vl],vols=[vol])
        for (mx,my) in ((7,6),(17,13))
            kw=(;mx,my,surface_zs=[.3+.2im,.5+.1im],via_sigma=5.8e7,volume_sigma=4e7)
            modal=assemble_planar_z(stack,grid,sheets,prob.basis,2pi*8e9;vias=prob.vias,vols=prob.vols,kw...)
            fft=assemble_planar_z_ufft(prob,8e9;kw...)
            @test norm(fft-modal)/norm(modal)<2e-12
            @test fft≈transpose(fft) rtol=2e-12
            direct=solve_planar(prob,8e9;method=:dense,kw...)
            fast=solve_planar(prob,8e9;method=:dense_fft,kw...)
            @test fast.y≈direct.y rtol=2e-10
            @test fast.s≈direct.s rtol=2e-10
            @test fast.currents≈direct.currents rtol=2e-10
            compact=solve_planar(prob,8e9;method=:dense_fft,retain_matrix=false,kw...)
            @test compact.z_mom===nothing
            @test compact.s≈fast.s rtol=1e-13
        end
        @test_throws ArgumentError assemble_planar_z_ufft(prob,8e9;max_bytes=1)
        @test_throws ArgumentError assemble_planar_z_ufft(prob,8e9;mx=typemax(Int))
        @test_throws ArgumentError solve_planar(prob,8e9;method=:dense_fft,max_bytes=1)
    end
    # Translated one-sided terminal spectra contain mixed sine/cosine
    # coefficients; nonuniform material and mutual sheet Gram are retained.
    grid=CellGrid(.006,.004,6,4)
    stack=PlanarStackup([PlanarLayer(1.,1.,.0005),PlanarLayer(1.,1.,.0005),PlanarLayer(1.,1.,.0005)],TERM_GND,TERM_GND,grid.a,grid.b)
    sheets=[sheet_level(1,6,4),sheet_level(2,6,4)]
    for sh in sheets
        sh.mask[2:5,2:3].=true
    end
    ports=[PlanarPort(1,:terminal_x,1,2:3,50.;metal_side=:positive),
        PlanarPort(2,:terminal_x,5,2:3,75.;metal_side=:negative)]
    prob=build_planar_problem(stack,grid,sheets,ports)
    maps=[fill(.1+.2im,6,4),fill(.3+.1im,6,4)];maps[1][3,2]=.9+.8im
    kw=(;mx=21,my=19,surface_zs=maps,sheet_coupling_zs=[.01+.01im .002;.002 .02+.01im])
    modal=assemble_planar_z(stack,grid,sheets,prob.basis,2pi*5e9;kw...)
    fft=assemble_planar_z_ufft(prob,5e9;kw...)
    @test norm(fft-modal)/norm(modal)<2e-12
end

function _fft_phase_tube_fixture(material)
    grid=CellGrid(.001,.001,12,12)
    epsr=material===:dielectric_loss ? 1-.02im : 1.
    stack=PlanarStackup([PlanarLayer(epsr,1.,.0005) for _ in 1:3],
        TERM_GND,TERM_GND,grid.a,grid.b)
    sheets=[sheet_level(2,12,12),sheet_level(1,12,12)]
    sheets[1].mask[1:8,5:8].=true;sheets[1].connect_west[5:8].=true
    sheets[2].mask[5:12,5:8].=true;sheets[2].connect_east[5:8].=true
    parts=[via_level(2,12,12) for _ in 1:2]
    for i in 5:8,j in 5:8
        sides=Int(i in (5,8))+Int(j in (5,8))
        sides>0 && (parts[sides].uni[i,j]=true)
    end
    problem=build_planar_problem(stack,grid,sheets,
        [PlanarPort(1,:west,5:8,50.),PlanarPort(2,:east,5:8,50.)];vias=parts)
    zs=material===:conductor_loss ? .25+1im : 1im
    return problem,[1/(zs*grid.dx),2/(zs*grid.dx)]
end

@testset "retained FFT assembly preserves imaginary modal phase and physical loss" begin
    for frequency in (1e6,1e8),modes in (48,192),material in (:reactive,:conductor_loss,:dielectric_loss)
        problem,sigma=_fft_phase_tube_fixture(material)
        direct=solve_planar_contracted(problem,frequency,Matrix{Float64}(I,2,2);
            method=:dense,mx=modes,my=modes,via_sigma=sigma,retain_matrix=true,max_bytes=256_000_000)
        fast=solve_planar_contracted(problem,frequency,Matrix{Float64}(I,2,2);
            method=:dense_fft,mx=modes,my=modes,via_sigma=sigma,retain_matrix=true,max_bytes=256_000_000)
        reference=direct.raw.z_mom
        @test norm(fast.raw.z_mom-reference)/norm(reference)<=2e-12
        if material===:reactive
            @test all(iszero,real.(fast.raw.z_mom))
            @test all(iszero,real.(fast.currents))
            @test all(iszero,real.(fast.y))
            @test opnorm(fast.s'*fast.s-I)<=2e-12
        elseif material===:conductor_loss
            @test real.(fast.raw.z_mom)==real.(reference)
            @test maximum(abs,real.(fast.raw.z_mom))>0
        else
            @test maximum(abs,real.(fast.raw.z_mom))>0
        end
        workspace=DiffMoM._planar_fft_workspace(problem,frequency,Val(true);
            mx=modes,my=modes,via_sigma=sigma,_fold_dense=true,max_bytes=256_000_000)
        @test (workspace isa DiffMoM._PlanarFFTBlockAssemblyWorkspace)==(modes==192)
        for fold in (false,true)
            operator=planar_ufft_operator(problem,frequency;mx=modes,my=modes,via_sigma=sigma,
                _fold_iterative=fold,max_bytes=256_000_000)
            @test (operator.folded!==nothing)==fold
            assembled=DiffMoM._planar_fft_dense_fill!(similar(reference),operator)
            @test norm(assembled-reference)/norm(reference)<=2e-12
            if material===:reactive
                @test all(iszero,real.(assembled))
            elseif material===:conductor_loss
                @test real.(assembled)==real.(reference)
            else
                @test maximum(abs,real.(assembled))>0
            end
        end
    end
end

@testset "the default assembly is the faster one that fits" begin
    grid=CellGrid(2.4e-3,1.6e-3,24,16)
    stack=PlanarStackup([PlanarLayer(4-.02im,1.,.2e-3),PlanarLayer(1.,1.,.6e-3)],TERM_GND,TERM_GND,grid.a,grid.b)
    function line(rows)
        sheet=sheet_level(1,24,16);sheet.mask[:,rows].=true
        sheet.connect_west[rows].=true;sheet.connect_east[rows].=true
        build_planar_problem(stack,grid,[sheet],[PlanarPort(1,:west,rows,50.),PlanarPort(1,:east,rows,50.)])
    end
    for (prob,method) in ((line(5:11),:dense_fft),(line(8:8),:dense))
        default=solve_planar(prob,9e9;surface_zs=.1)
        @test default.z_mom==solve_planar(prob,9e9;method,surface_zs=.1).z_mom
        other=solve_planar(prob,9e9;method=method===:dense ? :dense_fft : :dense,surface_zs=.1)
        @test default.z_mom!=other.z_mom
        @test default.s≈other.s rtol=1e-10
        contracted=solve_planar_contracted(prob,9e9,Matrix{Float64}(I,2,2);surface_zs=.1)
        @test contracted.s≈other.s rtol=1e-10
    end
    # The lattice kernels need their own memory. With less the modal sum runs.
    prob=line(5:11)
    payload=DiffMoM._planar_fft_layout(prob,true;_fold_dense=true).payload
    @test DiffMoM._planar_dense_method(prob,9e9,payload)===:dense_fft
    @test DiffMoM._planar_dense_method(prob,9e9,payload-1)===:dense
    # The transforms mix the real and imaginary parts, one of which is the
    # derivative with a complex step of the frequency.
    @test DiffMoM._planar_dense_method(prob,9e9+1e-6im,payload)===:dense
    @test_throws ArgumentError solve_planar(prob,9e9;method=:fft)
end
