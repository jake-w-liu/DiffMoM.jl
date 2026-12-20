module DXFUnitTests
using DiffMoM, Test

@testset "DXF inch, millimetre, microinch and mil drawings have identical SI geometry" begin
    mktempdir() do dir
        path=joinpath(dir,"square.dxf")
        function square(code,w)
            header="0\nSECTION\n2\nHEADER\n9\n\$INSUNITS\n70\n$code\n0\nENDSEC\n"
            entity="0\nSECTION\n2\nENTITIES\n0\nLWPOLYLINE\n8\nCu\n90\n4\n70\n1\n"
            vertices="10\n0\n20\n0\n10\n$w\n20\n0\n10\n$w\n20\n$w\n10\n0\n20\n$w\n"
            write(path,header,entity,vertices,"0\nENDSEC\n0\nEOF\n")
            return path
        end
        expected=0.0254*[0 1 1 0; 0 0 1 1]
        for (code,width) in ((1,1),(4,25.4),(8,1_000_000),(9,1_000))
            drawing=read_dxf(square(code,width))
            @test drawing.database_unit_m≈0.0254/width rtol=2eps(Float64)
            @test only(drawing.polygons).vertices≈expected rtol=2eps(Float64)
        end
        @test_throws ArgumentError read_dxf(square(0,1))
        @test read_dxf(square(8,1);unit_m=0.0254).database_unit_m==0.0254
    end
end
end
