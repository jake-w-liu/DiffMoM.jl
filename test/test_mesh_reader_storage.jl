module MeshLineStorageTests
using DiffMoM, Test

@testset "Contiguous and split mesh records retain their own bytes" begin
    for keep in (false,true), shift in (-2,-1,0,1)
        size=DiffMoM._MESH_INPUT_SCAN_BUFFER_BYTES+shift
        text="α"*"a"^(size-2)*"\r\nnext\n\r\n\n"*"b"^size*"\nlast"
        reader=DiffMoM._BoundedMeshTextIO(IOBuffer(text),"synthetic";max_line_bytes=size)
        expected=readlines(IOBuffer(text);keep)
        @test collect(eachline(reader;keep))==expected
        seekstart(reader)
        @test collect(eachline(reader;keep))==expected
        too_short=DiffMoM._BoundedMeshTextIO(IOBuffer(text),"synthetic";max_line_bytes=size-1)
        @test_throws ArgumentError readline(too_short;keep)
    end
end

@testset "Repeated STL positions and tolerance ties keep earliest and nearest" begin
    for shift in (0.,2.0^42)
        merger=DiffMoM._new_stl_vertex_merger(1.0)
        add(x)=DiffMoM._merge_stl_vertex!(merger,(x,0.,0.))
        @test add(0.)==1
        id=add(shift)
        @test add(shift+1.5)==id+1
        @test add(shift+.75)==id
        @test add(shift+1.)==id+1
        @test add(shift)==id
        @test add(shift+1.5)==id+1
    end
end
end
