using Test
using DiffMoM
using LinearAlgebra

# Independent stream writer used only for small known-coordinate fixtures.
function layout_test_u16(x)
    v=UInt16(x); UInt8[v>>8,v&0xff]
end
function layout_test_i32(x)
    v=reinterpret(UInt32,Int32(x)); UInt8[v>>24,(v>>16)&0xff,(v>>8)&0xff,v&0xff]
end
function layout_test_real(x)
    x==0 && return zeros(UInt8,8)
    power=floor(Int,log(abs(x))/log(16))+1
    mantissa=round(UInt64,abs(x)/16.0^power*2.0^56)
    UInt8[(x<0 ? 0x80 : 0x00)|(power+64),
        [(mantissa>>(8j))&0xff for j in 6:-1:0]...]
end
layout_test_record(kind,dtype,payload=UInt8[])=vcat(layout_test_u16(4+length(payload)),UInt8[kind,dtype],payload)
layout_test_string(x)=iseven(ncodeunits(x)) ? collect(codeunits(x)) : vcat(collect(codeunits(x)),0x00)
layout_test_xy(points)=reduce(vcat,layout_test_i32.(vec(points)))
function layout_test_gds(path;hierarchy=false)
    records=Vector{UInt8}[]
    put(k,d,p=UInt8[])=push!(records,layout_test_record(k,d,p))
    put(0,2,layout_test_u16(600)); put(1,2,zeros(UInt8,24)); put(2,6,layout_test_string("TEST"))
    put(3,5,vcat(layout_test_real(.001),layout_test_real(1e-6)))
    put(5,2,zeros(UInt8,24)); put(6,6,layout_test_string("RECT"))
    put(8,0); put(13,2,layout_test_u16(1)); put(14,2,layout_test_u16(0))
    vertices=hierarchy ? [0 4 4 0 0;0 0 2 2 0] : [0 1000 1000 0 0;375 375 625 625 375]
    put(16,3,layout_test_xy(vertices)); put(17,0); put(7,0)
    if hierarchy
        put(5,2,zeros(UInt8,24)); put(6,6,layout_test_string("TOP"))
        put(10,0); put(18,6,layout_test_string("RECT")); put(26,1,layout_test_u16(0x8000))
        put(27,5,layout_test_real(2.)); put(28,5,layout_test_real(90.)); put(16,3,layout_test_xy(reshape([10,20],2,1))); put(17,0)
        put(11,0); put(18,6,layout_test_string("RECT")); put(19,2,vcat(layout_test_u16(2),layout_test_u16(3)))
        put(16,3,layout_test_xy([0 8 0;0 0 12])); put(17,0); put(7,0)
    end
    put(4,0); write(path,reduce(vcat,records)); return path
end

# Elements, cells and libraries in database units of 1 nm.
layout_test_element(kind,points;layer=1,fields=())=vcat(layout_test_record(kind,0),
    layout_test_record(13,2,layout_test_u16(layer)),layout_test_record(14,2,layout_test_u16(0)),
    (layout_test_record(f...) for f in fields)...,layout_test_record(16,3,layout_test_xy(points)),layout_test_record(17,0))
layout_test_path(points,width)=layout_test_element(9,points;fields=((15,3,layout_test_i32(width)),))
layout_test_boundary(points;layer=1)=layout_test_element(8,hcat(points,points[:,1]);layer)
layout_test_reference(name)=vcat(layout_test_record(10,0),layout_test_record(18,6,layout_test_string(name)),
    layout_test_record(16,3,layout_test_xy([0;0;;])),layout_test_record(17,0))
layout_test_array(name,columns,rows)=vcat(layout_test_record(11,0),layout_test_record(18,6,layout_test_string(name)),
    layout_test_record(19,2,vcat(layout_test_u16(columns),layout_test_u16(rows))),
    layout_test_record(16,3,layout_test_xy([0 1000columns 0;0 0 1000rows])),layout_test_record(17,0))
layout_test_cell(name,elements...)=vcat(layout_test_record(5,2,zeros(UInt8,24)),
    layout_test_record(6,6,layout_test_string(name)),elements...,layout_test_record(7,0))
layout_test_library(cells...)=vcat(layout_test_record(0,2,layout_test_u16(600)),
    layout_test_record(1,2,zeros(UInt8,24)),layout_test_record(2,6,layout_test_string("TEST")),
    layout_test_record(3,5,vcat(layout_test_real(1e-3),layout_test_real(1e-9))),cells...,layout_test_record(4,0))
layout_test_dxf(entities...)="0\nSECTION\n2\nHEADER\n9\n\$INSUNITS\n70\n4\n0\nENDSEC\n0\nSECTION\n2\nENTITIES\n"*
    join(entities)*"0\nENDSEC\n0\nEOF\n"
layout_test_read(reader,content;kw...)=mktempdir() do dir
    file=joinpath(dir,"layout"); write(file,content); reader(file;kw...)
end
# Number of 1 um cells that a drawing covers in a box of 200 um. The port sits
# on a strip at the lower wall, on a layer of its own.
function layout_test_cells(document)
    strip=LayoutPolygon((7,0),[5 195 195 5;5 5 9 9].*1e-6)
    drawing=PlanarLayoutDocument("",[strip;document.polygons],[],1e-9)
    stack=PlanarStackup([PlanarLayer(1.,1.,1e-4),PlanarLayer(4.,1.,1e-4)],TERM_GND,TERM_GND,200e-6,200e-6)
    layout=layout_planar_layout(drawing,stack,CellGrid(200e-6,200e-6,200,200),
        Dict((7,0)=>1,(1,0)=>1,"Cu"=>1),[PlanarPort(1,:x,100,6:9,50.)])
    return count(@view layout.problem.sheets[1].mask[:,11:end])
end
layout_test_cells(elements::Vector{UInt8}...)=layout_test_cells(layout_test_read(read_gdsii,
    layout_test_library(layout_test_cell("TOP",elements...))))

@testset "GDSII polygons with holes" begin
    um(points)=layout_test_boundary(round.(Int,1000 .*(100 .+points)))
    # Outline 10 x 10 with a hole 4 x 4 that is joined by a cut line. In the
    # second one a cut line leads on to a hole 2 x 1.
    @test layout_test_cells(um([0 10 10 0 0 3 3 7 7 3 3 0;0 0 10 10 5 5 7 7 3 3 5 5]))==84
    @test layout_test_cells(um([0 20 20 0 0 3 3 7 7 9 9 11 11 9 9 7 7 3 3 0;
        0 0 10 10 5 5 7 7 5 5 6 6 5 5 5 5 3 3 5 5]))==182
    # A ring with sloping sides and a sloping cut line.
    ring=[25 0 -50 0 50 25 10 20 0 -20 0 10;25 50 0 -50 0 25 10 0 -20 0 20 10]
    @test layout_test_cells(um(ring.+[.3,.1]))==count(20<abs(i-100.8)+abs(j-100.6)<50 for i in 1:200,j in 1:200)
    # Edges that cross, two squares that overlap, and a hole that runs in the
    # same direction as the outline, which other programs fill.
    @test_throws ArgumentError layout_test_cells(um([0 10 10 0;0 10 0 9]))
    @test_throws ArgumentError layout_test_cells(um([10 10 5 0 0 10 10 15 15 5 5 5;5 10 10 10 0 0 5 5 15 15 10 5]))
    @test_throws ArgumentError layout_test_cells(um([0 10 10 0 0 3 3 7 7 3 3 0;0 0 10 10 5 5 3 3 7 7 5 5]))
end

@testset "Drawn paths with small bends" begin
    # Two parts of 50 um with a bend of 5.7 degrees, 6 um wide. The join at the
    # bend has an area of 0.45 um^2 and covers no cell center.
    @test abs(layout_test_cells(layout_test_path([50000 100000 149750;100000 100000 105000],6000))-600)<=12
    # Wide DXF polyline: 50 um straight, a quarter circle of radius 20 um, 30 um.
    vertex(x,y,bulge=0)="10\n$x\n20\n$y\n42\n$bulge\n"
    line="0\nLWPOLYLINE\n8\nCu\n90\n4\n70\n0\n43\n0.006\n"*vertex(.02,.1)*vertex(.07,.1,tan(pi/8))*vertex(.09,.12)*vertex(.09,.15)
    for curve_tolerance in (1e-7,1e-9)
        document=layout_test_read(read_dxf,layout_test_dxf(line);curve_tolerance)
        @test abs(layout_test_cells(document)-6*(80+10pi))<=12
    end
    # A path that covers no cell center at all, and one that leaves the box.
    @test_throws ArgumentError layout_test_cells(layout_test_path([50100 50900;100000 100000],100))
    @test_throws ArgumentError layout_test_cells(layout_test_path([50000 100000 100000;100000 100000 230000],6000))
end

@testset "GDSII padding, center lines and repeated points" begin
    square=layout_test_boundary([0 1000 1000 0;0 0 1000 1000])
    library(elements...)=layout_test_library(layout_test_cell("TOP",elements...))
    # Null words fill the last block of 2048 bytes; anything else is an error.
    padded=vcat(library(square),zeros(UInt8,2048-length(library(square))))
    @test length(layout_test_read(read_gdsii,padded).polygons)==1
    @test_throws ArgumentError layout_test_read(read_gdsii,vcat(library(square),UInt8[0,0,1,0]))
    # A path of width zero marks a line and has no area.
    document=layout_test_read(read_gdsii,library(square,layout_test_path([0 5000 5000;0 0 3000],0)))
    @test length(document.polygons)==1
    @test only(document.annotations).kind==:path && only(document.annotations).positions≈[0 5e-6 5e-6;0 0 3e-6]
    # Repeated points change nothing.
    points=[0 5000 5000;0 0 3000]
    once,twice=(layout_test_read(read_gdsii,library(layout_test_path(p,200))).polygons for p in (points,points[:,[1,1,2,2,2,3]]))
    @test [p.vertices for p in twice]==[p.vertices for p in once]
    @test_throws ArgumentError layout_test_read(read_gdsii,library(layout_test_path(points[:,[1,1]],200)))
end

@testset "GDSII hierarchies with many copies" begin
    # Every cell holds the one before it twice: 2^50 copies of the first cell.
    nested(first...;depth=50)=layout_test_library(layout_test_cell("A0",first...),
        (layout_test_cell("A$k",layout_test_reference("A$(k-1)"),layout_test_reference("A$(k-1)")) for k in 1:depth)...)
    text=layout_test_element(12,[0;0;;])
    square=layout_test_boundary([0 1000 1000 0;0 0 1000 1000])
    read(content;kw...)=layout_test_read(read_gdsii,content;kw...)
    seconds=@elapsed begin
        @test isempty(read(nested()).polygons)
        @test_throws ArgumentError read(nested(square);max_elements=1000)
        @test_throws ArgumentError read(nested(text);max_elements=1000)
        empty_array=layout_test_library(layout_test_cell("NONE"),layout_test_cell("TOP",square,layout_test_array("NONE",30000,30000)))
        @test length(read(empty_array).polygons)==1
    end
    @test seconds<30
    # Polygons and annotations are limited separately, up to the exact number.
    small=nested(square,text;depth=3)
    @test length(read(small;max_elements=8).polygons)==length(read(small;max_elements=8).annotations)==8
    @test_throws ArgumentError read(small;max_elements=7)
    loop=layout_test_library(layout_test_cell("A",layout_test_reference("B")),layout_test_cell("B",layout_test_reference("A")))
    @test_throws ArgumentError read(loop;topcell="A")
    @test_throws ArgumentError read(layout_test_library(layout_test_cell("TOP",layout_test_reference("ABSENT"))))
    @test_throws ArgumentError read(layout_test_library(layout_test_cell("NONE"),layout_test_cell("TOP",layout_test_array("NONE",0,3))))
end

layout_test_polyline(points;fields="")="0\nLWPOLYLINE\n8\nCu\n90\n$(size(points,2))\n70\n1\n"*fields*
    join("10\n$x\n20\n$y\n" for (x,y) in eachcol(points))
layout_test_vertex(x,y;fields="")="0\nVERTEX\n8\nCu\n10\n$x\n20\n$y\n"*fields
layout_test_polygons(entities...;kw...)=layout_test_read(read_dxf,layout_test_dxf(entities...);kw...).polygons
@testset "DXF paper space and invisible entities" begin
    square=[0 1 1 0;0 0 1 1]; frame=[-9 9 9 -9;-9 -9 9 9]
    old(fields)="0\nPOLYLINE\n8\nCu\n66\n1\n70\n1\n"*fields*join(layout_test_vertex(p...) for p in eachcol(frame))*"0\nSEQEND\n"
    for hidden in ("67\n1\n","60\n1\n")
        polygons=layout_test_polygons(layout_test_polyline(frame;fields=hidden),old(hidden),layout_test_polyline(square),
            "0\nVIEWPORT\n8\n0\n"*hidden)
        @test only(polygons).vertices≈1e-3square
    end
    @test length(layout_test_polygons(old("67\n0\n60\n0\n"),layout_test_polyline(square)))==2
end

@testset "DXF polyline fitted with a spline" begin
    # The file holds the control points (flag 16) and the points of the curve (flag 8).
    control=[0 10 10 0;0 0 10 10]; curve=[5 .+3 .*cospi.((0:7)./4)';5 .+3 .*sinpi.((0:7)./4)']
    rows(points,flag)=join(layout_test_vertex(p...;fields="70\n$flag\n") for p in eachcol(points))
    polygon=only(layout_test_polygons("0\nPOLYLINE\n8\nCu\n66\n1\n70\n5\n75\n5\n"*rows(control,16)*rows(curve,8)*"0\nSEQEND\n"))
    @test polygon.vertices≈1e-3curve
end

@testset "DXF entities with missing coordinates" begin
    corners(kind,n)="0\n$kind\n8\nCu\n"*join("$(10+j)\n$x\n$(20+j)\n$y\n" for (j,(x,y)) in zip(0:n-1,((5,5),(6,5),(5,6),(6,6))))
    for kind in ("SOLID","TRACE","3DFACE")
        # A triangle has three corners only.
        @test only(layout_test_polygons(corners(kind,3))).vertices≈1e-3*[5 6 5;5 5 6]
        @test_throws ArgumentError layout_test_polygons(corners(kind,2))
        @test_throws ArgumentError layout_test_polygons(corners(kind,3)*"13\n6\n")
    end
    @test only(layout_test_polygons(corners("SOLID",4))).vertices≈1e-3*[5 6 6 5;5 5 6 6]
    @test_throws ArgumentError layout_test_polygons("0\nCIRCLE\n8\nCu\n40\n1\n";circle_segments=8)
    @test_throws ArgumentError layout_test_polygons("0\nPOLYLINE\n8\nCu\n66\n1\n70\n1\n"*layout_test_vertex(1,1)*
        "0\nVERTEX\n8\nCu\n10\n2\n"*layout_test_vertex(2,2)*"0\nSEQEND\n")
end

@testset "DXF comments, blank last lines and repeated points" begin
    square=[0 1 1 0;0 0 1 1]
    plain=layout_test_dxf(layout_test_polyline(square))
    vertices(text)=only(layout_test_read(read_dxf,text).polygons).vertices
    @test vertices(plain*"\n")==vertices(plain*"\n  \n")==vertices(plain)
    @test vertices("999\nwritten by hand\n"*replace(plain,"ENTITIES\n"=>"ENTITIES\n999\nmetal\n"))==vertices(plain)
    @test_throws ArgumentError layout_test_read(read_dxf,plain*"0\n")
    # A closed wide line may give its first point again at the end.
    wide(points)=[p.vertices for p in layout_test_polygons(layout_test_polyline(points;fields="43\n0.1\n"))]
    @test Set(wide(square[:,[1,2,3,4,1]]))==Set(wide(square))
end

@testset "GDSII boundary in several XY records" begin
    # A circle of 10000 points, more than one record can hold.
    points=round.(Int,1e6 .*reduce(hcat,[[cospi(k/5000),sinpi(k/5000)] for k in 0:10000]))
    fields=[(16,3,layout_test_xy(points[:,range])) for range in (1:6000,6001:10000)]
    circle=layout_test_element(8,points[:,10001:10001];fields)
    polygon=only(layout_test_read(read_gdsii,layout_test_library(layout_test_cell("TOP",circle))).polygons)
    @test polygon.vertices≈1e-9points
end

@testset "GDSII/DXF physical layout import" begin
    mktempdir() do dir
        file=layout_test_gds(joinpath(dir,"line.gds"))
        doc=read_gdsii(file)
        @test doc isa PlanarLayoutDocument
        @test doc.database_unit_m≈1e-6 rtol=1e-14
        @test length(doc.polygons)==1
        @test doc.polygons[1].layer==(1,0)
        @test doc.polygons[1].vertices≈[0 .001 .001 0 0;.000375 .000375 .000625 .000625 .000375]
        @test_throws ArgumentError read_gdsii(file;max_bytes=10)
        @test_throws ArgumentError read_gdsii(file;topcell="absent")
        file2=layout_test_gds(joinpath(dir,"hierarchy.gds");hierarchy=true)
        hierarchy=read_gdsii(file2)
        @test length(hierarchy.polygons)==7
        @test minimum(hierarchy.polygons[1].vertices;dims=2)≈[10e-6;20e-6;;]
        @test maximum(hierarchy.polygons[1].vertices;dims=2)≈[14e-6;28e-6;;]
        @test minimum(hierarchy.polygons[7].vertices;dims=2)≈[4e-6;8e-6;;]
        @test maximum(hierarchy.polygons[7].vertices;dims=2)≈[8e-6;10e-6;;]
        @test_throws ArgumentError read_gdsii(file2;max_elements=3)
        damaged=joinpath(dir,"truncated.gds"); write(damaged,read(file)[1:end-1])
        @test_throws ArgumentError read_gdsii(damaged)

        dxf=joinpath(dir,"line.dxf")
        text="0\nSECTION\n2\nHEADER\n9\n\$INSUNITS\n70\n4\n0\nENDSEC\n0\nSECTION\n2\nENTITIES\n0\nLWPOLYLINE\n8\nCu\n90\n4\n70\n1\n10\n0\n20\n.375\n10\n1\n20\n.375\n10\n1\n20\n.625\n10\n0\n20\n.625\n0\nENDSEC\n0\nEOF\n"
        write(dxf,text); drawing=read_dxf(dxf)
        @test drawing.database_unit_m==.001
        @test drawing.polygons[1].layer=="Cu"
        @test drawing.polygons[1].vertices≈doc.polygons[1].vertices[:,1:4]
        write(dxf,replace(text,"70\n4\n"=>"70\n0\n";count=1))
        @test_throws ArgumentError read_dxf(dxf)
        @test read_dxf(dxf;unit_m=.001).polygons[1].vertices≈drawing.polygons[1].vertices
        write(dxf,replace(text,"LWPOLYLINE"=>"HATCH"))
        @test_throws ArgumentError read_dxf(dxf)
        write(dxf,replace(text,"90\n4"=>"90\n5"))
        @test_throws ArgumentError read_dxf(dxf)

        # Independent hand-built geometry and EM solve, not a parser roundtrip.
        stack=PlanarStackup([PlanarLayer(1.,1.,.0005),PlanarLayer(1.,1.,.0005)],TERM_GND,TERM_GND,.001,.001)
        grid=CellGrid(.001,.001,16,16)
        ports=[PlanarPort(1,:west,7:10,50.),PlanarPort(1,:east,7:10,50.)]
        imported=layout_planar_layout(doc,stack,grid,Dict((1,0)=>1),ports)
        direct=sheet_level(1,16,16); rasterize_rect!(direct,grid,0.,.001,.000375,.000625;connected=true)
        reference=build_planar_problem(stack,grid,[direct],ports)
        @test imported.problem.sheets[1].mask==direct.mask
        @test imported.problem.sheets[1].connect_west==direct.connect_west
        @test solve_planar(imported,1e9;mx=32,my=32).s≈solve_planar(reference,1e9;mx=32,my=32).s atol=1e-12
        copper=layout_planar_layout(doc,stack,grid,Dict((1,0)=>(interface=1,metal="film")),ports;metals=Dict("film"=>(f->2+0im)))
        @test solve_planar(copper,1e9;mx=32,my=32).s≈solve_planar(reference,1e9;mx=32,my=32,surface_zs=2.).s atol=1e-12
        @test_throws ArgumentError layout_planar_layout(doc,stack,grid,Dict(),ports)
        @test_throws ArgumentError layout_planar_layout(doc,stack,grid,Dict((1,0)=>3),ports)
        @test_throws ArgumentError layout_planar_layout(doc,stack,grid,Dict((1,0)=>1),ports;max_bytes=1)
        @test_throws ArgumentError layout_planar_layout(doc,stack,grid,Dict((1,0)=>1),ports;linear_transform=zeros(2,2))
    end
end
