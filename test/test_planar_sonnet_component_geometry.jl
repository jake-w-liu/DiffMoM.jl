using DiffMoM,Test,LinearAlgebra

# Metal strips in a 6 mm by 4 mm box, 24 by 16 cells. A polygon is a list of
# corners in mm, and native edges are counted from zero.
function _component_geometry_project(polygons,ports;component="",metal="",material="",
        technology="",dimension="",brick="")
    outline(id,v)="0 $(length(v)+1) $(isempty(metal) ? -1 : 0) N $id 1 1 100 100 0 0 0 Y\n" *
        join(("$x $y" for (x,y) in vcat(v,v[1:1])),"\n") * "\nEND\n"
    text="""
FTYP SONPROJ 19
VER "18.53"
DIM
FREQ GHZ
LNG MM
RES OH
END DIM
GEO
TMET "Lossless" 0 SUP 0 0 0 0
BMET "Lossless" 0 SUP 0 0 0 0
$(metal)$(material)BOX 1 6 4 48 32 20 0
0.5 1 1 0 0 0 1 "Air"
0.5 2 1 0 0 0 1 "Substrate"
$(technology)$(dimension)$(join("POR1 BOX\nPOLY $p 1\n$e\n$k 50 0 0 0 $x $y\n" for (k,(p,e,x,y)) in enumerate(ports)))$(component)NUM $(length(polygons)+!isempty(brick))
$(join(outline(id,v) for (id,v) in enumerate(polygons)))$(brick)END GEO
"""
    return mktempdir() do dir
        path=joinpath(dir,"component.son");write(path,text)
        read_sonnet_project(path)
    end
end
_geometry_component(ground,type,pins)="SMD 0 \"X1\"\nID 7\nGNDREF $ground\nTYPE $type\n" *
    join("SMDP 0 $x $y $side $label $k\nEXSMDP\nGNDREF AUTO\nTERMW FEED\nEND EXSMDP\n"
        for (k,(x,y,side,label)) in enumerate(pins)) * "END\n"

@testset "a FLOAT model with three pins joins the connected lines" begin
    strips=[[(0.,1.5),(2.5,1.5),(2.5,2.5),(0.,2.5)],[(3.5,1.5),(6.,1.5),(6.,2.5),(3.5,2.5)],
        [(2.5,3.),(3.5,3.),(3.5,4.),(2.5,4.)]]
    ports=[(1,3,0.,2.),(2,1,6.,2.),(3,2,3.,4.)]
    pins=[(2.5,2.,"L",4),(3.5,2.,"R",5),(3.,3.,"B",6)]
    project(ground;kw...)=_component_geometry_project(strips,ports;
        component=_geometry_component(ground,"SPARAM 0",pins),kw...)
    # The model connects its pins by 10 kS each. At 1 MHz the strips are
    # electrically short, which leaves the ideal junction of three 50 ohm
    # lines with Sii=-1/3 and Sij=2/3.
    response=(p,c,f)->(response=ComplexF64.(1e4*(3I-ones(3,3))),format=:y,z0=50)
    solve(ground)=solve_sonnet_project(project(ground),1e6;raw=true,mx=24,my=16,
        component_response=response)
    floating=solve("FLOAT")
    @test floating.s≈(2ones(3,3)-3I)/3 atol=1e-3
    # No current flows in the common node of this model, so its potential
    # cannot matter.
    @test floating.s≈solve("BOX AUTO").s rtol=1e-9
    # A dielectric brick beside the component stays in the solved problem.
    brick=project("FLOAT";material="BRI \"HiK\" 1 10 0.0 0\n",
        technology="TECHLAY BRICK \"HiKbrick\" \"HiK\" 0 0\nBRI POLY\n0 0 1 N 0 1 1 1 1 0 0 0 N\nEND\nEND\n",
        brick="BRI POLY\n0 4 1 N 11 1 1 1 1 0 0 0 N\nTLAYNAM \"HiKbrick\" INH\n" *
            "0.5 1.0\n2.0 1.0\n2.0 3.0\n0.5 3.0\nEND\n")
    @test length(sonnet_floating_model(brick,1e9;component_response=response).problem.bricks)==1
end

@testset "component terminals follow geometry dimensions" begin
    # The width of both strips is a dimension with the lower edges fixed.
    # Component and thick metal must see the same pads as in the project
    # that is drawn with the final width.
    strips(w)=[[(0.,1.5),(2.5,1.5),(2.5,1.5+w),(0.,1.5+w)],[(3.5,1.5),(6.,1.5),(6.,1.5+w),(3.5,1.5+w)]]
    ports(w)=[(1,3,0.,1.5+w/2),(2,1,6.,1.5+w/2)]
    dimension="""
VALVAR W LNG 0.5 "width"
GEOVAR W ANC YDIR 1 NSCD
POS 0 0
NOM 0.5
REF1 POLY 1 1
1
REF2 POLY 1 1
2
PS1 0
END
PS2 2
POLY 1 1
3
POLY 2 2
2
3
END
END
"""
    for metal in ("","MET \"Cu\" 1 TMM 5.8e7 0 0.25 2\n"),ground in ("BOX AUTO","FLOAT")
        component=_geometry_component(ground,"IDEAL RES 25",[(2.5,1.75,"L",3),(3.5,1.75,"R",4)])
        solve(p;kw...)=solve_sonnet_project(p,2e9;raw=true,mx=32,my=24,kw...).s
        resized=_component_geometry_project(strips(.5),ports(.5);component,metal,dimension)
        drawn=_component_geometry_project(strips(1.),ports(1.);component,metal)
        @test solve(resized;variables=Dict("W"=>1.))≈solve(drawn) rtol=1e-12
        @test solve(resized)≈solve(_component_geometry_project(strips(.5),ports(.5);component,metal)) rtol=1e-12
    end
end
