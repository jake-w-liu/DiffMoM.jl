using DiffMoM,Test,LinearAlgebra
if !isdefined(DiffMoM,:read_gerber)
    Base.include(DiffMoM,joinpath(@__DIR__,"..","src","planar","PlanarArtworkIO.jl"))
    Base.include(DiffMoM,joinpath(@__DIR__,"..","src","planar","PlanarGerberIO.jl"))
end
function _test_gerber_text(body;header="%FSLAX36Y36*%\n%MOMM*%\n",kw...)
    mktempdir() do directory
        path=joinpath(directory,"metal.gbr");write(path,header*body)
        return read_gerber(path;kw...)
    end
end
_gerber_member(doc,x,y)=begin
    occupied=false
    for object in doc.objects
        DiffMoM._artwork_contains(object.shape,x*1e-3,y*1e-3) && (occupied=object.dark)
    end
    occupied
end

@testset "Gerber analytic polarity, standard apertures and metadata" begin
    body=raw"""
%TF.FileFunction,Copper,L1,Top*%
%TA.AperFunction,Conductor*%
%ADD10C,2X1*%
%ADD11R,0.2X0.2*%
%ADD12O,3X1*%
%ADD13P,2X4X45*%
%TO.N,signal*%
D11*X0Y0D03*
D10*X0Y0D03*
%LPC*%D11*X800000Y0D03*
%LPD*%D12*X5000000Y0D03*
D13*X10000000Y0D03*
M02*
"""
    doc=_test_gerber_text(body)
    @test length(doc.objects)==5
    @test _gerber_member(doc,0,0) # aperture hole is transparent to old copper
    @test !_gerber_member(doc,.3,0)
    @test _gerber_member(doc,.6,0)
    @test !_gerber_member(doc,.8,0) # LPC clears the preceding circular object
    @test _gerber_member(doc,6.3,0)
    @test !_gerber_member(doc,6.3,.45)
    @test _gerber_member(doc,10.6,.6)
    @test !_gerber_member(doc,10.8,0)
    @test doc.attributes[".FileFunction"]==["Copper","L1","Top"]
    @test doc.objects[1].attributes[".AperFunction"]==["Conductor"]
    @test doc.objects[1].attributes[".N"]==["signal"]
    doc=_test_gerber_text("%ADD10C,1*%\nD10*X01Y02D03*M02*";header="%FSTAX24Y24*%%MOMM*%")
    @test collect(doc.objects[1].bounds)≈[.0005,.0015,.0015,.0025]
    doc=_test_gerber_text("%ADD10C,1*%D10*X1000000Y0D03*X1000000D03*M02*";header="%FSLIX36Y36*%%MOMM*%")
    @test _gerber_member(doc,1,0) && _gerber_member(doc,2,0)
end

@testset "Gerber macro arithmetic, butt ends and transformed holes" begin
    body=raw"""
%AMHole*$3=$1/2+0*21,1,$1,$1,0,0,0*1,0,$3,0,0*%
%AMVector*20,1,1,0,0,2,0,0*%
%AMThermal*7,0,0,4,2,0.4,0*%
%AMTriangle*4,1,3,0,0,2,0,0,2,0,0,0*%
%ADD10Hole,4*%%ADD11Vector*%%ADD12Thermal*%%ADD13Triangle*%
D10*X0Y0D03*
D11*X10000000Y0D03*
D12*X20000000Y0D03*
%LMX*%%LR90*%D13*X30000000Y0D03*
M02*
"""
    doc=_test_gerber_text(body)
    @test !_gerber_member(doc,0,0)
    @test _gerber_member(doc,1.5,0)
    @test !_gerber_member(doc,9.9,0) # macro vector lines have butt ends
    @test _gerber_member(doc,10.1,.4)
    @test !_gerber_member(doc,20,1.5)
    @test _gerber_member(doc,21.1,1.1)
    @test !_gerber_member(doc,20.5,.5)
    @test _gerber_member(doc,29.5,-.5)
    @test !_gerber_member(doc,30.5,.5)
    @test DiffMoM._gerber_expression(raw"$99+1+2+3",Dict{Int,Float64}())==6
    @test DiffMoM._gerber_expression("2x3x4",Dict{Int,Float64}())==24
    for (text,value) in (("1.",1),("-2.",-2),("1.x\$1",.5),("2./\$1",4),("1.+2.",3),("3.-1.x\$1",2.5),
            ("(2.)x.5",1),("10.x1.5",15),("\$1x2.",1))
        @test DiffMoM._gerber_expression(text,Dict(1=>.5))==value
    end
    @test_throws ArgumentError DiffMoM._gerber_expression("run(`calc`)",Dict{Int,Float64}())
    @test_throws ArgumentError DiffMoM._gerber_expression("1/0",Dict{Int,Float64}())
end

@testset "Gerber circular drawings, curved regions and cut-in hole" begin
    body="%ADD10C,0.2*%D10*G75*X2000000Y0D02*G03*X0Y2000000I-2000000J0D01*M02*"
    doc=_test_gerber_text(body)
    @test _gerber_member(doc,sqrt(2),sqrt(2))
    @test !_gerber_member(doc,-sqrt(2),sqrt(2))
    @test _gerber_member(doc,2,-.05) # circular aperture endpoint
    body="G75*G36*X1000000Y0D02*G03*X1000000Y0I-1000000J0D01*G37*M02*"
    doc=_test_gerber_text(body)
    for x in range(-.95,.95;length=17),y in range(-.93,.93;length=16)
        @test _gerber_member(doc,x,y)==(hypot(x,y)<1)
    end
    body="G36*X0Y0D02*X4000000Y0D01*X4000000Y4000000D01*X0Y4000000D01*X0Y2000000D01*X1000000Y2000000D01*X1000000Y3000000D01*X3000000Y3000000D01*X3000000Y1000000D01*X1000000Y1000000D01*X1000000Y2000000D01*X0Y2000000D01*X0Y0D01*G37*M02*"
    doc=_test_gerber_text(body)
    @test _gerber_member(doc,.5,.5)
    @test !_gerber_member(doc,2,2)
    @test _gerber_member(doc,3.5,2)
    @test_throws ArgumentError _test_gerber_text("G36*X0Y0D02*X1000000Y0D01*G37*M02*")
end

@testset "Gerber block/repeat image order and solver lowering" begin
    body="%ADD10C,2*%%ADD11C,1*%%ABD20*%D10*X0Y0D03*%LPC*%D11*X0Y0D03*%AB*%%LPD*%%SRX2Y2I3J3*%D20*X2000000Y2000000D03*%SR*%M02*"
    doc=_test_gerber_text(body)
    @test length(doc.objects)==8
    @test !_gerber_member(doc,2,2)
    @test _gerber_member(doc,2.7,2)
    @test _gerber_member(doc,5.7,5)
    grid=CellGrid(.008,.008,16,16);masks=artwork_cell_masks(doc,grid)
    @test count(masks["metal"])==32
    stack=PlanarStackup([PlanarLayer(1.,1.,.001)],TERM_GND,TERM_GND,grid.a,grid.b)
    prob=artwork_planar_problem(doc,stack,grid,Dict("metal"=>(;kind=:sheet,interface=0)),PlanarPort[])
    @test prob.sheets[1].mask==masks["metal"]
    @test_throws ArgumentError artwork_cell_masks(doc,grid;max_bytes=1)
    @test_throws ArgumentError artwork_planar_problem(doc,stack,grid,Dict(),PlanarPort[])
    @test_throws ArgumentError _test_gerber_text(body;max_objects=3)
    @test_throws ArgumentError _test_gerber_text(body;max_bytes=1)
    @test_throws ArgumentError _test_gerber_text("%ADD10C,1*%D10*X0Y0D03*")
    @test_throws ArgumentError _test_gerber_text("%KO*%M02*")
    negative=_test_gerber_text("%IPNEG*%M02*")
    @test all(artwork_cell_masks(negative,grid)["metal"])
    prob=artwork_planar_problem(negative,stack,grid,Dict("metal"=>(;kind=:sheet,interface=0)),PlanarPort[])
    @test all(prob.sheets[1].mask)
    block="%ADD10C,2*%%ADD11C,1*%%ABD20*%D10*X0Y0D03*%LPC*%D11*X0Y0D03*%AB*%%LPD*%D11*X0Y0D03*D20*X0Y0D03*"
    cleared=_test_gerber_text(block*"M02*")
    @test !_gerber_member(cleared,0,0) # block clear erases earlier pad
    @test _gerber_member(cleared,.7,0)
    toggled=_test_gerber_text(block*"%LPC*%D20*X0Y0D03*M02*")
    @test _gerber_member(toggled,0,0) # LPC toggles all block object polarities
    @test !_gerber_member(toggled,.7,0)
    @test_throws ArgumentError _test_gerber_text("%ADD10C,1*%%ABD20*%D10*X0Y0D03*%AB*%D20*X0D03*M02*")
end

@testset "Gerber arcs with a short chord" begin
    # One unit of the file between the endpoints: a ring and a disc around zero.
    arc="G75*X10000000Y0D02*G03*X10000001Y-1I-10000000J0D01*"
    ring=_test_gerber_text("%ADD10C,0.1*%D10*"*arc*"M02*")
    disc=_test_gerber_text("G36*"*arc*"G01*X10000000Y0D01*G37*M02*")
    for angle in range(0,2pi;length=61),radius in (9.94,9.96,10.04,10.06)
        x,y=radius*cos(angle),radius*sin(angle)
        @test _gerber_member(ring,x,y)==(9.95<radius<10.05)
        @test _gerber_member(disc,x,y)==(radius<10)
    end
    # Slit of 10 mil in a ring, stop point rounded by one unit of 0.1 mil.
    inch="%FSLAX24Y24*%%MOIN*%"
    slit=_test_gerber_text("%ADD10C,0.01*%D10*G75*X5000Y0D02*G03*X5000Y-101I-5000J0D01*M02*";header=inch)
    @test all(isapprox.(25.4e-3.*(-.505,.505,-.505,.505),slit.objects[1].bounds;atol=2.54e-6))
    # Disc of 0.1 inch radius from 800 short arcs with rounded endpoints.
    p(k)=round.(Int,1000 .*(cospi(k/400),sinpi(k/400)))
    pieces=join("X$(p(k)[1])Y$(p(k)[2])I$(-p(k-1)[1])J$(-p(k-1)[2])D01*" for k in 1:800 if p(k)!=p(k-1))
    disc=_test_gerber_text("G36*G75*X1000Y0D02*G03*"*pieces*"G37*M02*";header=inch)
    for angle in range(0,2pi;length=61),radius in (.5,.9,.995,1.005,1.1)
        @test _gerber_member(disc,2.54radius*cos(angle),2.54radius*sin(angle))==(radius<1)
    end
end

@testset "Gerber step and repeat order and deprecated forms" begin
    # The same picture with every flash written out, copies along Y first.
    apertures="%ADD10R,1X1*%%ADD11R,1.5X1*%"
    flash(code,x,y)=code*"*X$(round(Int,1e6x))Y$(round(Int,1e6y))D03*"
    block(x,y)="%LPD*%"*flash("D10",x-.7,y)*"%LPC*%"*flash("D11",x+.6,y-.8)
    repeated=_test_gerber_text(apertures*"%SRX3Y3I1J1*%"*block(0,0)*"%SR*%M02*")
    listed=_test_gerber_text(apertures*join(block(x,y) for x in 0:2 for y in 0:2)*"M02*")
    grid=CellGrid(5e-3,5e-3,97,97);masks(doc)=artwork_cell_masks(doc,grid;offset=(1.6e-3,1.6e-3))["metal"]
    @test masks(repeated)==masks(listed)
    @test _gerber_member(repeated,.3,.1)
    centers(body)=[round.(500 .*(o.bounds[1]+o.bounds[2],o.bounds[3]+o.bounds[4]);digits=6) for
        o in _test_gerber_text("%ADD10C,1*%"*body*"M02*").objects]
    dot="D10*X0Y0D03*"
    @test centers("%SRX1Y1I0J0*%"*dot)==[(0,0)]
    @test centers("%SRX2Y1I2J0*%"*dot*"%SRX1Y1I0J0*%"*dot)==[(0,0),(2,0),(0,0)]
    @test centers("%SRX2Y1I2J0*%"*dot*"%SRX1Y2I0J3*%"*dot)==[(0,0),(2,0),(0,0),(0,3)]
    @test_throws ArgumentError centers("%ABD20*%%SRX2Y1I2J0*%"*dot*"%SR*%%AB*%")
    @test_throws ArgumentError centers("%ABD20*%"*dot)
    @test_throws ArgumentError centers("%SRX2Y1I2J0*%G36*X0Y0D02*X1000000Y0D01*")
end

@testset "Gerber region with incremental coordinates" begin
    # A 0.7 mm square in seven steps for each side, in two units and two forms.
    steps=repeat([(1,0),(0,1),(-1,0),(0,-1)];inner=7)
    for (units,format,scale) in (("MM","24",1000),("IN","25",10000)),origin in ((0,0),(3,-11))
        corners=accumulate((p,s)->p.+s,steps;init=origin)
        word(p)="X$(p[1]*scale)Y$(p[2]*scale)"
        read_form(form,points)=_test_gerber_text("G36*"*word(origin)*"D02*"*join(word(p)*"D01*" for p in points)*"G37*M02*";
            header="%FSL$(form)X$(format)Y$(format)*%%MO$(units)*%").objects[1].shape.segments
        @test [s.stop for s in read_form("I",steps)]==[s.stop for s in read_form("A",corners)]
    end
end

@testset "Gerber objects and primitives without area" begin
    # Outline, arc and marks of diameter zero lie on cell centers of the grid.
    grid=CellGrid(4e-3,4e-3,41,41);offset=20.5 .*(grid.dx,grid.dy)
    cells(body)=artwork_cell_masks(_test_gerber_text(body*"M02*"),grid;offset)["metal"]
    pad="D11*X0Y0D03*";apertures="%ADD10C,0*%%ADD11C,1*%"
    marks="D10*X0Y0D03*X-1000000Y0D02*X1000000Y0D01*Y1000000D01*G75*G03*X0Y1000000I-500000J0D01*G01*"
    disc=cells(apertures*pad)
    @test count(disc)==count(hypot(i-21,j-21)<=.5*41/4 for i in 1:41,j in 1:41)
    @test cells(apertures*marks*pad)==disc && cells(apertures*pad*"%LPC*%"*marks)==disc
    @test !any(cells(apertures*marks))
    @test length(_test_gerber_text(apertures*marks*"M02*").objects)==4
    @test !any(cells("%SFA2B1*%"*apertures*marks))
    # Rounded rectangle with a corner radius of half its height: two of the
    # four edges between the corner centers have the length zero.
    macros(edges)="%AMRR*4,1,4,-0.5,-0.5,0.5,-0.5,0.5,0.5,-0.5,0.5,-0.5,-0.5,0*1,1,1,-0.5,0*1,1,1,0.5,0*"*edges*"%"
    edges="20,1,1,-0.5,0,0.5,0,0*20,1,1,0.5,0,0.5,0,0*20,1,1,-0.5,0,-0.5,0,0*21,1,1,0,0,0,0*"
    member(doc)=[_gerber_member(doc,x,y) for x in -1.05:.1:1.05,y in -.55:.1:.55]
    rounded=member(_test_gerber_text(macros(edges)*"%ADD10RR*%D10*X0Y0D03*M02*"))
    @test rounded==[hypot(max(abs(x)-.5,0),y)<=.5 for x in -1.05:.1:1.05,y in -.55:.1:.55]
    # Clear primitives without area take nothing away; a moire may have
    # rings of thickness zero, only its cross hair is copper.
    blank=raw"%AMB*1,1,1,0,0*1,0,0,0,0*21,0,1,0,0,0,0*20,0,0,-1,0,1,0,0*%%ADD10B*%D10*X0Y0D03*"
    @test cells(blank)==disc
    cross=cells("%AMM*6,0,0,2,0,0.2,3,0.3,2,0*%%ADD10M*%D10*X0Y0D03*")
    @test cross==[min(abs(i-21),abs(j-21))<=.15*41/4 && max(abs(i-21),abs(j-21))<=41/4 for i in 1:41,j in 1:41]
    @test_throws ArgumentError cells("%ADD10C,-1*%D10*X0Y0D03*")
end

@testset "Equal Gerber pads cover equal cells" begin
    # Pads of 0.3 x 0.3 mm in steps of 0.7 mm: all edges lie on the centers of
    # the cells of 0.1 mm. Flashes, regions and layout polygons agree.
    grid=CellGrid(15e-3,15e-3,150,150);pads=[(.7i,.7j) for i in 1:20 for j in 1:20]
    layout=sheet_level(1,150,150);u(x)=round(Int,1e6x)
    for (x,y) in pads
        rasterize_poly!(layout,grid,1e-3 .*(x.+[-.15,.15,.15,-.15]),1e-3 .*(y.+[-.15,-.15,.15,.15]))
    end
    flash(x,y)="X$(u(x))Y$(u(y))D03*"
    region(x,y)="G36*X$(u(x-.15))Y$(u(y-.15))D02*X$(u(x+.15))D01*Y$(u(y+.15))D01*X$(u(x-.15))D01*Y$(u(y-.15))D01*G37*"
    for draw in (flash,region),offset in ((0.,0.),(.1e-3,.3e-3))
        doc=_test_gerber_text("%ADD10R,.3X.3*%D10*"*join(draw(p...) for p in pads)*"M02*")
        mask=only(values(artwork_cell_masks(doc,grid;offset)))
        @test count(mask)==9length(pads)
        @test mask==circshift(layout.mask,round.(Int,offset./.1e-3))
    end
end

@testset "Gerber macros of any primitives share one type" begin
    # A type for each combination of primitives has to be compiled.
    disc,bar,hole="1,1,1,0,0*","21,1,2,.5,0,0,0*","1,0,.4,0,0*"
    dots=join("1,1,.2,0,$(k/4)*" for k in -4:5)
    body="%AMA*$disc$bar$hole%%AMB*$bar$hole$disc%%AMC*$dots%%ADD10A*%%ADD11B*%%ADD12C*%D10*X0Y0D03*D11*X3000000Y0D03*D12*X1500000Y0D03*"
    doc=_test_gerber_text(body*"M02*")
    @test typeof(doc.objects[1].shape)==typeof(doc.objects[2].shape)
    # The box cuts through the macros at the right and in the middle.
    grid=CellGrid(4e-3,2e-3,80,40)
    a(x,y)=(hypot(x,y)<.5 || max(abs(x),4abs(y))<1) && hypot(x,y)>.2
    b(x,y)=hypot(x,y)<.5 || max(abs(x),4abs(y))<1
    c(x,y)=any(k->hypot(x,y-k/4)<.1,-4:5)
    drawn(x,y)=a(x,y) || b(x-3,y) || c(x-1.5,y)
    for (text,copper) in ((body,drawn),
            ("G36*X-1000000Y-1000000D02*X3000000D01*Y0D01*X-1000000D01*Y-1000000D01*G37*%LPC*%"*body,
                (x,y)->y<0 && !drawn(x,y)))
        mask=artwork_cell_masks(_test_gerber_text(text*"M02*"),grid;offset=(1e-3,1e-3))["metal"]
        @test mask==[copper((i-.5)/20-1,(j-.5)/20-1) for i in 1:80,j in 1:40]
    end
end

@testset "Gerber blocks in blocks" begin
    # The same pads from a repeated block in a block and one by one. The inner
    # block is mirrored in x and then turned by 90 degrees.
    point(x,y)="X$(round(Int,1e6x))Y$(round(Int,1e6y))"
    pads=((0,0),(1.2,.4),(.3,-.8));copies=[(x,y) for x in (0,3.1) for y in (0,2.7)]
    inner="%ADD10R,.6X.2*%%ABD20*%D10*"*join(point(p...)*"D03*" for p in pads)*"%AB*%"
    outer="%ABD21*%%LMX*%%LR90*%D20*"*point(.5,1.5)*"D03*%LMN*%%LR0*%%AB*%"
    nested=_test_gerber_text(inner*outer*"%SRX2Y2I3.1J2.7*%D21*"*point(1,.5)*"D03*%SR*%M02*")
    single=_test_gerber_text("%ADD10R,.2X.6*%D10*"*
        join(point(1.5+u-y,2+v-x)*"D03*" for (u,v) in copies for (x,y) in pads)*"M02*")
    @test typeof.(getproperty.(nested.objects,:shape))==typeof.(getproperty.(single.objects,:shape))
    grid=CellGrid(6e-3,6e-3,97,97)
    mask=artwork_cell_masks(nested,grid)["metal"]
    @test count(mask)>0 && mask==artwork_cell_masks(single,grid)["metal"]
end

@testset "Gerber flashes share the geometry of their aperture" begin
    macro_text="%AMLOGO*"*join("1,1,.02,$(k/200),$(k%7/7)*" for k in 1:200)*"%%ADD10LOGO*%D10*"
    body=macro_text*join("X$(k)000000Y0D03*" for k in 1:500)*"M02*"
    doc=_test_gerber_text(body;max_bytes=1_000_000)
    @test length(doc.objects)==500 && Base.summarysize(doc)<1_000_000
    @test_throws ArgumentError _test_gerber_text(body;max_bytes=Base.summarysize(doc)÷2)
end

@testset "Gerber file attribute for negative polarity" begin
    # A plane layer: the drawn circle is a clearance of 1 mm.
    grid=CellGrid(4e-3,4e-3,40,40);flash="%ADD10C,1*%D10*X2000000Y2000000D03*M02*"
    metal(head)=artwork_cell_masks(_test_gerber_text(head*flash),grid)["metal"]
    pad=[hypot(i-20.5,j-20.5)<=5 for i in 1:40,j in 1:40]
    @test metal("%TF.FilePolarity,Negative*%")==.!pad
    @test metal("%TF.FilePolarity,Positive*%")==pad
    # IPNEG inverts the drawing and the attribute its meaning.
    @test metal("%IPNEG*%%TF.FilePolarity,Negative*%")==pad
end
