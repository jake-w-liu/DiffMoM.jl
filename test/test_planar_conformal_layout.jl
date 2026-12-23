using DiffMoM,Test,LinearAlgebra

function genuine_layout_polygon(name,vertices;level=1,metal="pec")
    v,b=planar_normalize_polygon(vertices)
    PlanarPolygon(name,level,metal,"",v,b)
end

function independent_convex_intersection_area(a,b)
    points=Tuple.(a.vertices)
    cross(p,q,r)=(q[1]-p[1])*(r[2]-p[2])-(q[2]-p[2])*(r[1]-p[1])
    for j in eachindex(b.vertices)
        q,r=Tuple(b.vertices[j]),Tuple(b.vertices[mod1(j+1,length(b.vertices))]);output=Tuple{Float64,Float64}[]
        isempty(points) && return 0.
        previous=last(points);dprevious=cross(q,r,previous)
        for current in points
            dcurrent=cross(q,r,current)
            if (dcurrent>=0)!=(dprevious>=0)
                t=dprevious/(dprevious-dcurrent)
                push!(output,(previous[1]+t*(current[1]-previous[1]),previous[2]+t*(current[2]-previous[2])))
            end
            dcurrent>=0 && push!(output,current)
            previous=current;dprevious=dcurrent
        end
        points=output
    end
    abs(sum(points[i][1]*points[mod1(i+1,length(points))][2]-points[i][2]*points[mod1(i+1,length(points))][1] for i in eachindex(points)))/2
end

@testset "exact polygon union holes constraints and material seams" begin
    rect(name,x0,x1,y0,y1;kw...)=genuine_layout_polygon(name,[(x0,y0),(x1,y0),(x1,y1),(x0,y1)];kw...)
    opts=(edge_size=.6,interior_size=1.,edge_band=.2)
    polygons=[rect("left",0.,2.,0.,2.),rect("right",1.,3.,1.,3.)]
    mesh=planar_conformal_mesh(polygons;opts...)
    @test sum(mesh.areas)≈7. rtol=1e-14
    hole=rect("void",.5,1.5,.5,1.5)
    hollow=planar_conformal_mesh([rect("outer",0.,2.,0.,2.)];holes=[hole],opts...)
    @test sum(hollow.areas)≈3. rtol=1e-14
    @test all(!( .5<sum(hollow.vertices[1,hollow.triangles[:,t]])/3<1.5 && .5<sum(hollow.vertices[2,hollow.triangles[:,t]])/3<1.5) for t in eachindex(hollow.areas))
    # Union of actual sloped quadrilaterals with intersecting boundaries.
    crossed=[genuine_layout_polygon("a",[(0.,0.),(2.,0.),(2.,1.),(0.,2.)]),
        genuine_layout_polygon("b",[(0.,1.),(2.,2.),(2.,3.),(0.,3.)])]
    crossing=planar_conformal_mesh(crossed;opts...)
    @test sum(crossing.areas)≈5.5 rtol=1e-14
    # Reproduces differing Float64 line evaluation at the same oblique
    # intersection. Both incident edges must use one canonical vertex.
    arbitrary=[genuine_layout_polygon("a",[(.13,.11),(1.81,.32),(.35,1.77)]),
        genuine_layout_polygon("b",[(.61,.21),(1.95,1.37),(.16,1.63)])]
    exact=planar_conformal_mesh(arbitrary;opts...)
    area(p)=abs(sum(p.vertices[i][1]*p.vertices[mod1(i+1,length(p.vertices))][2]-p.vertices[i][2]*p.vertices[mod1(i+1,length(p.vertices))][1] for i in eachindex(p.vertices)))/2
    @test sum(exact.areas)≈sum(area,arbitrary)-independent_convex_intersection_area(arbitrary...) rtol=2e-14
    stack=PlanarStackup([PlanarLayer(1.,1.,.5),PlanarLayer(1.,1.,.5)],TERM_GND,TERM_GND,2.,2.)
    cut=PlanarConformalPort(1,:internal,((0.,0.),(2.,2.)))
    layout=build_planar_conformal_layout(stack,[rect("full",0.,2.,0.,2.)],[cut];opts...)
    @test count(==(1),layout.problem.basis.port)>1
    @test sum(layout.problem.basis.width[layout.problem.basis.port.==1])≈sqrt(8.) rtol=1e-14
    material=[rect("copper",0.,1.,0.,2.;metal="a"),rect("nickel",1.,2.,0.,2.;metal="b")]
    ports=[PlanarConformalPort(1,:west,(0.,2.)),PlanarConformalPort(1,:east,(0.,2.))]
    layered=build_planar_conformal_layout(stack,material,ports;metals=Dict("a"=>1.,"b"=>f->2.),opts...)
    @test Set(layered.material_names)==Set(("a","b"))
    @test sum(layered.problem.mesh.areas[layered.triangle_materials.==1])≈2.
    @test sum(layered.problem.mesh.areas[layered.triangle_materials.==2])≈2.
    @test_throws ArgumentError planar_conformal_mesh([rect("a",0.,2.,0.,2.;metal="a"),rect("b",1.,3.,1.,3.;metal="b")];opts...)
    @test_throws ArgumentError planar_conformal_mesh(polygons;opts...,max_bytes=1)
    @test_throws ArgumentError planar_conformal_mesh(polygons;opts...,max_triangles=3)
    @test_throws ArgumentError build_planar_conformal_layout(stack,material,ports;opts...)
end

@testset "genuine material layout DC solve and constrained bulk contact" begin
    a,b=2e-3,2e-3;stack=PlanarStackup([PlanarLayer(1.,1.,.5e-3),PlanarLayer(1.,1.,.5e-3)],TERM_GND,TERM_GND,a,b)
    polys=[genuine_layout_polygon("left",[(0.,.5e-3),(a/2,.5e-3),(a/2,1.5e-3),(0.,1.5e-3)];metal="a"),
        genuine_layout_polygon("right",[(a/2,.5e-3),(a,.5e-3),(a,1.5e-3),(a/2,1.5e-3)];metal="b")]
    ports=[PlanarConformalPort(1,:west,(.5e-3,1.5e-3)),PlanarConformalPort(1,:east,(.5e-3,1.5e-3))]
    kw=(edge_size=.6e-3,interior_size=.8e-3,edge_band=.1e-3)
    layout=build_planar_conformal_layout(stack,polys,ports;metals=Dict("a"=>1.,"b"=>2.),kw...)
    r=solve_planar(layout,1e6;mx=24,my=24)
    @test real(2/(r.y[1,1]-r.y[1,2]))≈3. rtol=5e-6
    @test opnorm(r.s)<=1+1e-12
    @test_throws ArgumentError solve_planar(layout,1e6;surface_zs=0.)
    grid=CellGrid(a,b,4,4);via=via_level(1,4,4);via.uni[2,2:3].=true;via.tap[2,2:3].=true
    hybrid=build_planar_conformal_layout(stack,polys,ports;metals=Dict("a"=>0.,"b"=>0.),bulk_grid=grid,vias=[via],kw...)
    short=solve_planar(hybrid,1e8;mx=24,my=24)
    @test hybrid.problem isa PlanarHybridProblem
    @test abs(short.s[2,1])<.04
    @test opnorm(short.s)<=1+1e-10
end

@testset "exact box intersection preserves disconnected geometry and materials" begin
    rect(name,x0,x1,y0,y1;kw...)=genuine_layout_polygon(name,[(x0,y0),(x1,y0),(x1,y1),(x0,y1)];kw...)
    opts=(edge_size=.4,interior_size=.6,edge_band=.1)
    box=rect("box",0.,2.,0.,2.)
    source=rect("cover",-1.,3.,-1.,3.)
    mesh=planar_conformal_mesh([source];clip_box=(2.,2.),opts...)
    @test sum(mesh.areas)≈4. rtol=1e-14
    @test all(x->0<=x<=2.,mesh.vertices)
    triangle=genuine_layout_polygon("oblique",[(-1.,.25),(3.,.5),(1.,3.)])
    clipped=planar_conformal_mesh([triangle];clip_box=(2.,2.),opts...)
    @test sum(clipped.areas)≈independent_convex_intersection_area(triangle,box) rtol=2e-14
    @test all(x->0<=x<=2.,clipped.vertices)
    split=genuine_layout_polygon("split",[(-1.,.25),(2.5,.25),(2.5,.5),(-.5,.5),
        (-.5,1.5),(2.5,1.5),(2.5,1.75),(-1.,1.75)])
    pieces=planar_conformal_mesh([split];clip_box=(2.,2.),opts...)
    @test sum(pieces.areas)≈1. rtol=2e-14
    @test all(t->begin
        ys=pieces.vertices[2,pieces.triangles[:,t]]
        maximum(ys)<=.5 || minimum(ys)>=1.5
    end,eachindex(pieces.interfaces))
    hole=rect("void",-1.,1.,.5,1.5)
    hollow=planar_conformal_mesh([source];holes=[hole],clip_box=(2.,2.),opts...)
    @test sum(hollow.areas)≈3. rtol=1e-14
    # Overlap outside the box must not create an in-box material conflict.
    outside=rect("outside",-2.,-1.,0.,2.;metal="other")
    ignored=planar_conformal_mesh([rect("inside",-2.,.5,0.,2.),outside];clip_box=(2.,2.),opts...)
    @test sum(ignored.areas)≈1. rtol=1e-14
    empty=planar_conformal_mesh([outside];clip_box=(2.,2.),allow_empty=true,opts...)
    @test size(empty.vertices)==(2,0) && size(empty.triangles)==(3,0)
    @test isempty(empty.areas) && isempty(empty.interfaces)
    @test_throws ArgumentError planar_conformal_mesh([outside];clip_box=(2.,2.),opts...)
    for invalid in ((0.,2.),(-1.,2.),(Inf,2.),(NaN,2.),(big"1e1000",2.))
        @test_throws ArgumentError planar_conformal_mesh([source];clip_box=invalid,opts...)
    end
    @test_throws ArgumentError planar_conformal_mesh([source];clip_box=(2.,2.),max_bytes=1,opts...)
    @test_throws ArgumentError planar_conformal_mesh([source];clip_box=(2.,2.),max_triangles=1,opts...)
    stack=PlanarStackup([PlanarLayer(1.,1.,.5),PlanarLayer(1.,1.,.5)],TERM_GND,TERM_GND,2.,2.)
    ports=[PlanarConformalPort(1,:west,(0.,2.)),PlanarConformalPort(1,:east,(0.,2.))]
    @test_throws ArgumentError build_planar_conformal_layout(stack,[source],ports;opts...)
    material=[rect("left",-1.,1.,0.,2.;metal="a"),rect("right",1.,3.,0.,2.;metal="b")]
    layout=build_planar_conformal_layout(stack,material,ports;clip_to_box=true,metals=Dict("a"=>1.,"b"=>2.),opts...)
    @test layout.polygons==material
    @test sum(layout.problem.mesh.areas[layout.triangle_materials.==1])≈2. rtol=1e-14
    @test sum(layout.problem.mesh.areas[layout.triangle_materials.==2])≈2. rtol=1e-14
    @test_throws ArgumentError build_planar_conformal_layout(stack,[source],ports;clip_to_box=true,max_bytes=1,opts...)
    grid=CellGrid(2.,2.,4,4);via=via_level(1,4,4);via.uni[2,2]=true;via.tap[2,2]=true
    bulk=build_planar_conformal_layout(stack,[outside],PlanarConformalPort[];
        clip_to_box=true,bulk_grid=grid,vias=[via],bulk_ports=[PlanarPort(1,:via,6:6,50.)],
        metals=Dict("other"=>0.),opts...)
    @test bulk.problem isa PlanarProblem && isempty(bulk.triangle_materials)
    @test isempty(bulk.materials) && planar_basis_count(bulk.problem.basis)==2
    @test_throws ArgumentError build_planar_conformal_layout(stack,[outside],ports;
        clip_to_box=true,bulk_grid=grid,vias=[via],bulk_ports=[PlanarPort(1,:via,6:6,50.)],
        metals=Dict("other"=>0.),opts...)
    # Axis intersections keep exact plane coordinates rather than a residual
    # from finite-precision division of the oblique line parameter.
    point=DiffMoM._planar_conformal_cross_point((-.3,-.1),(.6,.2),(-1.,0.),(1.,0.))
    @test point!==nothing && point[2]===0.
end

# Triangles that are connected through common edges form one conductor.
function conductor_count(mesh)
    parent=collect(axes(mesh.triangles,2));edges=Dict{NTuple{2,Int},Int}()
    root(t)=parent[t]==t ? t : (parent[t]=root(parent[t]))
    for t in axes(mesh.triangles,2),j in 1:3
        edge=minmax(mesh.triangles[j,t],mesh.triangles[mod1(j+1,3),t])
        parent[root(get!(edges,edge,t))]=root(t)
    end
    count(t->root(t)==t,eachindex(parent))
end

@testset "coordinates that differ by rounding are equal" begin
    stack=PlanarStackup([PlanarLayer(4.,1.,.5e-3),PlanarLayer(1.,1.,2e-3)],TERM_GND,TERM_GND,4e-3,4e-3)
    opts=(edge_size=.8e-3,interior_size=.8e-3);w=.3e-3
    for angle in range(.1,6.;length=20)
        u,n=(cos(angle),sin(angle)),(-sin(angle),cos(angle))
        point(s,q)=(2e-3+s*u[1]+q*n[1],2e-3+s*u[2]+q*n[2])
        # The ends of the port lie on the long edges of a rotated strip. A sliver from
        # rounding has less than 1e-9 of the area of a genuine triangle.
        strip=genuine_layout_polygon("strip",[point(-1.2e-3,-w/2),point(1.2e-3,-w/2),point(1.2e-3,w/2),point(-1.2e-3,w/2)])
        port=PlanarConformalPort(1,:internal,(point(.2e-3,-w/2),point(.2e-3,w/2)))
        problem=build_planar_conformal_layout(stack,[strip],[port];opts...).problem
        @test minimum(problem.mesh.areas)>1e-6*w^2
        @test sum(problem.mesh.areas)≈2.4e-3*w rtol=1e-13
        @test sum(problem.basis.width[problem.basis.port.==1])≈w rtol=1e-13
        # A stub shares a part of the edge of the strip.
        stub=genuine_layout_polygon("stub",[point(-w/2,w/2),point(w/2,w/2),point(w/2,1.2e-3),point(-w/2,1.2e-3)])
        mesh=planar_conformal_mesh([strip,stub];opts...)
        @test minimum(mesh.areas)>1e-6*w^2
        @test conductor_count(mesh)==1
    end
    # The two halves of a circle have the same x coordinates up to rounding.
    for count in (8,16,30,64),(x,y,r) in ((1e-3,2e-3,.35e-3),(1.7e-3,.9e-3,.6e-3))
        disc=genuine_layout_polygon("disc",[(x+r*cos(2pi*k/count),y+r*sin(2pi*k/count)) for k in 0:count-1])
        mesh=planar_conformal_mesh([disc];opts...)
        @test sum(mesh.areas)≈count/2*r^2*sin(2pi/count) rtol=1e-12
        @test minimum(mesh.areas)>1e-6*r^2
    end
    # A strip that ends one rounding short of the wall touches the wall.
    b=4e-3;strip=genuine_layout_polygon("strip",[(-0.,1e-3),(prevfloat(b),1e-3),(prevfloat(b),2e-3),(0.,2e-3)])
    mesh=planar_conformal_mesh([strip];clip_box=(b,b),opts...)
    @test extrema(mesh.vertices[1,:])==(0.,b)
    @test sum(mesh.areas)≈b*1e-3 rtol=1e-14
    @test_throws ArgumentError planar_conformal_mesh([strip];constraints=[(1,((0.,NaN),(b,1e-3)))],opts...)
end

# A box of 8 mm by 6 mm with metal between a substrate of 0.5 mm and 2 mm of air.
const rim_stack=PlanarStackup([PlanarLayer(3.,1.,.5e-3),PlanarLayer(1.,1.,2e-3)],TERM_GND,TERM_GND,8e-3,6e-3)
rim_polygon(name,points;kw...)=genuine_layout_polygon(name,[1e-3 .*p for p in points];kw...)
rim_box(name,x0,x1,y0,y1;kw...)=rim_polygon(name,[(x0,y0),(x1,y0),(x1,y1),(x0,y1)];kw...)
rim_disc(n,r,x,y;kw...)=rim_polygon("disc",[(x+r*cospi(2k/n),y+r*sinpi(2k/n)) for k in 0:n-1];kw...)
rim_port(x,lo,hi)=PlanarConformalPort(1,:internal,((x,lo).*1e-3,(x,hi).*1e-3))
rim_layout(polygons,ports=PlanarConformalPort[];kw...)=
    build_planar_conformal_layout(rim_stack,polygons,ports;edge_size=.3e-3,interior_size=.6e-3,kw...)

@testset "the ends of a port are moved to the rim of the metal" begin
    strip=[rim_box("strip",1,6,2,3.2)];w=1.2
    port_width(layout)=sum(layout.problem.basis.width[layout.problem.basis.port.==1])
    exact=@test_logs rim_layout(strip,[rim_port(3.1,2,3.2)])
    y=solve_planar(exact,5e9).y
    for d in (1e-15,1e-12,1e-9,1e-5,2e-4),(u,v) in ((1,-1),(-1,1),(0,-1),(1,1))
        layout=@test_logs rim_layout(strip,[rim_port(3.1,2+u*d*w,3.2+v*d*w)])
        @test port_width(layout)≈w*1e-3 rtol=1e-12
        @test minimum(layout.problem.mesh.areas)>1e-3*w^2*1e-6
        d==1e-5 && @test solve_planar(layout,5e9).y≈y rtol=1e-9
    end
    # A real strip of metal beside the end, or metal all around the port
    for ports in ([rim_port(3.1,2,3.188)],[rim_port(3.1,2.2,3)])
        @test_logs (:warn,r"Metal beyond the end of port 1 at .* short-circuits the port") rim_layout(strip,ports)
    end
    # Oblique lines, coordinates with five digits
    turned(x,y)=(4e-3+1e-3(cos(.3)*x-sin(.3)*y),3e-3+1e-3(sin(.3)*x+cos(.3)*y))
    oblique=[genuine_layout_polygon("strip",[turned(-2,-.6),turned(2,-.6),turned(2,.6),turned(-2,.6)])]
    ends=(turned(-.4,-.6),turned(-.4,.6));rounded=map(p->round.(p;sigdigits=5),ends)
    layout=@test_logs rim_layout(oblique,[PlanarConformalPort(1,:internal,rounded)])
    @test port_width(layout)≈w*1e-3 rtol=1e-4
    # Ports side by side share their ends, and a contact at the wall ends where the port begins.
    pair=@test_logs rim_layout(strip,[rim_port(3.1,2,2.6-1e-6),rim_port(3.1,2.6+1e-6,3.2)])
    @test port_width(pair)≈.6e-3 rtol=1e-5
    @test sum(pair.problem.basis.width[pair.problem.basis.port.==2])≈.6e-3 rtol=1e-5
    @test minimum(pair.problem.mesh.areas)>1e-3*w^2*1e-6
    feed(d)=rim_layout([rim_box("line",0,3,2,3.2),rim_box("ground",0,3,4,5)],[PlanarConformalPort(1,:west,(2e-3+d,3.2e-3-d))];
        wall_contacts=[PlanarConformalPort(1,:west,(0.,6e-3))])
    reference=@test_logs feed(0.)
    @test solve_planar(@test_logs(feed(1e-10)),5e9).y≈solve_planar(reference,5e9).y rtol=1e-9
    @test_logs (:warn,r"at a wall it has to cover all the metal") feed(2e-5)
    # Ports without metal
    @test_throws "line of conformal port 1" rim_layout(strip,[rim_port(7,2,3.2)])
    @test_throws "no metal touches the west wall" rim_layout(strip,[PlanarConformalPort(1,:west,(2e-3,3.2e-3))])
    # A line close beside the port asks for more modes than there can be.
    beside=rim_layout(strip,[rim_port(3.1,2,3.2)];constraints=[(1,((3.1e-3+1e-12,2.2e-3),(3.1e-3+1e-12,3e-3)))])
    @test_throws "modes, because the triangles at port 1 are only" solve_planar(beside,5e9)
end

@testset "metal that nearly touches or nearly parts" begin
    port=[rim_port(3.1,2,3.2)];halves(d)=[rim_box("one",1,4.5,2,3.2),rim_box("two",4.5+d,6,2,3.2)]
    slot(d)=[rim_box("slot",4.5,4.8,2.3,3.2-d)];contact=[PlanarConformalPort(1,:east,(0.,6e-3))]
    strip=[rim_box("strip",1,6,2,3.2)]
    for d in (1e-12,1e-9,1e-5)
        @test_logs (:warn,r"only .* m away from other metal at .* let the polygons overlap") rim_layout(halves(d),port)
        @test_logs (:warn,r"only .* m wide at .* let the void reach beyond the rim") rim_layout(strip,port;holes=slot(d))
        @test_logs (:warn,r"ends .* m before the east wall at .* move its rim there") rim_layout([rim_box("line",1,8-d,2,3.2)],port;wall_contacts=contact)
    end
    for d in (0,-1e-9,.02)
        @test_logs rim_layout(halves(d),port)
        @test_logs rim_layout(strip,port;holes=slot(d))
    end
    @test_logs rim_layout([rim_box("line",1,8,2,3.2)],port;wall_contacts=contact)
    # Small details, a point and two squares that touch at a corner are meant so.
    chamfer=[rim_polygon("strip",[(1,2),(6,2),(6,3.1999),(5.9999,3.2),(1,3.2)])]
    tip=rim_polygon("tip",[(6,2.5),(7.5,2.6),(6,2.7)])
    for polygons in (chamfer,[strip;tip],[strip;rim_box("square",6,7,3.2,4.2)])
        @test_logs rim_layout(polygons,port)
    end
end

@testset "curves with many corners and lines inside the metal" begin
    mesh(polygons;kw...)=planar_conformal_mesh(polygons;edge_size=.3e-3,interior_size=.6e-3,kw...)
    rims(m)=(count=Dict{NTuple{2,Int},Int}();for t in eachcol(m.triangles),j in 1:3
        side=minmax(t[j],t[mod1(j+1,3)]);count[side]=get(count,side,0)+1
    end;[k for (k,n) in count if n==1])
    # A bar across another one leaves no line inside their common outline.
    outline=rim_polygon("tee",[(1,1),(5,1),(5,2),(3,2),(3,4),(2,4),(2,2),(1,2)])
    tee=mesh([outline]);overlap=mesh([rim_box("bar",1,5,1,2),rim_box("stem",2,3,1.4,4)])
    @test sum(overlap.areas)≈sum(tee.areas) rtol=1e-14
    @test !any(v->v≈[2e-3,1.4e-3],eachcol(overlap.vertices))
    @test length(overlap.areas)<1.1length(tee.areas)
    # Constraints stay, and so does the seam between two metals.
    line=((1.5e-3,1e-3),(1.5e-3,2e-3))
    kept=mesh([outline];constraints=[(1,line)],rim_tolerance=1e-5)
    on=[i for i in axes(kept.vertices,2) if abs(kept.vertices[1,i]-1.5e-3)<1e-15]
    @test extrema(kept.vertices[2,on])==(1e-3,2e-3)
    @test !any(t->minimum(kept.vertices[1,t])<1.5e-3-1e-9 && maximum(kept.vertices[1,t])>1.5e-3+1e-9,eachcol(kept.triangles))
    half(sign,metal)=rim_polygon(metal,[(3+sign*1.2cospi(k/200),3+1.2sinpi(k/200)) for k in -100:100];metal)
    two=rim_layout([half(-1,"a"),half(1,"b")];metals=Dict("a"=>.1,"b"=>.2),rim_tolerance=3e-6)
    for k in 1:2
        @test sum(two.problem.mesh.areas[two.triangle_materials.==k])≈.72pi*1e-6 rtol=6e-3
    end
    # Rims move by at most the tolerance, and corners of the drawing remain corners.
    pad=rim_disc(1000,.9,4,3);full=pi*.81e-6
    for tolerance in (1e-3,1e-2,5e-2)
        coarse=mesh([pad];rim_tolerance=tolerance*.3e-3);radius=[hypot(x-4e-3,y-3e-3) for (x,y) in eachcol(coarse.vertices)]
        @test all(((a,b),)->hypot((coarse.vertices[:,a].+coarse.vertices[:,b])./2 .-[4e-3,3e-3]...)>=.9e-3-1.01tolerance*.3e-3,rims(coarse))
        @test maximum(radius)≈.9e-3 rtol=1e-12
        @test 0<full-sum(coarse.areas)<2pi*.9e-3*tolerance*.3e-3
        @test length(rims(coarse))<4.5/sqrt(tolerance*.3/.9)
    end
    @test length(rims(mesh([pad])))==1000
    # The same shape with a hole; a tiny hole keeps its shape.
    hollow=mesh([pad];holes=[rim_disc(500,.4,4,3),rim_disc(7,1e-3,4.6,3)],rim_tolerance=3e-6)
    @test sum(hollow.areas)≈pi*.65e-6 rtol=6e-3
    @test count(((a,b),)->hypot(hollow.vertices[1,a]-4.6e-3,hollow.vertices[2,a]-3e-3)<2e-6,rims(hollow))==7
    # Without its notch the first shape would reach the tip of the second one.
    notch=[rim_polygon("notch",[(1,1),(3,1),(3,2),(2,1.84),(1,2)]),rim_polygon("tip",[(1,2.05),(2,1.85),(3,2.05),(3,3),(1,3)])]
    @test_throws "closer to each other than rim_tolerance" mesh(notch;rim_tolerance=.18e-3)
    @test sum(mesh(notch;rim_tolerance=.1e-3).areas)≈(2-.16+1.9+.2)*1e-6 rtol=1e-12
    for wrong in (-1e-9,.3e-3,NaN,Inf)
        @test_throws ArgumentError mesh([pad];rim_tolerance=wrong)
    end
end

@testset "default modes separate thin triangles side by side" begin
    # The round end of a strip. With two modes per cell the currents at the rim came out
    # forty times and the metal loss 1.4 times as large.
    port=[rim_port(3.1,2.45,2.75)];strip=rim_box("strip",1,5,2.45,2.75)
    layout(n;kw...)=rim_layout([strip,rim_disc(n,.15,5,2.6)],port;interior_size=.3e-3,metals=Dict("pec"=>.02),kw...)
    largest(r)=maximum(maximum(norm,eachcol(m.current)) for m in planar_conformal_current_maps(r))
    few=solve_planar(layout(32;rim_tolerance=3e-6),5e9);many=solve_planar(layout(32),5e9)
    @test real(many.y[1])≈real(few.y[1]) rtol=.02
    @test imag(many.y[1])≈imag(few.y[1]) rtol=.02
    @test largest(many)≈largest(few) rtol=.05
    counts(n;kw...)=DiffMoM._planar_conformal_mode_counts(layout(n;kw...).problem)
    plain=@test_logs counts(1000;rim_tolerance=3e-6)
    @test all(counts(32).>plain)
    slow=@test_logs (:warn,r"need \d+ by \d+ modes and much time.*rim_tolerance") counts(64)
    @test any(slow.>4 .*plain)
    # Eight times the modes would not be enough.
    @test all((@test_logs (:warn,r"With the default of \d+ by \d+ the currents .* rim_tolerance") counts(1000)).<2 .*plain)
end
