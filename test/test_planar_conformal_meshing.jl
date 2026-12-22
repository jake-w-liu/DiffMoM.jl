module ConformalMeshing
using DiffMoM,Test,Random,LinearAlgebra

function exact_orientation(a,b,c)
    q(x)=Rational{BigInt}(x)
    value=(q(b[1])-q(a[1]))*(q(c[2])-q(a[2]))-(q(b[2])-q(a[2]))*(q(c[1])-q(a[1]))
    # The denominator is a power of two, so that only the numerator rounds.
    ldexp(Float64(numerator(value)),1-ndigits(denominator(value);base=2))
end

@testset "orientation of points on and next to a line has the exact sign" begin
    rng=MersenneTwister(5);collinear=0
    for _ in 1:300
        a,b=4e-3*rand(rng,2),4e-3*rand(rng,2);middle,quarter=(a+b)/2,a+(b-a)/4
        base=[2e-3,1e-3]+1e-4*rand(rng,2);step=1e-4*rand(rng,2)
        for (p,q,r) in ((a,b,middle),(a,middle,b),(middle,b,a),(a,b,quarter),(quarter,middle,a),
                (a,b,[nextfloat(middle[1]),middle[2]]),(a,b,[middle[1],prevfloat(middle[2],3)]),
                (base,base+step,base+step/2),(base+step,base,base+step/4)),scale in (-300,0,300)
            p,q,r=ldexp.(p,scale),ldexp.(q,scale),ldexp.(r,scale)
            value,expected=DiffMoM._planar_orient2d(p...,q...,r...),exact_orientation(p,q,r)
            @test sign(value)==sign(expected)
            @test value≈expected rtol=.25
            collinear+=iszero(expected)
        end
    end
    @test collinear>500
end

function sheet(points;level=1)
    vertices,bounds=planar_normalize_polygon(points);PlanarPolygon("sheet",level,"pec","",vertices,bounds)
end
corner(mesh,i)=mesh.vertices[:,i]
sides(t)=((t[1],t[2],t[3]),(t[2],t[3],t[1]),(t[3],t[1],t[2]))   # with the opposite vertex
corner_angle(mesh,o,a,b)=(u=corner(mesh,a)-corner(mesh,o);w=corner(mesh,b)-corner(mesh,o);atand(abs(u[1]*w[2]-u[2]*w[1]),dot(u,w)))
smallest_angles(mesh)=[minimum(corner_angle(mesh,o,a,b) for (a,b,o) in sides(t)) for t in eachcol(mesh.triangles)]
distance(p,a,b)=(s=clamp(dot(p-a,b-a)/sum(abs2,b-a),0,1);norm(p-a-s*(b-a)))
function opposite_vertices(mesh)
    found=Dict{NTuple{2,Int},Vector{Int}}()
    for t in eachcol(mesh.triangles),(a,b,o) in sides(t)
        push!(get!(found,minmax(a,b),Int[]),o)
    end
    found
end
# Longest side of each triangle relative to its target: the edge size at the
# rim and within the band around it, the interior size elsewhere.
function relative_sizes(mesh,edge_size,interior_size,edge_band)
    opposite=opposite_vertices(mesh);rim=[corner.(Ref(mesh),e) for (e,o) in opposite if length(o)==1]
    map(eachcol(mesh.triangles)) do t
        center=sum(corner(mesh,i) for i in t)/3
        near=any(length(opposite[minmax(a,b)])==1 for (a,b,_) in sides(t)) || minimum(distance(center,e...) for e in rim)<=edge_band
        maximum(norm(corner(mesh,a)-corner(mesh,b)) for (a,b,_) in sides(t))/(near ? edge_size : interior_size)
    end
end

@testset "triangles of a strip are compact in every direction" begin
    counts=map((0.,17.2,45.,107.2,163.)) do degrees
        along,across=[cosd(degrees),sind(degrees)],[-sind(degrees),cosd(degrees)]
        at(s,q)=Tuple([2.,2.]+s*along+q*across)
        strip=sheet([at(-1.2,-.15),at(1.2,-.15),at(1.2,.15),at(-1.2,.15)])
        mesh=planar_conformal_mesh([strip];constraints=[(1,(at(.2,-.15),at(.2,.15)))],edge_size=.15,interior_size=.15)
        @test sum(mesh.areas)≈.72 rtol=1e-12
        @test maximum(relative_sizes(mesh,.15,.15,.3))<=1+1e-12
        @test minimum(smallest_angles(mesh))>25
        length(mesh.areas)
    end
    @test maximum(counts)<1.1minimum(counts)
end

@testset "a line keeps compact triangles next to other metal" begin
    line=sheet([(0.,1.85),(4.,1.85),(4.,2.15),(0.,2.15)]);pad=sheet([(1+.4cos(t),3.2+.4sin(t)) for t in 2pi*(0:63)/64])
    on_line(mesh)=[corner(mesh,t[1])[2]<2.2 for t in eachcol(mesh.triangles)]
    alone=planar_conformal_mesh([line];edge_size=.15,interior_size=.15)
    both=planar_conformal_mesh([line,pad];edge_size=.15,interior_size=.15)
    @test sum(both.areas[on_line(both)])≈1.2 rtol=1e-12
    @test count(on_line(both))<1.05length(alone.areas)
    @test minimum(smallest_angles(both)[on_line(both)])>25
    # The size changes at the edge of the band. The refinement has to end there.
    graded=planar_conformal_mesh([line,pad];edge_size=.12,interior_size=.3,max_triangles=4000)
    @test maximum(relative_sizes(graded,.12,.3,.24))<=1+1e-12
end

@testset "refinement divides the edges of a mesh and keeps them" begin
    # A pentagon as a fan of triangles.
    corners=[(cos(t),sin(t)).*(1+.3sin(3t)) for t in 2pi*(0:4)/5 .+.2]
    mesh=PlanarConformalMesh(hcat([.1,.05],collect.(corners)...),hcat(([1,j+1,mod1(j+1,5)+1] for j in 1:5)...))
    for (edge_size,interior_size,edge_band) in ((.35,.35,.1),(.12,.5,.05),(.2,.45,0.))
        refined=planar_refine_conformal(mesh;edge_size,interior_size,edge_band)
        @test sum(refined.areas)≈sum(mesh.areas) rtol=1e-12
        @test maximum(relative_sizes(refined,edge_size,interior_size,edge_band))<=1+1e-12
        given=collect(keys(opposite_vertices(mesh)));kept=zeros(length(given));largest=0.
        for (e,o) in opposite_vertices(refined)
            k=findfirst(g->all(distance(corner(refined,i),corner.(Ref(mesh),g)...)<1e-12 for i in e),given)
            if k===nothing
                largest=max(largest,sum(corner_angle(refined,v,e...) for v in o))
            else
                kept[k]+=norm(corner(refined,e[1])-corner(refined,e[2]))
            end
        end
        @test kept≈[norm(corner(mesh,a)-corner(mesh,b)) for (a,b) in given] rtol=1e-12
        # Up to 180 degrees the other diagonal has no larger smallest angle.
        @test largest<=180+1e-6
    end
end
end
