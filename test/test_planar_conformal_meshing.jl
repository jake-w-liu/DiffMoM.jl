using DiffMoM,Test,Random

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

# The refinement by its definition: bisect the edge that is longest relative
# to its target size and measure every triangle again after each bisection.
function bisect_by_definition(mesh,edge_size,interior_size,edge_band)
    vertices=[Tuple(v) for v in eachcol(mesh.vertices)];faces=[Tuple(t) for t in eachcol(mesh.triangles)]
    sides(f)=((f[1],f[2]),(f[2],f[3]),(f[3],f[1]))
    function distance(p,a,b)
        along=b.-a;s=clamp(sum((p.-a).*along)/sum(along.*along),0,1)
        hypot((p.-a.-s.*along)...)
    end
    while true
        uses=Dict{NTuple{2,Int},Int}()
        for f in faces,s in sides(f)
            uses[minmax(s...)]=get(uses,minmax(s...),0)+1
        end
        rim=[(vertices[a],vertices[b]) for ((a,b),n) in uses if n==1]
        longest=1+1e-12;selected=(0,0)
        for f in faces
            center=(vertices[f[1]].+vertices[f[2]].+vertices[f[3]])./3
            near=any(uses[minmax(s...)]==1 for s in sides(f)) || minimum(distance(center,a,b) for (a,b) in rim)<=edge_band
            for (a,b) in sides(f)
                ratio=hypot((vertices[a].-vertices[b])...)/(near ? edge_size : interior_size)
                ratio>longest && ((longest,selected)=(ratio,minmax(a,b)))
            end
        end
        selected==(0,0) && break
        a,b=selected;push!(vertices,(vertices[a].+vertices[b])./2);middle=length(vertices)
        for t in findall(f->a in f && b in f,faces)
            j=findfirst(s->minmax(s...)==selected,sides(faces[t]));first,last,opposite=faces[t][j],faces[t][mod1(j+1,3)],faces[t][mod1(j+2,3)]
            faces[t]=(first,middle,opposite);push!(faces,(middle,last,opposite))
        end
    end
    PlanarConformalMesh(reduce(hcat,collect.(vertices)),reduce(hcat,collect.(faces)))
end

@testset "bisection by measured changes gives the mesh of the definition" begin
    # A pentagon with a hole-free fan of triangles, and a finer size at its rim.
    corners=[(cos(t),sin(t)).*(1+.3sin(3t)) for t in 2pi*(0:4)/5 .+.2]
    mesh=PlanarConformalMesh(hcat([.1,.05],collect.(corners)...),hcat(([1,j+1,mod1(j+1,5)+1] for j in 1:5)...))
    for (edge_size,interior_size,edge_band) in ((.35,.35,.1),(.12,.5,.05),(.2,.45,0.))
        refined=planar_refine_conformal(mesh;edge_size,interior_size,edge_band)
        expected=bisect_by_definition(mesh,edge_size,interior_size,edge_band)
        @test length(refined.areas)>40
        @test refined.vertices==expected.vertices
        @test refined.triangles==expected.triangles
    end
end
