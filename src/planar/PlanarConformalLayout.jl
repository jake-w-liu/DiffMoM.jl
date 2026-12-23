export PlanarConformalLayout,build_planar_conformal_layout

# The intersection numerator has degree three in coordinate differences.
# Their IEEE-derived bit bound plus the two addition carries makes every
# numerator exact. It also exceeds the denominator/range bound needed to
# preserve the final Float64 rounding, including exact midpoints.
const _PLANAR_CONFORMAL_EXACT_BITS=
    3*(_PLANAR_CONFORMAL_COORDINATE_BITS+1)+2
function _planar_conformal_exact_workspace()
    _checked_payload_sum("conformal exact scalar workspace",
        _checked_array_payload_bytes(BigFloat,64),
        _checked_array_payload_bytes(UInt64,64,cld(_PLANAR_CONFORMAL_EXACT_BITS,64)))
end

@inline function _planar_conformal_line_y(a,b,x)
    x==a[1] && return a[2]
    x==b[1] && return b[2]
    a[2]==b[2] && return a[2]
    setprecision(BigFloat,_PLANAR_CONFORMAL_ORIENTATION_BITS) do
        ax,ay,bx,by,xx=BigFloat(a[1]),BigFloat(a[2]),BigFloat(b[1]),BigFloat(b[2]),BigFloat(x)
        den=bx-ax
        Float64((ay*den+(xx-ax)*(by-ay))/den,RoundNearest)
    end
end

function _planar_conformal_cross_point(a,b,c,d)
    o1=_planar_orient2d(a...,b...,c...);o2=_planar_orient2d(a...,b...,d...)
    o3=_planar_orient2d(c...,d...,a...);o4=_planar_orient2d(c...,d...,b...)
    ((o1>0 && o2<0)||(o1<0 && o2>0)) && ((o3>0 && o4<0)||(o3<0 && o4>0)) || return nothing
    a[1]==b[1] && c[2]==d[2] && return (a[1],c[2])
    a[2]==b[2] && c[1]==d[1] && return (c[1],a[2])
    setprecision(BigFloat,_PLANAR_CONFORMAL_EXACT_BITS) do
        ax,ay=BigFloat.(a);bx,by=BigFloat.(b);cx,cy=BigFloat.(c);dx,dy=BigFloat.(d)
        den=(bx-ax)*(dy-cy)-(by-ay)*(dx-cx)
        num=(cx-ax)*(dy-cy)-(cy-ay)*(dx-cx)
        x=a[1]==b[1] ? a[1] : c[1]==d[1] ? c[1] : Float64((ax*den+num*(bx-ax))/den,RoundNearest)
        y=a[2]==b[2] ? a[2] : c[2]==d[2] ? c[2] : Float64((ay*den+num*(by-ay))/den,RoundNearest)
        (x,y)
    end
end

function _planar_conformal_arrangement_budget(ne,nx,ntrap,nv,nt,max_bytes)
    _enforce_payload_limit(_checked_payload_sum("conformal polygon arrangement",
        _planar_conformal_exact_workspace(),
        _checked_array_payload_bytes(Float64,8,ne),_checked_array_payload_bytes(Float64,4,nx),
        _checked_array_payload_bytes(Float64,12,ntrap),_checked_array_payload_bytes(Int,12,ntrap),
        _checked_array_payload_bytes(Float64,4,nv),_checked_array_payload_bytes(Int,4,nv),
        _checked_array_payload_bytes(Int,24,nt),_checked_array_payload_bytes(Float64,8,nt)),
        max_bytes,"conformal polygon arrangement","max_bytes")
end

function _planar_conformal_contact_coordinate(value,level,dim,polygons,holes,cs,nsource)
    # Keep supplied physical coordinates. Lattice arithmetic and unit
    # conversion can round a coincident contact to adjacent Float64 values.
    # Only generated contact lines move; ambiguous source geometry rejects.
    lower,upper=prevfloat(value),nextfloat(value);chosen=value;found=false
    for p in Iterators.flatten((polygons,holes))
        p.level==level || continue
        for vertex in p.vertices
            candidate=vertex[dim]
            lower<=candidate<=upper || continue
            found && candidate!=chosen && throw(ArgumentError(
                "distinct physical coordinates within generated grid-contact rounding interval"))
            chosen=candidate;found=true
        end
    end
    for q in 1:nsource
        sourcelevel,(a,b)=cs[q];sourcelevel==level || continue
        for vertex in (a,b)
            candidate=vertex[dim]
            lower<=candidate<=upper || continue
            found && candidate!=chosen && throw(ArgumentError(
                "distinct physical coordinates within generated grid-contact rounding interval"))
            chosen=candidate;found=true
        end
    end
    chosen
end

# Points that are meant to be equal can differ by rounding, for example in the two halves
# of a circle, where two rotated strips abut, or in a port given in another unit. The
# exact arrangement would turn such a difference into a real gap or a real sliver of
# metal, which opens or shorts a circuit. Give coordinates of one level within the precision
# of the layout one common value, and make every vertex that lies on an edge a vertex of it. The
# points where edges cross are such vertices too.
function _planar_conformal_snap(polygons,holes,constraints,box,crossings)
    shapes=PlanarPolygon[polygons;holes]
    segments=[(Int(level),Float64.(Tuple(a)),Float64.(Tuple(b))) for (level,(a,b)) in constraints]
    points=[(p.level,(Float64(v[1]),Float64(v[2]))) for p in shapes for v in p.vertices];nown=length(points)
    for (level,a,b) in segments
        push!(points,(level,a),(level,b))
    end
    append!(points,crossings)
    tolerance=64eps(Float64)*maximum(((_,p),)->max(abs(p[1]),abs(p[2])),points)
    # Adding zero turns -0.0, which a dictionary tells apart, into 0.0.
    coordinate((level,p),axis)=(level,p[axis]+0.)
    common=map((1,2)) do axis
        walls=box===nothing ? Tuple{Int,Float64}[] : [(level,x) for level in unique(first.(points)) for x in (0.,box[axis])]
        own=Set(coordinate(point,axis) for point in view(points,1:nown))
        coordinates=sort!(unique!([walls;[coordinate(point,axis) for point in points]]))
        table=Dict{Tuple{Int,Float64},Float64}();start=1
        for i in eachindex(coordinates)
            i<lastindex(coordinates) && coordinates[i+1][1]==coordinates[i][1] &&
                coordinates[i+1][2]-coordinates[i][2]<=tolerance && continue
            # A wall keeps its value, then a polygon.
            group=view(coordinates,start:i);chosen=something(findfirst(in(walls),group),findfirst(in(own),group),1)
            for x in group
                table[x]=group[chosen][2]
            end
            start=i+1
        end
        table
    end
    unify(level,p)=(common[1][coordinate((level,p),1)],common[2][coordinate((level,p),2)])
    on_level=Dict{Int,Vector{NTuple{2,Float64}}}()
    for (level,p) in points
        push!(get!(()->NTuple{2,Float64}[],on_level,level),unify(level,p))
    end
    foreach(list->sort!(unique!(list)),values(on_level))
    # The vertices on the open segment from a to b, in this order.
    function between(level,a,b)
        dx,dy=b[1]-a[1],b[2]-a[2];length2=dx^2+dy^2;list=on_level[level]
        found=Tuple{Float64,NTuple{2,Float64}}[]
        for i in searchsortedfirst(list,(min(a[1],b[1])-tolerance,-Inf)):lastindex(list)
            c=list[i];c[1]<=max(a[1],b[1])+tolerance || break
            along=(c[1]-a[1])*dx+(c[2]-a[2])*dy
            0<along<length2 && c!=a && c!=b || continue
            abs((c[1]-a[1])*dy-(c[2]-a[2])*dx)<=tolerance*sqrt(length2) && push!(found,(along,c))
        end
        last.(sort!(found))
    end
    snapped=map(shapes) do p
        vertices=_P2[]
        for i in eachindex(p.vertices)
            a,b=unify(p.level,p.vertices[i]),unify(p.level,p.vertices[mod1(i+1,length(p.vertices))])
            a==b && continue
            push!(vertices,_P2(a...));append!(vertices,(_P2(c...) for c in between(p.level,a,b)))
        end
        PlanarPolygon(p.name,p.level,p.metal,p.net,vertices,isempty(vertices) ? p.bbox : _p2_bbox(vertices))
    end
    chains=map(segments) do (level,a,b)
        ends=unify(level,a),unify(level,b);level=>[ends[1];between(level,ends...);ends[2]]
    end
    snapped[1:length(polygons)],snapped[length(polygons)+1:end],chains
end

# The points where two edges of one level cross.
function _planar_conformal_crossings(edges)
    crossings=Tuple{Int,NTuple{2,Float64}}[]
    order=sort(edges;by=((_,a,b),)->min(a[1],b[1]))
    for i in eachindex(order)
        level,a,b=order[i]
        for j in i+1:length(order)
            other,c,d=order[j];min(c[1],d[1])<max(a[1],b[1]) || break
            other==level && min(a[2],b[2])<=max(c[2],d[2]) && min(c[2],d[2])<=max(a[2],b[2]) || continue
            point=_planar_conformal_cross_point(a,b,c,d)
            point===nothing || push!(crossings,(level,point))
        end
    end
    unique!(crossings)
end

# For each level with metal: its number, a triangulation with the lines of all polygons, voids and
# constraints as fixed sides, the metal of each triangle (0 without metal) and the constraints.
function _planar_conformal_arrangement(polygons,holes,constraints,box,max_bytes)
    parts=Tuple{Int,_PlanarTriangulation,Vector{Int},Vector{Vector{NTuple{2,Float64}}}}[]
    isempty(polygons) && return parts
    metals=unique(p.metal for p in polygons)
    levels=sort!(unique(p.level for p in polygons));sides=Tuple[constraints...]
    if box!==nothing
        corners=((0.,0.),(box[1],0.),box,(0.,box[2]))
        append!(sides,((level,(corners[i],corners[mod1(i+1,4)])) for level in levels for i in 1:4))
    end
    # Edges that cross get a common vertex, and are then snapped to it.
    crossings=Tuple{Int,NTuple{2,Float64}}[];shapes,voids=polygons,holes
    edges=Tuple{Int,NTuple{2,Float64},NTuple{2,Float64}}[];ne=0;chains=Pair{Int,Vector{NTuple{2,Float64}}}[]
    while true
        ne=sum(p->length(p.vertices),Iterators.flatten((shapes,voids)))+length(sides)+length(crossings)
        _planar_conformal_arrangement_budget(ne,2ne,0,0,0,max_bytes)
        shapes,voids,chains=_planar_conformal_snap(polygons,holes,sides,box,crossings)
        empty!(edges)
        for p in Iterators.flatten((shapes,voids)),i in eachindex(p.vertices)
            push!(edges,(p.level,minmax(Tuple(p.vertices[i]),Tuple(p.vertices[mod1(i+1,length(p.vertices))]))...))
        end
        for (level,chain) in chains,i in 1:length(chain)-1
            level in levels && chain[i]!=chain[i+1] || throw(ArgumentError("conformal constraint must be finite, nonzero and on a sheet interface"))
            push!(edges,(level,minmax(chain[i],chain[i+1])...))
        end
        found=setdiff(_planar_conformal_crossings(unique!(edges)),crossings)
        isempty(found) && break
        append!(crossings,found)
    end
    covers(p,point)=p.bbox[1]<=point[1]<=p.bbox[3] && p.bbox[2]<=point[2]<=p.bbox[4] && _p2_point_in_poly(point,p.vertices,0.)
    for level in levels
        number=Dict{NTuple{2,Float64},Int}();points=NTuple{2,Float64}[]
        ends=[map(p->get!(()->length(push!(points,p)),number,p),(a,b)) for (l,a,b) in edges if l==level]
        isempty(points) && continue
        _planar_conformal_arrangement_budget(ne,2ne,0,length(points)+4,2length(points)+2,max_bytes)
        m=_planar_triangulate(points,ends)
        metal=map(m.faces) do (a,b,c)
            x,y=(m.vertices[a].+m.vertices[b].+m.vertices[c])./3;point=_P2(x,y)
            box===nothing || (0<x<box[1] && 0<y<box[2]) || return 0
            any(p.level==level && covers(p,point) for p in voids) && return 0
            filled=[p.metal for p in shapes if p.level==level && covers(p,point)]
            allequal(filled) || throw(ArgumentError("different conformal sheet materials overlap on interface $level"))
            return isempty(filled) ? 0 : findfirst(==(first(filled)),metals)
        end
        any(!=(0),metal) && push!(parts,(level,m,metal,[chain for (l,chain) in view(chains,eachindex(constraints)) if l==level]))
    end
    parts
end

# The corners of a line from its first to its last point that keep it within `tolerance`
function _planar_simplified_line(points,tolerance)
    kept=falses(length(points));kept[1]=kept[end]=true;open=[(1,length(points))]
    while !isempty(open)
        i,j=pop!(open);j-i<2 && continue
        a,b=points[i],points[j]
        distance,k=findmax(k->a==b ? hypot((points[k].-a)...) : _planar_conformal_segment_distance(points[k]...,a,b),i+1:j-1)
        distance>tolerance && (k+=i;kept[k]=true;push!(open,(i,k),(k,j)))
    end
    points[kept]
end

# One level of an arrangement without the lines inside one metal, which come from polygons that
# overlap or touch, and without corners that change the rim or a seam between two metals by at most
# `tolerance`. The constraints `chains` and their ends stay.
function _planar_conformal_simplify(m,metal,chains,tolerance)
    P=NTuple{2,Float64}
    conflict()=throw(ArgumentError("lines of the layout are closer to each other than rim_tolerance=$tolerance; choose a smaller one"))
    held=Set(minmax(c[i],c[i+1]) for c in chains for i in 1:length(c)-1);ends=Set(p for c in chains for p in (first(c),last(c)))
    corners(m,t,j)=(m.vertices[m.faces[t][j]],m.vertices[m.faces[t][mod1(j+1,3)]])
    left=Dict{Tuple{P,P},Int}(corners(m,t,j)=>metal[t] for t in eachindex(m.faces) for j in 1:3 if m.fixed[t][j])
    # What a line separates: the metal on its left and right, and whether it is a constraint
    kind(a,b)=(left[(a,b)],left[(b,a)],minmax(a,b) in held)
    tolerance==0 && !any(side->((l,r,constraint)=kind(side...);l==r!=0 && !constraint),keys(left)) && return m,metal
    next=Dict{P,Vector{P}}()
    for (a,b) in keys(left)
        l,r,constraint=kind(a,b);(l!=r || (constraint && l!=0)) && push!(get!(next,a,P[]),b)
    end
    stays(p)=p in ends || length(next[p])!=2 || kind(next[p][1],p)!=kind(p,next[p][2])
    sides=Dict{Tuple{P,P},Int}();seen=Set{Tuple{P,P}}()
    function simplify!(start,second)
        (start,second) in seen && return
        line=[start,second]
        while line[end]!=start && !stays(line[end])
            a,b=next[line[end]];push!(line,a==line[end-1] ? b : a)
        end
        for i in 1:length(line)-1
            push!(seen,(line[i],line[i+1]),(line[i+1],line[i]))
        end
        short=tolerance==0 ? line : _planar_simplified_line(line,tolerance)
        # A small closed line keeps its shape.
        length(short)<4 && first(line)==last(line) && (short=line)
        l,r,_=kind(start,second)
        for i in 1:length(short)-1
            a,b=short[i],short[i+1]
            haskey(sides,(a,b)) && conflict();sides[(a,b)]=l;sides[(b,a)]=r
        end
    end
    order=sort!(collect(keys(next)))
    for p in order
        stays(p) && foreach(q->simplify!(p,q),next[p])
    end
    for p in order
        simplify!(p,first(next[p]))
    end
    isempty(_planar_conformal_crossings([(0,a,b) for (a,b) in keys(sides) if a<b])) || conflict()
    number=Dict{P,Int}();points=P[];index(p)=get!(()->length(push!(points,p)),number,p)
    simple=_planar_triangulate(points,[(index(a),index(b)) for (a,b) in sort!(collect(keys(sides))) if a<b])
    # The metal of the triangles beside the lines, and from there of all others
    label=fill(-1,length(simple.faces));open=Int[]
    for t in eachindex(simple.faces),j in 1:3
        simple.fixed[t][j] || continue
        value=sides[corners(simple,t,j)];label[t] in (-1,value) || conflict()
        label[t]==-1 && push!(open,t);label[t]=value
    end
    while !isempty(open)
        t=pop!(open)
        for j in 1:3
            u=simple.neighbors[t][j];(u==0 || simple.fixed[t][j] || label[u]==label[t]) && continue
            label[u]==-1 || conflict()
            label[u]=label[t];push!(open,u)
        end
    end
    simple,label
end

"""Triangulate the exact union of physical sheet polygons. Polygons of one
metal that overlap or touch become one shape, and seams between different
metals stay. `holes` subtracts explicitly named void polygons.
`constraints` is a vector of `(interface,((ax,ay),(bx,by)))`
segments, such as diagonal source cuts or galvanic contact boundaries.
`rim_tolerance` is a length. Corners are left out as long as rims and seams
move by at most this much. Curves with many corners make thin triangles,
which need many modes, and a hundredth of `edge_size` avoids most of them.
A constrained Delaunay triangulation connects the actual vertices and
segment intersections of each interface. There is no rasterization or
staircase geometry. Coordinates that agree within the
precision of the layout, `64eps` of its largest coordinate, count as equal,
and a vertex this close to an edge lies on it. Independent edge/interior sizing
then refines the shared mesh. Different materials overlapping on one
interface reject. Constraints ending inside metal are retained as mesh
vertices; source ports still require a complete shared-edge path.
`clip_box=(a,b)` intersects the union with `[0,a]×[0,b]` before material
selection. Concave polygons may become disconnected. `allow_empty=true`
returns an empty mesh when no positive-area metal remains."""
function planar_conformal_mesh(polygons::AbstractVector{PlanarPolygon};
        holes::AbstractVector{PlanarPolygon}=PlanarPolygon[],constraints=Tuple[],
        edge_size::Real,interior_size::Real,edge_band::Real=2edge_size,rim_tolerance::Real=0,
        max_triangles::Integer=100_000,max_bytes::Integer=_default_max_dense_payload_bytes(),
        clip_box=nothing,allow_empty::Bool=false)
    isempty(polygons) && throw(ArgumentError("conformal layout requires physical sheet polygons"))
    all(isfinite,(edge_size,interior_size,edge_band)) && 0<edge_size<=interior_size && edge_band>=0 && max_triangles>=1 ||
        throw(ArgumentError("conformal mesh sizes and triangle limit are invalid"))
    0<=rim_tolerance<edge_size || throw(ArgumentError("rim_tolerance must be at least zero and less than edge_size"))
    levels=sort!(unique(p.level for p in polygons));all(p->p.level in levels,holes) || throw(ArgumentError("void polygon requires a physical sheet interface"))
    clip_box===nothing || (clip_box isa Tuple && length(clip_box)==2 &&
        all(x->x isa Real && isfinite(x) && x>0,clip_box)) ||
        throw(ArgumentError("conformal clip box must have two positive finite extents"))
    box=clip_box===nothing ? nothing : (Float64(clip_box[1]),Float64(clip_box[2]))
    box===nothing || all(x->isfinite(x) && x>0,box) ||
        throw(ArgumentError("conformal clip box must fit positive finite Float64 extents"))
    all(isfinite,(x for (_,(a,b)) in constraints for x in (a...,b...))) ||
        throw(ArgumentError("conformal constraint must be finite, nonzero and on a sheet interface"))
    parts=map(_planar_conformal_arrangement(polygons,holes,constraints,box,max_bytes)) do (level,m,metal,chains)
        m,metal=_planar_conformal_simplify(m,metal,chains,Float64(rim_tolerance))
        level,_planar_part(m,metal.!=0)
    end
    if isempty(parts)
        allow_empty || throw(ArgumentError("conformal layout has no metal after subtracting voids"))
        return PlanarConformalMesh(zeros(Float64,2,0),zeros(Int,3,0),Int[],Float64[])
    end
    _planar_refined_mesh(last.(parts),first.(parts);edge_size,interior_size,edge_band,max_triangles,max_bytes)
end

# The ends of the line of a port or a wall contact.
function _planar_conformal_port_line(port,stack)
    if port.wall===:internal
        ax,ay,bx,by=port.endpoints;return (ax,ay),(bx,by)
    end
    lo,hi=port.span
    port.wall===:west ? ((0.,lo),(0.,hi)) : port.wall===:east ? ((stack.a,lo),(stack.a,hi)) :
        port.wall===:south ? ((lo,0.),(hi,0.)) : ((lo,stack.b),(hi,stack.b))
end

# The line of a port is meant to end at the rim of the metal, but coordinates that are rounded to
# a few digits miss it a little. A strip of metal beside the end short-circuits the port, however
# thin it is. Move an end to the closest corner of the lines in `rim`, or else to the closest point
# on them, if it is less than a thousandth of the edge size or of the port away.
function _planar_conformal_port_to_rim(port,rim,stack,edge_size)
    internal,along=port.wall===:internal,port.wall in (:west,:east) ? 2 : 1
    rounding=64eps(Float64)*max(stack.a,stack.b);reach=1e-3min(Float64(edge_size),port.span[2]-port.span[1])
    ends=map(_planar_conformal_port_line(port,stack)) do p
        closest,distance=p,reach
        for line in rim,q in line
            internal || abs(q[3-along]-p[3-along])<=rounding || continue
            d=hypot(q[1]-p[1],q[2]-p[2]);d<=distance && ((closest,distance)=(q,d))
        end
        distance<reach || !internal || for (a,b) in rim
            u=clamp(((p[1]-a[1])*(b[1]-a[1])+(p[2]-a[2])*(b[2]-a[2]))/((b[1]-a[1])^2+(b[2]-a[2])^2),0.,1.)
            q=(a[1]+u*(b[1]-a[1]),a[2]+u*(b[2]-a[2]));d=hypot(q[1]-p[1],q[2]-p[2])
            # An end on the edge up to rounding stays.
            d<distance && ((closest,distance)=(d<=rounding ? p : q,d))
        end
        closest
    end
    ends==_planar_conformal_port_line(port,stack) && return port
    PlanarConformalPort(port.interface,port.wall,internal ? ends : (ends[1][along],ends[2][along]);z0=port.z0,polarity=port.polarity)
end

"""Exact polygon layout on genuine triangles, optionally coupled to
physical bulk grid currents. Named material models are retained per
triangle and evaluated at each solved frequency. `problem` is a
`PlanarConformalProblem`, `PlanarHybridProblem`, or a bulk-only
`PlanarProblem` when box clipping removes all sheets; geometry is never
rasterized into sheet cells."""
struct PlanarConformalLayout{P}
    problem::P
    polygons::Vector{PlanarPolygon}
    triangle_materials::Vector{Int}
    material_names::Vector{String}
    materials::Vector{Any}
end

function _planar_conformal_geometry_payload(prob::PlanarConformalProblem)
    _checked_payload_sum("retained conformal geometry",
        sum(sizeof(eltype(a))*length(a) for a in (prob.mesh.vertices,prob.mesh.triangles,prob.mesh.interfaces,prob.mesh.areas,
            prob.basis.edges,prob.basis.triangles,prob.basis.interfaces,prob.basis.width,prob.basis.port,prob.basis.port_sign)),
        _checked_array_payload_bytes(eltype(prob.stack.layers),length(prob.stack.layers)))
end
function _planar_conformal_geometry_payload(prob::PlanarProblem)
    _checked_payload_sum("retained bulk geometry",
        sum(sizeof(eltype(getproperty(prob.basis,f)))*length(getproperty(prob.basis,f)) for f in fieldnames(PlanarBasisSet)),
        _checked_array_payload_bytes(UInt64,cld(BigInt(prob.grid.nx)*prob.grid.ny,64),length(prob.sheets)+2length(prob.vias)+length(prob.vols)),
        _checked_array_payload_bytes(UInt64,2,cld(BigInt(prob.grid.nx),64)+cld(BigInt(prob.grid.ny),64),length(prob.sheets)+length(prob.vols)),
        _checked_array_payload_bytes(eltype(prob.stack.layers),length(prob.stack.layers)))
end
_planar_conformal_geometry_payload(prob::PlanarHybridProblem)=_checked_payload_sum("retained hybrid geometry",
    _planar_conformal_geometry_payload(prob.conformal),_planar_conformal_geometry_payload(prob.bulk))
_planar_conformal_layout_payload(layout)=_checked_payload_sum("retained conformal layout",
    _planar_conformal_geometry_payload(layout.problem),_checked_array_payload_bytes(Int,length(layout.triangle_materials)))

"""Uniformly refine a genuine sheet layout while preserving every
descendant triangle's material, wall/interior source contracts and physical
bulk contacts. The conductor models and original polygon geometry retain
their names and frequency callbacks."""
function planar_refine_conformal_uniform(layout::PlanarConformalLayout,levels::Integer;
        max_triangles::Integer=100_000,max_bytes::Integer=_default_max_dense_payload_bytes())
    p=layout.problem;p isa PlanarProblem && throw(ArgumentError("uniform triangle refinement requires genuine sheet geometry"))
    c=p isa PlanarHybridProblem ? p.conformal : p
    mesh=planar_refine_conformal_uniform(c.mesh,levels;max_triangles,max_bytes)
    reserve=_checked_payload_sum("refined layout material/mesh",
        _checked_array_payload_bytes(Int,length(mesh.interfaces)),
        sum(sizeof(eltype(a))*length(a) for a in (mesh.vertices,mesh.triangles,mesh.interfaces,mesh.areas)))
    _enforce_payload_limit(reserve,max_bytes,"refined layout geometry","max_bytes")
    updated=PlanarConformalProblem(c.stack,mesh,c.ports;sidewalls=c.sidewalls,wall_contacts=c.wall_contacts,max_bytes=max_bytes-reserve)
    problem=p isa PlanarHybridProblem ? PlanarHybridProblem(updated,p.bulk) : updated
    ids=repeat(layout.triangle_materials;inner=Int(BigInt(4)^Int(levels)))
    PlanarConformalLayout(problem,layout.polygons,ids,layout.material_names,layout.materials)
end

"""Lower normalized physical sheet polygons into genuine conformal
triangles and exact material seams. Ports use `PlanarConformalPort` wall
or shared interior/diagonal cuts. Optional `bulk_grid,vias,vols,bulk_ports`
add mixed axial/transverse bulk currents; contact cell boundaries constrain
the sheet mesh. `holes` supplies explicit voids. Physical coordinates,
materials and independent edge/interior sizes are preserved. Overlapping
different metals reject. Solve with `solve_planar(layout,f)`; a requested
FFT solve requires all resulting vertices on its declared lattice.
An end of a port that misses the rim of the metal by less than a thousandth
of `edge_size` or of the port's length is moved onto it. `rim_tolerance`
leaves out corners of curves, see [`planar_conformal_mesh`](@ref).
`clip_to_box=true` intersects sheets with the physical box, preserving source
polygons and material ownership. Fully clipped sheets can leave a bulk-only
layout when there are no driven sheet ports."""
function build_planar_conformal_layout(stack::PlanarStackup,polygons::AbstractVector{PlanarPolygon},
        ports::AbstractVector{PlanarConformalPort};metals::AbstractDict=Dict("pec"=>0.,"PEC"=>0.),
        holes::AbstractVector{PlanarPolygon}=PlanarPolygon[],constraints=Tuple[],
        bulk_grid=nothing,vias::Vector{ViaLevel}=ViaLevel[],vols::Vector{VolLevel}=VolLevel[],bulk_ports::Vector{PlanarPort}=PlanarPort[],
        sidewalls::SidewallKind=WALL_PEC,wall_contacts::AbstractVector{PlanarConformalPort}=PlanarConformalPort[],
        edge_size::Real,interior_size::Real,edge_band::Real=2edge_size,rim_tolerance::Real=0,
        max_triangles::Integer=100_000,max_bytes::Integer=_default_max_dense_payload_bytes(),
        clip_to_box::Bool=false)
    planar_validate(stack)
    _enforce_payload_limit(_checked_array_payload_bytes(UInt8,40,length(constraints)+length(ports)+length(wall_contacts)),
        max_bytes,"conformal layout constraints","max_bytes")
    all(p->0<=p.level<=length(stack.layers) &&
        (clip_to_box || all(v->0<=v[1]<=stack.a && 0<=v[2]<=stack.b,p.vertices)),polygons) ||
        throw(ArgumentError("conformal polygons lie outside the physical box/stack"))
    names=unique(p.metal for p in polygons);all(n->haskey(metals,n),names) || throw(ArgumentError("conformal layout material model is missing"))
    portlines=length(constraints)+1:length(constraints)+length(ports)+length(wall_contacts)
    cs=Tuple[constraints...;[(p.interface,_planar_conformal_port_line(p,stack)) for p in Iterators.flatten((ports,wall_contacts))]]
    isempty(vias) && isempty(vols) && isempty(bulk_ports) || bulk_grid isa CellGrid || throw(ArgumentError("mixed conformal layout needs a physical bulk grid"))
    if bulk_grid!==nothing
        nsource=length(constraints)
        bulk_grid isa CellGrid && bulk_grid.walls==sidewalls && bulk_grid.a==stack.a && bulk_grid.b==stack.b || throw(ArgumentError("bulk grid must match the physical box and conformal sidewalls"))
        nc=BigInt(length(cs));levels=Set(p.level for p in polygons)
        for (models,via) in ((vias,true),(vols,false)),model in models
            1<=model.layer<=length(stack.layers) || throw(ArgumentError("conformal bulk layer lies outside the stack"))
            if via
                size(model.uni)==size(model.tap)==(bulk_grid.nx,bulk_grid.ny) || throw(DimensionMismatch("conformal via masks must match the bulk grid"))
            else
                _validate_sheet_grid(model,bulk_grid)
            end
            occupied=count(via ? model.uni[i,j]||model.tap[i,j] : model.mask[i,j] for j in 1:bulk_grid.ny for i in 1:bulk_grid.nx)
            nc+=4BigInt(occupied)*count(l->l in levels,(model.layer-1,model.layer))
        end
        _enforce_payload_limit(_checked_array_payload_bytes(UInt8,40,nc),max_bytes,"conformal bulk contact constraints","max_bytes")
        for (models,via) in ((vias,true),(vols,false)),model in models
            for j in 1:bulk_grid.ny,i in 1:bulk_grid.nx
                (via ? model.uni[i,j]||model.tap[i,j] : model.mask[i,j]) || continue
                for level in (model.layer-1,model.layer)
                    level in levels || continue
                    x0=_planar_conformal_contact_coordinate(((i-1)/bulk_grid.nx)*bulk_grid.a,level,1,polygons,holes,cs,nsource)
                    x1=_planar_conformal_contact_coordinate((i/bulk_grid.nx)*bulk_grid.a,level,1,polygons,holes,cs,nsource)
                    y0=_planar_conformal_contact_coordinate(((j-1)/bulk_grid.ny)*bulk_grid.b,level,2,polygons,holes,cs,nsource)
                    y1=_planar_conformal_contact_coordinate((j/bulk_grid.ny)*bulk_grid.b,level,2,polygons,holes,cs,nsource)
                    for (a,b) in (((x0,y0),(x1,y0)),((x1,y0),(x1,y1)),((x1,y1),(x0,y1)),((x0,y1),(x0,y0)))
                        push!(cs,(level,(a,b)))
                    end
                end
            end
        end
    end
    constraintbytes=_checked_array_payload_bytes(UInt8,40,length(cs))
    _enforce_payload_limit(constraintbytes,max_bytes,"conformal layout constraints","max_bytes")
    box=clip_to_box ? (stack.a,stack.b) : nothing
    if !isempty(portlines)
        rims=Dict(first(cs[i])=>Tuple{NTuple{2,Float64},NTuple{2,Float64}}[] for i in portlines);near(p)=haskey(rims,p.level)
        others=[cs[i] for i in eachindex(cs) if !(i in portlines) && haskey(rims,first(cs[i]))]
        for (level,m,metal,_) in _planar_conformal_arrangement(filter(near,polygons),filter(near,holes),others,box,max_bytes-constraintbytes)
            for t in findall(!=(0),metal),j in 1:3
                u=m.neighbors[t][j];u!=0 && metal[u]!=0 && continue
                push!(rims[level],(m.vertices[m.faces[t][j]],m.vertices[m.faces[t][mod1(j+1,3)]]))
            end
        end
        ports,wall_contacts=map((ports,wall_contacts)) do list
            map(list) do port
                moved=_planar_conformal_port_to_rim(port,rims[port.interface],stack,edge_size)
                # Ports that meet share their ends.
                push!(rims[port.interface],_planar_conformal_port_line(moved,stack));moved
            end
        end
        cs[portlines]=[(p.interface,_planar_conformal_port_line(p,stack)) for p in Iterators.flatten((ports,wall_contacts))]
    end
    mesh=planar_conformal_mesh(polygons;holes,constraints=cs,edge_size,interior_size,edge_band,rim_tolerance,max_triangles,
        max_bytes=max_bytes-constraintbytes,clip_box=box,allow_empty=clip_to_box && bulk_grid!==nothing)
    meshbytes=_checked_payload_sum("conformal layout mesh",
        sum(sizeof(eltype(a))*length(a) for a in (mesh.vertices,mesh.triangles,mesh.interfaces,mesh.areas)),
        _checked_array_payload_bytes(Int,length(mesh.interfaces)),constraintbytes)
    nr=bulk_grid===nothing ? 0 : _terminal_geometry_basis_count(bulk_grid,SheetLevel[],vias,vols)
    bulkbytes=_checked_payload_sum("conformal layout bulk basis",_checked_array_payload_bytes(Int,8,nr),
        _checked_array_payload_bytes(Float64,6,nr),_checked_array_payload_bytes(UInt8,2,nr))
    _enforce_payload_limit(_checked_payload_sum("conformal layout basis",meshbytes,bulkbytes,
        _checked_array_payload_bytes(Int,21,length(mesh.interfaces)),_checked_array_payload_bytes(Float64,6,length(mesh.interfaces))),
        max_bytes,"conformal layout basis","max_bytes")
    if isempty(mesh.interfaces)
        isempty(ports) || throw(ArgumentError("driven conformal sheet ports have no retained metal"))
        bulk=build_planar_problem(stack,bulk_grid,SheetLevel[],bulk_ports;vias,vols)
        return PlanarConformalLayout(bulk,collect(polygons),Int[],String[],Any[])
    end
    c=PlanarConformalProblem(stack,mesh,ports;sidewalls,wall_contacts,max_bytes=max_bytes-meshbytes-bulkbytes)
    problem=bulk_grid===nothing ? c : PlanarHybridProblem(c,bulk_grid,bulk_ports;vias,vols)
    ids=Int[]
    for t in eachindex(mesh.interfaces)
        point=_P2(sum(mesh.vertices[1,mesh.triangles[j,t]] for j in 1:3)/3,sum(mesh.vertices[2,mesh.triangles[j,t]] for j in 1:3)/3)
        inside(tolerance)=findfirst(p->p.level==mesh.interfaces[t] && p.bbox[1]-tolerance<=point[1]<=p.bbox[3]+tolerance &&
            p.bbox[2]-tolerance<=point[2]<=p.bbox[4]+tolerance && _p2_point_in_poly(point,p.vertices,tolerance),polygons)
        p=inside(0.);p===nothing && (p=inside(Float64(rim_tolerance)))
        p===nothing && throw(ArgumentError("refined triangle escaped its physical polygon"))
        push!(ids,findfirst(==(polygons[p].metal),names))
    end
    PlanarConformalLayout(problem,collect(polygons),ids,names,Any[metals[n] for n in names])
end

function solve_planar(layout::PlanarConformalLayout,freq::Number;max_bytes::Integer=_default_max_dense_payload_bytes(),kw...)
    :surface_zs in keys(kw) && throw(ArgumentError("conformal layout sheet materials are supplied by the layout"))
    materialbytes=_checked_array_payload_bytes(ComplexF64,length(layout.triangle_materials)+length(layout.materials))
    _enforce_payload_limit(materialbytes,max_bytes,"conformal layout materials","max_bytes")
    values=ComplexF64[m isa Number ? m : m(freq) for m in layout.materials]
    all(isfinite,values) || throw(ArgumentError("conformal material provider returned nonfinite impedance"))
    zs=values[layout.triangle_materials]
    if layout.problem isa PlanarHybridProblem
        solve_planar_hybrid(layout.problem,freq;surface_zs=zs,max_bytes=max_bytes-materialbytes,kw...)
    elseif layout.problem isa PlanarConformalProblem
        solve_planar_conformal(layout.problem,freq;surface_zs=zs,max_bytes=max_bytes-materialbytes,kw...)
    else
        solve_planar(layout.problem,freq;max_bytes=max_bytes-materialbytes,kw...)
    end
end
