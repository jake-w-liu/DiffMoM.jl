# Triangulations of sheet metal: the constrained Delaunay triangulation of
# points and segments, and a refinement by bisection that keeps the triangles
# in good shape.

# The vertices of a face run counterclockwise, and its side j goes from vertex
# j to the next one. For each side the face on the other side of it (0 at the
# rim) is stored, and whether the side has to stay.
struct _PlanarTriangulation
    vertices::Vector{NTuple{2,Float64}}
    faces::Vector{NTuple{3,Int}}
    neighbors::Vector{NTuple{3,Int}}
    fixed::Vector{NTuple{3,Bool}}
end
_planar_from_side(values,j)=(values[j],values[mod1(j+1,3)],values[mod1(j+2,3)])
_planar_find_side(face,a,b)=findfirst(j->face[j]==a && face[mod1(j+1,3)]==b,1:3)
# Positive if vertex c lies to the left of the line from vertex a to vertex b.
_planar_side_of(m,a,b,c)=_planar_orient2d(m.vertices[a]...,m.vertices[b]...,m.vertices[c]...)

# Write face t and let its neighbors point back to it.
function _planar_set_face!(m::_PlanarTriangulation,t,face,neighbors,fixed)
    if t>length(m.faces)
        push!(m.faces,face);push!(m.neighbors,neighbors);push!(m.fixed,fixed)
    else
        m.faces[t],m.neighbors[t],m.fixed[t]=face,neighbors,fixed
    end
    for j in 1:3
        u=neighbors[j];0<u<=length(m.faces) || continue
        k=_planar_find_side(m.faces[u],face[mod1(j+1,3)],face[j])
        k===nothing || (m.neighbors[u]=Base.setindex(m.neighbors[u],t,k))
    end
end

# Exchange side j of face t for the other diagonal of the two faces, if they
# form a convex quadrilateral.
function _planar_flip!(m::_PlanarTriangulation,t,j)
    u=m.neighbors[t][j];a,b,c=_planar_from_side(m.faces[t],j)
    k=_planar_find_side(m.faces[u],b,a);d=m.faces[u][mod1(k+2,3)]
    _planar_side_of(m,a,d,c)>0 && _planar_side_of(m,d,b,c)>0 || return false
    _,bc,ca=_planar_from_side(m.neighbors[t],j);_,ad,db=_planar_from_side(m.neighbors[u],k)
    _,fixed_bc,fixed_ca=_planar_from_side(m.fixed[t],j);_,fixed_ad,fixed_db=_planar_from_side(m.fixed[u],k)
    _planar_set_face!(m,t,(a,d,c),(ad,u,ca),(fixed_ad,false,fixed_ca))
    _planar_set_face!(m,u,(d,b,c),(db,bc,t),(fixed_db,fixed_bc,false))
    return true
end

# Divide side j of face t at vertex p. Returns the two or four faces around p.
function _planar_split_side!(m::_PlanarTriangulation,t,j,p)
    u=m.neighbors[t][j];a,b,c=_planar_from_side(m.faces[t],j);n=length(m.faces)
    _,bc,ca=_planar_from_side(m.neighbors[t],j);fixed,fixed_bc,fixed_ca=_planar_from_side(m.fixed[t],j)
    other=u==0 ? (0,0) : (n+2,u)
    if u!=0
        k=_planar_find_side(m.faces[u],b,a);d=m.faces[u][mod1(k+2,3)]
        _,ad,db=_planar_from_side(m.neighbors[u],k);_,fixed_ad,fixed_db=_planar_from_side(m.fixed[u],k)
    end
    _planar_set_face!(m,t,(a,p,c),(other[1],n+1,ca),(fixed,false,fixed_ca))
    _planar_set_face!(m,n+1,(p,b,c),(other[2],bc,t),(fixed,fixed_bc,false))
    u==0 && return [t,n+1]
    _planar_set_face!(m,u,(b,p,d),(n+1,n+2,db),(fixed,false,fixed_db))
    _planar_set_face!(m,n+2,(p,a,d),(t,ad,u),(fixed,fixed_ad,false))
    return [t,n+1,u,n+2]
end

# Insert vertex p, which lies in face t or on one of its sides.
function _planar_insert!(m::_PlanarTriangulation,t,p)
    a,b,c=m.faces[t]
    j=findfirst(((q,r),)->_planar_side_of(m,q,r,p)==0,((a,b),(b,c),(c,a)))
    j===nothing || return _planar_split_side!(m,t,j,p)
    ab,bc,ca=m.neighbors[t];fixed_ab,fixed_bc,fixed_ca=m.fixed[t];n=length(m.faces)
    _planar_set_face!(m,t,(a,b,p),(ab,n+1,n+2),(fixed_ab,false,false))
    _planar_set_face!(m,n+1,(b,c,p),(bc,n+2,t),(fixed_bc,false,false))
    _planar_set_face!(m,n+2,(c,a,p),(ca,t,n+1),(fixed_ca,false,false))
    return [t,n+1,n+2]
end

# Flip sides until the two angles opposite to each of them add up to at most
# 180 degrees, starting at the faces `open`. This gives the largest smallest
# angle that the vertices and the fixed sides allow. Returns all faces that
# were started from or changed.
function _planar_delaunay!(m::_PlanarTriangulation,open)
    function cotangent(o,a,b)
        ax,ay=m.vertices[a].-m.vertices[o];bx,by=m.vertices[b].-m.vertices[o]
        (ax*bx+ay*by)/abs(_planar_side_of(m,o,a,b))
    end
    seen=copy(open)
    while !isempty(open)
        t=pop!(open)
        for j in 1:3
            u=m.neighbors[t][j];(u==0 || m.fixed[t][j]) && continue
            a,b,c=_planar_from_side(m.faces[t],j)
            d=m.faces[u][mod1(_planar_find_side(m.faces[u],b,a)+2,3)]
            one,two=cotangent(c,a,b),cotangent(d,a,b)
            # The margin keeps rounding from flipping four points on a circle
            # back and forth.
            one+two<-1e-9*(1+abs(one)+abs(two)) && _planar_flip!(m,t,j) || continue
            push!(open,t,u);push!(seen,u);break
        end
    end
    return seen
end

# The sides that the segment from vertex a to vertex b crosses, in this order,
# each from its end on the right to its end on the left. If the segment is a
# side itself, this side is the second result. `at[a]` is any face at vertex a.
function _planar_crossed_sides(m::_PlanarTriangulation,a,b,at)
    crossed=NTuple{2,Int}[];t,j=at[a],0
    while true
        j=findfirst(==(a),m.faces[t]);_,right,left=_planar_from_side(m.faces[t],j)
        right==b && return crossed,(t,j)
        left==b && return crossed,(t,mod1(j+2,3))
        if _planar_side_of(m,a,b,right)<0 && _planar_side_of(m,a,b,left)>0
            j=mod1(j+1,3);break
        end
        t=m.neighbors[t][mod1(j+2,3)]
        t==at[a] && throw(ArgumentError("polygon edges are closer than the Float64 mesh resolution"))
    end
    while true
        push!(crossed,(t,j))
        _,right,left=_planar_from_side(m.faces[t],mod1(j+2,3))
        u=m.neighbors[t][j];k=_planar_find_side(m.faces[u],left,right);next=m.faces[u][mod1(k+2,3)]
        next==b && return crossed,(0,0)
        t,j=u,_planar_side_of(m,a,b,next)>0 ? mod1(k+1,3) : mod1(k+2,3)
    end
end

# Make the segment from vertex a to vertex b a side that stays.
function _planar_fix_side!(m::_PlanarTriangulation,a,b,at)
    while true
        crossed,(t,j)=_planar_crossed_sides(m,a,b,at)
        if isempty(crossed)
            u=m.neighbors[t][j];k=_planar_find_side(m.faces[u],m.faces[t][mod1(j+1,3)],m.faces[t][j])
            m.fixed[t]=Base.setindex(m.fixed[t],true,j);m.fixed[u]=Base.setindex(m.fixed[u],true,k)
            return
        end
        # Take the vertex on the left that is farthest from the segment. One of
        # the crossed sides at this vertex can always be flipped, because its
        # neighbors there and the other ends of these sides lie on different
        # sides of the segment. This frees one vertex after the other.
        sort!(crossed;by=((t,j),)->_planar_side_of(m,a,b,m.faces[t][mod1(j+1,3)]),rev=true)
        flipped=any(((t,j),)->m.fixed[t][j],crossed) ? nothing : findfirst(((t,j),)->_planar_flip!(m,t,j),crossed)
        flipped===nothing && throw(ArgumentError("polygon edges are closer than the Float64 mesh resolution"))
        t=crossed[flipped][1]
        for s in (t,m.neighbors[t][2]),v in m.faces[s]
            at[v]=s
        end
    end
end

# Constrained Delaunay triangulation of the points with the segments, given by
# the numbers of their ends, as fixed sides. It fills a rectangle whose corners
# are appended to the points.
function _planar_triangulate(points,segments)
    n=length(points);x,y=extrema(first,points),extrema(last,points);w=max(x[2]-x[1],y[2]-y[1])
    m=_PlanarTriangulation([points;[(x[1]-w,y[1]-w),(x[2]+w,y[1]-w),(x[2]+w,y[2]+w),(x[1]-w,y[2]+w)]],
        [(n+1,n+2,n+3),(n+1,n+3,n+4)],[(0,0,2),(1,0,0)],fill((false,false,false),2))
    t=1
    for p in 1:n
        # Walk through the sides that have the point on their other side.
        beyond(t)=findfirst(j->_planar_side_of(m,m.faces[t][j],m.faces[t][mod1(j+1,3)],p)<0,1:3)
        for _ in eachindex(m.faces)
            j=beyond(t);j===nothing && break
            t=m.neighbors[t][j]
        end
        beyond(t)===nothing || (t=findfirst(t->beyond(t)===nothing,eachindex(m.faces)))
        _planar_delaunay!(m,_planar_insert!(m,t,p))
    end
    at=zeros(Int,length(m.vertices))
    for t in eachindex(m.faces),v in m.faces[t]
        at[v]=t
    end
    for (a,b) in segments
        _planar_fix_side!(m,a,b,at)
    end
    _planar_delaunay!(m,collect(eachindex(m.faces)))
    return m
end

# The faces with keep[t]. Sides at the new rim stay.
function _planar_part(m::_PlanarTriangulation,keep)
    number=cumsum(keep);chosen=findall(keep)
    neighbors=[map(u->u!=0 && keep[u] ? number[u] : 0,m.neighbors[t]) for t in chosen]
    _PlanarTriangulation(m.vertices,m.faces[chosen],neighbors,[m.fixed[t] .| (n.==0) for (t,n) in zip(chosen,neighbors)])
end

# The triangles of one sheet level, all of whose edges stay.
function _planar_level_triangulation(mesh,level)
    number=Dict{Int,Int}();vertices=NTuple{2,Float64}[]
    renumbered(i)=get!(()->length(push!(vertices,(mesh.vertices[1,i],mesh.vertices[2,i]))),number,i)
    faces=[ntuple(j->renumbered(mesh.triangles[j,t]),Val(3)) for t in axes(mesh.triangles,2) if mesh.interfaces[t]==level]
    owner=Dict((f[j],f[mod1(j+1,3)])=>t for (t,f) in enumerate(faces) for j in 1:3)
    _PlanarTriangulation(vertices,faces,[ntuple(j->get(owner,(f[mod1(j+1,3)],f[j]),0),Val(3)) for f in faces],
        fill((true,true,true),length(faces)))
end

# Bisect sides until none is longer than its target size: `he` for a face at
# the rim or with its centroid within `band` of it, `hi` for the others.
# `check(nv,nt)` is called before the numbers of vertices and faces grow.
function _planar_refine!(m::_PlanarTriangulation,he,hi,band,check)
    corners(t)=map(i->m.vertices[i],m.faces[t])
    rim=[(corners(t)[j],corners(t)[mod1(j+1,3)]) for t in eachindex(m.faces) for j in 1:3 if m.neighbors[t][j]==0]
    lengths(t)=(v=corners(t);ntuple(j->hypot(v[j][1]-v[mod1(j+1,3)][1],v[j][2]-v[mod1(j+1,3)][2]),Val(3)))
    beside(x,a,b)=min(a,b)-band<=x<=max(a,b)+band
    function target(t)
        (he==hi || 0 in m.neighbors[t]) && return he
        x,y=sum(first,corners(t))/3,sum(last,corners(t))/3
        any(((a,b),)->beside(x,a[1],b[1]) && beside(y,a[2],b[2]) && _planar_conformal_segment_distance(x,y,a,b)<=band,rim) ? he : hi
    end
    function bisect!(t,j)
        check(length(m.vertices)+1,length(m.faces)+(m.neighbors[t][j]==0 ? 1 : 2))
        a,b=corners(t)[j],corners(t)[mod1(j+1,3)];push!(m.vertices,((a[1]+b[1])/2,(a[2]+b[2])/2))
        _planar_delaunay!(m,_planar_split_side!(m,t,j,length(m.vertices)))
    end
    # First the sides that stay get all their vertices. A vertex inside a face
    # with a long rim would end up too close to it.
    limit=1+64eps(Float64);open=collect(eachindex(m.faces))
    while !isempty(open)
        t=pop!(open);size=target(t);j=findfirst(j->m.fixed[t][j] && lengths(t)[j]>limit*size,1:3)
        j===nothing || append!(open,bisect!(t,j))
    end
    measure(t)=(l=lengths(t);j=argmax(l);(l[j]/target(t),j))
    longest=[measure(t) for t in eachindex(m.faces)]
    while true
        (ratio,j),t=findmax(longest)
        ratio>limit || return m
        # A longer side of the next face comes first. A new vertex then keeps a
        # distance from the old ones, and the refinement ends also where the
        # target size changes.
        while !m.fixed[t][j]
            u=m.neighbors[t][j];k=longest[u][2]
            lengths(u)[k]>limit*lengths(t)[j] || break
            t,j=u,k
        end
        changed=bisect!(t,j);resize!(longest,length(m.faces))
        for u in unique!(changed)
            longest[u]=measure(u)
        end
    end
end

# Refine the triangulations of all levels within common limits and join them
# to one mesh without unused vertices.
function _planar_refined_mesh(parts,levels;edge_size,interior_size,edge_band,max_triangles,max_bytes)
    he,hi,band=Float64(edge_size),Float64(interior_size),Float64(edge_band)
    all(isfinite,(he,hi,band)) && 0<he<=hi && band>=0 ||
        throw(ArgumentError("mesh sizes must be finite with 0<edge_size<=interior_size and edge_band>=0"))
    sum(length(m.faces) for m in parts;init=0)<=max_triangles ||
        throw(ArgumentError("conformal mesh exceeds max_triangles=$max_triangles"))
    for (k,m) in enumerate(parts)
        nv,nt=(sum(length(getfield(p,f)) for (q,p) in enumerate(parts) if q!=k;init=0) for f in (:vertices,:faces))
        _planar_refine!(m,he,hi,band,(v,t)->begin
            nt+t<=max_triangles || throw(ArgumentError("conformal refinement exceeds max_triangles=$max_triangles"))
            _planar_conformal_mesher_budget(nv+v,nt+t,max_bytes)
        end)
    end
    number=Dict{NTuple{2,Float64},Int}();vertices=NTuple{2,Float64}[];faces=NTuple{3,Int}[];interfaces=Int[]
    for (m,level) in zip(parts,levels),face in m.faces
        push!(faces,map(i->get!(()->length(push!(vertices,m.vertices[i])),number,m.vertices[i]),face));push!(interfaces,level)
    end
    PlanarConformalMesh(collect(reinterpret(reshape,Float64,vertices)),collect(reinterpret(reshape,Int,faces));interfaces,max_bytes)
end
