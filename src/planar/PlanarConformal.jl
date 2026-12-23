# Genuine conformal triangle currents: normal-continuous RWG functions,
# analytic affine Fourier moments and exact polynomial conductor Gram.

export PlanarConformalMesh, PlanarConformalPort, PlanarConformalProblem
export PlanarConformalResult, assemble_planar_conformal_z, solve_planar_conformal
export planar_conformal_current_maps

"""Physical triangle mesh with coordinates `vertices[2,Nv]`, vertex indices
`triangles[3,Nt]` and one stack interface per triangle. Triangles are genuine
physical subsections; their coordinates and sizes are preserved. Coincident
vertex coordinates are interned, orientations become counterclockwise, and
overlapping, nonmanifold or nonconforming triangles are rejected."""
struct PlanarConformalMesh
    vertices::Matrix{Float64}
    triangles::Matrix{Int}
    interfaces::Vector{Int}
    areas::Vector{Float64}
end

# Every finite Float64 coordinate is an integer multiple of its least
# subnormal. The integer occupies at most this IEEE-derived bit count.
const _PLANAR_CONFORMAL_COORDINATE_BITS =
    exponent(floatmax(Float64))-exponent(nextfloat(0.0))+1
# Differences add one carry bit; the difference of two degree-two
# products adds one more. This makes the orientation numerator exact.
const _PLANAR_CONFORMAL_ORIENTATION_BITS =
    2*(_PLANAR_CONFORMAL_COORDINATE_BITS+1)+1

@inline function _planar_orient2d(ax,ay,bx,by,cx,cy)
    x1,y1,x2,y2=bx-ax,by-ay,cx-ax,cy-ay
    value=x1*y2-y1*x2
    bound=8eps(Float64)*(abs(x1*y2)+abs(y1*x2))
    abs(value)>bound && return value
    # Geometry predicates retain the exact sign of the input Float64
    # coordinates when an edge is collinear or nearly collinear.
    (ax==bx==cx || ay==by==cy) && return 0.0
    # Neighbors in a mesh often lie on one line up to rounding, such as the
    # halves of a sloped edge. If the four differences are exact, so are the
    # two products with their rounding errors. When these four numbers add up
    # in one rounding, the sum is the exact value without wide arithmetic.
    p,q=x1*y2,y1*x2
    exact_difference(a,b,d)=iszero(_sonnet_geovar_sum_error(a,-b,d))
    if 1e-280<min(abs(p),abs(q)) && max(abs(p),abs(q))<Inf &&
            exact_difference(bx,ax,x1) && exact_difference(by,ay,y1) &&
            exact_difference(cx,ax,x2) && exact_difference(cy,ay,y2)
        ep,eq=fma(x1,y2,-p),fma(y1,x2,-q);high,low=p-q,ep-eq
        exact_difference(p,q,high) && exact_difference(ep,eq,low) && return high+low
    end
    return setprecision(BigFloat,_PLANAR_CONFORMAL_ORIENTATION_BITS) do
        exact=(BigFloat(bx)-BigFloat(ax))*(BigFloat(cy)-BigFloat(ay))-
            (BigFloat(by)-BigFloat(ay))*(BigFloat(cx)-BigFloat(ax))
        stored=Float64(exact,RoundNearest)
        !iszero(exact) && iszero(stored) && throw(ArgumentError(
            "conformal orientation magnitude is unrepresentable"))
        stored
    end
end
@inline _planar_tri_orientation(v,a,b,c)=_planar_orient2d(v[1,a],v[2,a],v[1,b],v[2,b],v[1,c],v[2,c])
@inline function _planar_on_segment(v,a,b,c)
    _planar_tri_orientation(v,a,b,c)==0 || return false
    return min(v[1,a],v[1,b])<=v[1,c]<=max(v[1,a],v[1,b]) &&
        min(v[2,a],v[2,b])<=v[2,c]<=max(v[2,a],v[2,b])
end
function _planar_check_triangle_pair(v,t,u)
    for d in 1:2
        tlo,thi=min(v[d,t[1]],v[d,t[2]],v[d,t[3]]),max(v[d,t[1]],v[d,t[2]],v[d,t[3]])
        ulo,uhi=min(v[d,u[1]],v[d,u[2]],v[d,u[3]]),max(v[d,u[1]],v[d,u[2]],v[d,u[3]])
        (thi<ulo || uhi<tlo) && return
    end
    for c in t
        c in u && continue
        all(_planar_tri_orientation(v,u[j],u[mod1(j+1,3)],c)>0 for j in 1:3) &&
            throw(ArgumentError("conformal triangles overlap"))
        any(_planar_on_segment(v,u[j],u[mod1(j+1,3)],c) for j in 1:3) &&
            throw(ArgumentError("triangle mesh has a hanging vertex; split the adjacent edge"))
    end
    for c in u
        c in t && continue
        all(_planar_tri_orientation(v,t[j],t[mod1(j+1,3)],c)>0 for j in 1:3) &&
            throw(ArgumentError("conformal triangles overlap"))
        any(_planar_on_segment(v,t[j],t[mod1(j+1,3)],c) for j in 1:3) &&
            throw(ArgumentError("triangle mesh has a hanging vertex; split the adjacent edge"))
    end
    for j in 1:3,k in 1:3
        a,b=t[j],t[mod1(j+1,3)];c,d=u[k],u[mod1(k+1,3)]
        o1,o2=_planar_tri_orientation(v,a,b,c),_planar_tri_orientation(v,a,b,d)
        o3,o4=_planar_tri_orientation(v,c,d,a),_planar_tri_orientation(v,c,d,b)
        ((o1>0 && o2<0)||(o1<0 && o2>0)) &&
            ((o3>0 && o4<0)||(o3<0 && o4>0)) &&
            throw(ArgumentError("conformal triangle edges intersect"))
    end
end

function PlanarConformalMesh(vertices::AbstractMatrix{<:Real},triangles::AbstractMatrix{<:Integer};
        interfaces=1,max_bytes::Integer=_default_max_dense_payload_bytes())
    size(vertices,1)==2 && size(triangles,1)==3 && size(vertices,2)>=3 && size(triangles,2)>=1 ||
        throw(ArgumentError("vertices must be 2×Nv and triangles 3×Nt"))
    nv,nt=size(vertices,2),size(triangles,2)
    est=_checked_payload_sum("conformal mesh",_planar_conformal_exact_workspace(),
        _checked_array_payload_bytes(Float64,2,nv),
        _checked_array_payload_bytes(Int,8,nt),_checked_array_payload_bytes(Float64,3,nt),
        _checked_array_payload_bytes(Int,2,nv))
    _enforce_payload_limit(est,max_bytes,"conformal mesh","max_bytes")
    all(isfinite,vertices) && all(i->1<=i<=nv,triangles) ||
        throw(ArgumentError("triangle coordinates must be finite and vertex indices valid"))
    levels=interfaces isa Integer ? fill(Int(interfaces),nt) :
        interfaces isa AbstractVector{<:Integer} && length(interfaces)==nt ? Int.(interfaces) :
        throw(ArgumentError("interfaces must be an integer or one integer per triangle"))
    all(>=(0),levels) || throw(ArgumentError("triangle interfaces must be nonnegative"))
    v=Matrix{Float64}(vertices)
    all(isfinite,v) || throw(ArgumentError("triangle coordinates must fit finite Float64 values"))
    canonical=Dict{Tuple{Float64,Float64},Int}();mapids=Vector{Int}(undef,nv)
    for i in 1:nv
        mapids[i]=get!(canonical,(v[1,i],v[2,i]),i)
    end
    tris=map(i->mapids[i],triangles);areas=Vector{Float64}(undef,nt)
    seen=Set{NTuple{4,Int}}();edges=Dict{NTuple{3,Int},Int}()
    for t in 1:nt
        a,b,c=tris[:,t];signed=_planar_tri_orientation(v,a,b,c)
        isfinite(signed) && signed!=0 || throw(ArgumentError("triangle $t has zero or nonfinite area"))
        signed<0 && ((tris[2,t],tris[3,t])=(tris[3,t],tris[2,t]))
        areas[t]=abs(signed)/2
        ids=sort([a,b,c]);key=(levels[t],ids...)
        key in seen && throw(ArgumentError("duplicate conformal triangle"));push!(seen,key)
        for j in 1:3
            p,q=tris[j,t],tris[mod1(j+1,3),t];edge=(levels[t],min(p,q),max(p,q))
            edges[edge]=get(edges,edge,0)+1
            edges[edge]<=2 || throw(ArgumentError("nonmanifold triangle edge"))
        end
    end
    # Two triangles can only touch if their ranges along the longer side of the
    # mesh overlap.
    axis=argmax(d->maximum(view(v,d,:))-minimum(view(v,d,:)),1:2)
    low=[minimum(i->v[axis,i],view(tris,:,t)) for t in 1:nt];high=[maximum(i->v[axis,i],view(tris,:,t)) for t in 1:nt]
    order=sortperm(low)
    for i in 1:nt
        t=order[i]
        for k in i+1:nt
            u=order[k];low[u]>high[t] && break
            levels[t]==levels[u] && _planar_check_triangle_pair(v,view(tris,:,t),view(tris,:,u))
        end
    end
    return PlanarConformalMesh(v,Matrix{Int}(tris),levels,areas)
end

"""Wall or shared interior-edge port on a genuine triangle mesh. For box
walls, `span=(lo,hi)` is the transverse coordinate interval and current
points into metal. `PlanarConformalPort(interface,:internal,((ax,ay),(bx,by)))`
selects a continuous shared-edge path; positive current flows toward the
left of its oriented endpoints. Every internal edge requires metal on both
sides. `polarity=-1` reverses both excitation and current extraction.
`z0` accepts a positive-real-part complex reference or frequency provider;
references do not alter the physical current basis."""
struct PlanarConformalPort
    interface::Int
    wall::Symbol
    span::Tuple{Float64,Float64}
    z0::Any
    endpoints::Union{Nothing,NTuple{4,Float64}}
    polarity::Int
    function PlanarConformalPort(interface::Integer,wall::Symbol,span::Tuple{<:Real,<:Real};z0=50.,polarity::Integer=1)
        interface>=0 && wall in (:west,:east,:south,:north) ||
            throw(ArgumentError("conformal port requires a nonnegative interface and box wall"))
        lo,hi=Float64.(span);ref=_planar_store_reference(z0)
        isfinite(lo) && isfinite(hi) && lo<hi && polarity in (-1,1) ||
            throw(ArgumentError("port span must increase and polarity must be ±1"))
        new(Int(interface),wall,(lo,hi),ref,nothing,Int(polarity))
    end
    function PlanarConformalPort(interface::Integer,kind::Symbol,
            endpoints::Tuple{Tuple{<:Real,<:Real},Tuple{<:Real,<:Real}};z0=50.,polarity::Integer=1)
        interface>=0 && kind===:internal && polarity in (-1,1) || throw(ArgumentError("shared-edge ports require :internal and polarity ±1"))
        a,b=Float64.(endpoints[1]),Float64.(endpoints[2]);ref=_planar_store_reference(z0);width=hypot(b[1]-a[1],b[2]-a[2])
        all(isfinite,(a...,b...,width)) && width>0 || throw(ArgumentError("internal port endpoints must differ and be finite"))
        new(Int(interface),kind,(0.,width),ref,(a...,b...),Int(polarity))
    end
end

struct _PlanarConformalBasis
    edges::Matrix{Int}
    triangles::Matrix{Int}
    interfaces::Vector{Int}
    width::Vector{Float64}
    port::Vector{Int}
    port_sign::Vector{Float64}
end

"""Shielded multilayer sheet problem on genuine conformal triangles.
Construct with `(stack,mesh,ports;sidewalls=WALL_PEC,max_bytes=...)`.
`wall_contacts` declares undriven PEC box-wall spans; source spans override
their zero-voltage contact. Open sheet boundaries otherwise carry no normal
current. Shared triangle edges carry normal-continuous affine currents. Wall sources
claim boundary half functions; internal sources claim complete shared-edge
functions, with power-conjugate voltage/current orientation."""
struct PlanarConformalProblem{T<:Number}
    stack::PlanarStackup{T}
    mesh::PlanarConformalMesh
    ports::Vector{PlanarConformalPort}
    sidewalls::SidewallKind
    basis::_PlanarConformalBasis
    wall_contacts::Vector{PlanarConformalPort}
end

function _planar_conformal_edge_port(stack,mesh,edge,ports)
    level,a,b=edge;v=mesh.vertices;found=0
    for (p,port) in enumerate(ports)
        port.interface==level || continue
        if port.wall===:internal
            ax,ay,bx,by=port.endpoints;ux,uy=bx-ax,by-ay;length=port.span[2]
            tol=64eps(Float64)*max(stack.a,stack.b)
            abs(_planar_orient2d(ax,ay,bx,by,v[1,a],v[2,a]))<=tol*length &&
                abs(_planar_orient2d(ax,ay,bx,by,v[1,b],v[2,b]))<=tol*length || continue
            ca=((v[1,a]-ax)*ux+(v[2,a]-ay)*uy)/length
            cb=((v[1,b]-ax)*ux+(v[2,b]-ay)*uy)/length
            lo,hi=minmax(ca,cb)
            min(hi,length)>max(lo,0.)+tol || continue
            lo>=-tol && hi<=length+tol || throw(ArgumentError("internal port cuts a conformal edge"))
            found==0 || throw(ArgumentError("conformal ports overlap"));found=p
            continue
        end
        wall=port.wall;dim=wall in (:west,:east) ? 1 : 2;tdim=3-dim
        coordinate=wall in (:west,:south) ? 0. : wall===:east ? stack.a : stack.b
        tol=64eps(Float64)*max(stack.a,stack.b)
        abs(v[dim,a]-coordinate)<=tol && abs(v[dim,b]-coordinate)<=tol || continue
        lo,hi=minmax(v[tdim,a],v[tdim,b]);pl,ph=port.span
        min(hi,ph)>max(lo,pl)+tol || continue
        lo>=pl-tol && hi<=ph+tol || throw(ArgumentError("port span cuts a conformal boundary edge"))
        found==0 || throw(ArgumentError("conformal wall ports overlap"));found=p
    end
    found
end

# Metal that goes on beyond the end of a port carries current around it and short-circuits it.
function _planar_warn_shorted_ports(mesh,basis,ports)
    side(b)=view(basis.edges,:,b)
    at=Dict((basis.interfaces[b],minmax(side(b)...)...)=>b for b in eachindex(basis.port))
    for p in eachindex(ports)
        line=findall(==(p),basis.port);uses=Dict{Int,Int}()
        for b in line,v in side(b)
            uses[v]=get(uses,v,0)+1
        end
        for b in line,v in side(b)
            uses[v]==1 || continue
            # Turn around the end v from each side of the line to the next side without current,
            # port or contact at a wall, or back to the line.
            limits=map(filter(!=(0),basis.triangles[:,b])) do t
                last=b
                while true
                    third=only(i for i in view(mesh.triangles,:,t) if !(i in side(last)))
                    last=get(at,(basis.interfaces[b],minmax(v,third)...),0)
                    last==0 && return :rim
                    last==b && return :line
                    basis.port[last]==0 || return :port
                    basis.triangles[2,last]==0 && return :wall
                    t=basis.triangles[1,last]==t ? basis.triangles[2,last] : basis.triangles[1,last]
                end
            end
            :line in limits || all(==(:wall),limits) || continue
            @warn "Metal beyond the end of port $p at ($(mesh.vertices[1,v]), $(mesh.vertices[2,v])) on interface " *
                "$(basis.interfaces[b]) short-circuits the port. A port has to reach from rim to rim of the metal, " *
                "and at a wall it has to cover all the metal that touches the wall."
            break
        end
    end
end

# Coordinates that are rounded to a few digits leave gaps where metal is meant to be joined and
# bridges where it is meant to be cut. Look for places of the rim that nearly touch each other, or
# a wall with a contact, although the way along the rim is long.
function _planar_warn_near_misses(stack,mesh,edges,wall_contacts)
    v=mesh.vertices;point(i)=(v[1,i],v[2,i]);side(a,b)=hypot(v[1,a]-v[1,b],v[2,a]-v[2,b])
    rounding=64eps(Float64)*max(stack.a,stack.b)
    for level in unique(mesh.interfaces)
        rim=[(a,b,only(faces)) for ((l,a,b),faces) in edges if l==level && length(faces)==1]
        next=Dict{Int,Vector{Int}}()
        for (a,b,_) in rim
            push!(get!(next,a,Int[]),b);push!(get!(next,b,Int[]),a)
        end
        function joined(start,limit,arrived)
            way=Dict(start=>0.);open=[start]
            while !isempty(open)
                p=pop!(open);arrived(p) && return true
                for q in next[p]
                    length=way[p]+side(p,q)
                    length<=limit && length<get(way,q,Inf) && (way[q]=length;push!(open,q))
                end
            end
            false
        end
        order=sort!(collect(keys(next));by=i->v[1,i]);x=v[1,order];closest=Inf;place=nothing
        for (a,b,t) in rim
            reach=1e-3side(a,b);lo,hi=minmax(v[1,a],v[1,b])
            for k in searchsortedfirst(x,lo-reach):searchsortedlast(x,hi+reach)
                i=order[k];(i==a || i==b) && continue
                d=_planar_conformal_segment_distance(point(i)...,point(a),point(b))
                d<min(reach,closest) && !joined(i,100d,in((a,b))) && ((closest,place)=(d,(i,a,b,t)))
            end
        end
        if place!==nothing
            i,a,b,t=place;c=only(j for j in view(mesh.triangles,:,t) if j!=a && j!=b)
            metal=_planar_tri_orientation(v,a,b,c)*_planar_tri_orientation(v,a,b,i)>0
            @warn "The metal on interface $level is only $closest m " * (metal ? "wide" : "away from other metal") *
                " at $(point(i)). " * (metal ? "If it is meant to be cut there, let the void reach beyond the rim." :
                "If both are meant to be joined, let the polygons overlap.")
        end
        for contact in wall_contacts
            contact.interface==level || continue
            dim=contact.wall in (:west,:east) ? 1 : 2;lo,hi=contact.span
            wall=contact.wall in (:west,:south) ? 0. : dim==1 ? stack.a : stack.b
            touches(i)=abs(v[dim,i]-wall)<=rounding
            for (a,b,_) in rim,i in (a,b)
                d=abs(v[dim,i]-wall)
                rounding<d<1e-3side(a,b) && lo-d<=v[3-dim,i]<=hi+d && !joined(i,100d,touches) || continue
                @warn "The metal on interface $level ends $d m before the $(contact.wall) wall at $(point(i)) and is " *
                    "not connected to it. If it is meant to touch the wall, move its rim there."
                break
            end
        end
    end
end

function PlanarConformalProblem(stack::PlanarStackup,mesh::PlanarConformalMesh,
        ports::AbstractVector{PlanarConformalPort};sidewalls::SidewallKind=WALL_PEC,
        wall_contacts::AbstractVector{PlanarConformalPort}=PlanarConformalPort[],
        max_bytes::Integer=_default_max_dense_payload_bytes())
    planar_validate(stack);L=length(stack.layers);nt=length(mesh.interfaces)
    all(i->0<=i<=L,mesh.interfaces) &&
        all(i->0<=i<=L,(p.interface for p in ports)) || throw(ArgumentError("conformal interface is outside the stack"))
    all(p->p.wall!==:internal && 0<=p.interface<=L,wall_contacts) || throw(ArgumentError("conformal ground contacts require box-wall spans"))
    isempty(wall_contacts) || sidewalls===WALL_PEC || throw(ArgumentError("galvanic box-wall contacts require PEC sidewalls"))
    all(x->0<=x<=stack.a,view(mesh.vertices,1,:)) && all(y->0<=y<=stack.b,view(mesh.vertices,2,:)) ||
        throw(ArgumentError("conformal triangles must lie inside the box"))
    _enforce_payload_limit(_checked_payload_sum("conformal basis",
        _checked_array_payload_bytes(Int,21,nt),_checked_array_payload_bytes(Float64,6,nt)),
        max_bytes,"conformal basis","max_bytes")
    edges=Dict{NTuple{3,Int},Vector{Int}}()
    for t in 1:nt,j in 1:3
        a,b=mesh.triangles[j,t],mesh.triangles[mod1(j+1,3),t]
        push!(get!(edges,(mesh.interfaces[t],min(a,b),max(a,b)),Int[]),t)
    end
    be=Tuple{Int,Int}[];bt=Tuple{Int,Int}[];levels=Int[];widths=Float64[];assignment=Int[];senses=Float64[]
    for edge in sort!(collect(keys(edges)))
        faces=edges[edge];p=_planar_conformal_edge_port(stack,mesh,edge,ports)
        p!=0 && ports[p].wall===:internal && length(faces)!=2 && throw(ArgumentError("internal conformal port requires metal on both sides of every edge"))
        ground=length(faces)==1 && p==0 && any(contact->_planar_conformal_edge_port(stack,mesh,edge,(contact,))!=0,wall_contacts)
        length(faces)==1 && p==0 && !ground && continue
        level,a,b=edge;w=hypot(mesh.vertices[1,a]-mesh.vertices[1,b],mesh.vertices[2,a]-mesh.vertices[2,b])
        isfinite(w) && w>0 || throw(ArgumentError("nonfinite conformal edge length"))
        push!(be,(a,b));push!(bt,(faces[1],length(faces)==2 ? faces[2] : 0));push!(levels,level)
        push!(widths,w);push!(assignment,p)
        sense=1.
        if p!=0
            port=ports[p];sense=Float64(port.polarity)
            if port.wall===:internal
                ax,ay,bx,by=port.endpoints
                free=only(i for i in mesh.triangles[:,faces[1]] if i!=a && i!=b)
                sense*=_planar_orient2d(ax,ay,bx,by,mesh.vertices[1,free],mesh.vertices[2,free])>0 ? -1. : 1.
            end
        end
        push!(senses,sense)
    end
    for (p,port) in enumerate(ports)
        selected=findall(==(p),assignment)
        isempty(selected) && throw(ArgumentError(port.wall===:internal ?
            "no sides of triangles lie on the line of conformal port $p" :
            "no metal touches the $(port.wall) wall within the span of conformal port $p"))
        abs(sum(widths[selected])-(port.span[2]-port.span[1]))<=
            64eps(Float64)*length(selected)*max(stack.a,stack.b) ||
            throw(ArgumentError("conformal port $p span is not completely covered by conductor"))
    end
    nb=length(be);em=Matrix{Int}(undef,2,nb);tm=similar(em)
    for b in 1:nb
        em[:,b].=be[b];tm[:,b].=bt[b]
    end
    basis=_PlanarConformalBasis(em,tm,levels,widths,assignment,senses)
    _planar_warn_shorted_ports(mesh,basis,ports)
    _planar_warn_near_misses(stack,mesh,edges,wall_contacts)
    PlanarConformalProblem(stack,mesh,collect(ports),sidewalls,basis,collect(wall_contacts))
end

@inline function _planar_conformal_half_values(prob,b,half)
    t=prob.basis.triangles[half,b];ids=view(prob.mesh.triangles,:,t)
    a,c=prob.basis.edges[1,b],prob.basis.edges[2,b];free=only(i for i in ids if i!=a && i!=c)
    sign=half==2 || prob.basis.triangles[2,b]==0 ? -1. : 1.
    factor=sign*prob.basis.width[b]/(2prob.mesh.areas[t]);v=prob.mesh.vertices
    x=ntuple(j->factor*(v[1,ids[j]]-v[1,free]),Val(3))
    y=ntuple(j->factor*(v[2,ids[j]]-v[2,free]),Val(3))
    return t,x,y
end

"""Exact vector plane-wave integral of a physical conformal basis function:
`(∫fx exp(+i k⋅r)dA, ∫fy exp(+i k⋅r)dA)`. The wave numbers are real."""
function _planar_conformal_fourier(prob::PlanarConformalProblem,b::Integer,kx::Real,ky::Real)
    1<=b<=length(prob.basis.width) && isfinite(kx) && isfinite(ky) ||
        throw(ArgumentError("invalid conformal basis or wave number"))
    fx,fy=0.0im,0.0im
    for half in 1:2
        prob.basis.triangles[half,b]==0 && continue
        t,x,y=_planar_conformal_half_values(prob,b,half)
        vertices=view(prob.mesh.vertices,:,view(prob.mesh.triangles,:,t))
        hx,hy=_planar_triangle_affine_fourier_pair(vertices,x,y,kx,ky)
        fx+=hx;fy+=hy
    end
    return fx,fy
end

# Integrals of the two wall modes over triangle t, each alone and times the
# distance from the centroid along the current: cos(kx*x)*sin(ky*y) for the x
# current and sin(kx*x)*cos(ky*y) for the y current between electric walls,
# the other way round between magnetic walls.
@inline function _planar_conformal_mode_moments(prob,t,kx,ky)
    center,offsets=_planar_triangle_offsets(view(prob.mesh.vertices,:,view(prob.mesh.triangles,:,t)))
    plus=_planar_triangle_centroid_moments(center,offsets,2prob.mesh.areas[t],kx,ky)
    minus=_planar_triangle_centroid_moments(center,offsets,2prob.mesh.areas[t],kx,-ky)
    difference(j)=(imag(plus[j])-imag(minus[j]))/2   # with cos(kx*x)*sin(ky*y)
    mean(j)=(imag(plus[j])+imag(minus[j]))/2         # with sin(kx*x)*cos(ky*y)
    prob.sidewalls===WALL_PEC ? (difference(1),difference(2),mean(1),mean(3)) :
        (mean(1),mean(2),difference(1),difference(3))
end
# x and y flow of one RWG half through the wall modes. Its current is a
# multiple of the distance from the vertex opposite to the edge.
@inline function _planar_conformal_half_flow(prob,b,half,moments)
    t=prob.basis.triangles[half,b];ids=view(prob.mesh.triangles,:,t)
    a,c=prob.basis.edges[1,b],prob.basis.edges[2,b]
    free=ids[1]!=a && ids[1]!=c ? 1 : ids[2]!=a && ids[2]!=c ? 2 : 3
    sign=half==2 || prob.basis.triangles[2,b]==0 ? -1. : 1.
    factor=sign*prob.basis.width[b]/(2prob.mesh.areas[t])
    offset=_planar_triangle_offsets(view(prob.mesh.vertices,:,ids))[2][free]
    factor*(moments[2]-offset[1]*moments[1]),factor*(moments[4]-offset[2]*moments[3])
end
# `moments(t)` gives the four mode integrals of triangle t.
@inline function _planar_conformal_weights_from!(moments,te,tm,prob,kx,ky)
    for b in eachindex(prob.basis.width)
        px,py=_planar_conformal_half_flow(prob,b,1,moments(prob.basis.triangles[1,b]))
        if prob.basis.triangles[2,b]!=0
            qx,qy=_planar_conformal_half_flow(prob,b,2,moments(prob.basis.triangles[2,b]))
            px+=qx;py+=qy
        end
        te[b]=ky*px-kx*py;tm[b]=kx*px+ky*py
    end
    return te,tm
end
_planar_conformal_weights!(te,tm,prob,kx,ky)=
    _planar_conformal_weights_from!(t->_planar_conformal_mode_moments(prob,t,kx,ky),te,tm,prob,kx,ky)
# The mode integrals of a triangle are shared by its up to three RWG halves.
_planar_conformal_triangle_cache_bytes(prob)=
    _checked_array_payload_bytes(Float64,4,length(prob.mesh.interfaces))
_planar_conformal_triangle_cache(prob)=Matrix{Float64}(undef,4,length(prob.mesh.interfaces))
function _planar_conformal_cached_weights!(te,tm,prob,kx,ky,cache)
    for t in axes(cache,2)
        cache[1,t],cache[2,t],cache[3,t],cache[4,t]=_planar_conformal_mode_moments(prob,t,kx,ky)
    end
    _planar_conformal_weights_from!(t->(cache[1,t],cache[2,t],cache[3,t],cache[4,t]),te,tm,prob,kx,ky)
end

function _planar_conformal_weights(prob,kx,ky)
    nb=length(prob.basis.width)
    _planar_conformal_weights!(Vector{Float64}(undef,nb),Vector{Float64}(undef,nb),prob,kx,ky)
end

@inline _planar_affine_triangle_gram(a,b,area)=area/12*(sum(a)*sum(b)+sum(a[j]*b[j] for j in 1:3))
function _planar_conformal_loss_entries(emit,prob,surface_zs)
    nt=length(prob.mesh.interfaces)
    surface_zs isa Number || surface_zs isa AbstractVector && length(surface_zs)==nt ||
        throw(ArgumentError("conformal surface_zs must be scalar or one value per triangle"))
    all(z->z isa Number && isfinite(ComplexF64(z)),surface_zs isa Number ? (surface_zs,) : surface_zs) ||
        throw(ArgumentError("conformal surface impedances must be finite numbers"))
    parts=[Tuple{Int,NTuple{3,Float64},NTuple{3,Float64}}[] for _ in 1:nt]
    for b in eachindex(prob.basis.width),half in 1:2
        prob.basis.triangles[half,b]==0 && continue
        t,x,y=_planar_conformal_half_values(prob,b,half);push!(parts[t],(b,x,y))
    end
    for t in 1:nt
        zs=ComplexF64(surface_zs isa Number ? surface_zs : surface_zs[t]);iszero(zs) && continue
        for (p,x,y) in parts[t],(q,u,v) in parts[t]
            emit(p,q,-zs*(_planar_affine_triangle_gram(x,u,prob.mesh.areas[t])+
                _planar_affine_triangle_gram(y,v,prob.mesh.areas[t])))
        end
    end
end

function _planar_conformal_modal_batch(prob,groups,available)
    nb=length(prob.basis.width);ng=length(groups)
    percolumn=_checked_payload_sum("conformal modal batch",
        _checked_array_payload_bytes(Float64,3,nb),
        _checked_array_payload_bytes(ComplexF64,ng,ng))
    percolumn==0 && return nothing
    capacity=Int(min(256,available÷percolumn))
    capacity>=2 || return nothing
    (weights=Matrix{Float64}(undef,nb,capacity),
     voltages=Array{ComplexF64}(undef,ng,ng,capacity),
     scaled=Matrix{ComplexF64}(undef,nb,capacity),capacity=capacity)
end
# Add the collected modes to the lower half of the symmetric matrix, in strips
# of columns. The weights are real, so that products of real matrices suffice.
function _planar_conformal_flush_batch!(Z,batch,groups,filled)
    target,scaled=reinterpret(Float64,Z),reinterpret(Float64,batch.scaled)
    for (i,(_,rows)) in enumerate(groups),(j,(_,cols)) in enumerate(groups)
        i>=j || continue
        for k in 1:filled,b in rows
            batch.scaled[b,k]=batch.voltages[i,j,k]*batch.weights[b,k]
        end
        for strip in Iterators.partition(cols,64)
            below=2max(first(rows),first(strip))-1:2last(rows)
            mul!(view(target,below,strip),view(scaled,below,1:filled),
                transpose(view(batch.weights,strip,1:filled)),1.,1.)
        end
    end
    nothing
end

# Numbers of modes along x and y that resolve the triangles. There are two
# modes per cell as in the rectangular solver, and a triangle counts as half of
# a square cell with the same longest side. The smallest tenth of the triangles
# is left out, because a few small ones hardly change the result. Those at a
# port always count: the charges on its two sides cancel in modes that are too
# coarse, and the current gets far too large.
# The same happens between two thin triangles side by side, as at a curve with
# many corners: their charges look alike in modes whose half waves are longer
# than twice the distance of their centres, and 1.5 times is safe. Such pairs
# get up to eight times the modes, unless even these would be too few.
function _planar_conformal_mode_counts(prob)
    v,basis=prob.mesh.vertices,prob.basis
    sides=[maximum(hypot(v[1,t[j]]-v[1,t[mod1(j+1,3)]],v[2,t[j]]-v[2,t[mod1(j+1,3)]]) for j in 1:3) for t in eachcol(prob.mesh.triangles)]
    cell=isempty(sides) ? Inf : partialsort!(sides,cld(length(sides),10))/sqrt(2);finest=0
    for p in eachindex(prob.ports)
        # The mean height of the triangles over the edges of the port.
        width,inverse=0.,0.
        for b in findall(==(p),basis.port),t in view(basis.triangles,:,b)
            t==0 && continue
            width+=basis.width[b];inverse+=basis.width[b]^2/2prob.mesh.areas[t]
        end
        width/inverse<cell && ((cell,finest)=(width/inverse,p))
    end
    pair=(0.,0.)
    for (t,u) in eachcol(basis.triangles)
        u==0 && continue
        distance=ntuple(d->abs(sum(j->v[d,prob.mesh.triangles[j,t]]-v[d,prob.mesh.triangles[j,u]],1:3))/3,2)
        pair=max.(pair,distance./sum(abs2,distance))
    end
    # Rounding must not add a mode to a whole number of cells.
    whole(x)=ceil(x-1e-6);sizes=(prob.stack.a,prob.stack.b)
    counts=max.(64.,whole.(2 .*sizes./cell));needed=max.(counts,whole.(2 .*sizes.*pair./3))
    enough=3 .*needed.<=32 .*counts;modes=ifelse.(enough,min.(needed,8 .*counts),counts)
    prod(modes)<=1e8 || throw(ArgumentError("the default would be $(modes[1]) by $(modes[2]) modes, because the triangles " *
        (finest==0 ? "are" : "at port $finest are") * " only $cell m high. Remove lines and corners of the metal that " *
        "nearly touch, or lines beside a port or a via, or give mx and my"))
    if any(needed.>4 .*counts)
        cause="Thin triangles side by side, as at curves with many corners, need $(Int(needed[1])) by $(Int(needed[2])) modes"
        remedy="Draw curves with fewer corners, for example with rim_tolerance in build_planar_conformal_layout, or give mx and my."
        if all(enough)
            @warn "$cause and much time. $remedy" maxlog=1
        else
            @warn "$cause. With the default of $(Int(modes[1])) by $(Int(modes[2])) the currents between them and the " *
                "metal loss can be far too large. $remedy" maxlog=1
        end
    end
    Int.(modes)
end

"""Exact finite TE/TM Galerkin modal sum for genuine triangular currents.
`mx,my` are the numbers of box modes along x and y. The default resolves the
triangles at the ports and nine tenths of the others with two modes per cell,
where two triangles make a cell, and it is at least 64. Modes that are too
coarse for the triangles at a port give useless results. Curves with many
corners make thin triangles side by side. With too few modes the currents
between them and the metal loss come out far too large, while Y and S hardly
change. The default takes up to eight times as many modes for them and warns
if this is not enough. Strips and gaps narrower than the
triangles need more modes. The time grows with `mx*my`.
`surface_zs` is a scalar or one scalar per physical triangle. No Green or
surface quadrature is used."""
function assemble_planar_conformal_z(prob::PlanarConformalProblem,freq::Number;
        mx::Integer=_planar_conformal_mode_counts(prob)[1],my::Integer=_planar_conformal_mode_counts(prob)[2],surface_zs=0.,
        max_bytes::Integer=_default_max_dense_payload_bytes())
    omega=2pi*ComplexF64(freq);nb=length(prob.basis.width);L=length(prob.stack.layers)
    isfinite(omega) && real(omega)>0 && mx>=1 && my>=1 || throw(ArgumentError("frequency and mode counts must be positive and finite"))
    _checked_array_payload_bytes(UInt8,mx,my;label="conformal mode count")
    est=_checked_payload_sum("conformal assembly",_checked_array_payload_bytes(ComplexF64,nb,nb),
        _checked_array_payload_bytes(Float64,7,mx),_checked_array_payload_bytes(Float64,7,my),
        _checked_array_payload_bytes(Float64,2,nb),_checked_array_payload_bytes(ComplexF64,15,L+1),
        _checked_array_payload_bytes(Float64,24,length(prob.mesh.interfaces)),
        _checked_array_payload_bytes(ComplexF64,nb),_checked_array_payload_bytes(Int,3,nb))
    _enforce_payload_limit(est,max_bytes,"conformal assembly","max_bytes")
    Z=zeros(ComplexF64,nb,nb)
    _planar_conformal_loss_entries((p,q,value)->(Z[p,q]+=value),prob,surface_zs)
    mg=planar_mode_grid(CellGrid(prob.stack.a,prob.stack.b,1,1;walls=prob.sidewalls),mx,my)
    Wte=Vector{Float64}(undef,nb);Wtm=similar(Wte);Wcomplex=Vector{ComplexF64}(undef,nb)
    groups=[(level,findfirst(==(level),prob.basis.interfaces):findlast(==(level),prob.basis.interfaces)) for level in unique(prob.basis.interfaces)]
    cte,ctm,scratch,_,_=_planar_mode_workspace(L,false,false)
    # The allowance of 24 Float64 per triangle for the loss associations also
    # covers the four mode integrals per triangle, which are needed later.
    cache=_planar_conformal_triangle_cache(prob)
    batch=_planar_conformal_modal_batch(prob,groups,max_bytes-est)
    filled=0
    for n in 1:mg.my,m in 1:mg.mx
        kx,ky=mg.kx[m],mg.ky[n];kc2=kx*kx+ky*ky
        _planar_conformal_cached_weights!(Wte,Wtm,prob,kx,ky,cache)
        pec=prob.sidewalls===WALL_PEC
        nte2=pec ? ky^2*mg.ic[m]*mg.js[n]+kx^2*mg.is[m]*mg.jc[n] : ky^2*mg.is[m]*mg.jc[n]+kx^2*mg.ic[m]*mg.js[n]
        ntm2=pec ? kx^2*mg.ic[m]*mg.js[n]+ky^2*mg.is[m]*mg.jc[n] : kx^2*mg.is[m]*mg.jc[n]+ky^2*mg.ic[m]*mg.js[n]
        for (pol,W,norm2) in ((TE_POL,Wte,nte2),(TM_POL,Wtm,ntm2))
            norm2==0 && continue
            cascade=pol===TE_POL ? cte : ctm
            planar_mode_cascade!(cascade,prob.stack,omega,kc2,pol,scratch)
            if batch===nothing
                Wcomplex.=W
                for (f,rows) in groups,(s,cols) in groups
                    voltage=-planar_modal_voltage(cascade,f,s)/norm2
                    LinearAlgebra.BLAS.geru!(voltage,view(Wcomplex,rows),view(Wcomplex,cols),view(Z,rows,cols))
                end
            else
                filled+=1
                for q in eachindex(W)
                    batch.weights[q,filled]=W[q]
                end
                for (i,(f,_)) in enumerate(groups),(j,(s,_)) in enumerate(groups)
                    batch.voltages[i,j,filled]=-planar_modal_voltage(cascade,f,s)/norm2
                end
                if filled==batch.capacity
                    _planar_conformal_flush_batch!(Z,batch,groups,filled)
                    filled=0
                end
            end
        end
    end
    filled==0 || _planar_conformal_flush_batch!(Z,batch,groups,filled)
    if batch!==nothing
        for q in 1:nb,p in q+1:nb
            Z[q,p]=Z[p,q]
        end
    end
    return Z
end

"""Conformal solve result; the retained LU factors the two-sided edge-length
equilibrated matrix. `basis_scale` maps its unknowns to physical coefficients."""
struct PlanarConformalResult{F}
    problem::PlanarConformalProblem
    freq::ComplexF64
    omega::ComplexF64
    z_mom::Union{Nothing,Matrix{ComplexF64}}
    lu_fact::F
    basis_scale::Vector{Float64}
    currents::Matrix{ComplexF64}
    y::Matrix{ComplexF64}
    s::Matrix{ComplexF64}
    relative_residuals::Vector{Float64}
    z0::Vector{ComplexF64}
end
PlanarConformalResult(prob::PlanarConformalProblem,freq,omega,Z,F,scale,X,Y,S,residuals)=
    PlanarConformalResult(prob,freq,omega,Z,F,scale,X,Y,S,residuals,
        _planar_reference_values([p.z0 for p in prob.ports],length(prob.ports);freq=real(freq)))

"""Solve exact triangular Galerkin wall excitations and extract Y/S.
The coefficients have the RWG convention A/m; their normal edge current is
coefficient×edge length. Every port voltage drives all its boundary edges.
`mx,my` set the numbers of box modes. By default the dense solve takes them
from the size of the triangles, see [`assemble_planar_conformal_z`](@ref).
If rounding errors of the matrix change the currents by more than about 1e-6, as
in small triangles at low frequencies, the currents are computed anew from separate
reactions of charges and currents, to which `relative_residuals` then refers."""
function solve_planar_conformal(prob::PlanarConformalProblem,freq::Number;
        method::Symbol=:dense,retain_matrix::Bool=true,max_bytes::Integer=_default_max_dense_payload_bytes(),kw...)
    method in (:dense,:ufft) || throw(ArgumentError("conformal method must be :dense or :ufft"))
    method===:ufft && return solve_planar_conformal_ufft(prob,freq;max_bytes,kw...)
    omega=2pi*ComplexF64(freq)
    isfinite(omega) && real(omega)>0 || throw(ArgumentError("conformal solve frequency must be finite with positive real part"))
    nb=length(prob.basis.width);np=length(prob.ports)
    nb>0 && np>0 || throw(ArgumentError("conformal solve needs basis functions and ports"))
    payload=_checked_payload_sum("conformal solve",_checked_array_payload_bytes(ComplexF64,nb,np),
        _checked_array_payload_bytes(ComplexF64,3,nb),_checked_array_payload_bytes(Float64,2,nb),
        _checked_array_payload_bytes(ComplexF64,5,np,np),_checked_array_payload_bytes(Float64,np),
        _checked_array_payload_bytes(ComplexF64,2,np))
    est=_checked_dense_lu_work_bytes(ComplexF64,nb,retain_matrix ? 2 : 1,payload;label="conformal solve")
    _enforce_payload_limit(est,max_bytes,"conformal solve","max_bytes")
    refs=_planar_reference_values([p.z0 for p in prob.ports],np;freq=real(freq))
    reserve=_checked_payload_sum("conformal assembly reservation",payload,
        _checked_array_payload_bytes(ComplexF64,nb,nb,retain_matrix ? 1 : 0))
    Z=assemble_planar_conformal_z(prob,freq;max_bytes=max_bytes-reserve,kw...)
    all(isfinite,Z) || throw(ArgumentError("conformal matrix is nonfinite; check box resonances"))
    scale=inv.(prob.basis.width);scaled=retain_matrix ? copy(Z) : Z
    for q in 1:nb,p in 1:nb
        scaled[p,q]*=scale[p]*scale[q]
    end
    F=lu!(scaled);X=zeros(ComplexF64,nb,np)
    for b in 1:nb
        p=prob.basis.port[b];p==0 || (X[b,p]=-prob.basis.port_sign[b]*prob.basis.width[b]*scale[b])
    end
    ldiv!(F,X);separate=_planar_rounding_error(F,X)>_PLANAR_DENSE_CURRENT_RTOL
    X .*= scale;residuals=Float64[]
    if separate
        rhs=ComplexF64[prob.basis.port[b]==p ? -prob.basis.port_sign[b]*prob.basis.width[b] : 0 for b in 1:nb,p in 1:np]
        X,residuals=_planar_separate_currents(prob,omega,rhs,prob.basis.width;max_bytes,reserved=est,kw...)
    end
    Y=zeros(ComplexF64,np,np)
    for b in 1:nb
        p=prob.basis.port[b];p==0 && continue
        for q in 1:np
            Y[p,q]+=prob.basis.port_sign[b]*prob.basis.width[b]*X[b,q]
        end
    end
    if retain_matrix && !separate
        rhs=zeros(ComplexF64,nb);residual=similar(rhs)
        for p in 1:np
            for b in 1:nb
                rhs[b]=prob.basis.port[b]==p ? -prob.basis.port_sign[b]*prob.basis.width[b] : 0.0im
            end
            mul!(residual,Z,view(X,:,p))
            for b in 1:nb
                residual[b]=(residual[b]-rhs[b])*scale[b];rhs[b]*=scale[b]
            end
            push!(residuals,norm(residual)/norm(rhs))
        end
    end
    PlanarConformalResult(prob,ComplexF64(freq),2pi*ComplexF64(freq),retain_matrix ? Z : nothing,F,scale,X,Y,planar_y_to_s(Y,refs),residuals,refs)
end

"""Piecewise affine physical currents on each genuine triangle. Each record
contains its three physical vertices, current values there, exact integrated
current, and interface. Excitation is supplied as terminal voltages or waves."""
function _planar_conformal_map_payload(prob)
    nt=length(prob.mesh.interfaces)
    _checked_payload_sum("conformal currents",_checked_array_payload_bytes(ComplexF64,14,nt),
        _checked_array_payload_bytes(Float64,6,nt))
end
function _planar_conformal_maps_from_coefficients(prob,coefficients;max_bytes::Integer=_default_max_dense_payload_bytes())
    length(coefficients)==length(prob.basis.width) && all(isfinite,coefficients) ||
        throw(ArgumentError("conformal coefficients must be finite and match the physical basis"))
    _enforce_payload_limit(_planar_conformal_map_payload(prob),max_bytes,"conformal currents","max_bytes")
    nt=length(prob.mesh.interfaces);currents=zeros(ComplexF64,2,3,nt)
    for b in eachindex(coefficients),half in 1:2
        prob.basis.triangles[half,b]==0 && continue
        t,x,y=_planar_conformal_half_values(prob,b,half)
        for j in 1:3
            currents[1,j,t]+=coefficients[b]*x[j];currents[2,j,t]+=coefficients[b]*y[j]
        end
    end
    [(interface=prob.mesh.interfaces[t],vertices=prob.mesh.vertices[:,prob.mesh.triangles[:,t]],
        current=currents[:,:,t],integrated_current=ComplexF64[
            prob.mesh.areas[t]/3*(currents[1,1,t]+currents[1,2,t]+currents[1,3,t]),
            prob.mesh.areas[t]/3*(currents[2,1,t]+currents[2,2,t]+currents[2,3,t])]) for t in 1:nt]
end
function _planar_conformal_current_maps(result;port::Integer=1,voltages=nothing,incident_waves=nothing,
        max_bytes::Integer=_default_max_dense_payload_bytes())
    n=length(result.problem.ports)
    reserve=_checked_payload_sum("conformal current excitation",
        _checked_array_payload_bytes(ComplexF64,length(result.problem.basis.width)),
        _checked_array_payload_bytes(ComplexF64,10,n))
    _enforce_payload_limit(_checked_payload_sum("conformal current reconstruction",reserve,
        _planar_conformal_map_payload(result.problem)),max_bytes,"conformal currents","max_bytes")
    voltages!==nothing && incident_waves!==nothing && throw(ArgumentError("provide voltages or incident_waves"))
    supplied=voltages===nothing ? incident_waves : voltages
    v=if supplied===nothing
        1<=port<=n || throw(ArgumentError("invalid conformal port"))
        x=zeros(ComplexF64,n);x[port]=1;x
    else
        supplied isa AbstractVector && length(supplied)==n && all(isfinite,supplied) || throw(ArgumentError("conformal excitation must be finite and match ports"))
        _planar_stored_phasor.(supplied)
    end
    incident_waves===nothing || (v=_planar_wave_voltage(result.s,v,result.z0))
    _planar_conformal_maps_from_coefficients(result.problem,result.currents*v;max_bytes=max_bytes-reserve)
end
"""Reconstruct exact piecewise affine physical triangle currents from a
dense or FFT conformal result. Supply terminal `voltages` or
`incident_waves`, or choose the unit-voltage `port`. Each triangle record
includes physical vertices, current at those vertices, stack interface and
its exact integrated vector current."""
planar_conformal_current_maps(result::PlanarConformalResult;kw...)=_planar_conformal_current_maps(result;kw...)
planar_current_maps(result::PlanarConformalResult;kw...)=_planar_conformal_current_maps(result;kw...)
