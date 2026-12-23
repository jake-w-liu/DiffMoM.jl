# Symmetric native projects (`SYM`).
#
# With symmetry on, the native program ignores everything below the centre line of
# the box and mirrors there what lies above it, so a file may hold the upper half
# only. The y axis of a file points down: the upper half is y <= b/2. Runs of
# em 18.53 (`test_planar_sonnet_symmetry.jl`) show the rules for special cases:
# - a polygon across the line is cut there and its upper part mirrored,
# - a port above the line without a counterpart gets one with the same number,
# - a port below the line without a counterpart above is an error,
# - the reference plane of the top wall holds for the bottom wall, too.
# The solvers here need both halves, so the missing parts are added to the project.

# Corners of an outline, without repeated points and points within a straight edge.
function _sonnet_outline_corners(v,tol)
    near(a,b)=abs(a[1]-b[1])<=tol && abs(a[2]-b[2])<=tol
    within(a,b,c)=near(a,b) || near(b,c) || dot(b-a,c-b)>=0 &&
        abs((c[1]-a[1])*(b[2]-a[2])-(c[2]-a[2])*(b[1]-a[1]))<=tol*norm(c-a)
    corners=_P2[]
    for i in 1:_sonnet_polygon_edge_count(v)
        point=_P2(v[1,i],v[2,i])
        while length(corners)>1 && within(corners[end-1],corners[end],point);pop!(corners);end
        push!(corners,point)
    end
    while length(corners)>2 && within(corners[end-1],corners[end],corners[1]);pop!(corners);end
    while length(corners)>2 && within(corners[end],corners[1],corners[2]);popfirst!(corners);end
    return corners
end

# Whether two outlines consist of the same edges, in any order and direction.
function _sonnet_same_outline(v,w,tol)
    a,b=_sonnet_outline_corners(v,tol),_sonnet_outline_corners(w,tol)
    n=length(a);n==length(b) || return false
    near(p,q)=abs(p[1]-q[1])<=tol && abs(p[2]-q[2])<=tol
    return all(1:n) do i
        p,q=a[i],a[mod1(i+1,n)]
        any(1:n) do j
            r,s=b[j],b[mod1(j+1,n)]
            near(p,r) && near(q,s) || near(p,s) && near(q,r)
        end
    end
end

_sonnet_mirrored(v::AbstractMatrix,center)=[v[1:1,:];2center.-v[2:2,:]]
_sonnet_mirrored(point::_P2,center)=_P2(point[1],2center-point[2])

# The parts of an outline above the line y = `center` together with their mirror
# images. A part that meets the line along one stretch gives one outline with its
# image, any other part gives two. Nothing remains of an outline below the line.
function _sonnet_symmetric_outlines(v,center,tol)
    n=_sonnet_polygon_edge_count(v)
    height(i)=abs(v[2,i]-center)<=tol ? center : v[2,i]
    upper=_P2[]
    for i in 1:n
        j=mod1(i+1,n);y,next=height(i),height(j)
        y<=center && push!(upper,_P2(v[1,i],y))
        (y-center)*(next-center)<0 && push!(upper,
            _P2(v[1,i]+(center-y)/(next-y)*(v[1,j]-v[1,i]),center))
    end
    any(point->point[2]<center,upper) || return Matrix{Float64}[]
    closed(points)=reduce(hcat,[points;points[1:1]])
    m=length(upper);online(k)=upper[mod1(k,m)][2]==center
    # Stretches of the outline that run from the line to the line.
    chains=map(filter(k->online(k) && !online(k+1),1:m)) do k
        last_=k+1
        while !online(last_);last_+=1;end
        upper[mod1.(k:last_,m)]
    end
    isempty(chains) && return [closed(upper),_sonnet_mirrored(closed(upper),center)]
    # Along the line, metal lies between the first and second of their ends, the
    # third and fourth, and so on.
    ends=sort!([(side==1 ? first(chain)[1] : last(chain)[1],k,side) for (k,chain) in enumerate(chains) for side in 1:2])
    across=Dict{Tuple{Int,Int},Tuple{Int,Int}}()
    for i in 1:2:length(ends)
        a,b=ends[i][2:3],ends[i+1][2:3];across[a]=b;across[b]=a
    end
    outlines=Matrix{Float64}[];used=falses(length(chains))
    for (k,chain) in enumerate(chains)
        used[k] && continue
        if across[(k,1)]==(k,2) && first(chain)!=last(chain)
            # An edge at right angles to the line continues in its image.
            image=[_sonnet_mirrored(point,center) for point in reverse(chain[2:end-1])]
            start=chain[1][1]==chain[2][1] ? 2 : 1
            stop=chain[end][1]==chain[end-1][1] ? length(chain)-1 : length(chain)
            push!(outlines,closed([chain[start:stop];image]))
            continue
        end
        half=_P2[];(link,side)=(k,1)
        while !used[link]
            used[link]=true
            append!(half,side==1 ? chains[link] : reverse(chains[link]))
            link,side=across[(link,3-side)]
        end
        push!(outlines,closed(half),_sonnet_mirrored(closed(half),center))
    end
    return outlines
end

# The project's records with the reference planes of the symmetric circuit: the plane
# of the top wall holds for the bottom wall, too, whose own one is ignored. `link`
# names the polygon and vertex that a linked plane of a wall refers to now.
function _sonnet_symmetric_planes(p::SonnetProject,link)
    first_=findfirst(r->length(r.tokens)==1 && _sonnet_ieq(r.tokens[1],"GEO"),p.records)
    geo=_sonnet_section(p.records,"GEO",p.source)
    stop=findfirst(r->_sonnet_ieq(r.tokens[1],"NUM"),geo)
    any(r->_sonnet_ieq(r.tokens[1],"DRP1"),@view geo[1:stop-1]) || return p.records
    rows=SonnetRecord[];i=1
    while i<stop
        if !_sonnet_ieq(geo[i].tokens[1],"DRP1")
            push!(rows,geo[i]);i+=1
            continue
        end
        plane,count=_sonnet_drp_record(geo,i,p.source,stop)
        old=geo[i:i+count-1];i+=count
        for wall in (plane.edge===:south ? (:south,:north) : plane.edge===:north ? () : (plane.edge,))
            head=copy(old[1].tokens);wall===:north && (head[2]="BOTTOM")
            push!(rows,SonnetRecord(old[1].line,head))
            plane.mode===:link || continue
            polygon,vertex=link(plane.link,wall)
            push!(rows,SonnetRecord(old[2].line,["POLY",string(polygon),"1"]),
                SonnetRecord(old[3].line,[string(vertex)]))
        end
    end
    length(rows)==stop-1 && all(k->rows[k].tokens==geo[k].tokens,eachindex(rows)) && return p.records
    return [p.records[1:first_];rows;p.records[first_+stop:end]]
end

# The project with both halves, or `p` itself if it holds them or has no symmetry.
function _sonnet_symmetric_geometry(p::SonnetProject,freq,variables)
    row=findfirst(r->length(r.tokens)==1 && _sonnet_ieq(r.tokens[1],"SYM"),p.records)
    row===nothing && return p
    refuse(text)=_sonnet_error(p.source,p.records[row].line,"symmetry is on (SYM), but "*text)
    center=sonnet_variable_value(p,p.box[3];variables=variables,freq=freq)*p.length_scale/2
    tol=_SONNET_EDGE_TOLERANCE*4center/_file_integer(p.box[5])

    # A polygon whose mirror image is in the project stays as it is. The second
    # flag is the number of the polygon.
    alike(q,r)=q.kind===r.kind && q.level==r.level && q.material==r.material && q.target==r.target &&
        q.technology==r.technology && q.technology_mode==r.technology_mode &&
        length(q.flags)==length(r.flags) && all(i->i==2 || q.flags[i]==r.flags[i],eachindex(q.flags))
    boxes=[(extrema(@view q.vertices[1,:])...,extrema(@view q.vertices[2,:])...) for q in p.polygons]
    images=map(p.polygons,boxes) do q,box
        wanted=(box[1],box[2],2center-box[4],2center-box[3]);flipped=_sonnet_mirrored(q.vertices,center)
        findfirst(eachindex(p.polygons)) do i
            all(k->abs(boxes[i][k]-wanted[k])<=tol,1:4) && alike(p.polygons[i],q) &&
                _sonnet_same_outline(p.polygons[i].vertices,flipped,tol)
        end
    end
    # `family` holds the polygons that a polygon and its image have become.
    polygons=SonnetPolygon[];family=Vector{SonnetPolygon}[];lastid=maximum(q->q.id,p.polygons;init=0)
    for (q,image) in zip(p.polygons,images)
        if image!==nothing
            push!(polygons,q);push!(family,p.polygons[image]===q ? [q] : [q,p.polygons[image]])
            continue
        end
        parts=[SonnetPolygon(q.kind,q.level,q.material,k==1 ? q.id : (lastid+=1),outline,
            q.target,q.technology,q.technology_mode,q.flags)
            for (k,outline) in enumerate(_sonnet_symmetric_outlines(q.vertices,center,tol))]
        append!(polygons,parts);push!(family,parts)
    end

    # A port on a sheet belongs to an edge, one on a via polygon to all of it.
    index=Dict(q.id=>i for (i,q) in enumerate(p.polygons))
    height(y)=abs(y-center)<=tol ? center : y
    function ends(q,edge)
        i,j=_sonnet_port_edge_indices(q.vertices,edge);v=q.vertices
        return _P2(v[1,i],height(v[2,i])),_P2(v[1,j],height(v[2,j]))
    end
    flip((a,b))=(_sonnet_mirrored(a,center),_sonnet_mirrored(b,center))
    same(a,b)=all(k->abs(a[k]-b[k])<=tol,1:2)
    samedge((a,b),(c,d))=same(a,c) && same(b,d) || same(a,d) && same(b,c)
    # The part of the port's edge above the line, or nothing for a port below it.
    function upper(port)
        i=index[port.polygon];q=p.polygons[i]
        q.kind===:via && return boxes[i][3]<center-tol ? ends(q,port.edge) : nothing
        a,b=ends(q,port.edge)
        a[2]<=b[2] || ((a,b)=(b,a))
        a[2]<center || b[2]==center || return nothing
        return b[2]<=center ? (a,b) : (a,_P2(a[1]+(center-a[2])/(b[2]-a[2])*(b[1]-a[1]),center))
    end
    segments=upper.(p.ports)
    # Edges of the new polygons on which the port and its image lie.
    function places(k)
        port=p.ports[k];relatives=family[index[port.polygon]]
        if p.polygons[index[port.polygon]].kind===:via
            return [(q.id,q.id==port.polygon && q in p.polygons ? port.edge : 0) for q in relatives]
        end
        found=Tuple{Int,Int}[]
        function place(segment)
            for q in relatives,edge in 0:_sonnet_polygon_edge_count(q.vertices)-1
                samedge(ends(q,edge),segment) && return push!(found,(q.id,edge))
            end
        end
        a,b=segments[k]
        # An edge at right angles to the line is one with its image.
        b[2]==center && place((a,_sonnet_mirrored(a,center)))
        if isempty(found)
            place((a,b));place(flip((a,b)))
            length(found)==2 || refuse("port $(port.number) lies along the centre line of the box")
        end
        return unique(found)
    end
    function counterpart(k,other)
        port=p.ports[k]
        port.number==other.number && port.kind===other.kind && length(port.values)==length(other.values) &&
            all(i->i in (6,7) || port.values[i]==other.values[i],eachindex(port.values)) || return false
        i,j=index[port.polygon],index[other.polygon];q,r=p.polygons[i],p.polygons[j]
        q.kind===r.kind && q.level==r.level || return false
        return q.kind===:via ? images[i]==j : samedge(flip(segments[k]),ends(r,other.edge))
    end
    above=findall(!isnothing,segments)
    for k in findall(isnothing,segments)
        any(i->counterpart(i,p.ports[k]),above) || refuse("port $(p.ports[k].number) lies below " *
            "the centre line of the box and has no counterpart above it")
    end
    sites=Dict(k=>places(k) for k in above)
    complete(k)=length(sites[k])==1 || any(other->counterpart(k,other),p.ports)
    pins=[(t[2],sonnet_variable_value(p,t[3];variables,freq)*p.length_scale,
        sonnet_variable_value(p,t[4];variables,freq)*p.length_scale)
        for component in p.components for t in (r.tokens for r in component) if _sonnet_ieq(t[1],"SMDP")]
    all(pin->any(other->other[1]==pin[1] && same(other[2:3],(pin[2],2center-pin[3])),pins),pins) ||
        refuse("a component lies beside the centre line of the box and has no counterpart there")
    index_of(link)=haskey(index,link.polygon) ? index[link.polygon] : link.polygon
    function relink(link,wall)
        i=index_of(link)
        checkbounds(Bool,p.polygons,i) && link.vertex+1 in axes(p.polygons[i].vertices,2) ||
            return link.polygon,link.vertex
        wall!==:north && images[i]!==nothing && return p.polygons[i].id,link.vertex
        # Only the distance from the wall counts.
        axis=wall in (:west,:east) ? 1 : 2;target=p.polygons[i].vertices[axis,link.vertex+1]
        wall===:north && (target=2center-target)
        for q in family[i],k in axes(q.vertices,2)
            abs(q.vertices[axis,k]-target)<=tol && return q.id,k-1
        end
        refuse("a reference plane is linked to a point below the centre line of the box")
    end
    records=_sonnet_symmetric_planes(p,relink)
    if all(!isnothing,images) && all(complete,above)
        records===p.records && return p
        polygons,ports=p.polygons,p.ports
    else
        isempty(p.components) || refuse("the two halves of the project differ; one with components must hold both")
        source=Dict(q.id=>q for q in polygons);ports=SonnetPortSpec[]
        for k in above
            port=p.ports[k];port.kind===:cup && length(sites[k])>1 &&
                refuse("the co-calibrated port $(port.number) has no counterpart below the centre line of the box")
            for (id,edge) in sites[k]
                a,b=ends(source[id],edge);values=copy(port.values)
                for axis in 1:2;values[5+axis]=string((a[axis]+b[axis])/2/p.length_scale);end
                push!(ports,SonnetPortSpec(port.kind,id,edge,port.number,values,port.records))
            end
        end
    end
    return SonnetProject(p.source,p.units,p.length_scale,p.frequency_scale,p.box,p.layers,p.metals,
        p.top,p.bottom,polygons,ports,p.variables,p.components,p.sweeps,records)
end
