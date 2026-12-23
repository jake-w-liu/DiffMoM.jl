export PlanarRadiationPattern, planar_farfield, planar_radiated_power
using PlotlySupply: scatterpolar
export planar_radiation_stack, write_planar_radiation_csv
export planar_radiation_metrics, plot_planar_radiation

"""Continuous-angle fields `r*E*exp(+ik*r)` [V], radiation intensity
[W/sr], and accepted peak-phasor power [W]. Matrices are indexed
`[theta,phi]`; angles are radians. The source stack is extended infinitely
in x/y for this current-based radiation calculation. Its radiation model
is distinct from the finite-sidewall model that produced the currents."""
struct PlanarRadiationPattern
    theta::Vector{Float64}
    phi::Vector{Float64}
    etheta::Matrix{ComplexF64}
    ephi::Matrix{ComplexF64}
    intensity::Matrix{Float64}
    accepted_power::Union{Nothing,Float64}
    frequency::Float64
end

function _planar_radiation_power(value,label="accepted power")
    value===nothing && return nothing
    value isa Real && isfinite(value) && value>0 ||
        throw(ArgumentError("$label must be finite and positive"))
    stored=Float64(value)
    isfinite(stored) && stored>0 ||
        throw(ArgumentError("$label must fit a finite positive Float64"))
    return stored
end

# A cover sheet with the impedance of free space radiates like the open
# half-space it stands for.
_planar_radiation_face(term)=_planar_free_space_sheet(term) ? TERM_SPACE : term

"""Choose the infinite-layer radiation environment independently of the
current solve. PEC terminations represent infinite ground planes. Open
terminations specify lossless exterior media. A resistive native
`FREESPACE` cover becomes `TERM_SPACE`, the open half-space it stands for,
unless `top` or `bottom` names another exterior medium."""
function planar_radiation_stack(stack::PlanarStackup;
        bottom=_planar_radiation_face(stack.bottom),top=_planar_radiation_face(stack.top))
    result=PlanarStackup(stack.layers,bottom,top,stack.a,stack.b)
    planar_validate(result)
    for term in (result.bottom,result.top)
        term.kind in (TERM_PEC,TERM_OPEN) || throw(ArgumentError(
            "radiation terminations must be an infinite PEC plane or an open exterior medium"))
        term.kind==TERM_OPEN && (!isreal(term.epsr) || !isreal(term.mur)) &&
            throw(ArgumentError("radiation exterior media must be lossless"))
    end
    return result
end

@inline function _planar_rooftop_fourier(prob::PlanarProblem,p,kx,ky)
    basis,grid=prob.basis,prob.grid
    kind=_sheet_kind(basis.kind[p]);i,j=basis.ei[p],basis.ej[p]
    dx,dy=grid.dx,grid.dy
    if _is_via_kind(basis.kind[p]) || basis.kind[p]==_BASIS_BZ
        return dx*dy*_sinc0(kx*dx/2)*_sinc0(ky*dy/2)*
            cis(kx*(i-.5)*dx+ky*(j-.5)*dy)
    elseif kind==_BASIS_X_FULL
        return dx*dy*_sinc0sq(kx*dx/2)*_sinc0(ky*dy/2)*
            cis(kx*i*dx+ky*(j-.5)*dy)
    elseif kind in (_BASIS_X_LO,_BASIS_X_HI)
        sign=kind==_BASIS_X_LO ? 1. : -1.
        return dy*_sinc0(ky*dy/2)*cis(kx*i*dx+ky*(j-.5)*dy)*
            complex(_ramp_cos(kx,dx),sign*_ramp_sin(kx,dx))
    elseif kind==_BASIS_Y_FULL
        return dx*dy*_sinc0(kx*dx/2)*_sinc0sq(ky*dy/2)*
            cis(kx*(i-.5)*dx+ky*j*dy)
    else
        sign=kind==_BASIS_Y_LO ? 1. : -1.
        return dx*_sinc0(kx*dx/2)*cis(kx*(i-.5)*dx+ky*j*dy)*
            complex(_ramp_cos(ky,dy),sign*_ramp_sin(ky,dy))
    end
end

# Fields of a unit plane wave incident from the observation medium.
# Reciprocity converts its exact overlap with each current basis into
# the outgoing field. V is transverse E; H follows V'=-Zseries*H.
function _planar_receive_fields(stack,omega,kc2,pol,vinc,zext)
    casc=planar_mode_cascade(stack,omega,kc2,pol)
    L=length(stack.layers)
    V=zeros(ComplexF64,L+1);H=similar(V)
    zd=casc.zdn[end]
    if _planarisinf(zd)
        V[end]=2vinc;H[end]=0
    else
        den=zd+zext
        iszero(den) && throw(DomainError(den,"radiation receive-field resonance"))
        V[end]=2vinc*zd/den;H[end]=-2vinc/den
    end
    for j in L:-1:1
        a,b,c,scale=_planar_layer_abcd(pol,omega,kc2,stack.layers[j])
        load=casc.zdn[j]
        if _planarisinf(load)
            H[j]=0
            V[j]=abs(a)>=abs(c)*abs(zext) ? scale*V[j+1]/a : -scale*H[j+1]/c
        else
            dv,dh=a*load+b,c*load+a
            # The H equation also resolves a voltage node at a quarter
            # wave; choosing the finite equation avoids division by zero.
            current=abs(dv)>=abs(dh)*abs(zext) ? scale*V[j+1]/dv : -scale*H[j+1]/dh
            H[j]=-current;V[j]=load*current
        end
    end
    all(isfinite,V) && all(isfinite,H) || throw(DomainError(kc2,"nonfinite radiation receive fields"))
    return V,H
end

# The uniform-medium solution also supplies the exact horizon limit;
# subtracting k² from kc² at grazing incidence would lose its digits.
function _planar_receive_direction(stack,omega,k,kc2,c,pol,vinc,zext)
    term=stack.top
    matched=all(l->l.epsr==term.epsr && l.mur==term.mur &&
        l.epsr_z==l.epsr && l.mur_z==l.mur,stack.layers)
    lower=stack.bottom
    if matched && (lower.kind==TERM_PEC || (lower.kind==TERM_OPEN && lower.epsr==term.epsr && lower.mur==term.mur))
        heights=real.(planar_interfaces(stack));height=heights[end];kz=k*c
        V=Vector{ComplexF64}(undef,length(heights));H=similar(V)
        for j in eachindex(heights)
            down=cis(kz*(heights[j]-height))
            up=lower.kind==TERM_PEC ? -cis(-kz*(heights[j]+height)) : 0.0im
            # The PEC image difference vanishes at grazing. expm1 retains
            # that antisymmetric component before the final multiplication.
            V[j]=lower.kind==TERM_PEC ? vinc*down*(-expm1(-2im*kz*heights[j])) : vinc*down
            H[j]=vinc*(-down+up)/zext
        end
        return V,H
    end
    return _planar_receive_fields(stack,omega,kc2,pol,vinc,zext)
end

# Exact axial field-integral series in the unit disk. Successive term
# ratios decrease factorially; retain terms to working-arithmetic nonprogress.
@inline function _planar_receive_integral_series(q)
    s=one(q);c2=one(q)/2;c3=one(q)/3
    st=one(q);t2=one(q)/2;t3=one(q)/3;n=1
    while true
        st*=q/((2n)*(2n+1))
        t2*=q/((2n+1)*(2n+2))
        t3*=q*(n+1)/(n*(2n+2)*(2n+3))
        ns,n2,n3=s+st,c2+t2,c3+t3
        ns==s && n2==c2 && n3==c3 && return s,c2,c3
        s,c2,c3=ns,n2,n3;n+=1
    end
end

# Contract uniform/taper weights before rounding the moments. In particular,
# a zero-mean linear current cancels the constant term exactly while its
# separately representable higher-order field remains in the series.
@inline function _planar_receive_current_series(q,h,hb,ys,vb,wu,wt)
    hscale=h*hb;escale=ys*h*h*vb
    hs=hscale*(wu+wt/2);es=escale*(wu/2+wt/3)
    st=one(q);t2=one(q)/2;n=1
    while true
        st*=q/((2n)*(2n+1));t2*=q/((2n+1)*(2n+2))
        ht=hscale*st*((2n+2)*wu+(2n+1)*wt)/(2n+2)
        et=escale*t2*((2n+3)*wu+(2n+2)*wt)/(2n+3)
        nh,ne=hs+ht,es+et
        nh==hs && ne==es && return hs-es
        hs,es=nh,ne;n+=1
    end
end

@inline function _planar_receive_via_pair(b,p)
    return p<length(b.kind) && b.kind[p]==_BASIS_VIA_U && b.kind[p+1]==_BASIS_VIA_T &&
        b.level[p]==b.level[p+1] && b.ei[p]==b.ei[p+1] && b.ej[p]==b.ej[p+1]
end

@inline function _planar_receive_moments(layer,omega,kc2,pol,vb,vt,hb,ht,g2=_planar_gamma2_layer(pol,kc2,omega,layer))
    h=real(layer.thickness);q=g2*h*h
    zs=pol==TE_POL ? 1im*omega*_MU0*layer.mur : g2/(1im*omega*_EPS0*layer.epsr)
    ys=pol==TM_POL ? 1im*omega*_EPS0*layer.epsr : g2/(1im*omega*_MU0*layer.mur)
    if abs2(q)<=one(abs2(q))
        # The integrals are analytic in gamma squared at cutoff. Avoid
        # differentiating sqrt(g2) and then squaring its singular derivative.
        s,c2,c3=_planar_receive_integral_series(q)
        return vb*s-zs*h*hb*c2,
            h*hb*s-ys*h*h*vb*c2,
            h*hb*(s-c2)-ys*h*h*vb*c3
    end
    x=sqrt(g2)*h
    e=exp(-x);e2=e*e
    # Use face interpolation only when both endpoint denominators retain
    # at least the exponential's magnitude. This bounds their cancellation
    # directly and leaves propagating half/full-wave nodes on the forward path.
    if abs2(e)<=abs2(1-e) && abs2(e)<=abs2(1+e)
        w=(1-e)/(x*(1+e))
        vm=w*(vb+vt);hm=h*w*(hb+ht)
        cb=inv(x*x)-2e/(x*(1-e2))
        ct=(1+e2)/(x*(1-e2))-inv(x*x)
        return vm,hm,h*(cb*hb+ct*ht)
    end
    s,c2,c3=sinh(x)/x,(cosh(x)-1)/q,(cosh(x)-sinh(x)/x)/q
    return vb*s-zs*h*hb*c2,
        h*hb*s-ys*h*h*vb*c2,
        h*hb*(s-c2)-ys*h*h*vb*c3
end

# For a layer matching the observation medium, retain the physical axial
# wave number. Subtracting kc² from k² erases the horizon displacement.
@inline function _planar_receive_moment_gamma2(stack,layer,omega,kc2,pol,axial_direction)
    if axial_direction!==nothing && layer.epsr==stack.top.epsr && layer.mur==stack.top.mur &&
            layer.epsr_z==layer.epsr && layer.mur_z==layer.mur
        k,c=axial_direction[1],axial_direction[2]
        return complex(-(k*c)^2)
    end
    return _planar_gamma2_layer(pol,kc2,omega,layer)
end

function _planar_radiation_overlap(prob::PlanarProblem,coeff,stack,omega,kx,ky,pol,V,H,side,normal_direction=(1.,0.),axial_direction=nothing)
    # Retain the linear norm even when its square underflows. The squared
    # norm still belongs to the layer dispersion relation below.
    kc=hypot(kx,ky)
    cp,sp=iszero(kc) ? normal_direction : (kx/kc,ky/kc)
    overlap=0.0im;L=length(stack.layers);kc2=kx*kx+ky*ky;paired_next=0
    for p in eachindex(coeff)
        p==paired_next && continue
        iszero(coeff[p]) && continue
        kind=prob.basis.kind[p];elem=_basis_elem(prob.basis,p,prob.sheets,prob.vias,prob.vols,prob.bricks)
        field=if _is_via_kind(kind) || kind==_BASIS_BZ
            pol==TE_POL && continue
            origlayer=kind==_BASIS_BZ ? prob.bricks[prob.basis.level[p]].layer :
                prob.vias[prob.basis.level[p]].layer
            j=side==1 ? origlayer : L-origlayer+1
            layer=stack.layers[j]
            g2=_planar_receive_moment_gamma2(stack,layer,omega,kc2,TM_POL,axial_direction)
            h=real(layer.thickness);q=g2*h*h
            if _planar_receive_via_pair(prob.basis,p) && !iszero(coeff[p+1]) &&
                    abs2(q)<=one(abs2(q)) && axial_direction!==nothing
                paired_next=p+1
                # Binary scaling follows coefficient/angle representation,
                # keeping the current contraction inside its finite range.
                _,ce=frexp(max(abs(real(coeff[p])),abs(imag(coeff[p])),
                    abs(real(coeff[p+1])),abs(imag(coeff[p+1]))))
                cu=complex(ldexp(real(coeff[p]),-ce),ldexp(imag(coeff[p]),-ce))
                ct=complex(ldexp(real(coeff[p+1]),-ce),ldexp(imag(coeff[p+1]),-ce))
                wu,wt=side==1 ? (cu,ct) : (cu+ct,-ct)
                ys=1im*omega*_EPS0*layer.epsr
                moment=_planar_receive_current_series(q,h,H[j],ys,V[j],wu,wt)
                k,_,sine=axial_direction;sm,se=frexp(sine)
                weighted=moment*_planar_rooftop_fourier(prob,p,kx,ky)*
                    (side*k*sm/(omega*_EPS0*layer.epsr_z))
                overlap+=complex(ldexp(real(weighted),ce+se),ldexp(imag(weighted),ce+se))
                continue
            end
            _,hu,ht=_planar_receive_moments(layer,omega,kc2,TM_POL,V[j],V[j+1],H[j],H[j+1],g2)
            moment=kind==_BASIS_VIA_U || kind==_BASIS_BZ ? hu :
                side==1 ? ht : hu-ht
            value=side*kc/(omega*_EPS0*layer.epsr_z)*moment
            if (iszero(value) || issubnormal(real(value)) || issubnormal(imag(value))) && !iszero(moment) && axial_direction!==nothing
                # A subnormal sine can erase the unit reaction before the
                # solved current amplifies it. Split the physical sine and
                # current into binary mantissas and restore their exponents
                # after weighting, without a selected angular cutoff.
                k,_,sine=axial_direction
                if !iszero(sine)
                    sm,se=frexp(sine)
                    _,ce=frexp(max(abs(real(coeff[p])),abs(imag(coeff[p]))))
                    normalized=complex(ldexp(real(coeff[p]),-ce),ldexp(imag(coeff[p]),-ce))
                    weighted=normalized*_planar_rooftop_fourier(prob,p,kx,ky)*moment*
                        (side*k*sm/(omega*_EPS0*layer.epsr_z))
                    overlap+=complex(ldexp(real(weighted),ce+se),ldexp(imag(weighted),ce+se))
                    continue
                end
            end
            value
        else
            value=if _is_vol_kind(kind) || _is_brick_xy_kind(kind)
                origlayer=_is_brick_kind(kind) ? prob.bricks[prob.basis.level[p]].layer :
                    prob.vols[prob.basis.level[p]].layer
                j=side==1 ? origlayer : L-origlayer+1
                first(_planar_receive_moments(stack.layers[j],omega,kc2,pol,V[j],V[j+1],H[j],H[j+1],_planar_receive_moment_gamma2(stack,stack.layers[j],omega,kc2,pol,axial_direction)))
            else
                V[(side==1 ? elem : L-elem)+1]
            end
            directional=pol==TE_POL ? (_is_xdir(kind) ? -sp : cp) : (_is_xdir(kind) ? cp : sp)
            value*directional
        end
        overlap+=coeff[p]*_planar_rooftop_fourier(prob,p,kx,ky)*field
    end
    return overlap
end

function _planar_radiation_overlap(prob::PlanarConformalProblem,coeff,stack,omega,kx,ky,pol,V,H,side,normal_direction=(1.,0.),axial_direction=nothing)
    kc=hypot(kx,ky);cp,sp=iszero(kc) ? normal_direction : (kx/kc,ky/kc)
    result=0.0im;L=length(stack.layers)
    for b in eachindex(coeff)
        fx,fy=_planar_conformal_fourier(prob,b,kx,ky)
        level=prob.basis.interfaces[b]
        v=V[(side==1 ? level : L-level)+1]
        result+=coeff[b]*v*(pol==TE_POL ? -sp*fx+cp*fy : cp*fx+sp*fy)
    end
    return result
end
function _planar_radiation_overlap(prob::PlanarHybridProblem,coeff,stack,omega,kx,ky,pol,V,H,side,normal_direction=(1.,0.),axial_direction=nothing)
    nc=length(prob.conformal.basis.width)
    return _planar_radiation_overlap(prob.conformal,view(coeff,1:nc),stack,omega,kx,ky,pol,V,H,side,normal_direction,axial_direction)+
        _planar_radiation_overlap(prob.bulk,view(coeff,nc+1:length(coeff)),stack,omega,kx,ky,pol,V,H,side,normal_direction,axial_direction)
end
_planar_radiation_basis_count(prob::PlanarProblem)=planar_basis_count(prob.basis)
_planar_radiation_basis_count(prob::PlanarConformalProblem)=length(prob.basis.width)
_planar_radiation_basis_count(prob::PlanarHybridProblem)=
    length(prob.conformal.basis.width)+planar_basis_count(prob.bulk.basis)

function _planar_farfield_direction(prob,coeff,stack,frequency,theta,phi)
    side=theta<=pi/2 ? 1 : -1
    term=side==1 ? stack.top : stack.bottom
    term.kind==TERM_PEC && return 0.0im,0.0im,0.
    omega=2pi*frequency;k=omega/_C0*sqrt(real(term.epsr*term.mur))
    eta=sqrt(_MU0*real(term.mur)/(_EPS0*real(term.epsr)))
    # Use the physical angle directly. The homogeneous receiving solution
    # retains its axial limit without clipping the observation direction.
    c=abs(cos(theta))
    # Exact pole endpoints have zero transverse phase; direct sine also
    # preserves near-axis angles whose cosine rounds to one.
    pole=iszero(theta) || theta==Float64(pi)
    s=pole ? 0. : sin(theta)
    normal_direction=(cos(phi),sin(phi))
    kx,ky=k*s*cos(phi),k*s*sin(phi);kc2=kx*kx+ky*ky
    receiving=side==1 ? stack : PlanarStackup(reverse(stack.layers),stack.top,stack.bottom,stack.a,stack.b)
    # Weight the linear receiving fields by the final spherical-wave
    # factor before a subnormal reaction is rounded. A later multiplication
    # cannot recover a separately representable field lost in that reaction.
    zface=side==1 ? sum(real(l.thickness) for l in stack.layers) : 0.
    factor=-1im*omega*_MU0*real(term.mur)/(4pi)*cis(side*k*c*zface)
    vtm=side*c*factor
    Vtm,Htm=_planar_receive_direction(receiving,omega,k,kc2,c,TM_POL,vtm,eta*c)
    Vte,Hte=_planar_receive_direction(receiving,omega,k,kc2,c,TE_POL,factor,eta/c)
    axial_direction=(k,c,s)
    tm=_planar_radiation_overlap(prob,coeff,receiving,omega,kx,ky,TM_POL,Vtm,Htm,side,normal_direction,axial_direction)
    te=_planar_radiation_overlap(prob,coeff,receiving,omega,kx,ky,TE_POL,Vte,Hte,side,normal_direction,axial_direction)
    # The receiving amplitudes already include the spherical-wave factor
    # and the exterior interface's physical phase origin.
    et,ep=tm,te
    # Normalize each field before squaring. This preserves representable
    # intensity when the unnormalized squares exceed Float64's range.
    # The factor two is the peak-phasor time-average convention.
    normalization=sqrt(2eta)
    return et,ep,abs2(et/normalization)+abs2(ep/normalization)
end

"""Compute polarized far fields by Lorentz reciprocity in the infinite
layered substrate. Exact analytic Fourier integrals are used for sheet,
via, volume and conformal triangle currents. `coefficients` are solved
peak-phasor basis amplitudes. Angles are radians; azimuth is measured from
+x toward +y. Observation angles retain their physical sine and cosine.
This postprocessing does not remove finite-box errors in the input currents;
box/cover convergence must be checked for radiating designs.
`accepted_power` [W], which the gain refers to, is stored in the pattern."""
function planar_farfield(prob::Union{PlanarProblem,PlanarConformalProblem,PlanarHybridProblem},coefficients::AbstractVector,freq::Real;
        theta=range(0.,pi;length=181),phi=[0.],radiation_stack=prob.stack,
        accepted_power=nothing,max_bytes::Integer=_default_max_dense_payload_bytes())
    isfinite(freq) && freq>0 || throw(ArgumentError("radiation frequency must be finite and positive"))
    power=_planar_radiation_power(accepted_power)
    nb=_planar_radiation_basis_count(prob)
    length(coefficients)==nb && all(isfinite,coefficients) || throw(ArgumentError("radiation coefficients must match the basis and be finite"))
    all(t->isfinite(t) && 0<=t<=pi,theta) && all(isfinite,phi) && !isempty(theta) && !isempty(phi) ||
        throw(ArgumentError("theta must lie in [0,pi] and phi must be finite; neither angle list may be empty"))
    L=length(prob.stack.layers)
    payload=_checked_payload_sum("planar radiation",
        _checked_array_payload_bytes(ComplexF64,nb),
        _checked_array_payload_bytes(ComplexF64,2,length(theta),length(phi)),
        _checked_array_payload_bytes(Float64,length(theta),length(phi)),
        _checked_array_payload_bytes(Float64,length(theta)+length(phi)),
        _checked_array_payload_bytes(ComplexF64,32,L+1))
    _enforce_payload_limit(payload,max_bytes,"planar radiation","max_bytes")
    stack=planar_radiation_stack(radiation_stack)
    stack.layers==prob.stack.layers || throw(ArgumentError("radiation layers must match the source layers; only exterior terminations may change"))
    coeff=ComplexF64.(coefficients);all(isfinite,coeff) || throw(ArgumentError("radiation coefficients must fit finite ComplexF64"))
    ts,ps=Float64.(theta),Float64.(phi)
    all(isfinite,ts) && all(isfinite,ps) && isfinite(Float64(freq)) || throw(ArgumentError("radiation angles and frequency must fit finite Float64"))
    et=Matrix{ComplexF64}(undef,length(ts),length(ps));ep=similar(et);u=Matrix{Float64}(undef,size(et))
    for j in eachindex(ps),i in eachindex(ts)
        et[i,j],ep[i,j],u[i,j]=_planar_farfield_direction(prob,coeff,stack,Float64(freq),ts[i],ps[j])
        all(isfinite,(et[i,j],ep[i,j],u[i,j])) || throw(ArgumentError(
            "radiation fields and intensity must fit finite Float64 values"))
    end
    return PlanarRadiationPattern(ts,ps,et,ep,u,power,Float64(freq))
end

_planar_radiation_problem(result::Union{PlanarContractedResult,PlanarCalibratedResult})=_planar_radiation_problem(result.raw)
_planar_radiation_problem(result)=result.problem

const _PlanarFieldResult=Union{PlanarResult,PlanarUFFTResult,PlanarSourceResult,PlanarContractedResult,PlanarCalibratedResult,PlanarConformalResult,PlanarConformalUFFTResult,PlanarConformalDefectResult,PlanarHybridResult,PlanarHybridUFFTResult}

# Shared excitation resolution for result-level far-field products. The
# default sets `port` to one volt and shorts the other gap voltages;
# `incident_waves` instead specifies incident power-wave amplitudes with
# matched port terminations, so accepted power includes the reflected-wave
# correction.
function _planar_result_radiation_excitation(result::_PlanarFieldResult;
        port::Integer=1,voltages=nothing,incident_waves=nothing,
        max_bytes::Integer=_default_max_dense_payload_bytes())
    n=size(result.y,1)
    source=_planar_radiation_problem(result)
    direct=result isa Union{PlanarConformalResult,PlanarConformalUFFTResult,PlanarConformalDefectResult,PlanarHybridResult,PlanarHybridUFFTResult}
    nb=_planar_radiation_basis_count(source)
    extra=result isa PlanarCalibratedResult ? _checked_array_payload_bytes(ComplexF64,nb,n) : 0
    reserve=_checked_payload_sum("radiation excitation",_checked_array_payload_bytes(ComplexF64,nb),
        _checked_array_payload_bytes(ComplexF64,8,n),extra)
    raw_columns=result isa PlanarCalibratedResult ? result.raw.currents : result.currents
    if eltype(raw_columns)!==ComplexF64
        bits=_planar_current_precision(raw_columns)
        scalar=_planar_wide_scalar_payload(bits)
        reserve=_checked_payload_sum("wide radiation excitation",reserve,
            _checked_array_payload_bytes(UInt8,_planar_wide_complex_payload(bits),nb),
            # Calibrated columns and the final voltage contraction each call the
            # four-scalar owned product; include both operation workspaces.
            _checked_array_payload_bytes(UInt8,scalar,4*(result isa PlanarCalibratedResult ? 2 : 1)),
            result isa PlanarCalibratedResult ? _checked_array_payload_bytes(UInt8,_planar_wide_complex_payload(bits),nb,n) : 0)
    end
    if incident_waves!==nothing && result.y!==nothing
        reserve=_checked_payload_sum("retained admittance radiation excitation",reserve,
            _checked_array_payload_bytes(ComplexF64,n,n),
            _checked_array_payload_bytes(Int,n),
            # S conversion owns reference/reflected/voltage vectors; stored
            # incident waves are borrowed from the caller-owned input buffer.
            # its consistency check owns current, recovery owns voltage.
            # Both voltage routes own roots.
            _checked_array_payload_bytes(ComplexF64,3+1+1,n),
            _checked_array_payload_bytes(Float64,1+1,n))
    end
    _enforce_payload_limit(reserve,max_bytes,"radiation excitation","max_bytes")
    refs=_planar_reference_values(hasproperty(result,:z0) ? result.z0 :
        [p.z0 for p in result.problem.ports],n;freq=real(result.freq))
    voltages===nothing || incident_waves===nothing || throw(ArgumentError("provide voltages or incident_waves"))
    input=voltages===nothing ? incident_waves : voltages
    if input===nothing
        1<=port<=n || throw(ArgumentError("port outside solved network"))
        v=zeros(ComplexF64,n);v[port]=1
    else
        input isa AbstractVector && length(input)==n && all(isfinite,input) || throw(ArgumentError("excitation must match solved ports and be finite"))
        v=_planar_stored_phasor.(input)
        if incident_waves!==nothing
            v=result.y===nothing ? _planar_wave_voltage(result.s,v,refs) :
                _planar_wave_voltage_retained(result.y,result.s,v,refs)
        end
    end
    X=direct ? result.currents : _planar_coefficient_columns(result)
    current=_planar_terminal_current(result.y,v;max_bytes,retained_bytes=reserve);pin=_planar_accepted_power(v,current;max_bytes,retained_bytes=reserve)
    tolerance=_planar_radiation_power_tolerance(result.y,v)
    isfinite(pin) && pin>=-tolerance || throw(ArgumentError("radiation gain requires finite nonnegative accepted power"))
    return (problem=source,coefficients=_planar_current_product(X,v),freq=real(result.freq),
        accepted_power=pin>0 ? pin : nothing,
        budget=Int(BigInt(_validated_resource_limit("max_bytes",max_bytes))-reserve))
end

function _planar_radiation_power_tolerance(y,v)
    tolerance=100eps(Float64)*norm(y)*sum(abs2,v)
    isfinite(tolerance) && tolerance>0 && return tolerance
    # Preserve the same relative roundoff bound when a large voltage
    # squares beyond range before multiplication by a small admittance.
    ys=maximum(z->max(abs(real(z)),abs(imag(z))),y;init=0.)
    vs=maximum(z->max(abs(real(z)),abs(imag(z))),v;init=0.)
    (iszero(ys) || iszero(vs)) && return 0.
    yn=sum(abs2(real(z)/ys)+abs2(imag(z)/ys) for z in y)
    vn=sum(abs2(real(z)/vs)+abs2(imag(z)/vs) for z in v)
    mantissa,power=_planar_metal_product_parts((100eps(Float64),ys,sqrt(yn),vs,vs,vn))
    return ldexp(mantissa,power)
end

"""Far field of a solved network. The default sets `port` to one volt and
shorts the other gap voltages. `incident_waves` instead specifies incident
power-wave amplitudes with matched port terminations; accepted power
includes the reflected-wave correction. Calibrated/contracted results
retain their physical source coefficient mapping."""
function planar_farfield(result::_PlanarFieldResult;
        port::Integer=1,voltages=nothing,incident_waves=nothing,
        max_bytes::Integer=_default_max_dense_payload_bytes(),kw...)
    excitation=_planar_result_radiation_excitation(result;port,voltages,incident_waves,max_bytes)
    return planar_farfield(excitation.problem,excitation.coefficients,excitation.freq;
        accepted_power=excitation.accepted_power,max_bytes=excitation.budget,kw...)
end

"""Radiated power of a solved network, integrated over the sphere.
Excitation and accepted-power conventions match [`planar_farfield`](@ref);
quadrature controls follow the problem-level method."""
function planar_radiated_power(result::_PlanarFieldResult;
        port::Integer=1,voltages=nothing,incident_waves=nothing,
        max_bytes::Integer=_default_max_dense_payload_bytes(),kw...)
    excitation=_planar_result_radiation_excitation(result;port,voltages,incident_waves,max_bytes)
    return planar_radiated_power(excitation.problem,excitation.coefficients,excitation.freq;
        max_bytes=excitation.budget,kw...)
end

"""Integrate the radiated power over the sphere using Gauss-Legendre
quadrature in cos(theta) and a periodic azimuth rule, with no duplicated
poles or 0/2pi samples. `ntheta` and `nphi` are the numbers of angles.
Returns power and the independently doubled-grid
change when `refine=true`; the change is a quadrature estimate, not a
certificate of current-solve accuracy."""
function planar_radiated_power(prob::Union{PlanarProblem,PlanarConformalProblem,PlanarHybridProblem},coefficients::AbstractVector,freq::Real;
        ntheta::Integer=24,nphi::Integer=48,refine::Bool=true,radiation_stack=prob.stack,
        max_bytes::Integer=_default_max_dense_payload_bytes())
    ntheta>=2 && nphi>=4 || throw(ArgumentError("radiation power needs ntheta>=2 and nphi>=4"))
    _checked_array_payload_bytes(Float64,refine ? 2BigInt(ntheta) : BigInt(ntheta),
        refine ? 2BigInt(ntheta) : BigInt(ntheta);label="radiation quadrature rule")
    nphi<=typemax(Int)÷(refine ? 2 : 1) || throw(ArgumentError("radiation azimuth count overflows Int"))
    nt=Int(ntheta);np=Int(nphi)
    # The symmetric tridiagonal eigenvectors used by gauss_legendre are
    # dense; account for both the coarse and refined rules before work.
    rule=refine ? 2nt : nt
    reserve=_checked_payload_sum("radiation quadrature",_checked_array_payload_bytes(Float64,rule,rule),
        _checked_array_payload_bytes(Float64,6,rule+np*(refine ? 2 : 1)),
        _checked_array_payload_bytes(Float64,3,rule,rule))
    _enforce_payload_limit(reserve,max_bytes,"radiation quadrature","max_bytes")
    budget=Int(BigInt(_validated_resource_limit("max_bytes",max_bytes))-reserve)
    function integrate(nt,np)
        x,w=gauss_legendre(nt)
        pattern=planar_farfield(prob,coefficients,freq;theta=acos.(x),phi=[2pi*j/np for j in 0:np-1],radiation_stack,max_bytes=budget)
        # Each positive contribution must carry its solid-angle weight
        # before summation; the unnormalized azimuth sum can overflow
        # even when the integrated power is representable.
        azimuth=2pi/np
        return sum((w[i]*azimuth)*pattern.intensity[i,j] for i in 1:nt,j in 1:np)
    end
    coarse=integrate(nt,np)
    fine=refine ? integrate(2nt,2np) : coarse
    scale=max(fine,coarse)
    return (power=fine,coarse_power=coarse,relative_change=refine ? (iszero(scale) ? 0. : abs(fine-coarse)/scale) : nothing,
        ntheta=refine ? 2nt : nt,nphi=refine ? 2np : np)
end

@inline function _planar_radiation_normalized_power(intensity,power)
    weighted=4pi*intensity
    return isfinite(weighted) ? weighted/power : 4pi*(intensity/power)
end

# Singular values of the two real polarization columns determine the
# ellipse axes. Normalize before squaring and recover the minor axis
# from their determinant, avoiding cancellation near linear polarization.
@inline function _planar_radiation_axial_ratio(et,ep)
    scale=max(abs(real(et)),abs(imag(et)),abs(real(ep)),abs(imag(ep)))
    iszero(scale) && return NaN
    xr,xi=real(et)/scale,imag(et)/scale
    yr,yi=real(ep)/scale,imag(ep)/scale
    a=xr*xr+xi*xi;b=yr*yr+yi*yi;c=xr*yr+xi*yi
    major2=(a+b+hypot(a-b,2c))/2
    left=xr*yi;right=xi*yr
    determinant=(left-right)+(fma(xr,yi,-left)-fma(xi,yr,-right))
    return iszero(determinant) ? Inf : max(1.,major2/abs(determinant))
end

@inline function _planar_radiation_circular_sum(x,y)
    total=x+y
    return isfinite(total) ? total/sqrt(2) : x/sqrt(2)+y/sqrt(2)
end

@inline function _planar_radiation_circular(et,ep,sign)
    complex(_planar_radiation_circular_sum(real(et),-sign*imag(ep)),
        _planar_radiation_circular_sum(imag(et),sign*real(ep)))
end

"""Write complex polarized fields, intensity and accepted-power gain
(when available) to a deterministic CSV. Angles are radians and fields
are spherical-wave amplitudes [V], not fields at an arbitrary distance."""
function write_planar_radiation_csv(path::AbstractString,p::PlanarRadiationPattern)
    size(p.etheta)==size(p.ephi)==size(p.intensity)==(length(p.theta),length(p.phi)) || throw(ArgumentError("radiation data dimensions disagree"))
    all(isfinite,p.etheta) && all(isfinite,p.ephi) && all(x->isfinite(x) && x>=0,p.intensity) || throw(ArgumentError("radiation data must be finite"))
    all(t->isfinite(t) && 0<=t<=pi,p.theta) && all(isfinite,p.phi) && isfinite(p.frequency) && p.frequency>0 ||
        throw(ArgumentError("radiation frequency and angle metadata must be valid"))
    p.accepted_power===nothing || (isfinite(p.accepted_power) && p.accepted_power>0) || throw(ArgumentError("accepted power must be positive"))
    open(path,"w") do io
        println(io,"frequency_hz,theta_rad,phi_rad,Etheta_real_V,Etheta_imag_V,Ephi_real_V,Ephi_imag_V,intensity_W_per_sr,gain")
        for j in eachindex(p.phi),i in eachindex(p.theta)
            gain=p.accepted_power===nothing ? "" : string(_planar_radiation_normalized_power(p.intensity[i,j],p.accepted_power))
            println(io,join((p.frequency,p.theta[i],p.phi[j],real(p.etheta[i,j]),imag(p.etheta[i,j]),real(p.ephi[i,j]),imag(p.ephi[i,j]),p.intensity[i,j],gain),','))
        end
    end
    return path
end

"""Polarization and power-normalized radiation curves. `radiated_power`
is an independently integrated full-sphere power, required for directivity
and efficiency. Gain uses accepted port power. Efficiencies above one are
preserved as a finite-box/current-normalization diagnostic. Circular
components are explicitly `(Etheta ± i*Ephi)/sqrt(2)`; `axial_ratio` is
the major/minor polarization-ellipse amplitude ratio (infinite for linear
polarization and undefined for a zero field)."""
function planar_radiation_metrics(p::PlanarRadiationPattern;radiated_power=nothing,
        max_bytes::Integer=_default_max_dense_payload_bytes())
    accepted=_planar_radiation_power(p.accepted_power)
    radiated=_planar_radiation_power(radiated_power,"radiated power")
    shape=size(p.etheta)
    size(p.ephi)==size(p.intensity)==shape || throw(DimensionMismatch("radiation data dimensions disagree"))
    all(isfinite,p.etheta) && all(isfinite,p.ephi) && all(u->isfinite(u) && u>=0,p.intensity) || throw(ArgumentError("radiation data must be finite"))
    _enforce_payload_limit(_checked_array_payload_bytes(Float64,24,shape...),max_bytes,"radiation metrics","max_bytes")
    return (circular_plus=_planar_radiation_circular.(p.etheta,p.ephi,1),
        circular_minus=_planar_radiation_circular.(p.etheta,p.ephi,-1),
        axial_ratio=_planar_radiation_axial_ratio.(p.etheta,p.ephi),
        gain=accepted===nothing ? nothing : _planar_radiation_normalized_power.(p.intensity,accepted),
        directivity=radiated===nothing ? nothing : _planar_radiation_normalized_power.(p.intensity,radiated),
        efficiency=radiated===nothing || accepted===nothing ? nothing : radiated/accepted)
end

"""Interactive angular radiation cuts. `quantity` is :intensity,
:gain, :directivity, :etheta or :ephi. The directivity needs `radiated_power`
from [`planar_radiated_power`](@ref). Power quantities use 10log10 and
field quantities use 20log10 when `db=true`. One trace per azimuth retains
the actual sampled polar angles, without smoothing or clipping nulls. The dB
axis shows `db_range` decibels, since a field that vanishes, as along a ground
plane, is rounding noise near -300 dB. In a polar plot `theta=0` points up."""
function plot_planar_radiation(p::PlanarRadiationPattern;quantity::Symbol=:intensity,
        radiated_power=nothing,db::Bool=true,polar::Bool=true,db_range::Real=40,
        title::AbstractString="Radiation pattern",width::Integer=750,height::Integer=650)
    quantity in (:intensity,:gain,:directivity,:etheta,:ephi) || throw(ArgumentError("unknown radiation plot quantity"))
    accepted=quantity==:gain ? _planar_radiation_power(p.accepted_power) : nothing
    radiated=quantity==:directivity ? _planar_radiation_power(radiated_power,"radiated power") : nothing
    quantity==:gain && accepted===nothing && throw(ArgumentError("gain requires accepted power"))
    quantity==:directivity && radiated===nothing && throw(ArgumentError("directivity requires integrated radiated power"))
    isfinite(db_range) && db_range>0 || throw(ArgumentError("db_range must be finite and positive"))
    values=quantity==:etheta ? abs.(p.etheta) : quantity==:ephi ? abs.(p.ephi) :
        quantity==:gain ? _planar_radiation_normalized_power.(p.intensity,accepted) : quantity==:directivity ? _planar_radiation_normalized_power.(p.intensity,radiated) : p.intensity
    plotted=db ? (quantity in (:etheta,:ephi) ? 20log10.(values) : 10log10.(values)) : values
    sf=polar ? subplots(1,1;sync=false,show=false,title=String(title),width=Int(width),height=Int(height),
        specs=reshape([Spec(kind="polar")],1,1)) : _planar_plot_canvas(title,width,height)
    for j in eachindex(p.phi)
        name="φ=$(round(rad2deg(p.phi[j]);digits=6))°"
        trace=polar ? scatterpolar(theta=rad2deg.(p.theta),r=_planar_plot_finite(plotted[:,j]),mode="lines+markers",name=name) :
            scatter(x=rad2deg.(p.theta),y=_planar_plot_finite(plotted[:,j]),mode="lines+markers",name=name)
        addtraces!(sf,trace;row=1,col=1)
    end
    unit=db ? " [dB]" : quantity==:intensity ? " [W/sr]" : quantity in (:etheta,:ephi) ? " [V]" : ""
    axis=attr(title="$quantity$unit")
    top=db ? maximum(plotted;init=-Inf) : -Inf
    isfinite(top) && (axis[:range]=5ceil(top/5) .+ [-db_range,0])
    polar ? relayout!(sf.plot,polar_angularaxis=attr(rotation=90,direction="clockwise"),polar_radialaxis=axis) :
        relayout!(sf.plot,xaxis=attr(title="Theta [deg]"),yaxis=axis)
    return sf.plot
end
