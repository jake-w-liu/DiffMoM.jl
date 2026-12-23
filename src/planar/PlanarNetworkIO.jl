# Network databanks use Kurokawa power waves. Touchstone specification:
# https://ibis.org/touchstone_ver2.1/touchstone_ver2_1.pdf
export PlanarNetworkData, planar_read_touchstone, planar_write_touchstone
export planar_network_response, planar_renormalize_s

"""Network databank with increasing `frequencies` [Hz], Kurokawa power-wave
`s` matrices, references `z0` [Ω] with positive real parts, and unique names.
Optional `reference_series` stores each sample's references. Numeric or
frequency-dependent `z0` providers are evaluated at the sample frequencies.
Real fixed references retain their Float64 representation.
The constructor copies its inputs. Touchstone mixed-mode data is converted
to physical single-ended ports by [`planar_read_touchstone`](@ref)."""
struct PlanarNetworkData{T<:Number}
    frequencies::Vector{Float64}
    s::Vector{Matrix{ComplexF64}}
    z0::Vector{T}
    port_names::Vector{String}
    reference_series::Union{Nothing,Vector{Vector{T}}}
    function PlanarNetworkData(freqs::Vector{Float64},series::Vector{Matrix{ComplexF64}},
            refs::AbstractVector{<:Number},names::Vector{String},::Val{:owned};reference_series=nothing)
        n=_network_series_validate(freqs,series)
        base=_planar_reference_values(refs,n)
        evaluated=reference_series===nothing ? nothing :
            [_planar_reference_values(z,n;freq=f) for (f,z) in zip(freqs,reference_series)]
        reference_series===nothing || length(reference_series)==length(freqs) ||
            throw(DimensionMismatch("reference series must match frequency samples"))
        evaluated===nothing || first(evaluated)==base || throw(ArgumentError("base references must match the first sample"))
        T=all(isreal,base) && (evaluated===nothing || all(z->all(isreal,z),evaluated)) ? Float64 : ComplexF64
        stored=evaluated===nothing ? nothing : T===Float64 ? [real.(z) for z in evaluated] : evaluated
        return new{T}(freqs,series,T===Float64 ? real.(base) : base,names,stored)
    end
    function PlanarNetworkData(freqs::AbstractVector{<:Real},
            series::AbstractVector{<:AbstractMatrix}; z0=nothing, reference_series=nothing,port_names=nothing,
            max_bytes::Integer=_default_max_dense_payload_bytes())
        n = _network_series_validate(freqs, series)
        previous=-Inf
        for frequency in freqs
            stored=_circuit_stored_real(frequency,"network frequency")
            stored>previous || throw(ArgumentError("network frequencies collapse in Float64"))
            previous=stored
        end
        names = port_names === nothing ? ["p$i" for i in 1:n] : [String(name) for name in port_names]
        length(names)==n && length(unique(names))==n && all(!isempty,names) ||
            throw(ArgumentError("network port names must be nonempty, unique and match ports"))
        bytes = _network_databank_bytes(n,length(freqs))
        _enforce_payload_limit(bytes,max_bytes,"network databank","max_bytes")
        stored_freqs=collect(Float64,freqs)
        stored_series=[_network_stored_sample(s) for s in series]
        _network_series_validate(stored_freqs,stored_series)
        reference_series===nothing || length(reference_series)==length(freqs) ||
            throw(DimensionMismatch("reference series must match frequency samples"))
        dynamic=z0!==nothing && !(z0 isa Number ||
            ((z0 isa AbstractVector || z0 isa Tuple) && all(z->z isa Number,z0)))
        evaluated=reference_series===nothing ? (dynamic ?
            [_planar_reference_values(z0,n;freq=f) for f in stored_freqs] : nothing) :
            [_planar_reference_values(z,n;freq=f) for (f,z) in zip(stored_freqs,reference_series)]
        refs=z0===nothing ? (evaluated===nothing ? fill(50.0+0im,n) : first(evaluated)) :
            dynamic && reference_series===nothing ? first(evaluated) :
            _planar_reference_values(z0,n;freq=first(stored_freqs))
        evaluated===nothing || first(evaluated)==refs || throw(ArgumentError("base references must match the first sample"))
        return PlanarNetworkData(stored_freqs,stored_series,refs,names,Val(:owned);reference_series=evaluated)
    end
end

function _network_stored_sample(s)
    stored=Matrix{ComplexF64}(undef,size(s))
    stored .= _planar_stored_phasor.(s)
    return stored
end

function _network_series_validate(freqs,series)
    !isempty(freqs) && length(freqs)==length(series) || throw(DimensionMismatch(
        "network requires matching nonempty frequency and matrix arrays"))
    all(f -> isfinite(f) && f>=0,freqs) &&
        all(k -> freqs[k]>freqs[k-1],2:length(freqs)) || throw(ArgumentError(
            "network frequencies must be finite, nonnegative and strictly increasing"))
    n = size(first(series),1)
    n>0 || throw(ArgumentError("network needs at least one port"))
    for (k,s) in enumerate(series)
        size(s)==(n,n) || throw(DimensionMismatch("network matrix $k must be $n by $n"))
        all(isfinite,s) || throw(ArgumentError("network matrix $k must be finite"))
    end
    return n
end

# The databank owns mutable vectors. Recheck their alignment before
# producing output so a shortened reference series cannot truncate a
# report or attach the wrong reference to an otherwise valid matrix.
function _network_data_validate(data::PlanarNetworkData)
    n=_network_series_validate(data.frequencies,data.s)
    length(data.z0)==n || throw(ArgumentError("network references must match ports"))
    foreach(_planar_reference_number,data.z0)
    if data.reference_series!==nothing
        length(data.reference_series)==length(data.frequencies) ||
            throw(ArgumentError("reference series must match frequency samples"))
        first(data.reference_series)==data.z0 ||
            throw(ArgumentError("base references must match the first sample"))
        for refs in data.reference_series
            length(refs)==n || throw(ArgumentError("sample references must match ports"))
            foreach(_planar_reference_number,refs)
        end
    end
    return n
end

_network_databank_bytes(n,m)=_checked_payload_sum("network databank",
    _checked_array_payload_bytes(ComplexF64,m,n,n),_checked_array_payload_bytes(Float64,m),
    _checked_array_payload_bytes(ComplexF64,3m+3,n))

"""Change Kurokawa power-wave references without converting through Y or Z.
Exact opens, shorts and thrus retain finite S matrices. A singular change
of basis for an active network raises an `ArgumentError`."""
planar_renormalize_s(S::AbstractMatrix,old_z0,new_z0)=
    _network_renormalize_s(S,old_z0,new_z0,nothing)

function _network_renormalize_s(S,old_z0,new_z0,max_bytes)
    n = size(S,1)
    n>0 && size(S,2)==n && all(isfinite,S) || throw(ArgumentError(
        "renormalization requires a finite nonempty square S matrix"))
    old,new = _planar_reference_values(old_z0,n),_planar_reference_values(new_z0,n)
    matrix=eltype(S)===ComplexF64 ? S : Matrix{ComplexF64}(S)
    all(isfinite,matrix) || throw(ArgumentError("S must remain finite in ComplexF64"))
    old==new && return copy(matrix)
    result=_wave_convert(matrix,old,new)
    return isnothing(result) ? _wave_recover(matrix,old,new,max_bytes) : result
end

function _wave_convert(S,old,new)
    n=size(S,1)
    A=Matrix{ComplexF64}(undef,n,n); B=similar(A)
    scale=0.; margin=Inf
    for p in 1:n
        left,right=sqrt(real(old[p])),sqrt(real(new[p]))
        u=(.5left)/right+(.5right)/left
        # Subtract before taking roots to retain adjacent real references.
        w=((real(old[p])-real(new[p]))/max(left,right))/(2min(left,right))
        # Scale a potentially overflowing reactance difference by powers of two.
        difference=imag(new[p])-imag(old[p])
        if isfinite(difference)
            mantissa,exponent=frexp(difference)
        else
            peak=max(abs(imag(old[p])),abs(imag(new[p])))
            mantissa,exponent=frexp(peak)
            mantissa*=imag(new[p])/peak-imag(old[p])/peak
        end
        lm,le=frexp(left);rm,re=frexp(right)
        v=ldexp(mantissa/(2lm*rm),exponent-le-re)
        a=complex(u,v); b=complex(w,-v)
        c=complex(w,v); d=complex(u,-v)
        radius=0.
        for j in 1:n
            A[p,j]=b*S[p,j]
            B[p,j]=d*S[p,j]
            radius+=abs(real(A[p,j]))+abs(imag(A[p,j]))
        end
        A[p,p]+=a; B[p,p]+=c
        margin=min(margin,max(u,abs(v))-radius)
        scale=max(scale,u+abs(v)+radius)
        if S[p,p]!=1 && abs2(1-S[p,p])<eps(Float64)
            return nothing
        end
    end
    isfinite(scale) && all(isfinite,B) || return nothing
    f=lu!(A;check=false)
    issuccess(f) && all(isfinite,A) || return nothing
    # Strict row dominance bounds the inverse cheaply in ordinary cases.
    # Otherwise estimate the reciprocal condition relative to the original
    # terms, before cancellation in a + b*S[p,p]. Retain about 12 digits.
    tol=1e-4
    if margin<tol*scale
        LinearAlgebra.LAPACK.gecon!('I',A,scale)>tol || return nothing
    end
    LinearAlgebra.rdiv!(B,f)
    return all(isfinite,B) ? B : nothing
end

# For old z=x+iy and new w=r+it, roots h=sqrt(xr), define rows
# P=x(I+S)+( r+i(t-y))(I-S), Q=x(I+S)+(-r+i(t-y))(I-S).
# The new scattering matrix is diag(1/h) (Q/P) diag(h). Only the
# unrounded P determines whether an active network has a true pole.
function _wave_pair(z,w,s,diagonal)
    x,y=reim(z); r,t=reim(w)
    v=x*(diagonal+s); current=diagonal-s
    return v+complex(r,t-y)*current,v+complex(-r,t-y)*current
end

# These transformations have the same diag(1/h) (Q/P) diag(h)
# structure with h=sqrt(real(z)). Use the terminal equations directly
# when forming a normalized Float64 coefficient would lose range.
_admittance_to_wave_pair(z,_,y,d)=(d+z*y,d-conj(z)*y)
_impedance_to_wave_pair(z,_,v,d)=(v+z*d,v-conj(z)*d)
_wave_row_pair(pair,p)=pair
_wave_row_pair(pair::Tuple,p)=pair[p]

# The stored inputs are dyadic. Clear each column's denominators before
# solving Pᵀ W = Qᵀ. The same column scale cancels in Q / P.
function _wave_integral(S,old,new,pair=_wave_pair)
    n=size(S,1); T=Complex{Rational{BigInt}}
    A=Matrix{Complex{BigInt}}(undef,n,2n)
    row=Vector{T}(undef,2n)
    scaled(x,d)=numerator(x)*div(d,denominator(x))
    for j in 1:n
        d=big(1)
        for i in 1:n
            row[i],row[n+i]=_wave_row_pair(pair,i)(T(old[i]),T(new[i]),T(S[i,j]),i==j)
        end
        for a in row
            d=max(d,denominator(real(a)),denominator(imag(a)))
        end
        for i in eachindex(row)
            A[j,i]=complex(scaled(real(row[i]),d),scaled(imag(row[i]),d))
        end
    end
    return A
end

# Fraction-free Gauss-Jordan elimination. Each division by the previous
# pivot is exact. The final pivot is a common denominator for all columns.
function _wave_bareiss!(A)
    n=size(A,1); previous=one(eltype(A))
    for k in 1:n
        p=k
        while p<=n && iszero(A[p,k]); p+=1; end
        p>n && throw(ArgumentError("singular wave-reference conversion"))
        if p!=k
            for j in k:2n; A[k,j],A[p,j]=A[p,j],A[k,j]; end
        end
        pivot=A[k,k]; conjugate=conj(previous); d=abs2(previous)
        for j in k+1:2n,i in 1:n
            i==k && continue
            a=(pivot*A[i,j]-A[i,k]*A[k,j])*conjugate
            A[i,j]=complex(div(real(a),d),div(imag(a),d))
        end
        previous=pivot
    end
    return previous
end

_wave_narrow(w)=complex(Float64(real(w),RoundNearest),Float64(imag(w),RoundNearest))

function _wave_exact(S,old,new,pair=_wave_pair)
    A=_wave_integral(S,old,new,pair)
    pivot=_wave_bareiss!(A)
    n=size(S,1); out=Matrix{ComplexF64}(undef,n,n)
    setprecision(BigFloat,160) do
        roots=[sqrt(BigFloat(real(old[i]))*BigFloat(real(new[i]))) for i=1:n]
        d=BigFloat(abs2(pivot))
        for j in 1:n,i in 1:n
            w=A[j,n+i]*conj(pivot)
            out[i,j]=_wave_narrow(Complex{BigFloat}(w)*(roots[j]/(roots[i]*d)))
        end
    end
    all(isfinite,out) || throw(ArgumentError("wave-reference conversion exceeds finite Float64 range"))
    return out
end

# On larger networks, try a bounded-precision inverse before exact
# elimination. Test its residual against P and allow for rounding in
# forming P and multiplying by the inverse. A finite LU solve by itself
# is insufficient: rounding can turn a singular matrix into a full-rank one.
function _wave_wide(S,old,new,pair=_wave_pair)
    n=size(S,1)
    setprecision(BigFloat,256) do
        T=Complex{BigFloat}
        P=Matrix{T}(undef,n,n); Q=similar(P)
        roots=Vector{BigFloat}(undef,n)
        scale=zero(BigFloat)
        for i in 1:n
            z,w=T(old[i]),T(new[i])
            roots[i]=sqrt(real(z)*real(w))
            m=one(BigFloat)
            for j in 1:n
                s=T(S[i,j])
                P[i,j],Q[i,j]=_wave_row_pair(pair,i)(z,w,s,i==j)
                m+=abs(real(s))+abs(imag(s))
            end
            scale=max(scale,(real(z)+real(w)+abs(imag(w)-imag(z)))*m)
        end
        f=lu(P;check=false)
        issuccess(f) || return nothing
        H=ldiv!(f,Matrix{T}(I,n,n))
        tol=eps(Float64)^2*minimum(roots)/maximum(roots)
        64n*eps(BigFloat)*scale*opnorm(H,Inf)<tol || return nothing
        opnorm(P*H-I,Inf)<tol || return nothing
        W=Q*H
        out=[_wave_narrow(W[i,j]*(roots[j]/roots[i])) for i in 1:n,j in 1:n]
        return all(isfinite,out) ? out : nothing
    end
end

@noinline function _wave_recover(S,old,new,max_bytes,pair=_wave_pair)
    n=size(S,1)
    budget=max_bytes===nothing ? _default_max_dense_payload_bytes() : max_bytes
    function check(payload)
        _enforce_payload_limit(_checked_payload_sum("wave recovery",
            _network_export_storage_bytes(n),payload),budget,"wave recovery","max_bytes")
    end
    if n>4
        check(_checked_array_payload_bytes(UInt8,_planar_wide_complex_payload(256),8,n,n))
        converted=_wave_wide(S,old,new,pair)
        isnothing(converted) || return converted
    end
    # A binary64 product spans at most 4196 bits. After clearing powers
    # of two, Bareiss entries are minors of at most n such rows. Include
    # sums, complex products, the n! bound and the temporary rational row.
    bits=_checked_array_payload_bytes(UInt8,n,4204+ndigits(n;base=2))
    check(_checked_payload_sum("exact wave recovery",
        _checked_array_payload_bytes(UInt8,_planar_wide_complex_payload(bits),2,n,n),
        _checked_array_payload_bytes(UInt8,_planar_wide_complex_payload(4204),5,n)))
    return _wave_exact(S,old,new,pair)
end

# Multiplying both endpoints by their weights first can erase subnormal
# samples, including identical positive reference resistances.
@inline function _network_linear(a::Real,b::Real,t)
    a==b && return a
    if signbit(a)==signbit(b)
        return t<=.5 ? fma(t,b-a,a) : fma(1-t,a-b,b)
    end
    return (1-t)*a+t*b
end
@inline _network_linear(a::Complex,b::Complex,t)=
    complex(_network_linear(real(a),real(b),t),_network_linear(imag(a),imag(b),t))

function _network_reference_at(data::PlanarNetworkData,f::Real)
    data.reference_series===nothing && return data.z0
    isfinite(f) && first(data.frequencies)<=f<=last(data.frequencies) ||
        throw(ArgumentError("frequency lies outside the sampled reference series"))
    k=searchsortedlast(data.frequencies,f;lt=(<))
    (k==length(data.frequencies) || data.frequencies[k]==f) && return data.reference_series[k]
    t=(f-data.frequencies[k])/(data.frequencies[k+1]-data.frequencies[k])
    return _network_linear.(data.reference_series[k],data.reference_series[k+1],t)
end

# A finite complex sample can have an overflowing magnitude or a
# subnormal magnitude that loses significant bits before taking log10.
function _network_magnitude_db(s)
    m=abs(s)
    if isinf(m) || 0<m<floatmin(Float64)
        a=max(abs(real(s)),abs(imag(s)))
        return 20log10(a)+10log10(abs2(s/a))
    end
    return 20log10(m)
end

# Kurokawa s=(V-conj(z)I)/(V+zI) gives Zin=(u+iv)/d, with d=|1-s|².
# Keep this common denominator through the Smith transform and SWR. Rounding
# Zin or |Γ| first can erase a pole or turn a finite SWR into infinity.
@inline function _network_load_terms(s,z)
    a,b=reim(s);x,y=reim(z)
    d=(1-a)^2+b^2
    p=(1-a)*(1+a)-b^2
    t=2*x*b
    v=t-y*d
    if a isa Float64
        # Near the unit circle, recover the low bits of 1-a²-b². The
        # two-sum residual of 1-m and both product residuals preserve
        # small positive losses without widening an entire sweep.
        if abs(p)<b^2/16
            aa,bb=a*a,b*b
            n,m=minmax(aa,bb)
            w=1-m
            p=(w-n)+(((1-w)-m)-(fma(a,a,-aa)+fma(b,b,-bb)))
        end
        # Recompute near cancellation and at extreme exponents before
        # using these terms in products of degree up to six.
        (_ieee_dense_extreme_factor(s,Float64) ||
         _ieee_dense_extreme_factor(z,Float64) ||
         d<eps(Float64) || abs(p)<eps(Float64)*b^2 || abs(v)<abs(t)/1024) && return nothing
    end
    return x*p,v,d
end

# The rare fallback uses the exact binary inputs. Fix the final conversion
# precision independently of the caller's BigFloat settings.
_network_load_float(x::Float64)=x
_network_load_float(x::Rational{BigInt})=Float64(BigFloat(x,RoundNearest;precision=160),RoundNearest)

function _network_load_swr((u,v,d),x)
    zin=complex(_network_load_float(u/d),_network_load_float(v/d))
    u<0 && return zin,NaN
    iszero(u) && return zin,Inf
    # t=|Γ|²/(1-|Γ|²). The denominator uses the difference of squares
    # 4u*x*d, which remains positive even when |Γ| rounds to one.
    h=x*d
    t=_network_load_float(((u-h)^2+v^2)/(4*u*h))
    return zin,(sqrt(1+t)+sqrt(t))^2
end

@noinline function _network_wide_load(s,z)
    T=Complex{Rational{BigInt}}
    ref=T(z)
    return _network_load_swr(_network_load_terms(T(s),ref),real(ref))
end

function _network_input_and_swr(s,z)
    s==1 && return complex(Inf,0.),Inf
    a,b=ComplexF64(s),ComplexF64(z)
    terms=_network_load_terms(a,b)
    isnothing(terms) && return _network_wide_load(a,b)
    return _network_load_swr(terms,real(b))
end

_network_input_impedance(s,z)=first(_network_input_and_swr(s,z))

# Γ=(u-rd+iv)/(u+rd+iv) for a real Smith-chart reference r.
function _network_load_reflection((u,v,d),r)
    h=r*d
    num=(u-h)*(u+h)+v^2
    if r isa Float64 && abs(num)<(u^2+h^2+v^2)/1024
        return nothing
    end
    den=(u+h)^2+v^2
    iszero(den) && throw(ArgumentError("terminated input has a singular real-reference reflection"))
    return complex(_network_load_float(num/den),_network_load_float(2*h*v/den))
end

@noinline function _network_wide_reflection(s,z,r)
    T=Complex{Rational{BigInt}}
    return _network_load_reflection(_network_load_terms(T(s),T(z)),Rational{BigInt}(r))
end

function _network_impedance_reflection(s,z,r::Real)
    (z==r || s==1) && return ComplexF64(s)
    a,b,h=ComplexF64(s),ComplexF64(z),Float64(r)
    terms=_network_load_terms(a,b)
    value=isnothing(terms) || _ieee_dense_extreme_factor(h,Float64) ? nothing :
        _network_load_reflection(terms,h)
    isnothing(value) && (value=_network_wide_reflection(a,b,h))
    isfinite(value) || throw(ArgumentError("terminated input has a singular real-reference reflection"))
    return value
end

"""Evaluate a databank at `f` [Hz]. Exact knots return a copy; other points
use linear interpolation of complex S in a common reference basis.
Sampled references are linearly interpolated by default; each neighbouring
matrix is renormalized to that basis before interpolation. Extrapolation
rejects. Optional `z0` supplies the output references (including providers).
Interpolation is a data model, not an EM solve."""
function planar_network_response(data::PlanarNetworkData,f::Real;z0=nothing)
    f=_circuit_stored_real(f,"network response frequency")
    isfinite(f) && first(data.frequencies)<=f<=last(data.frequencies) ||
        throw(ArgumentError("frequency lies outside the network databank"))
    k = searchsortedlast(data.frequencies,f;lt=(<))
    refs=z0===nothing ? _network_reference_at(data,f) : _planar_reference_values(z0,length(data.z0);freq=f)
    sample_ref(i)=data.reference_series===nothing ? data.z0 : data.reference_series[i]
    sample(i)=sample_ref(i)==refs ? copy(data.s[i]) : planar_renormalize_s(data.s[i],sample_ref(i),refs)
    if data.frequencies[k]==f || k==length(data.frequencies)
        S = sample(k)
    else
        t = (f-data.frequencies[k])/(data.frequencies[k+1]-data.frequencies[k])
        S = sample(k)
        S .= _network_linear.(S,sample(k+1),t)
    end
    return S
end

_network_float(text) = parse(Float64,replace(text,'D'=>'E','d'=>'e'))

function _touchstone_numeric_bytes(owned,count)
    _checked_array_payload_bytes(Float64,_checked_payload_sum("Touchstone numeric input",owned,count))
end

function _touchstone_append_numbers!(target,text,other_owned,max_bytes;termination=false)
    count=0;continued=false
    for token in eachsplit(text)
        continued && throw(ArgumentError("Sonnet termination continuation marker must end its line"))
        if termination && token=="&"
            continued=true
        else
            count<typemax(Int) || throw(ArgumentError("Touchstone numeric field count overflows Int"))
            count+=1
        end
    end
    termination && count==0 && throw(ArgumentError("empty Sonnet termination record"))
    owned=_checked_payload_sum("Touchstone numeric input",other_owned,length(target))
    _enforce_payload_limit(_touchstone_numeric_bytes(owned,count),max_bytes,
        "Touchstone numeric input","max_bytes")
    start=length(target);resize!(target,start+count)
    for (k,token) in enumerate(eachsplit(text))
        termination && token=="&" && break
        value=_network_float(token)
        isfinite(value) || throw(ArgumentError("nonfinite Touchstone numeric data"))
        target[start+k]=value
    end
    return continued
end

function _touchstone_termination_values(text;max_bytes=_default_max_dense_payload_bytes(),other_owned=0)
    values=Float64[]
    continued=_touchstone_append_numbers!(values,text,other_owned,max_bytes;termination=true)
    return values,continued
end

function _touchstone_minimum_workspace(n,max_bytes)
    n>0 || return
    # Every accepted sample produces a dense matrix even for triangular
    # input, and the reader's conversion workspace reserves eight more.
    _enforce_payload_limit(_checked_array_payload_bytes(ComplexF64,9,n,n),
        max_bytes,"Touchstone minimum workspace","max_bytes")
end

# Sonnet writes at least two numbers behind TERM and FTERM. Other lines, as
# `! Term 1 is the input`, are ordinary comments.
const _TOUCHSTONE_TERMINATION=
    r"^\s*!\s*(F?TERM)(\s+[+\-]?(?:[0-9.]+|nan|inf)\S*\s+(?:&|[+\-]?(?:[0-9.]+|nan|inf)).*)$"i
_touchstone_tryfloat(text)=tryparse(Float64,replace(text,'D'=>'E','d'=>'e'))
function _touchstone_options(text;max_bytes=_default_max_dense_payload_bytes(),other_owned=0)
    # No array of tokens or uppercase copy of an arbitrarily long line.
    count=0;references=false
    for token in eachsplit(text)
        if token in ("R","r")
            references=true
        elseif references
            # Known option keywords end the numeric reference group. Count
            # first; do not parse or copy each numeric token before preflight.
            keyword=isletter(first(token)) ? uppercase(token) : ""
            if keyword in ("HZ","KHZ","MHZ","GHZ","S","Y","Z","H","G","RI","MA","DB")
                references=false
            else
                count<typemax(Int)-1 || throw(ArgumentError("Touchstone option reference count overflows Int"))
                count+=1
            end
        end
    end
    _enforce_payload_limit(_touchstone_numeric_bytes(other_owned,count+1),max_bytes,
        "Touchstone option references","max_bytes")
    scale,kind,format,refs = 1e9,"S","MA",[50.]
    unit_set=kind_set=format_set=reference_set=false
    tokens=eachsplit(text);state=iterate(tokens)
    while state!==nothing
        token,nextstate=state;t=uppercase(token)
        if t in ("HZ","KHZ","MHZ","GHZ")
            unit_set && throw(ArgumentError("duplicate Touchstone frequency unit"))
            unit_set=true
            scale=t=="HZ" ? 1. : t=="KHZ" ? 1e3 : t=="MHZ" ? 1e6 : 1e9
        elseif t in ("S","Y","Z","H","G")
            kind_set && throw(ArgumentError("duplicate Touchstone parameter type"))
            kind_set=true
            kind=t
        elseif t in ("RI","MA","DB")
            format_set && throw(ArgumentError("duplicate Touchstone format"))
            format_set=true
            format=t
        elseif t=="R"
            reference_set && throw(ArgumentError("duplicate Touchstone reference option"))
            reference_set=true
            refs=Float64[];state=iterate(tokens,nextstate)
            while state!==nothing
                value=_touchstone_tryfloat(state[1]);value===nothing && break
                push!(refs,value);state=iterate(tokens,state[2])
            end
            isempty(refs) && throw(ArgumentError("Touchstone R requires a positive reference"))
            length(refs)>1 && state!==nothing && throw(ArgumentError(
                "per-port Touchstone references must end the option line"))
            continue
        else
            throw(ArgumentError("unknown Touchstone option $t"))
        end
        state=iterate(tokens,nextstate)
    end
    all(z -> isfinite(z) && z>0,refs) || throw(ArgumentError("invalid Touchstone reference"))
    return scale,kind,format,refs
end

function _network_constitutive_s(E,F,refs,recover=nothing,pair=nothing)
    roots=sqrt.(refs)
    left=E*Diagonal(roots);right=F*Diagonal(inv.(roots))
    # Include the scale before subtraction. For Z=-R the rounded roots
    # can produce a spurious tiny pivot despite an exact physical pole.
    scale=recover===nothing ? 0. : opnorm(left,Inf)+opnorm(right,Inf)
    # Each scaled constitutive block is needed twice. Form both wave
    # coefficients in place, then reuse their owned buffers for LU and S.
    # For Z inputs solve for S-I, for Y inputs solve for S+I. If
    # L=E√R and B=F/√R, then (L-B)(S-I)=-2L and (L-B)(S+I)=-2B.
    # This keeps small transmissions at the respective open and short
    # limits. Each hybrid input column uses its own terminal quantity.
    for j in axes(left,2)
        impedance=_wave_row_pair(pair,j)===_impedance_to_wave_pair
        for i in axes(left,1)
            e,f=left[i,j],right[i,j]
            left[i,j]=e-f
            right[i,j]=pair===nothing ? -e-f : -2*(impedance ? e : f)
        end
    end
    if recover!==nothing
        isfinite(scale) && all(isfinite,left) && all(isfinite,right) || return recover()
    end
    factor=lu!(left;check=recover===nothing)
    if recover!==nothing
        issuccess(factor) && all(isfinite,left) &&
            LinearAlgebra.LAPACK.gecon!('I',left,scale)>1e-4 || return recover()
    end
    S=ldiv!(factor,right)
    if pair!==nothing
        for i in axes(S,1)
            S[i,i]+=_wave_row_pair(pair,i)===_impedance_to_wave_pair ? 1 : -1
        end
    end
    recover!==nothing && !all(isfinite,S) && return recover()
    all(isfinite,S) || throw(ArgumentError("network constitutive equations have a singular wave solve"))
    return S isa Matrix{ComplexF64} ? S : Matrix{ComplexF64}(S)
end

function _touchstone_to_s(M,kind,refs,version,max_bytes=nothing)
    n=size(M,1)
    kind=="S" && return M
    # Version 1 uses V/sqrt(R) and I*sqrt(R), hence unit wave references
    # for both common and unequal R. Denormalizing and then normalizing
    # again can overflow or erase finite data. Version 2 uses SI values.
    version<2 && (refs=ones(n))
    # H maps (I1,V2) to (V1,I2), G maps (V1,I2) to (I1,V2).
    # Their two source rows are therefore one Z row and one Y row.
    y,z=_admittance_to_wave_pair,_impedance_to_wave_pair
    if kind=="Y"
        E,F,pair=M,Matrix{ComplexF64}(-I,n,n),y
    elseif kind=="Z"
        E,F,pair=Matrix{ComplexF64}(I,n,n),-M,z
    elseif n!=2
        throw(ArgumentError("Touchstone H/G parameters require two ports"))
    elseif kind=="H"
        E=ComplexF64[1 -M[1,2]; 0 -M[2,2]]
        F=ComplexF64[-M[1,1] 0; -M[2,1] 1]
        pair=(z,y)
    else
        E=ComplexF64[-M[1,1] 0; -M[2,1] 1]
        F=ComplexF64[1 -M[1,2]; 0 -M[2,2]]
        pair=(y,z)
    end
    return _network_constitutive_s(E,F,refs,()->_wave_recover(M,refs,ones(n),max_bytes,pair),pair)
end

function _touchstone_polar(a,b,format)
    # Reduce degrees before dividing by 180 so full turns cannot absorb
    # the fractional turn. A DB magnitude can exceed Float64 even if
    # both of its Cartesian coordinates fit.
    direction=cispi(rem(b,360.)/180)
    if format=="MA"
        a>=0 || throw(ArgumentError("negative Touchstone magnitude"))
        return a*direction
    end
    exponent=a/20
    value=exponent>308 ? (10.0^(exponent-1)*direction)*10 : 10.0^exponent*direction
    iszero(value) && throw(ArgumentError("Touchstone DB magnitude underflows ComplexF64"))
    return value
end

function _touchstone_mixed_transforms(order,n,refs)
    length(order)==n || throw(ArgumentError("mixed-mode order must contain one entry per port"))
    U=zeros(Float64,n,n); P=zeros(Float64,n,n); Q=zeros(Float64,n,n)
    for (r,item) in enumerate(order)
        m=match(r"^([SDC])(\d+)(?:,(\d+))?$",uppercase(item))
        m===nothing && throw(ArgumentError("invalid Touchstone mixed-mode entry $item"))
        kind=m.captures[1]; i=_file_integer(m.captures[2])
        1<=i<=n || throw(ArgumentError("mixed-mode port outside network"))
        if kind=="S"
            m.captures[3]===nothing || throw(ArgumentError("single-ended mode cannot have a pair"))
            U[r,i]=P[r,i]=Q[r,i]=1.
        else
            m.captures[3]===nothing && throw(ArgumentError("differential/common mode needs a pair"))
            j=_file_integer(m.captures[3])
            1<=j<=n && j!=i && refs[i]==refs[j] || throw(ArgumentError(
                "mixed-mode pair requires distinct in-range ports with equal references"))
            sign=kind=="D" ? -1. : 1.
            U[r,i]=1/sqrt(2.); U[r,j]=sign/sqrt(2.)
            voltage=kind=="D" ? 1. : .5
            current=kind=="D" ? .5 : 1.
            P[r,i]=voltage; P[r,j]=sign*voltage
            Q[r,i]=current; Q[r,j]=sign*current
        end
    end
    norm(U*transpose(U)-I,Inf)<1e-12 || throw(ArgumentError(
        "mixed-mode entries must form a complete independent port basis"))
    return U,P,Q
end

"""Read Touchstone 1.0/1.1/2.0/2.1 network data: S/Y/Z and two-port H/G,
RI/MA/DB, per-port references, wrapped rows, full/upper/lower matrices,
and standard mixed-mode order. Version 1 non-S values use normalized units.
Two-port noise records and version 2 information blocks are parsed
separately and excluded from the network response. Unknown keywords and incomplete
records reject. `nports` may specify the count when the filename has no
`.sNp` suffix. Sonnet `! TERM` (R,X) and `! FTERM` (R,X,L,C) records
are retained as complex references; their values use SI units and FTERM
uses Sonnet's parallel capacitance. Wrapped `&` continuations are consumed
before network data. These extensions require single-ended S data.
`max_bytes` bounds owned numeric storage and conversion workspace. Numeric
records are counted before parsing/appending; version 2 matrix records
retain their permitted arbitrary physical line length. A version 1 record
starts on a new line and is wrapped between number pairs only; data of
another port count than the filename or `nports` states is rejected."""
function planar_read_touchstone(path::AbstractString;nports::Union{Nothing,Integer}=nothing,
        max_bytes::Integer=_default_max_dense_payload_bytes())
    isfile(path) || throw(ArgumentError("network file not found: $path"))
    suffix=match(r"\.s(\d+)p$"i,path)
    n=nports===nothing ? (suffix===nothing ? 0 : _file_integer(suffix.captures[1])) : Int(nports)
    nports===nothing || n>0 || throw(ArgumentError("nports must be positive"))
    _touchstone_minimum_workspace(n,max_bytes)
    version=1.; scale,kind,format,options=_touchstone_options("";max_bytes)
    refs=Float64[]; payload=Float64[]; noise=Float64[]; mixed=String[]
    matrix_format="FULL"; order="21_12"; nf=nothing; nnf=nothing
    state=:header; seen=Set{String}(); option_seen=false; ended=false
    termination_kind=nothing;termination_values=Float64[];termination_continued=false
    open(path,"r") do io
    lines=Iterators.flatten(eachsplit(_file_text(row),'\r') for row in eachline(io))
    for (line_no,line) in enumerate(lines)
        text=strip(first(split(line,'!';limit=2)))
        state==:information && uppercase(text)!="[END INFORMATION]" && continue
        extension=match(_TOUCHSTONE_TERMINATION,line)
        if extension!==nothing
            ended && throw(ArgumentError("termination record after Touchstone [End]"))
            termination_kind===nothing || throw(ArgumentError("duplicate Sonnet termination record"))
            isempty(payload) || throw(ArgumentError("Sonnet terminations must precede network data"))
            termination_kind=uppercase(extension.captures[1])
            termination_continued=_touchstone_append_numbers!(termination_values,extension.captures[2],
                length(payload)+length(refs)+length(noise)+length(options),max_bytes;termination=true)
            continue
        elseif termination_continued
            isempty(text) && continue
            termination_continued=_touchstone_append_numbers!(termination_values,text,
                length(payload)+length(refs)+length(noise)+length(options),max_bytes;termination=true)
            continue
        end
        isempty(text) && continue
        ended && throw(ArgumentError("data after Touchstone [End] at line $line_no"))
        if startswith(text,"#")
            # IBIS 2.1 section Option Line: only the first line applies.
            option_seen && continue
            scale,kind,format,options=_touchstone_options(text[2:end];max_bytes,
                other_owned=length(payload)+length(refs)+length(noise)+length(termination_values)); option_seen=true
            version<2 && (state=:network)
            continue
        end
        if startswith(text,"[")
            m=match(r"^\[([^\]]+)\]\s*(.*)$",text)
            m===nothing && throw(ArgumentError("invalid Touchstone keyword at line $line_no"))
            key=uppercase(strip(m.captures[1])); value=strip(m.captures[2])
            key in seen && throw(ArgumentError("duplicate Touchstone [$key]"))
            if key=="VERSION"
                !option_seen && isempty(seen) || throw(ArgumentError("Touchstone [Version] must appear first"))
            elseif key=="NUMBER OF PORTS"
                version>=2 && option_seen || throw(ArgumentError("expected [Version] and options before [Number of Ports]"))
            elseif !("NUMBER OF PORTS" in seen)
                throw(ArgumentError("expected Touchstone [Number of Ports] before [$key]"))
            elseif key in ("NOISE DATA","END")
                "NETWORK DATA" in seen || throw(ArgumentError("expected [Network Data] before [$key]"))
            elseif "NETWORK DATA" in seen
                throw(ArgumentError("unexpected Touchstone [$key] after [Network Data]"))
            end
            key in ("NETWORK DATA","NOISE DATA","END","BEGIN INFORMATION","END INFORMATION") &&
                !isempty(value) && throw(ArgumentError("unexpected text after Touchstone [$key]"))
            push!(seen,key)
            if key=="VERSION"
                value in ("2.0","2.1") || throw(ArgumentError("unsupported Touchstone version"))
                version=_network_float(value)
                state=:header
            elseif key=="NUMBER OF PORTS"
                count=_file_integer(value); count>0 || throw(ArgumentError("invalid port count"))
                n in (0,count) || throw(ArgumentError("Touchstone port count disagrees with filename/nports"))
                n=count;_touchstone_minimum_workspace(n,max_bytes);state=:header
            elseif key=="NUMBER OF FREQUENCIES"
                nf=_file_integer(value); nf>0 || throw(ArgumentError("invalid frequency count")); state=:header
            elseif key=="NUMBER OF NOISE FREQUENCIES"
                nnf=_file_integer(value); nnf>0 || throw(ArgumentError("invalid noise count")); state=:header
            elseif key=="REFERENCE"
                _touchstone_append_numbers!(refs,value,length(payload)+length(noise)+length(termination_values)+length(options),max_bytes)
                state=:reference
            elseif key=="MATRIX FORMAT"
                matrix_format=uppercase(value)
                matrix_format in ("FULL","LOWER","UPPER") || throw(ArgumentError("invalid matrix format"))
                state=:header
            elseif key=="TWO-PORT DATA ORDER"
                order=uppercase(value); order in ("21_12","12_21") || throw(ArgumentError("invalid two-port order")); state=:header
            elseif key=="MIXED-MODE ORDER"
                append!(mixed,split(value)); state=:mixed
            elseif key=="NETWORK DATA"
                state=:network
            elseif key=="NOISE DATA"
                state=:noise
            elseif key=="BEGIN INFORMATION"
                state=:information
            elseif key=="END INFORMATION"
                state==:information || throw(ArgumentError("unmatched information block")); state=:header
            elseif key=="END"
                ended=true
            else
                throw(ArgumentError("unsupported Touchstone keyword [$key]"))
            end
            continue
        end
        state==:information && continue
        if state==:mixed
            append!(mixed,split(text)); continue
        end
        # Legacy two-port noise has no keyword. Its first frequency
        # restarts at or below the final network frequency (IBIS §Noise
        # Parameter Data). Check the five-field record at a sample boundary.
        if version<2 && n==2 && state==:network && !isempty(payload) &&
                length(payload)%9==0 && _network_float(first(eachsplit(text)))<=payload[end-8] &&
                Base.count(_->true,eachsplit(text))==5
            state=:noise
        end
        if state==:noise
            Base.count(_->true,eachsplit(text))==5 || throw(ArgumentError("invalid Touchstone noise record"))
        end
        target=state==:reference ? refs : state==:network ? payload : state==:noise ? noise : nothing
        target===nothing && throw(ArgumentError("unexpected numeric data before [Network Data]"))
        owned=_checked_payload_sum("Touchstone numeric input",length(payload),length(refs),length(noise),length(termination_values),length(options))
        filled=length(target)
        _touchstone_append_numbers!(target,text,owned-length(target),max_bytes)
        if version<2 && state==:network && n>0
            # A version 1 record starts on a new line with its frequency, and
            # lines keep number pairs together: only its first line has an odd
            # count. Data of another port count breaks this rule.
            record=1+2n^2;width=length(payload)-filled
            isodd(width)==iszero(filled%record) && filled%record+width<=record || throw(ArgumentError(
                "line $line_no does not fit the records of $n-port Touchstone data"))
        end
    end
    end
    termination_continued && throw(ArgumentError("unfinished Sonnet termination continuation"))
    option_seen && n>0 || throw(ArgumentError("Touchstone needs an option line and a known port count"))
    if version>=2
        all(k -> k in seen,("NUMBER OF PORTS","NUMBER OF FREQUENCIES","NETWORK DATA","END")) ||
            throw(ArgumentError("incomplete Touchstone version 2 header"))
        (n==2)==("TWO-PORT DATA ORDER" in seen) || throw(ArgumentError(
            "Touchstone [Two-Port Data Order] is required for two ports only"))
        length(options)==1 || throw(ArgumentError("version 2 per-port references require [Reference]"))
        "MIXED-MODE ORDER" in seen && isempty(mixed) && throw(ArgumentError(
            "Touchstone [Mixed-Mode Order] needs one descriptor per port"))
        ("NOISE DATA" in seen)==(nnf!==nothing) || throw(ArgumentError(
            "Touchstone [Noise Data] requires a matching [Number of Noise Frequencies]"))
    elseif !isempty(seen)
        throw(ArgumentError("Touchstone keywords require [Version] 2.0 or 2.1"))
    end
    kind in ("H","G") && n!=2 && throw(ArgumentError("H/G data needs two ports"))
    "REFERENCE" in seen && isempty(refs) && throw(ArgumentError(
        "Touchstone [Reference] must contain one resistance per port"))
    refs=isempty(refs) ? (length(options)==1 ? fill(only(options),n) : options) : refs
    refs=_planar_reference_values(refs,n)
    all(isreal,refs) || throw(ArgumentError("standard Touchstone references must be real"))
    refs=real.(refs)
    if termination_kind!==nothing
        kind=="S" && isempty(mixed) || throw(ArgumentError("Sonnet termination extensions require single-ended S data"))
        length(termination_values)==(termination_kind=="TERM" ? 2n : 4n) ||
            throw(ArgumentError("Sonnet termination record must contain all port references"))
    end
    count=matrix_format=="FULL" ? _checked_array_payload_bytes(UInt8,n,n) :
        Int(BigInt(n)*(BigInt(n)+1)÷2)
    stride=_checked_payload_sum("Touchstone record",1,2BigInt(count))
    !isempty(payload) && length(payload)%stride==0 || throw(ArgumentError("incomplete Touchstone network record"))
    samples=length(payload)÷stride
    nf===nothing || samples==nf || throw(ArgumentError("Touchstone frequency count mismatch"))
    version<2 && !isempty(noise) && (nnf=length(noise)÷5)
    if !isempty(noise) || nnf!==nothing
        n==2 && nnf!==nothing && length(noise)÷5==nnf && length(noise)%5==0 ||
            throw(ArgumentError("invalid Touchstone noise block"))
        noise[1]<=payload[end-stride+1] || throw(ArgumentError("noise starts beyond the network frequencies"))
        all(k -> noise[5k-4]>=0 && (k==1 || noise[5k-4]>noise[5k-9]),1:nnf) ||
            throw(ArgumentError("invalid noise frequencies"))
    end
    bytes=_checked_payload_sum("Touchstone workspace",
        _checked_array_payload_bytes(Float64,length(payload)+length(noise)+samples),
        _checked_array_payload_bytes(ComplexF64,samples+8,n,n),
        _checked_array_payload_bytes(ComplexF64,3samples+3,n),
        _checked_array_payload_bytes(Float64,length(termination_values)))
    _enforce_payload_limit(bytes,max_bytes,"Touchstone workspace","max_bytes")
    transforms=isempty(mixed) ? nothing : _touchstone_mixed_transforms(mixed,n,refs)
    !isempty(mixed) && !(kind in ("S","Y","Z")) && throw(ArgumentError("mixed-mode data supports only S/Y/Z"))
    frequencies=Vector{Float64}(undef,samples); matrices=Vector{Matrix{ComplexF64}}(undef,samples)
    reference_series=termination_kind=="FTERM" ? Vector{Vector{ComplexF64}}(undef,samples) : nothing
    term_refs=termination_kind=="TERM" ? _planar_reference_values(
        [complex(termination_values[2p-1],termination_values[2p]) for p in 1:n],n) : nothing
    term_models=termination_kind=="FTERM" ? [PlanarPortImpedance(
        r=termination_values[4p-3],x=termination_values[4p-2],l=termination_values[4p-1],
        c=termination_values[4p],topology=:parallel) for p in 1:n] : nothing
    for k in 1:samples
        offset=(k-1)*stride; frequencies[k]=scale*payload[offset+1]
        reference_series===nothing || (reference_series[k]=_planar_reference_values(term_models,n;freq=frequencies[k]))
        M=zeros(ComplexF64,n,n); index=offset+2
        positions=matrix_format=="FULL" && n==2 && order=="21_12" ?
            ((p,q) for q in 1:n for p in 1:n) :
            ((p,q) for p in 1:n for q in 1:n if matrix_format=="FULL" ||
                (matrix_format=="LOWER" ? q<=p : q>=p))
        for (p,q) in positions
            a,b=payload[index],payload[index+1]; index+=2
            value=format=="RI" ? complex(a,b) : _touchstone_polar(a,b,format)
            isfinite(value) || throw(ArgumentError("nonfinite converted Touchstone value"))
            M[p,q]=value
            matrix_format=="FULL" || (M[q,p]=value)
        end
        if transforms!==nothing
            U,P,Q=transforms
            M=kind=="S" ? transpose(U)*M*U : kind=="Y" ? Q\(M*P) : P\(M*Q)
        end
        matrices[k]=_touchstone_to_s(M,kind,refs,version,Int(max_bytes)-bytes)
    end
    # Arrays are already owned: avoid a second complete databank copy.
    stored_refs=term_refs===nothing ? (reference_series===nothing ? refs : first(reference_series)) : term_refs
    return _owned_network_data(frequencies,matrices,stored_refs;reference_series)
end

function _owned_network_data(freqs,series,refs;reference_series=nothing)
    return PlanarNetworkData(freqs,series,refs,["p$i" for i in eachindex(refs)],Val(:owned);reference_series)
end

function _network_fixed_real_export(data::PlanarNetworkData,z0,max_bytes)
    n=_network_data_validate(data)
    refs=_planar_reference_values(z0===nothing ? real.(data.z0) : z0,n)
    all(isreal,refs) || throw(ArgumentError("file exports require fixed real positive output references"))
    _enforce_payload_limit(_network_export_storage_bytes(n),max_bytes,
        "network file conversion","max_bytes")
    # Validate conversions before opening a destination. Do not retain a
    # second complete databank: export recomputes only changed wave bases.
    for k in eachindex(data.frequencies);_network_export_sample(data,k,refs,max_bytes);end
    return real.(refs)
end

_network_export_storage_bytes(n)=_checked_payload_sum("network file conversion",
    _checked_array_payload_bytes(ComplexF64,8,n,n),_checked_array_payload_bytes(ComplexF64,6,n))

function _network_data_for_export(freqs,series;max_bytes,z0=nothing,kw...)
    n=_network_series_validate(freqs,series);reserve=_network_export_storage_bytes(n)
    _enforce_payload_limit(reserve,max_bytes,"network file conversion","max_bytes")
    remaining=Int(BigInt(_validated_resource_limit("max_bytes",max_bytes))-reserve)
    data=PlanarNetworkData(freqs,series;z0,max_bytes=remaining,kw...)
    return data,Int(max_bytes)-_network_databank_bytes(n,length(freqs))
end
function _network_export_sample(data,k,refs,max_bytes)
    source=data.reference_series===nothing ? data.z0 : data.reference_series[k]
    return source==refs ? data.s[k] : _network_renormalize_s(data.s[k],source,refs,max_bytes)
end

_network_touchstone_version(version)=version in ("1.0","1.1","2.0","2.1") ? version :
    throw(ArgumentError("Touchstone output version must be 1.0, 1.1, 2.0 or 2.1"))

"""Write a complete Touchstone RI databank. `version=\"2.1\"` is the
default; `\"1.0\"`, `\"1.1\"` and `\"2.0\"` select their standard syntax.
Version 1.0 requires the same real reference at every port; use `z0` to
request a common output basis. Version 1.1 and version 2 retain per-port
real references. Complex or frequency-dependent input references are converted
to one fixed real basis, defaulting to `real.(data.z0)`; `z0` overrides it.
All data is validated before opening `path`. Numeric values
are written with round-trip precision. Noise data is not synthesized."""
function planar_write_touchstone(path::AbstractString,data::PlanarNetworkData;
        z0=nothing,version::AbstractString="2.1",max_bytes::Integer=_default_max_dense_payload_bytes())
    _network_touchstone_version(version)
    n=_network_series_validate(data.frequencies,data.s)
    refs=_network_fixed_real_export(data,z0,max_bytes)
    version=="1.0" && !all(==(refs[1]),refs) && throw(ArgumentError(
        "Touchstone 1.0 output requires a common reference; supply z0 or use version 1.1/2"))
    legacy=startswith(version,"1.")
    open(path,"w") do io
        println(io,"! DiffMoM network databank")
        if legacy
            println(io,"# Hz S RI R ",version=="1.0" ? string(refs[1]) : join(refs," "))
        else
            println(io,"[Version] ",version,"\n# Hz S RI R 50")
            println(io,"[Number of Ports] ",n)
            n==2 && println(io,"[Two-Port Data Order] 12_21")
            println(io,"[Number of Frequencies] ",length(data.frequencies))
            println(io,"[Reference] ",join(refs," "))
            println(io,"[Matrix Format] Full\n[Network Data]")
        end
        for (k,f) in enumerate(data.frequencies)
            S=_network_export_sample(data,k,refs,max_bytes)
            print(io,f)
            if legacy && n==2
                for q in 1:n,p in 1:n
                    print(io," ",real(S[p,q])," ",imag(S[p,q]))
                end
                println(io)
            elseif legacy && n>=3
                # Legacy files start each matrix row on a new line and
                # allow at most four complex pairs on any physical line.
                for p in 1:n
                    for q in 1:n
                        q>1 && (q-1)%4==0 && println(io)
                        print(io," ",real(S[p,q])," ",imag(S[p,q]))
                    end
                    println(io)
                end
            else
                for p in 1:n,q in 1:n
                    print(io," ",real(S[p,q])," ",imag(S[p,q]))
                end
                println(io)
            end
        end
        legacy || println(io,"[End]")
    end
    return path
end

function planar_write_touchstone(path::AbstractString,freqs::AbstractVector,series::AbstractVector;
        z0=nothing,output_z0=nothing,version::AbstractString="2.1",
        max_bytes::Integer=_default_max_dense_payload_bytes(),kw...)
    _network_touchstone_version(version)
    data,reserve=_network_data_for_export(freqs,series;z0,max_bytes,kw...)
    return planar_write_touchstone(path,data;z0=output_z0,version,max_bytes=reserve)
end
