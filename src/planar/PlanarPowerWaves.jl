# A finite Float64 product is an integer multiple of the squared least
# subnormal. Two such real terms form each complex-dot coordinate.
# The full lattice span and term count therefore retain the exact sum.
function _planar_terminal_product_precision(n::Integer)
    n>=0 || throw(ArgumentError("terminal term count must be nonnegative"))
    span=exponent(floatmax(Float64))+1-exponent(nextfloat(0.0))
    2span+ndigits(max(2BigInt(n),1);base=2)
end

_planar_terminal_current(Y,v;max_bytes,retained_bytes)=Y*v
function _planar_terminal_current(Y::AbstractMatrix{T},v::AbstractVector{ComplexF64};
        max_bytes,retained_bytes) where {T<:Union{Float16,Float32,Float64,ComplexF16,ComplexF32,ComplexF64}}
    current=Y*v
    all(isfinite,current) && return current
    bits=_planar_terminal_product_precision(size(Y,2))
    budget=max_bytes===nothing ? _default_max_dense_payload_bytes() : max_bytes
    # Two accumulators, two operands and one product are the five live
    # owned scalar roles. The existing current buffer is reused.
    _enforce_payload_limit(_checked_payload_sum("terminal current recovery",retained_bytes,
        _checked_array_payload_bytes(UInt8,_planar_wide_scalar_payload(bits),5)),
        budget,"terminal current recovery","max_bytes")
    re,im,left,right,product=ntuple(_->BigFloat(0.;precision=bits),5)
    for p in axes(Y,1)
        isfinite(current[p]) && continue
        _planar_wide_set!(re,0.0);_planar_wide_set!(im,0.0)
        for q in axes(Y,2)
            _planar_wide_set!(left,Float64(real(Y[p,q])));_planar_wide_set!(right,real(v[q]))
            _planar_wide_mul!(product,left,right);_planar_wide_add!(re,re,product)
            _planar_wide_set!(left,Float64(imag(Y[p,q])));_planar_wide_set!(right,imag(v[q]))
            _planar_wide_mul!(product,left,right);_planar_wide_sub!(re,re,product)
            _planar_wide_set!(left,Float64(real(Y[p,q])));_planar_wide_set!(right,imag(v[q]))
            _planar_wide_mul!(product,left,right);_planar_wide_add!(im,im,product)
            _planar_wide_set!(left,Float64(imag(Y[p,q])));_planar_wide_set!(right,real(v[q]))
            _planar_wide_mul!(product,left,right);_planar_wide_add!(im,im,product)
        end
        current[p]=complex(Float64(re),Float64(im))
    end
    current
end

# Every finite Float64 is an integer multiple of the least subnormal.
# Two-factor products span twice that lattice-to-maximum exponent range;
# a complex real dot has two scalar terms per coordinate. These bits
# retain every product and sum exactly, including overflow cancellation.
_planar_power_product_precision(n::Integer)=_planar_terminal_product_precision(n)

function _planar_accepted_power(v,i;max_bytes,retained_bytes)
    power=.5real(dot(v,i))
    magnitude=0.0;has_real_product=false
    for p in eachindex(v,i)
        for component in (real,imag)
            left,right=component(v[p]),component(i[p])
            has_real_product |= !iszero(left) && !iszero(right)
            magnitude+=abs(left*right)
        end
    end
    # Real and imaginary coordinates contribute two real products per port.
    # A finite BLAS dot can still lose the entire net accepted power when
    # entering and leaving powers nearly cancel. Exact reactive/zero drives
    # with no real-coordinate products need no wider workspace.
    has_real_product || return 0.0
    bound=_ieee_product_error_factor(Float64,2,length(v))*magnitude
    isfinite(power) && isfinite(bound) && abs(power)>=floatmin(Float64) &&
        magnitude>=floatmin(Float64) && abs(power)>bound && return power
    bits=_planar_power_product_precision(length(v))
    # Exactly four owned scalar roles: accumulator, two operands, product.
    _enforce_payload_limit(_checked_payload_sum("accepted power recovery",retained_bytes,
        _checked_array_payload_bytes(UInt8,_planar_wide_scalar_payload(bits),4)),
        max_bytes,"accepted power recovery","max_bytes")
    total,left,right,product=ntuple(_->BigFloat(0.;precision=bits),4)
    for p in eachindex(v,i)
        for component in (real,imag)
            _planar_wide_set!(left,component(v[p]))
            _planar_wide_set!(right,component(i[p]))
            _planar_wide_mul!(product,left,right)
            _planar_wide_add!(total,total,product)
        end
    end
    # Divide before narrowing: the dot may exceed Float64 while power fits.
    _planar_wide_set!(left,2.0)
    _planar_wide_div!(total,total,left)
    Float64(total)
end

export PlanarPortImpedance, planar_power_waves, planar_wave_voltages, planar_s_to_y

# Excitations are stored before voltage/current transfers can amplify them.
# Reject conversion loss rather than silently changing a nonzero drive to zero.
@inline function _planar_stored_phasor(value::Number)
    stored=ComplexF64(value)
    isfinite(stored) && (iszero(real(value)) || !iszero(real(stored))) &&
        (iszero(imag(value)) || !iszero(imag(stored))) || throw(ArgumentError(
            "phasors must fit finite ComplexF64 values and preserve nonzero components"))
    return stored
end

function _planar_stored_phasors(values::AbstractVector)
    stored=Vector{ComplexF64}(undef,length(values))
    for (i,value) in enumerate(values)
        stored[i]=_planar_stored_phasor(value)
    end
    return stored
end

function _planar_reference_number(value)
    value isa Number && isfinite(value) && real(value)>0 || throw(ArgumentError(
        "power-wave reference impedances must be finite with positive real part"))
    stored=ComplexF64(value)
    isfinite(stored) && real(stored)>0 || throw(ArgumentError(
        "power-wave reference impedances must remain finite with positive real part in ComplexF64"))
    return stored
end

function _planar_reference_values(z0,n::Integer;freq=nothing)
    n>0 || throw(ArgumentError("power waves require at least one port"))
    if z0 isa Number
        return fill(_planar_reference_number(z0),n)
    elseif z0 isa AbstractVector || z0 isa Tuple
        length(z0)==n || throw(DimensionMismatch("reference impedances must match the port count"))
        return ComplexF64[_planar_reference_number(z isa Number ? z :
            _planar_reference_provider_value(z,freq)) for z in z0]
    else
        evaluated=_planar_reference_provider_value(z0,freq)
        evaluated isa Number || evaluated isa AbstractVector || evaluated isa Tuple ||
            throw(ArgumentError("reference provider must return a number or per-port vector"))
        return _planar_reference_values(evaluated,n;freq)
    end
end

function _planar_reference_provider_value(provider,freq)
    freq===nothing && throw(ArgumentError("frequency-dependent references require freq"))
    freq isa Real && isfinite(freq) && freq>=0 || throw(ArgumentError(
        "reference provider frequency must be finite and nonnegative"))
    applicable(provider,freq) || throw(ArgumentError("reference provider must accept frequency in Hz"))
    return provider(freq)
end

function _planar_store_references(z0,n::Integer)
    if z0 isa Number || ((z0 isa AbstractVector || z0 isa Tuple) && all(z->z isa Number,z0))
        return _planar_reference_values(z0,n)
    elseif z0 isa AbstractVector || z0 isa Tuple
        length(z0)==n || throw(DimensionMismatch("reference impedances must match the port count"))
        for z in z0
            z isa Number ? _planar_reference_number(z) : applicable(z,1.) ||
                throw(ArgumentError("reference providers must accept frequency in Hz"))
        end
        return collect(z0)
    end
    applicable(z0,1.) || throw(ArgumentError("reference providers must accept frequency in Hz"))
    return z0
end

function _planar_store_reference(z0)
    z0 isa Number && return _planar_reference_number(z0)
    applicable(z0,1.) || throw(ArgumentError("reference provider must accept frequency in Hz"))
    return z0
end

"""Reference impedance with SI units. `topology=:series` gives
`R+jX+jωL+1/(jωC)`. `topology=:parallel` places the capacitor across
`R+jX+jωL`, matching the native Sonnet port circuit.
Each keyword may be a real number or a frequency [Hz] provider. `r` is
positive; `x,l,c` may have either sign because they define a reference,
rather than a physical passive load. `c=0`
omits the capacitor. A nonzero series capacitor at DC has an infinite
reference for the series topology and rejects explicitly. Call the object with frequency to
evaluate its impedance; use it directly as a port's `z0` provider."""
struct PlanarPortImpedance{R,X,L,C}
    r::R
    x::X
    l::L
    c::C
    topology::Symbol
end

function _planar_reference_parameter(value,label;positive=false,nonnegative=false)
    value isa Real && isfinite(value) && (!positive || value>0) &&
        (!nonnegative || value>=0) || throw(ArgumentError("invalid reference $label"))
    stored=Float64(value)
    isfinite(stored) && (!positive || stored>0) && (iszero(value) || !iszero(stored)) || throw(ArgumentError(
        "reference $label must remain finite in Float64"))
    return stored
end

function PlanarPortImpedance(;r=50.,x=0.,l=0.,c=0.,topology::Symbol=:series)
    topology in (:series,:parallel) || throw(ArgumentError("reference topology must be :series or :parallel"))
    for (value,label,positive,nonnegative) in ((r,"resistance",true,false),
            (x,"reactance",false,false),(l,"inductance",false,false),(c,"capacitance",false,false))
        value isa Number ? _planar_reference_parameter(value,label;positive,nonnegative) :
            applicable(value,1.) || throw(ArgumentError("reference $label provider must accept frequency in Hz"))
    end
    return PlanarPortImpedance(r,x,l,c,topology)
end
PlanarPortImpedance(r,x,l,c)=PlanarPortImpedance(;r,x,l,c)

function _planar_reference_omega_product(f,value)
    (iszero(f) || iszero(value)) && return 0.
    fm,fe=frexp(f);vm,ve=frexp(value)
    return ldexp((2pi*fm)*vm,fe+ve)
end

function (z::PlanarPortImpedance)(freq::Real)
    isfinite(freq) && freq>=0 || throw(ArgumentError("reference frequency must be finite and nonnegative"))
    freq=_planar_reference_parameter(freq,"frequency")
    evaluate(value)=value isa Number ? value : value(freq)
    r=_planar_reference_parameter(evaluate(z.r),"resistance";positive=true)
    x=_planar_reference_parameter(evaluate(z.x),"reactance")
    l=_planar_reference_parameter(evaluate(z.l),"inductance")
    c=_planar_reference_parameter(evaluate(z.c),"capacitance")
    z.topology in (:series,:parallel) || throw(ArgumentError("invalid reference topology"))
    z.topology===:series && iszero(freq) && !iszero(c) && throw(ArgumentError(
        "nonzero series capacitance has an infinite power-wave reference at DC"))
    base=complex(r,x+_planar_reference_omega_product(freq,l))
    return _planar_reference_number(iszero(c) || (z.topology===:parallel && iszero(freq)) ? base : z.topology===:series ?
        base+inv(im*_planar_reference_omega_product(freq,c)) :
        inv(inv(base)+im*_planar_reference_omega_product(freq,c)))
end

# Recover a sum of complex triple products before division by a real
# reference scale. No product of stored binary64 inputs lies below the
# cube of the least subnormal. Four real terms per coordinate, plus
# the number of terms in the sum, determine the exact accumulator width.
@noinline function _planar_wide_wave(terms,divisor,max_bytes,retained)
    span=exponent(floatmax(Float64))+1-exponent(nextfloat(0.))
    bits=3span+ndigits(4BigInt(length(terms));base=2)
    budget=max_bytes===nothing ? _default_max_dense_payload_bytes() : max_bytes
    _enforce_payload_limit(_checked_payload_sum("wave scalar recovery",retained,
        _checked_array_payload_bytes(UInt8,_planar_wide_scalar_payload(bits),4)),
        budget,"wave scalar recovery","max_bytes")
    re,im,product,factor=ntuple(_->BigFloat(0.;precision=bits),4)
    for (a,b,c) in terms
        ar,ai=reim(a);br,bi=reim(b);cr,ci=reim(c)
        for (x,y,z,result) in ((ar,br,cr,re),(-ai,bi,cr,re),(-ar,bi,ci,re),(-ai,br,ci,re),
                (ar,br,ci,im),(-ai,bi,ci,im),(ar,bi,cr,im),(ai,br,cr,im))
            (iszero(x)||iszero(y)||iszero(z)) && continue
            _planar_wide_set!(product,x)
            _planar_wide_set!(factor,y);_planar_wide_mul!(product,product,factor)
            _planar_wide_set!(factor,z);_planar_wide_mul!(product,product,factor)
            _planar_wide_add!(result,result,product)
        end
    end
    _planar_wide_set!(factor,divisor)
    _planar_wide_div!(re,re,factor);_planar_wide_div!(im,im,factor)
    return complex(Float64(re,RoundNearest),Float64(im,RoundNearest))
end

@inline _planar_wave_peak(x)=max(abs(real(x)),abs(imag(x)))

# A fused product can have twice the binary64 significand width. In the
# bottom binades its residual may round to zero before division by 2√R.
@inline function _planar_wave_residual_lost(v,t)
    return _planar_metal_subnormal(t) || (iszero(t) && !iszero(v) &&
        abs(v)<ldexp(floatmin(Float64),precision(Float64)+1))
end

@inline function _planar_wave_scalar(v,i,z,divisor,max_bytes,retained)
    product=z*i
    # Retain the product residual at a real-reference match.
    numerator=isreal(z) ? complex(fma(real(z),real(i),real(v)),
        fma(real(z),imag(i),imag(v))) : v+product
    if !isfinite(numerator) || _planar_metal_product_lost(z,i) ||
            (isreal(z) ?
             (_planar_wave_residual_lost(real(v),real(numerator)) ||
              _planar_wave_residual_lost(imag(v),imag(numerator))) :
             (_scaled_sum_requires_exact(v,product,numerator) ||
              _planar_wave_peak(numerator)<_planar_wave_peak(product)/64))
        unit=one(ComplexF64)
        return _planar_wide_wave(((v,unit,unit),(z,i,unit)),divisor,max_bytes,retained)
    end
    return numerator/divisor
end

@noinline function _planar_wide_wave_voltage(matrix,incident,p,z,r,max_bytes,retained)
    # The real-reference formula has a single common root multiplier.
    factor,divisor=isreal(z) ? (complex(r),1.) : (z,r)
    unit=one(ComplexF64)
    terms=(q==0 ? (conj(factor),incident[p],unit) : (factor,matrix[p,q],incident[q])
        for q in 0:length(incident))
    return _planar_wide_wave(terms,divisor,max_bytes,retained)
end

# A rounded reflected wave can equal the incident wave even when the
# current is nonzero. Test cancellation against the inputs to the dot
# product. A loss of six bits can amplify a few ulps beyond the 3e-14
# wave tolerance. Only rows that fail the global screen need inspection.
@noinline function _planar_wave_row_lost(matrix,incident,p,b,z,r,v,near_open)
    peak=max(_planar_wave_peak(incident[p]),_planar_wave_peak(b))
    coupled=false
    for q in eachindex(incident)
        s=matrix[p,q];a=incident[q]
        (iszero(s) || iszero(a)) && continue
        coupled |= q!=p
        peak=max(peak,_planar_wave_peak(s)*_planar_wave_peak(a))
    end
    if !coupled
        # Certify a structural zero, open or real-reference short.
        iszero(incident[p]) && return false
        matrix[p,p]==1 && return false
        isreal(z) && matrix[p,p]==-1 && return false
    end
    return near_open || _planar_wave_peak(v)*r <= (_planar_wave_peak(z)/64)*peak
end

function _planar_wave_voltage(S::AbstractMatrix,a::AbstractVector,refs;
        max_bytes=nothing,retained=0)
    n=length(a)
    size(S)==(n,n) && all(isfinite,a) || throw(ArgumentError(
        "power-wave voltage needs finite matching S and incident waves"))
    z=_planar_reference_values(refs,n);r=_planar_reference_roots(z)
    matrix=eltype(S)===ComplexF64 ? S : Matrix{ComplexF64}(S)
    # Stored incident waves are read-only; reflected and output voltages
    # use separate buffers. Wider storage still needs checked conversion.
    incident=a isa AbstractVector{ComplexF64} ? a : _planar_stored_phasors(a)
    smax=maximum(_planar_wave_peak,matrix)
    amax=maximum(_planar_wave_peak,incident)
    isfinite(smax) && isfinite(amax) || throw(ArgumentError("power-wave data must fit finite ComplexF64 values"))
    bound=smax*amax
    dot_error=_ieee_product_error_factor(Float64,2,n)
    reflected=matrix*incident;value=Vector{ComplexF64}(undef,n)
    for p in 1:n
        ap,bp=incident[p],reflected[p]
        v=isreal(z[p]) || ap==bp ? r[p]*(ap+bp) : (conj(z[p])*ap+z[p]*bp)/r[p]
        peak=max(bound,_planar_wave_peak(ap),_planar_wave_peak(bp))
        # Coherent terms can accumulate enough error to swamp a near-zero
        # current even when the reactance is only moderately large.
        near_open=abs(imag(z[p]))>real(z[p]) && !iszero(ap) &&
            _planar_wave_peak(ap-bp)<=dot_error*_planar_wave_peak(ap)
        if !isfinite(v) || _planar_metal_subnormal(bp) ||
                (_ieee_dense_extreme_factor(z[p],Float64) &&
                 (_planar_metal_product_lost(z[p],ap) || _planar_metal_product_lost(z[p],bp))) ||
                ((near_open || _planar_wave_peak(v)*r[p] <= (_planar_wave_peak(z[p])/64)*peak) &&
                 _planar_wave_row_lost(matrix,incident,p,bp,z[p],r[p],v,near_open))
            v=_planar_wide_wave_voltage(matrix,incident,p,z[p],r[p],max_bytes,retained)
        end
        value[p]=v
    end
    all(isfinite,value) || throw(ArgumentError("power-wave voltages are nonfinite"))
    return value
end

# Physical terminal excitation from retained admittance. S can round to an
# exact short while the admittance still carries a finite voltage/current.
function _planar_wave_voltage_admittance(Y::AbstractMatrix,a::AbstractVector,refs)
    n=length(a)
    n>0 && size(Y)==(n,n) && all(isfinite,Y) && all(isfinite,a) ||
        throw(ArgumentError("admittance excitation needs finite matching ports and incident waves"))
    z=if refs isa AbstractVector{ComplexF64}
        length(refs)==n || throw(DimensionMismatch("reference impedances must match the port count"))
        all(ref->isfinite(ref) && real(ref)>0,refs) ||
            throw(ArgumentError("power-wave references must be finite with positive real part"))
        refs
    else
        _planar_reference_values(refs,n)
    end
    r=_planar_reference_roots(z)
    # Stored ComplexF64 incident waves are read-only here; the solution
    # has its own buffer. Wider inputs still use checked conversion.
    incident=a isa AbstractVector{ComplexF64} ? a : _planar_stored_phasors(a)
    K=Matrix{ComplexF64}(undef,n,n);value=Vector{ComplexF64}(undef,n)
    for p in 1:n
        scale=0.0
        for q in 1:n
            entry=z[p]*Y[p,q]+(p==q)
            K[p,q]=entry
            isfinite(K[p,q]) || throw(ArgumentError("admittance voltage coefficients exceed finite ComplexF64 values"))
            scale=max(scale,abs(real(K[p,q])),abs(imag(K[p,q])))
        end
        iszero(scale) && throw(ArgumentError("admittance voltage system is singular"))
        for q in 1:n;K[p,q]/=scale;end
        # Scale the physical RHS with binary exponents before rounding.
        # Dividing first could erase a small RHS that a large wave amplifies.
        rm,re=frexp(r[p]);sm,se=frexp(scale)
        am,ae=frexp(real(incident[p]));bm,be=frexp(imag(incident[p]))
        value[p]=complex(ldexp(2rm*am/sm,re+ae-se),ldexp(2rm*bm/sm,re+be-se))
    end
    all(isfinite,value) || throw(ArgumentError("admittance incident RHS is nonfinite"))
    factor=lu!(K;check=false)
    issuccess(factor) || throw(ArgumentError("admittance voltage system is singular"))
    ldiv!(factor,value)
    all(isfinite,value) || throw(ArgumentError("admittance terminal voltages are nonfinite"))
    return value
end

# Positive magnitude arithmetic rounds outward by one adjacent stored
# value, so a computed magnitude cannot underestimate its exact inputs.
@inline _planar_wave_upper_add(a,b)=iszero(a) && iszero(b) ? 0.0 : nextfloat(a+b)
@inline _planar_wave_upper_mul(a,b)=iszero(a) || iszero(b) ? 0.0 : nextfloat(a*b)
@inline _planar_wave_magnitude(z)=_planar_wave_upper_add(abs(real(z)),abs(imag(z)))

# Existing Kurokawa incident-wave accuracy requirement, independently
# enforced in test_planar_power_waves.jl. This is an integration acceptance
# target, not a universal forward-error bound for conditioned voltage solves.
const _PLANAR_POWER_WAVE_RTOL=3e-14

function _planar_wave_boundary_consistent(Y,v,a,refs)
    n=length(a)
    current=Y*v
    # A complex dot coordinate has a gamma_(2n) bound. The subsequent
    # complex product contributes two rounding steps, voltage addition one,
    # square root one, RHS product one, and residual subtraction one.
    # gamma_k=k*u/(1-k*u), with IEEE nearest-rounding unit u=eps/2.
    operations=2n+2+1+1+1+1
    unit=eps(Float64)/2
    factor=operations*unit
    factor<1 || return false
    gamma=nextfloat(factor/(1-factor))
    tiny=nextfloat(0.0)
    for p in 1:n
        lhs=v[p]+refs[p]*current[p]
        rhs=2sqrt(real(refs[p]))*a[p]
        all(isfinite,(lhs,rhs)) || return false
        terms=0.0
        for q in 1:n
            terms=_planar_wave_upper_add(terms,
                _planar_wave_upper_mul(_planar_wave_magnitude(Y[p,q]),_planar_wave_magnitude(v[q])))
        end
        zsize=_planar_wave_magnitude(refs[p])
        magnitude=_planar_wave_upper_add(_planar_wave_upper_add(_planar_wave_magnitude(v[p]),
            _planar_wave_upper_mul(zsize,terms)),_planar_wave_magnitude(rhs))
        # Each dot-coordinate underflow has at most one least-subnormal
        # storage unit; its error is amplified by the following reference
        # product. Account for the remaining scalar operation units too.
        floor=_planar_wave_upper_add(_planar_wave_upper_mul(zsize,
            _planar_wave_upper_mul(2n,tiny)),_planar_wave_upper_mul(2+1+1+1+1,tiny))
        bound=_planar_wave_upper_add(_planar_wave_upper_mul(gamma,magnitude),floor)
        # A stored scattering response already satisfies this physical
        # incident-wave accuracy requirement. A roundoff-only screen can
        # otherwise replace ordinary S arithmetic by a few last bits and
        # amplify coefficient cancellation in its radiation contraction.
        # Preserve the existing operation/underflow bound for zero drives.
        acceptance=_planar_wave_upper_mul(_PLANAR_POWER_WAVE_RTOL,abs(rhs))
        bound=max(bound,acceptance)
        isfinite(bound) && abs(lhs-rhs)<=bound || return false
    end
    return true
end

# Preserve ordinary declared-S arithmetic when its terminal equation is
# consistent at the operation-derived rounding bound. Test consistency
# before forming a retained-Y system: normalized S can be representable
# even when an unnormalized coefficient would overflow. Zero and nonzero
# S quantization both recover through Y when this equation is inconsistent.
function _planar_wave_voltage_retained(Y::AbstractMatrix,S::AbstractMatrix,
        a::AbstractVector,refs)
    declared=_planar_wave_voltage(S,a,refs)
    _planar_wave_boundary_consistent(Y,declared,a,refs) && return declared
    return _planar_wave_voltage_admittance(Y,a,refs)
end

function _planar_incident_admittance(Y::AbstractMatrix,v::AbstractVector,refs;
        max_bytes=nothing,retained_bytes=0)
    n=length(v)
    n>0 && size(Y)==(n,n) && all(isfinite,Y) && all(isfinite,v) ||
        throw(ArgumentError("admittance excitation needs finite matching ports and terminal voltages"))
    z=if refs isa AbstractVector{ComplexF64}
        length(refs)==n || throw(DimensionMismatch("reference impedances must match the port count"))
        all(ref->isfinite(ref) && real(ref)>0,refs) ||
            throw(ArgumentError("power-wave references must be finite with positive real part"))
        refs
    else
        _planar_reference_values(refs,n)
    end
    r=_planar_reference_roots(z)
    voltage=_planar_stored_phasors(v)
    current=_planar_terminal_current(Y,voltage;max_bytes,retained_bytes)
    all(isfinite,current) || throw(ArgumentError("admittance terminal currents are nonfinite"))
    for p in 1:n
        voltage[p]=_planar_wave_scalar(voltage[p],current[p],z[p],2r[p],max_bytes,retained_bytes)
    end
    all(isfinite,voltage) || throw(ArgumentError("admittance incident waves are nonfinite"))
    return voltage
end

function _planar_wave_voltage_matrix(S::AbstractMatrix,refs;max_bytes=nothing,retained=0)
    n=size(S,1)
    n>0 && size(S,2)==n && all(isfinite,S) || throw(ArgumentError(
        "power-wave voltage transfer needs a finite nonempty square S matrix"))
    z=_planar_reference_values(refs,n);r=_planar_reference_roots(z)
    result=Matrix{ComplexF64}(undef,n,n)
    for q in 1:n,p in 1:n
        result[p,q]=iszero(imag(z[p])) ? r[p]*(S[p,q]+(p==q)) :
            _planar_wave_scalar(p==q ? conj(z[p]) : zero(ComplexF64),
                _planar_stored_phasor(S[p,q]),z[p],r[p],max_bytes,retained)
    end
    all(isfinite,result) || throw(ArgumentError("power-wave voltage transfer is nonfinite"))
    return result
end

function _planar_incident_from_voltage(S::AbstractMatrix,v::AbstractVector,refs)
    length(v)==size(S,1) && all(isfinite,v) || throw(ArgumentError(
        "terminal voltages must be finite and match S ports"))
    factor=lu!(_planar_wave_voltage_matrix(S,refs);check=false)
    issuccess(factor) || throw(ArgumentError("terminal voltages do not determine independent incident waves"))
    result=factor\_planar_stored_phasor.(v)
    all(isfinite,result) || throw(ArgumentError("incident waves are nonfinite"))
    return result
end

"""Kurokawa incident/reflected power waves for physical peak-phasor
terminal `voltages,currents` directed into the network. Returns `a,b`
and `accepted_power=.5real(dot(voltages,currents))` [W]. References
may be complex with positive real part. `a=(V+Z I)/(2sqrt(real(Z)))`
and `b=(V-conj(Z) I)/(2sqrt(real(Z)))`; consequently accepted power
equals `.5(sum(abs2,a)-sum(abs2,b))`."""
function planar_power_waves(voltages::AbstractVector,currents::AbstractVector;z0=50.,
        freq=nothing,max_bytes::Integer=_default_max_dense_payload_bytes())
    n=length(voltages)
    length(currents)==n && n>0 && all(isfinite,voltages) && all(isfinite,currents) ||
        throw(ArgumentError("power-wave voltages and currents must be finite matching vectors"))
    retained=_checked_array_payload_bytes(ComplexF64,6,n)
    _enforce_payload_limit(retained,max_bytes,"power-wave conversion","max_bytes")
    z=_planar_reference_values(z0,n;freq);r=_planar_reference_roots(z)
    v=_planar_stored_phasors(voltages);i=_planar_stored_phasors(currents)
    all(isfinite,v) && all(isfinite,i) || throw(ArgumentError("power-wave phasors must fit finite ComplexF64 values"))
    a=Vector{ComplexF64}(undef,n);b=similar(a)
    for p in 1:n
        a[p]=_planar_wave_scalar(v[p],i[p],z[p],2r[p],max_bytes,retained)
        b[p]=_planar_wave_scalar(v[p],i[p],-conj(z[p]),2r[p],max_bytes,retained)
    end
    all(isfinite,a) && all(isfinite,b) || throw(ArgumentError("power waves must fit finite ComplexF64 values"))
    power=_planar_accepted_power(v,i;max_bytes,retained_bytes=retained)
    isfinite(power) || throw(ArgumentError("accepted power is nonfinite"))
    return (a,b,accepted_power=power)
end

"""Physical terminal voltages for Kurokawa incident waves `a` and
network scattering matrix `S`: `V=(conj(Z)*a+Z*S*a)/sqrt(real(Z))`.
The references are finite with positive real parts; real references
reduce to `sqrt(Z)*(a+S*a)`."""
function planar_wave_voltages(S::AbstractMatrix,a::AbstractVector;z0=50.,
        freq=nothing,max_bytes::Integer=_default_max_dense_payload_bytes())
    retained=_checked_payload_sum("power-wave voltage workspace",
        _checked_array_payload_bytes(ComplexF64,6,length(a)),
        eltype(S)===ComplexF64 ? 0 : _checked_array_payload_bytes(ComplexF64,size(S)...))
    _enforce_payload_limit(retained,max_bytes,"power-wave voltage conversion","max_bytes")
    return _planar_wave_voltage(S,a,_planar_reference_values(z0,length(a);freq);max_bytes,retained)
end

"""Convert Kurokawa scattering parameters to physical port admittance.
`z0` supplies finite per-port references with positive real parts, which
may be complex. References that depend on the frequency need `freq` [Hz].
Exact shorts/thrus can have singular terminal-voltage
maps and reject; use native S constitutive equations for those networks."""
function planar_s_to_y(S::AbstractMatrix,z0;
        freq=nothing,max_bytes::Integer=_default_max_dense_payload_bytes())
    n=size(S,1)
    n>0 && size(S,2)==n && all(isfinite,S) || throw(ArgumentError(
        "admittance conversion needs a finite nonempty square S matrix"))
    retained=_checked_payload_sum("power-wave admittance conversion",
        _checked_array_payload_bytes(ComplexF64,4,n,n),
        _checked_array_payload_bytes(ComplexF64,3,n))
    _enforce_payload_limit(retained,max_bytes,"power-wave admittance conversion","max_bytes")
    refs=_planar_reference_values(z0,n;freq);roots=_planar_reference_roots(refs)
    voltage=_planar_wave_voltage_matrix(S,refs;max_bytes,retained)
    factor=lu!(voltage;check=false)
    issuccess(factor) || throw(ArgumentError("S has no finite admittance representation"))
    current=Matrix{ComplexF64}(S)
    all(isfinite,current) || throw(ArgumentError("S must fit finite ComplexF64 values"))
    for q in 1:n,p in 1:n;current[p,q]=((p==q)-current[p,q])/roots[p];end
    result=Matrix{ComplexF64}(current/factor)
    all(isfinite,result) || throw(ArgumentError("S admittance conversion is nonfinite"))
    return result
end
