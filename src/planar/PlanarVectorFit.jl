# Real shared-pole vector fitting. Private numerator coefficients are
# eliminated with one QR factorization before fitting the shared poles;
# workspace grows with nports^2, rather than nports^4.

export PlanarRationalModel, planar_fit_rational, planar_rational_eval
export planar_write_spice, planar_rational_passivity
export planar_rational_certificate

"""Stable real admittance model `Y(s)=d+s*e+sum(residues[k]/(s-poles[k]))`.
Complex poles/residues occur in conjugate pairs. `sampled_passive` and
`passivity_margin` describe the checked frequency grid. `globally_passive`
records the positive-real certificate and `passivity_method` identifies
it. `rms_error` and `relative_rms_error` include every change made by the
passivity repair: poles, residues, largest added conductance
`passivity_shift` and `capacitance_adjustment`."""
struct PlanarRationalModel
    poles::Vector{ComplexF64}
    residues::Vector{Matrix{ComplexF64}}
    d::Matrix{Float64}
    e::Matrix{Float64}
    frequencies::Vector{Float64}
    rms_error::Float64
    relative_rms_error::Float64
    sampled_passive::Bool
    globally_passive::Bool
    passivity_method::Symbol
    passivity_margin::Float64
    passivity_shift::Float64
    capacitance_adjustment::Float64
end

# Round an exact integer quotient directly to IEEE Float64. Integer
# division/remainder selects the neighboring lattice point, with exact
# ties to even; caller MPFR precision/rounding never participates.
function _vf_ratio_scratch()
    roles=(:absolute_numerator,:scaled_denominator,:quotient,:remainder,:comparison)
    (buffers=ntuple(_->BigInt(),length(roles)),bits=Ref(0))
end
function _vf_float_ratio(numerator::BigInt,denominator::BigInt,scratch)
    iszero(numerator) && return 0.0
    denominator>0 || throw(ArgumentError("exact response denominator must be positive"))
    nbits=ndigits(numerator;base=2);dbits=ndigits(denominator;base=2)
    smallest=exponent(nextfloat(0.0))
    bits=max(nbits-smallest,dbits)+1 # subnormal scaling and rounding carry
    if bits>scratch.bits[]
        for value in scratch.buffers
            ccall((:__gmpz_realloc2,_vf_gmp_library),Cvoid,(Ref{BigInt},Culong),value,bits)
        end
        scratch.bits[]=bits
    end
    magnitude,scaled_denominator,quotient,remainder,comparison=scratch.buffers
    negative=signbit(numerator)
    _vf_mpz_set!(magnitude,numerator)
    negative && _vf_mpz_neg!(magnitude,magnitude)
    power=nbits-dbits
    if power>=0
        _vf_mpz_set!(comparison,denominator);_vf_mpz_mul_2exp!(comparison,power)
        magnitude<comparison && (power-=1)
    else
        _vf_mpz_set!(comparison,magnitude);_vf_mpz_mul_2exp!(comparison,-power)
        comparison<denominator && (power-=1)
    end
    spacing=max(power-(precision(Float64)-1),smallest)
    _vf_mpz_set!(scaled_denominator,denominator)
    if spacing>=0
        _vf_mpz_mul_2exp!(scaled_denominator,spacing)
    else
        _vf_mpz_mul_2exp!(magnitude,-spacing)
    end
    _vf_mpz_tdiv_qr!(quotient,remainder,magnitude,scaled_denominator)
    _vf_mpz_set!(comparison,remainder);_vf_mpz_mul_2exp!(comparison,1)
    if comparison>scaled_denominator || (comparison==scaled_denominator && isodd(quotient))
        ccall((:__gmpz_add_ui,_vf_gmp_library),Cvoid,(Ref{BigInt},Ref{BigInt},Culong),quotient,quotient,1)
    end
    value=ldexp(Float64(quotient),spacing)
    negative ? -value : value
end
@inline function _vf_complex_ratio(value,scratch)
    real_value,imag_value=real(value),imag(value)
    complex(_vf_float_ratio(numerator(real_value),denominator(real_value),scratch),
        _vf_float_ratio(numerator(imag_value),denominator(imag_value),scratch))
end

@inline function _vf_mpz_divexact!(out,numerator,denominator)
    ccall((:__gmpz_divexact,_vf_gmp_library),Cvoid,
        (Ref{BigInt},Ref{BigInt},Ref{BigInt}),out,numerator,denominator)
    out
end

function _vf_exact_eval_integer_workspace(model,f,s)
    angular=isfinite(s) ? (Float64(real(s)),Float64(imag(s))) : (Float64(f),Float64(2pi))
    scalars=Iterators.flatten((model.d,model.e,model.poles,Iterators.flatten(model.residues),angular))
    denbits=maximum(x->max(_spice_dyadic_denbits(Float64(real(x))),
        _spice_dyadic_denbits(Float64(imag(x)))),scalars;init=0)
    !isfinite(s) && (denbits=max(denbits,_spice_dyadic_denbits(Float64(f))+_spice_dyadic_denbits(Float64(2pi))))
    inputbits=maximum(x->max(iszero(real(x)) ? 0 : exponent(abs(Float64(real(x))))+1+denbits,
        iszero(imag(x)) ? 0 : exponent(abs(Float64(imag(x))))+1+denbits),scalars;init=0)
    inputbits=max(inputbits,denbits)
    coordinate_bits(x)=max(iszero(real(x)) ? 0 : exponent(abs(Float64(real(x))))+1+denbits,
        iszero(imag(x)) ? 0 : exponent(abs(Float64(imag(x))))+1+denbits)
    angularbits=isfinite(s) ? coordinate_bits(s) : sum(coordinate_bits,angular)
    polebits=max(angularbits,maximum(coordinate_bits,model.poles;init=0))+1 # s-p addition carry
    divisorbits=2polebits+1 # squared real/imaginary denominator sum
    terms=length(model.poles)
    commonbits=2BigInt(denbits)+BigInt(terms)*divisorbits+1
    affinebits=max(inputbits+denbits,angularbits+inputbits)+1
    numeratorbits=commonbits+max(affinebits,inputbits+polebits+1)+ndigits(terms+1;base=2)
    # Quantization can shift a numerator to the minimum IEEE subnormal.
    workbits=Int(numeratorbits-exponent(nextfloat(0.))+1)
    smallbits=max(polebits,divisorbits)
    roles=(:angular_real,:angular_imag,:common_divisor,:left_operand,:right_operand,
        :left_product,:right_product,:real_sum,:imag_sum,:ratio_numerator,
        :ratio_divisor,:ratio_quotient,:ratio_remainder,:ratio_comparison)
    # Each pole owns two coordinates, one divisor and one shared weight.
    widebytes=cld(workbits,_vf_gmp_limb_bits)*_vf_gmp_limb_bytes
    smallbytes=cld(smallbits,_vf_gmp_limb_bits)*_vf_gmp_limb_bytes
    payload=_checked_payload_sum("exact rational evaluation workspace",
        _checked_array_payload_bytes(Ptr{Cvoid},4,terms),
        _checked_array_payload_bytes(UInt8,3,terms,sizeof(BigInt)+smallbytes),
        _checked_array_payload_bytes(UInt8,terms+length(roles),sizeof(BigInt)+widebytes),
        _checked_array_payload_bytes(ComplexF64,size(model.d)...),
        _checked_array_payload_bytes(ComplexF64,size(model.d)...))
    return denbits,workbits,smallbits,payload
end

# Shared integer denominator replaces repeated rational reductions. Four
# pole-coordinate/divisor/weight vectors are reused across every port
# entry; fourteen named buffers assemble each entry and round it directly.
function _vf_exact_eval_integer(model,f,s;max_bytes=nothing)
    denbits,bits,smallbits,payload=_vf_exact_eval_integer_workspace(model,f,s)
    limit=max_bytes===nothing ? _default_max_dense_payload_bytes() : max_bytes
    _enforce_payload_limit(payload,limit,"exact rational evaluation workspace","max_bytes")
    roles=(:angular_real,:angular_imag,:common_divisor,:left_operand,:right_operand,
        :left_product,:right_product,:real_sum,:imag_sum,:ratio_numerator,
        :ratio_divisor,:ratio_quotient,:ratio_remainder,:ratio_comparison)
    sr,si,common,left,right,product,other,real_sum,imag_sum,ratio_num,ratio_den,quotient,remainder,comparison=
        ntuple(_->BigInt(;nbits=bits),length(roles))
    scratch=(buffers=(ratio_num,ratio_den,quotient,remainder,comparison),bits=Ref(bits))
    if isfinite(s)
        _vf_set_dyadic!(sr,Float64(real(s)),denbits);_vf_set_dyadic!(si,Float64(imag(s)),denbits)
    else
        _vf_set_dyadic!(left,Float64(2pi),denbits);_vf_set_dyadic!(right,Float64(f),denbits)
        _vf_mpz_mul!(si,left,right);_vf_mpz_fdiv_q_2exp!(si,denbits)
    end
    count=length(model.poles)
    real_poles=Vector{BigInt}(undef,count);imag_poles=similar(real_poles)
    divisors=similar(real_poles);weights=similar(real_poles)
    _vf_mpz_set_ui!(common,1);_vf_mpz_mul_2exp!(common,2denbits)
    for k in eachindex(model.poles)
        zr=BigInt(;nbits=smallbits);zi=BigInt(;nbits=smallbits);divisor=BigInt(;nbits=smallbits)
        _vf_set_dyadic!(left,real(model.poles[k]),denbits);_vf_mpz_sub!(zr,sr,left)
        _vf_set_dyadic!(left,imag(model.poles[k]),denbits);_vf_mpz_sub!(zi,si,left)
        _vf_mpz_mul!(divisor,zr,zr);_vf_mpz_mul!(product,zi,zi);_vf_mpz_add!(divisor,divisor,product)
        iszero(divisor) && return nothing # a true pole retains ordinary Inf/NaN
        _vf_mpz_mul!(common,common,divisor)
        real_poles[k]=zr;imag_poles[k]=zi;divisors[k]=divisor
    end
    for k in eachindex(divisors)
        weights[k]=_vf_mpz_divexact!(BigInt(;nbits=bits),common,divisors[k])
    end
    result=Matrix{ComplexF64}(undef,size(model.d))
    for i in eachindex(result)
        _vf_set_dyadic!(left,model.d[i],denbits);_vf_mpz_mul_2exp!(left,denbits)
        _vf_set_dyadic!(right,model.e[i],denbits)
        _vf_mpz_mul!(real_sum,sr,right);_vf_mpz_add!(real_sum,real_sum,left)
        _vf_mpz_mul!(imag_sum,si,right)
        _vf_mpz_mul!(real_sum,real_sum,common);_vf_mpz_fdiv_q_2exp!(real_sum,2denbits)
        _vf_mpz_mul!(imag_sum,imag_sum,common);_vf_mpz_fdiv_q_2exp!(imag_sum,2denbits)
        for k in eachindex(weights)
            r=model.residues[k][i]
            _vf_set_dyadic!(left,real(r),denbits);_vf_set_dyadic!(right,imag(r),denbits)
            _vf_mpz_mul!(product,left,real_poles[k]);_vf_mpz_mul!(other,right,imag_poles[k]);_vf_mpz_add!(product,product,other)
            _vf_mpz_mul!(product,product,weights[k]);_vf_mpz_add!(real_sum,real_sum,product)
            _vf_mpz_mul!(product,right,real_poles[k]);_vf_mpz_mul!(other,left,imag_poles[k]);_vf_mpz_sub!(product,product,other)
            _vf_mpz_mul!(product,product,weights[k]);_vf_mpz_add!(imag_sum,imag_sum,product)
        end
        result[i]=complex(_vf_float_ratio(real_sum,common,scratch),_vf_float_ratio(imag_sum,common,scratch))
    end
    result
end

# Rare exact fallback for finite coefficients whose angular frequency,
# denominator difference, affine product or partial sum exceeds storage.
# Exact rationals require no selected precision and preserve cancellation.
# Shared pole inverses are computed once; original matrices are borrowed.
function _vf_exact_eval(model,f,s,ordinary;max_bytes=nothing)
    all(isfinite,model.d) && all(isfinite,model.e) && all(isfinite,model.poles) &&
        all(R->all(isfinite,R),model.residues) || return ordinary
    if eltype(ordinary)===ComplexF64 && (isfinite(s) || f isa Union{Float16,Float32,Float64})
        result=_vf_exact_eval_integer(model,f,s;max_bytes)
        return result===nothing ? ordinary : result
    end
    X=Complex{Rational{BigInt}}
    exact_s=isfinite(s) ? X(s) : complex(Rational{BigInt}(0),Rational{BigInt}(2pi)*Rational{BigInt}(f))
    any(p->iszero(exact_s-X(p)),model.poles) && return ordinary
    inverse=[inv(exact_s-X(p)) for p in model.poles]
    T=eltype(ordinary);result=Matrix{T}(undef,size(model.d))
    scratch=T===ComplexF64 ? _vf_ratio_scratch() : nothing
    for i in eachindex(result)
        value=X(model.d[i])+exact_s*X(model.e[i])
        for k in eachindex(inverse)
            value+=X(model.residues[k][i])*inverse[k]
        end
        result[i]=T===ComplexF64 ? _vf_complex_ratio(value,scratch) : T(value)
    end
    result
end

"""Evaluate a real, stable N-port admittance model at frequency [Hz]."""
planar_rational_eval(model::PlanarRationalModel,f::Real)=_vf_rational_eval(model,f)

function _vf_rational_eval(model::PlanarRationalModel,f::Real;max_bytes=nothing)
    isfinite(f) || throw(ArgumentError("model frequency must be finite"))
    max_bytes===nothing || _enforce_payload_limit(
        _checked_array_payload_bytes(ComplexF64,2,size(model.d)...),
        max_bytes,"rational evaluation","max_bytes")
    s=2pi*1im*f
    # Retain the existing MPFR exponent-range contract. An exact integer
    # expansion beyond that boundary can require the full exponent's
    # bit count even for a constant model; it is not a chosen cutoff.
    !isfinite(s) && s isa Complex{BigFloat} && throw(ArgumentError(
        "rational angular frequency exceeds the working exponent range"))
    Y=model.d .+ s .* model.e
    needs_exact=!isfinite(s)
    for k in eachindex(model.poles)
        denominator=s-model.poles[k]
        needs_exact |= !isfinite(denominator)
        residue=model.residues[k]
        axes(residue)==axes(Y) || throw(DimensionMismatch("rational residue dimensions disagree"))
        for i in eachindex(Y)
            r=residue[i];value=r/denominator
            # A zero component with a possible nonzero numerator can
            # hide several individually rounded-away contributions.
            # Exact fallback also resolves true phase cancellation; a
            # structural zero needs no work and retains ordinary paths.
            potential_real=(!iszero(real(r)) && !iszero(real(denominator))) ||
                (!iszero(imag(r)) && !iszero(imag(denominator)))
            potential_imag=(!iszero(imag(r)) && !iszero(real(denominator))) ||
                (!iszero(real(r)) && !iszero(imag(denominator)))
            needs_exact |= (iszero(real(value)) && potential_real) ||
                (iszero(imag(value)) && potential_imag)
            Y[i]+=value
        end
    end
    needs_exact |= !all(isfinite,Y)
    return needs_exact ? _vf_exact_eval(model,f,s,Y;max_bytes) : Y
end

function _vf_pair_indices(poles)
    ci = zeros(Int,length(poles))
    k = 1
    while k <= length(poles)
        if iszero(imag(poles[k]))
            k += 1
        else
            k < length(poles) && isapprox(poles[k+1],conj(poles[k]);rtol=1e-7) ||
                throw(ArgumentError("vector-fit poles must contain adjacent conjugate pairs"))
            ci[k],ci[k+1] = 1,2
            k += 2
        end
    end
    return ci
end

# Interleave equal conjugate modes in place by rotating the middle blocks.
# Divide at a pair boundary; recursion depth follows the number of modes.
function _vf_interleave_conjugates!(poles,left,pairs)
    pairs<=1 && return poles
    first_pairs=pairs÷2;remaining=pairs-first_pairs
    middle=left+first_pairs
    reverse!(poles,middle,middle+remaining-1)
    reverse!(poles,middle+remaining,middle+remaining+first_pairs-1)
    reverse!(poles,middle,middle+remaining+first_pairs-1)
    _vf_interleave_conjugates!(poles,left,first_pairs)
    _vf_interleave_conjugates!(poles,left+2first_pairs,remaining)
    return poles
end

function _vf_sort(poles)
    # Exact real/imaginary coordinates keep distinct decay rates separate.
    values=sort(ComplexF64.(poles);by=p->(real(p),abs(imag(p)),-imag(p)))
    left=1
    while left<=length(values)
        p=values[left]
        if iszero(imag(p));left+=1;continue;end
        stop=left+1
        while stop<=length(values) && real(values[stop])==real(p) && abs(imag(values[stop]))==abs(imag(p))
            stop+=1
        end
        pairs=(stop-left)÷2
        stop-left==2pairs || throw(ArgumentError("vector-fit poles must contain exact conjugate pairs"))
        for k in 1:pairs
            values[left+k-1]==conj(values[left+pairs+k-1]) ||
                throw(ArgumentError("vector-fit poles must contain exact conjugate pairs"))
        end
        _vf_interleave_conjugates!(values,left,pairs)
        left=stop
    end
    return values
end

function _vf_basis(s,poles)
    ci = _vf_pair_indices(poles)
    A = Matrix{ComplexF64}(undef,length(s),length(poles)+2)
    for r in eachindex(s)
        k = 1
        while k <= length(poles)
            if ci[k] == 0
                A[r,k] = inv(s[r]-poles[k])
                k += 1
            else
                p = poles[k]
                A[r,k] = inv(s[r]-p)+inv(s[r]-conj(p))
                A[r,k+1] = 1im*(inv(s[r]-p)-inv(s[r]-conj(p)))
                k += 2
            end
        end
        A[r,end-1],A[r,end] = 1.0,s[r]
    end
    return A
end

# Online scaled sum of squares, retaining finite magnitudes before squaring.
# The state represents scale^2*squares; no selected range threshold is needed.
@inline function _vf_scaled_square(state,value::Real)
    scale,squares=state
    magnitude=abs(value)
    iszero(magnitude) && return state
    return magnitude>scale ? (magnitude,1+squares*(scale/magnitude)^2) :
        (scale,squares+(magnitude/scale)^2)
end

function _vf_fit_errors(model,fs,Ys;max_bytes=nothing)
    errors=(0.0,0.0);data=(0.0,0.0)
    for k in eachindex(fs)
        predicted=_vf_rational_eval(model,fs[k];max_bytes)
        for index in eachindex(predicted,Ys[k])
            difference=predicted[index]-Ys[k][index]
            errors=_vf_scaled_square(_vf_scaled_square(errors,real(difference)),imag(difference))
            value=Ys[k][index]
            data=_vf_scaled_square(_vf_scaled_square(data,real(value)),imag(value))
        end
    end
    rms=errors[1]*sqrt(errors[2]/(length(fs)*length(Ys[1])))
    relative=if iszero(data[1])
        rms
    elseif iszero(errors[1])
        0.0
    else
        # Form the scale ratio with binary exponents so its intermediate
        # division cannot overflow or erase a representable final ratio.
        em,ee=frexp(errors[1]);dm,de=frexp(data[1])
        ldexp((em/dm)*sqrt(errors[2]/data[2]),ee-de)
    end
    return rms,relative
end

function _vf_shared_relocate(s,Ys,poles)
    order,m,nel = length(poles),length(s),length(Ys[1])
    # Uniform response scaling cancels from C*x=b. Normalize before QR
    # projection so representable small responses retain the same pole fit.
    # Component maxima remain finite even when a complex magnitude overflows.
    amplitude=maximum(Y->maximum(y->max(abs(real(y)),abs(imag(y))),Y;init=0.0),Ys;init=0.0)
    iszero(amplitude) && return poles
    basis = _vf_basis(s,poles)
    Ar = vcat(real.(basis),imag.(basis))
    factor = LinearAlgebra.qr(Ar)
    omitted = (order+3):(2m)
    C = zeros(Float64,length(omitted)*nel,order)
    b = zeros(Float64,size(C,1))
    for e in 1:nel
        fe = ComplexF64[Y[e]/amplitude for Y in Ys]
        sigma = -fe .* view(basis,:,1:order)
        reduced = transpose(factor.Q)*hcat(vcat(real.(sigma),imag.(sigma)),
            vcat(real.(fe),imag.(fe)))
        rows = ((e-1)*length(omitted)+1):(e*length(omitted))
        C[rows,:] .= view(reduced,omitted,1:order)
        b[rows] .= view(reduced,omitted,order+1)
    end
    all(iszero,b) && return poles
    # Rank-revealing SVD prevents a constant/affine response or inactive
    # matrix entry from creating spurious poles through a singular fit.
    F = LinearAlgebra.svd(C;full=false)
    # Match the standard LinearAlgebra numerical-rank convention: the
    # smaller matrix dimension times working epsilon and largest singular value.
    cutoff = maximum(F.S;init=0.0)*min(size(C)...)*eps(eltype(F.S))
    x = F.V * [F.S[k] > cutoff ? dot(view(F.U,:,k),b)/F.S[k] : 0.0
        for k in eachindex(F.S)]
    H = zeros(Float64,order,order)
    drive = zeros(Float64,order)
    ci = _vf_pair_indices(poles)
    k = 1
    while k <= order
        if ci[k] == 0
            H[k,k],drive[k] = real(poles[k]),1.0
            k += 1
        else
            a,beta = real(poles[k]),imag(poles[k])
            H[k,k]=H[k+1,k+1]=a
            H[k,k+1],H[k+1,k] = beta,-beta
            drive[k] = 2.0
            k += 2
        end
    end
    H .-= drive*transpose(x)
    relocated=eigvals(H)
    all(isfinite,relocated) || throw(ArgumentError("vector-fit relocation produced nonfinite poles"))
    # Reflect unstable poles without imposing an unrelated decay rate.
    # A transient zero real part remains available to subsequent relocation;
    # strict stability is checked on the final physical pole set.
    return _vf_sort([complex(-abs(real(p)),imag(p)) for p in relocated])
end

# Poles on the scaled axis. Those that lossless data put on the imaginary
# axis get the smallest decay that Float64 resolves in the band.
function _vf_relocate(s,Ys,poles,iterations)
    for _ in 1:iterations
        poles = _vf_shared_relocate(s,Ys,poles)
    end
    poles = ComplexF64[iszero(real(p)) ? complex(-eps(Float64),imag(p)) : p for p in poles]
    all(p->isfinite(p) && real(p)<0,poles) || throw(ArgumentError(
        "vector fit does not determine finite strictly decaying poles"))
    return poles
end

# A Hermitian pair owns one output entry. Preserve ordinary sum-then-half
# arithmetic; finite overflow alone needs the equivalent halved operands.
function _vf_hermitian_part(Y)
    H=similar(Y)
    for column in axes(Y,2),row in axes(Y,1)
        left,right=Y[row,column],conj(Y[column,row])
        value=(left+right)/2
        if !isfinite(value) && isfinite(left) && isfinite(right)
            value=if value isa Complex
                complex(isfinite(real(value)) ? real(value) : real(left)/2+real(right)/2,
                    isfinite(imag(value)) ? imag(value) : imag(left)/2+imag(right)/2)
            else
                left/2+right/2
            end
        end
        H[row,column]=value
    end
    return H
end

"""Check the Hermitian part of the admittance on an explicit nonempty
frequency grid. Returns `(passive,margin,frequencies)`; this is a sampled
check, and stable poles establish causality of the fitted rational model.

The smallest eigenvalue, the `margin`, may be negative by `tol` [S].
At zero tolerance, passivity also checks exact stored Hermitian energy;
the reported floating margin can round a subnormal direction to zero."""
function planar_rational_passivity(model::PlanarRationalModel,frequencies;
        tol::Real=1e-9)
    return _vf_sampled_passivity(model,frequencies;tol)
end

_vf_sample_workspace(n)=_checked_payload_sum("sampled passivity workspace",
    _checked_array_payload_bytes(ComplexF64,8,n,n),
    _checked_array_payload_bytes(Float64,6,n))

function _vf_sampled_passivity(model,frequencies;tol,max_bytes=nothing)
    isfinite(tol) && tol >= 0 || throw(ArgumentError("passivity tolerance must be finite and nonnegative"))
    reserved=if max_bytes===nothing
        0
    else
        bytes=_checked_payload_sum("sampled passivity workspace",_vf_sample_workspace(size(model.d,1)),
            _checked_array_payload_bytes(Float64,3,length(frequencies)))
        _enforce_payload_limit(bytes,max_bytes,"sampled passivity workspace","max_bytes")
    end
    fs = Float64.(collect(frequencies))
    !isempty(fs) && all(f -> isfinite(f) && f >= 0,fs) ||
        throw(ArgumentError("passivity grid must be nonempty, finite, and nonnegative"))
    margin = Inf
    exact_energy=true
    for f in fs
        Y = _vf_rational_eval(model,f;max_bytes=max_bytes===nothing ? nothing : max_bytes-reserved)
        iszero(tol) && (exact_energy &= max_bytes===nothing ? _vf_psd(Y,tol;hermitian=true) :
            _vf_psd(Y,tol;hermitian=true,max_bytes=max_bytes-reserved))
        H=_vf_hermitian_part(Y)
        margin = min(margin,minimum(eigvals(Hermitian(H))))
    end
    return (passive=margin >= -tol && exact_energy,margin=margin,frequencies=fs)
end

using GMP_jll: libgmp
const _vf_gmp_library=libgmp
# The loaded GMP ABI exposes its usable limb width. Its byte payload is
# derived from the C unsigned-byte width, never from a chosen capacity.
const _vf_gmp_limb_bits=Int(unsafe_load(cglobal((:__gmp_bits_per_limb,_vf_gmp_library),Cint)))
const _vf_gmp_limb_bytes=cld(_vf_gmp_limb_bits,ndigits(typemax(UInt8);base=2))
# MPFR_RNDU is the public C enumeration value 2 (mpfr.h). Dependency
# tests check mpfr_print_rnd_mode against the loaded public library.
const _vf_mpfr_up=Cint(2)

@inline function _vf_mpz_set_d!(out,x)
    ccall((:__gmpz_set_d,_vf_gmp_library),Cvoid,(Ref{BigInt},Cdouble),out,x)
    out
end
@inline function _vf_mpz_set_ui!(out,x)
    ccall((:__gmpz_set_ui,_vf_gmp_library),Cvoid,(Ref{BigInt},Culong),out,x)
    out
end
@inline function _vf_mpz_set!(out,x)
    ccall((:__gmpz_set,_vf_gmp_library),Cvoid,(Ref{BigInt},Ref{BigInt}),out,x)
    out
end
@inline function _vf_mpz_mul_2exp!(out,bits)
    ccall((:__gmpz_mul_2exp,_vf_gmp_library),Cvoid,(Ref{BigInt},Ref{BigInt},Culong),out,out,bits)
    out
end
@inline function _vf_mpz_fdiv_q_2exp!(out,bits)
    ccall((:__gmpz_fdiv_q_2exp,_vf_gmp_library),Cvoid,(Ref{BigInt},Ref{BigInt},Culong),out,out,bits)
    out
end
@inline function _vf_mpz_add!(out,a,b)
    ccall((:__gmpz_add,_vf_gmp_library),Cvoid,(Ref{BigInt},Ref{BigInt},Ref{BigInt}),out,a,b)
    out
end
@inline function _vf_mpz_sub!(out,a,b)
    ccall((:__gmpz_sub,_vf_gmp_library),Cvoid,(Ref{BigInt},Ref{BigInt},Ref{BigInt}),out,a,b)
    out
end
@inline function _vf_mpz_mul!(out,a,b)
    ccall((:__gmpz_mul,_vf_gmp_library),Cvoid,(Ref{BigInt},Ref{BigInt},Ref{BigInt}),out,a,b)
    out
end
@inline function _vf_mpz_neg!(out,a)
    ccall((:__gmpz_neg,_vf_gmp_library),Cvoid,(Ref{BigInt},Ref{BigInt}),out,a)
    out
end
# value=mantissa*2^power with 1/2<=|mantissa|<1, truncated to Float64.
@inline function _vf_mpz_frexp(value,power::Ref{Clong})
    mantissa=ccall((:__gmpz_get_d_2exp,_vf_gmp_library),Cdouble,(Ref{Clong},Ref{BigInt}),power,value)
    mantissa,Int(power[])
end
@inline function _vf_mpz_tdiv_qr!(quotient,remainder,numerator,denominator)
    ccall((:__gmpz_tdiv_qr,_vf_gmp_library),Cvoid,
        (Ref{BigInt},Ref{BigInt},Ref{BigInt},Ref{BigInt}),quotient,remainder,numerator,denominator)
    quotient
end

# Hermitian energy is preserved by realification: [[Re(H),-Im(H)];
# [Im(H),Re(H)]]. Return its two original stored operands, keeping sums
# exact even when halving a subnormal value would erase its sign.
@inline function _vf_psd_pair(A,i,j,hermitian)
    !hermitian && return Float64(real(A[i,j])),0.0
    n=size(A,1)
    if eltype(A)<:Complex
        row,column=mod1(i,n),mod1(j,n)
        if (i<=n)==(j<=n)
            return Float64(real(A[row,column])),Float64(real(A[column,row]))
        elseif i<=n
            return Float64(imag(A[column,row])),-Float64(imag(A[row,column]))
        else
            return Float64(imag(A[row,column])),-Float64(imag(A[column,row]))
        end
    end
    return Float64(A[i,j]),Float64(A[j,i])
end
@inline _vf_psd_dimension(A,hermitian)=hermitian && eltype(A)<:Complex ? 2size(A,1) : size(A,1)

# The common dyadic denominator turns stored IEEE components into integers.
# k! times the largest entry to power k bounds every k-order minor;
# n^n bounds k!, deriving capacity from dimensions and actual input range.
function _vf_psd_integer_workspace(A;hermitian::Bool=false,diagonal_shift::Float64=0.0)
    n=_vf_psd_dimension(A,hermitian)
    denbits=maximum(x->max(_spice_dyadic_denbits(Float64(real(x))),
        hermitian ? _spice_dyadic_denbits(Float64(imag(x))) : 0),A;init=0)
    denbits=max(denbits,_spice_dyadic_denbits(diagonal_shift))
    entrybits=maximum(x->max(iszero(real(x)) ? 0 : exponent(abs(Float64(real(x))))+1+denbits,
        hermitian && !iszero(imag(x)) ? exponent(abs(Float64(imag(x))))+1+denbits : 0),A;init=0)
    !iszero(diagonal_shift) && (entrybits=max(entrybits,exponent(abs(diagonal_shift))+1+denbits))
    terms=hermitian ? 2 : 1
    !iszero(diagonal_shift) && (terms+=hermitian ? 2 : 1)
    terms>1 && (entrybits+=ndigits(terms-1;base=2))
    return denbits,_vf_psd_integer_payload(n,entrybits,0)...
end
function _vf_psd_integer_payload(n,entrybits,scalars)
    minorbits=BigInt(n)*(entrybits+ndigits(n;base=2))
    minorlimbs=cld(minorbits,_vf_gmp_limb_bits)
    limbs=2minorlimbs+1 # two minor products and one subtraction carry
    bits=Int(limbs*_vf_gmp_limb_bits)
    entries=BigInt(n)*(n+1)÷2
    roles=(:prior_pivot,:left_product,:right_product,:numerator,:remainder)
    bytes=_checked_payload_sum("exact positive-semidefinite workspace",
        _checked_array_payload_bytes(Ptr{Cvoid},n,n),
        _checked_array_payload_bytes(Float64,n+1,n),
        _checked_array_payload_bytes(UInt8,entries+length(roles)+scalars,
            sizeof(BigInt)+Int(limbs)*_vf_gmp_limb_bytes))
    return bits,bytes
end
@inline function _vf_set_dyadic!(value,x,denbits)
    mantissa,power=frexp(x)
    _vf_mpz_set_d!(value,ldexp(mantissa,precision(Float64)))
    shift=power-precision(Float64)+denbits
    if shift>=0
        _vf_mpz_mul_2exp!(value,shift)
    else
        _vf_mpz_fdiv_q_2exp!(value,-shift)
    end
    return value
end

function _vf_psd(A,tol;hermitian::Bool=false,diagonal_shift::Float64=0.0,max_bytes=nothing,retained_bytes::Integer=0)
    all(isfinite,A) || return false
    !hermitian && (A!=transpose(A) || any(x->!iszero(imag(x)),A)) && return false
    isfinite(diagonal_shift) && all(i->real(A[i,i])>=diagonal_shift,axes(A,1)) || return false
    n=_vf_psd_dimension(A,hermitian);diagonal=true
    for i in 1:n,j in i+1:n
        x,y=_vf_psd_pair(A,i,j,hermitian)
        x==-y && continue
        (real(A[mod1(i,size(A,1)),mod1(i,size(A,1))])==diagonal_shift ||
            real(A[mod1(j,size(A,1)),mod1(j,size(A,1))])==diagonal_shift) && return false
        diagonal=false
    end
    diagonal && return true
    denbits,bits,bytes=_vf_psd_integer_workspace(A;hermitian,diagonal_shift)
    total=_checked_payload_sum("exact positive-semidefinite workspace",bytes,retained_bytes)
    limit=max_bytes===nothing ? _default_max_dense_payload_bytes() : max_bytes
    _enforce_payload_limit(total,limit,"exact positive-semidefinite workspace","max_bytes")
    previous=BigInt(;nbits=bits)
    left=BigInt(;nbits=bits)
    right=BigInt(;nbits=bits)
    numerator=BigInt(;nbits=bits)
    remainder=BigInt(;nbits=bits)
    integers=Matrix{BigInt}(undef,n,n)
    for i in 1:n,j in i:n
        x,y=_vf_psd_pair(A,i,j,hermitian)
        value=_vf_set_dyadic!(BigInt(;nbits=bits),x,denbits)
        if hermitian
            _vf_set_dyadic!(left,y,denbits)
            _vf_mpz_add!(value,value,left)
        end
        if i==j && !iszero(diagonal_shift)
            _vf_set_dyadic!(left,diagonal_shift,denbits)
            hermitian && _vf_mpz_mul_2exp!(left,1)
            _vf_mpz_sub!(value,value,left)
        end
        integers[i,j]=integers[j,i]=value
    end
    return _vf_psd_integer!(integers,previous,left,right,numerator,remainder)
end

# For the symmetric residue R=A+iB of the pole p=-a+ib the conjugate pair
# has the Hermitian energy 2[(aA-bB)|p|^2+w^2(aA+bB)]/|(iw-p)(iw-conj(p))|^2.
# It is nonnegative at every w iff aA+bB and aA-bB are both semidefinite.
# Their entries are sums of two products, exact in the integer lattice.
function _vf_pole_pair_psd(p,R;max_bytes,retained_bytes::Integer=0)
    all(x->iszero(imag(x)),R) && return _vf_psd(R,0.;max_bytes,retained_bytes)
    R==transpose(R) || return false
    values=Iterators.flatten((R,(p,)))
    denbits=maximum(x->max(_spice_dyadic_denbits(real(x)),_spice_dyadic_denbits(imag(x))),values)
    inputbits=maximum(x->max(iszero(real(x)) ? 0 : exponent(real(x))+1+denbits,
        iszero(imag(x)) ? 0 : exponent(imag(x))+1+denbits),values)
    n=size(R,1)
    bits,bytes=_vf_psd_integer_payload(n,2BigInt(inputbits)+1,2)
    _enforce_payload_limit(_checked_payload_sum("exact positive-semidefinite workspace",bytes,retained_bytes),
        max_bytes,"exact positive-semidefinite workspace","max_bytes")
    previous,left,right,numerator,remainder,decay,frequency=ntuple(_->BigInt(;nbits=bits),7)
    _vf_set_dyadic!(decay,-real(p),denbits);_vf_set_dyadic!(frequency,imag(p),denbits)
    integers=Matrix{BigInt}(undef,n,n)
    for combine! in (_vf_mpz_add!,_vf_mpz_sub!)
        for i in 1:n,j in i:n
            value=BigInt(;nbits=bits)
            _vf_set_dyadic!(numerator,real(R[i,j]),denbits);_vf_mpz_mul!(left,decay,numerator)
            _vf_set_dyadic!(numerator,imag(R[i,j]),denbits);_vf_mpz_mul!(right,frequency,numerator)
            integers[i,j]=integers[j,i]=combine!(value,left,right)
        end
        _vf_psd_integer!(integers,previous,left,right,numerator,remainder) || return false
    end
    return true
end

# Frobenius norm bounds spectral norm. Every square and sum is exact in
# the IEEE-derived product lattice; sqrt/division/accumulation round upward.
# The returned Float64 also rounds upward, so it remains a true bound.
function _vf_frobenius_bound(model;max_bytes,retained_bytes::Integer=0)
    count=maximum(length,model.residues;init=0)
    bits=_planar_terminal_product_precision(count)
    roles=(:bound,:squares,:operand,:product,:decay)
    payload=_checked_payload_sum("certified residue norm bound",retained_bytes,
        _checked_array_payload_bytes(UInt8,length(roles),_planar_wide_scalar_payload(bits)))
    _enforce_payload_limit(payload,max_bytes,"certified residue norm bound","max_bytes")
    bound,squares,operand,product,decay=ntuple(_->BigFloat(0.;precision=bits),length(roles))
    up=_vf_mpfr_up
    for k in eachindex(model.residues)
        _planar_wide_set!(squares,0.)
        for value in model.residues[k],component in (real,imag)
            _planar_wide_set!(operand,component(value))
            _planar_wide_mul!(product,operand,operand)
            _planar_wide_add!(squares,squares,product)
        end
        ccall((:mpfr_sqrt,_planar_mpfr_library),Cint,
            (Ref{BigFloat},Ref{BigFloat},Cint),squares,squares,up)
        _planar_wide_set!(decay,-real(model.poles[k]))
        ccall((:mpfr_div,_planar_mpfr_library),Cint,
            (Ref{BigFloat},Ref{BigFloat},Ref{BigFloat},Cint),product,squares,decay,up)
        ccall((:mpfr_add,_planar_mpfr_library),Cint,
            (Ref{BigFloat},Ref{BigFloat},Ref{BigFloat},Cint),bound,bound,product,up)
    end
    return Float64(bound,RoundUp)
end

# Binary scaling keeps a finite x/(y*z) from overflowing or disappearing
# in its intermediate product/divisions. y and z are positive scales.
@inline function _vf_certificate_ratio(x::Float64,y::Float64,z::Float64)
    iszero(x) && return x
    xm,xe=frexp(x);ym,ye=frexp(y);zm,ze=frexp(z)
    ldexp(xm/(ym*zm),xe-ye-ze)
end
@inline function _vf_certificate_product_ratio(x::Float64,y::Float64,z::Float64)
    iszero(x) && return x
    xm,xe=frexp(x);ym,ye=frexp(y);zm,ze=frexp(z)
    ldexp((xm*ym)/zm,xe+ye-ze)
end

# Exact original-model KYP verification. All stored inputs share one
# dyadic denominator. The largest polynomial degree is four (a*f*A*P).
# Clearing its denominator multiplies the whole inequality by a positive
# power of two; it cannot alter positive semidefiniteness.
function _vf_storage_integer_workspace(model,P,a,f)
    scalars=Iterators.flatten((P,model.d,model.poles,Iterators.flatten(model.residues),(a,f)))
    denbits=maximum(x->max(_spice_dyadic_denbits(Float64(real(x))),
        _spice_dyadic_denbits(Float64(imag(x)))),scalars;init=0)
    inputbits=maximum(x->max(iszero(real(x)) ? 0 : exponent(abs(Float64(real(x))))+1+denbits,
        iszero(imag(x)) ? 0 : exponent(abs(Float64(imag(x))))+1+denbits),scalars;init=0)
    inputbits=max(inputbits,denbits)
    # Each A column has at most two entries, giving four top-block terms.
    # Cross-block sums have at most one driven state per pole and port;
    # conjugate residue representation introduces an exact factor of two.
    terms=max(4,length(model.poles)+1)
    entrybits=4BigInt(inputbits)+ndigits(terms-1;base=2)+1
    states=size(P,1);n=states+size(model.d,1)
    minorbits=BigInt(n)*(entrybits+ndigits(n;base=2))
    limbs=2cld(minorbits,_vf_gmp_limb_bits)+1
    bits=Int(limbs*_vf_gmp_limb_bits)
    entries=BigInt(n)*(n+1)÷2+BigInt(states)*(states+1)÷2
    roles=(:prior_pivot,:left_operand,:right_operand,:product,:accumulator,
        :admittance_scale,:frequency_scale)
    bytes=_checked_payload_sum("exact positive-real storage workspace",
        _checked_array_payload_bytes(Ptr{Cvoid},n,n),
        _checked_array_payload_bytes(Float64,n+1,n),
        _checked_array_payload_bytes(Ptr{Cvoid},states,states),
        _checked_array_payload_bytes(UInt8,entries+length(roles),
            sizeof(BigInt)+Int(limbs)*_vf_gmp_limb_bytes))
    return denbits,bits,bytes
end

# Proof of positive definiteness in Float64 (S. M. Rump, Verification of
# positive definiteness, BIT 46, 2006). Powers of two scale the diagonal to
# [1/4,1). If the Cholesky factorization of A-c*I runs to its end, its error
# is at most (n+2)u*trace(A) to first order in the unit roundoff u; storing A
# and A-c*I in Float64 adds at most 4u*norm(A). With twice the sum as c the
# integer matrix is definite. A factorization that stops proves nothing.
function _vf_definite_in_float(integers)
    n=size(integers,1)
    power=Ref{Clong}(0);scaling=Vector{Int}(undef,n);A=Matrix{Float64}(undef,n,n)
    for i in 1:n
        integers[i,i]>0 || return false
        scaling[i]=cld(last(_vf_mpz_frexp(integers[i,i],power)),2)
    end
    trace=squares=0.0
    for j in 1:n,i in 1:j
        mantissa,exponent=_vf_mpz_frexp(integers[i,j],power)
        A[i,j]=ldexp(mantissa,exponent-scaling[i]-scaling[j])
        squares+=(i==j ? 1 : 2)*A[i,j]^2
        i==j && (trace+=A[i,j])
    end
    u=eps(Float64)/2
    c=2((n+2)*u*trace+4u*sqrt(squares))+n*floatmin(Float64)
    isfinite(c) || return false
    for i in 1:n
        A[i,i]-=c
    end
    factor=LinearAlgebra.cholesky!(LinearAlgebra.Symmetric(A);check=false)
    # A NaN passes the pivot test of some libraries and ends on the diagonal.
    return issuccess(factor) && all(i->isfinite(A[i,i]),1:n)
end

function _vf_psd_integer!(integers,previous,left,right,numerator,remainder)
    # The integers of the exact elimination grow with every step. It decides
    # only what rounding errors leave open, such as singular matrices.
    _vf_definite_in_float(integers) && return true
    n=size(integers,1)
    _vf_mpz_set_ui!(previous,1)
    for k in 1:n
        pivot=integers[k,k]
        pivot>=0 || return false
        if iszero(pivot)
            all(i->iszero(integers[k,i]),k+1:n) || return false
            continue
        end
        for i in k+1:n,j in i:n
            _vf_mpz_mul!(left,pivot,integers[i,j])
            _vf_mpz_mul!(right,integers[i,k],integers[k,j])
            _vf_mpz_sub!(numerator,left,right)
            _vf_mpz_tdiv_qr!(integers[i,j],remainder,numerator,previous)
            iszero(remainder) || error("exact positive-semidefinite elimination lost divisibility")
        end
        _vf_mpz_set!(previous,pivot)
    end
    true
end

function _vf_storage_exact(model,ci,P,a,f;max_bytes,retained_bytes::Integer=0)
    _vf_psd(P,0.;max_bytes,retained_bytes) || return false
    denbits,bits,bytes=_vf_storage_integer_workspace(model,P,a,f)
    _enforce_payload_limit(_checked_payload_sum("exact positive-real storage workspace",bytes,retained_bytes),
        max_bytes,"exact positive-real storage workspace","max_bytes")
    roles=(:prior_pivot,:left_operand,:right_operand,:product,:accumulator,
        :admittance_scale,:frequency_scale)
    previous,left,right,product,accumulator,admittance,frequency=ntuple(_->BigInt(;nbits=bits),length(roles))
    _vf_set_dyadic!(admittance,a,denbits);_vf_set_dyadic!(frequency,f,denbits)
    states=size(P,1);ports=size(model.d,1);n=states+ports
    storage=Matrix{BigInt}(undef,states,states)
    for i in 1:states,j in i:states
        value=_vf_set_dyadic!(BigInt(;nbits=bits),P[i,j],denbits)
        storage[i,j]=storage[j,i]=value
    end
    integers=Matrix{BigInt}(undef,n,n)
    for i in 1:n,j in i:n
        value=BigInt(;nbits=bits)
        if j<=states
            # A'P+PA: each real pole contributes a diagonal, each
            # conjugate mode contributes one additional coupling.
            for (column,other) in ((i,j),(j,i))
                k=cld(column,ports)
                _vf_set_dyadic!(left,real(model.poles[k]),denbits)
                _vf_mpz_mul!(product,left,storage[column,other])
                _vf_mpz_add!(value,value,product)
                if ci[k]!=0
                    partner=column+(ci[k]==1 ? ports : -ports)
                    _vf_set_dyadic!(left,-imag(model.poles[k]),denbits)
                    _vf_mpz_mul!(product,left,storage[partner,other])
                    _vf_mpz_add!(value,value,product)
                end
            end
            _vf_mpz_mul!(value,value,admittance)
            _vf_mpz_mul!(value,value,frequency)
            _vf_mpz_neg!(value,value)
        elseif i<=states
            port=j-states;k=cld(i,ports);column=mod1(i,ports)
            residue=ci[k]==2 ? imag(model.residues[k-1][port,column]) : real(model.residues[k][port,column])
            _vf_set_dyadic!(value,residue,denbits)
            ci[k]!=0 && _vf_mpz_mul_2exp!(value,1)
            _vf_mpz_mul_2exp!(value,3denbits)
            _vf_mpz_set_ui!(accumulator,0)
            for pole in eachindex(ci)
                ci[pole]==2 && continue
                _vf_mpz_add!(accumulator,accumulator,storage[i,(pole-1)*ports+port])
            end
            _vf_mpz_mul!(product,admittance,frequency)
            _vf_mpz_mul!(product,product,accumulator)
            _vf_mpz_mul_2exp!(product,denbits)
            _vf_mpz_sub!(value,value,product)
        else
            row,column=i-states,j-states
            _vf_set_dyadic!(value,model.d[row,column],denbits)
            _vf_set_dyadic!(left,model.d[column,row],denbits)
            _vf_mpz_add!(value,value,left)
            _vf_mpz_mul_2exp!(value,3denbits)
        end
        integers[i,j]=integers[j,i]=value
    end
    _vf_psd_integer!(integers,previous,left,right,product,accumulator)
end


# Reserve the named dense arrays owned by the Hamiltonian and storage
# stages. Array shapes follow the realization; temporary results are
# included conservatively. This is raw payload, excluding Julia headers
# and opaque LAPACK workspace, as with the other dense resource guards.
function _vf_hamiltonian_payload(states,n,npoles)
    state_square=(:state_matrix,:shifted_state_matrix,:input_gram,:output_gram,
        :storage_solve,:storage_symmetry,:input_gram_copy,:closed_state,
        :closed_product,:closed_eigen_input,:lyapunov_storage,:lyapunov_identity,
        :lyapunov_transpose,:curvature_left_product,:curvature_product,
        :curvature_singular_input,:storage_increment,:storage_sum,
        :scaled_input_gram,:scaled_output_gram,:negated_state_transpose)
    hamiltonian_square=(:hamiltonian,:schur_form,:schur_vectors,
        :ordered_schur_form,:ordered_schur_vectors,:hamiltonian_eigen_input)
    port_square=(:normalized_feedthrough,:hermitian_feedthrough,:feedthrough_sum,
        :feedthrough_factorization,:feedthrough_spectral_input)
    state_port=(:input_matrix,:output_matrix,:feedthrough_output_solve,
        :feedthrough_input_solve,:output_gram_solve)
    total=0
    for _ in state_square
        total=_checked_payload_sum("positive-real dense workspace",total,
            _checked_array_payload_bytes(Float64,states,states))
    end
    for _ in hamiltonian_square
        total=_checked_payload_sum("positive-real dense workspace",total,
            _checked_array_payload_bytes(Float64,2,states,2,states))
    end
    for _ in port_square
        total=_checked_payload_sum("positive-real dense workspace",total,
            _checked_array_payload_bytes(Float64,n,n))
    end
    for _ in state_port
        total=_checked_payload_sum("positive-real dense workspace",total,
            _checked_array_payload_bytes(Float64,states,n))
    end
    return _checked_payload_sum("positive-real dense workspace",total,
        _checked_array_payload_bytes(ComplexF64,n,n),
        _checked_array_payload_bytes(ComplexF64,npoles),
        _checked_array_payload_bytes(Int,npoles),
        _checked_array_payload_bytes(Int,states),
        _checked_array_payload_bytes(Float64,states),
        _checked_array_payload_bytes(Bool,2,states),
        _checked_array_payload_bytes(ComplexF64,2,states),
        _checked_array_payload_bytes(ComplexF64,2,states),
        _checked_array_payload_bytes(ComplexF64,2,states),
        _checked_array_payload_bytes(ComplexF64,states))
end

function _vf_storage_witness(model,ci,H,balancing,admittance_scale,frequency_scale;max_bytes,retained_bytes::Integer=0)
    states=size(H,1)÷2;n=size(model.d,1)
    factor=LinearAlgebra.schur(H)
    all(value->!iszero(real(value)),factor.values) || return false
    count(value->real(value)<0,factor.values)==states || return false
    ordered=LinearAlgebra.ordschur(factor,[real(value)<0 for value in factor.values])
    top=@view ordered.Z[1:states,1:states]
    bottom=@view ordered.Z[states+1:2states,1:states]
    P=try
        -balancing*(bottom/top)
    catch error
        error isa LinearAlgebra.SingularException || rethrow()
        return false
    end
    all(isfinite,P) || return false
    P=_vf_hermitian_part(P)
    Abar=@view H[1:states,1:states]
    G=-(@view H[1:states,states+1:2states])/balancing
    closed=Abar+G*P
    all(value->real(value)<0,eigvals(closed)) || return false
    # Moving into the storage-inequality interior avoids certifying a
    # floating approximation of an equality. Lyapunov gives L>0 and the
    # increment delta=1/(2*||LGL||) maximizes delta-delta^2*||LGL||.
    L=LinearAlgebra.lyap(Matrix(transpose(closed)),Matrix{Float64}(I,states,states))
    curvature=opnorm(L*G*L,2)
    isfinite(curvature) && curvature>0 || return false
    P+=ldexp.(L/curvature,-1)
    for i in 1:states,j in i:states
        P[i,j]=P[j,i]=(P[i,j]/2+P[j,i]/2)
    end
    all(isfinite,P) || return false
    return _vf_storage_exact(model,ci,P,admittance_scale,frequency_scale;max_bytes,retained_bytes)
end

"""Numerical positive-real certificate over all frequencies. A symmetric
positive-semidefinite affine term is required. Pole terms that are positive
real one by one (`:positive_residues`: a real pole with a semidefinite
residue, or a conjugate pair ``p=-a+jb`` with ``R=A+jB`` and semidefinite
``aA\\pm bB``) and uniform norm bounds also cover semidefinite feedthrough. Otherwise a
balanced real Hamiltonian locates every potential imaginary-axis zero of
the Hermitian admittance, and an exact positive-real storage inequality must also verify the
original stored model before the proper response is certified. `certified=false` is not proof
of nonpassivity; it can indicate a zero/tolerance boundary, for which `tol` is
the relative tolerance. The certificate
reports its method and potential crossover frequencies, not a grid claim.

The Hamiltonian criterion follows the positive-real state-space test;
see Semlyen & Gustavsen, IEEE TPWRD 24(1), 2009, DOI 10.1109/TPWRD.2008.923406. The exact original-model storage
inequality follows the positive-real lemma in Boyd et al., *Linear Matrix
Inequalities in System and Control Theory*, section 2.7.2 (1994).
Numerical absence of an imaginary-axis crossing alone is not a proof."""
function planar_rational_certificate(model::PlanarRationalModel;
        tol::Real=1e-8,max_bytes::Integer=_default_max_dense_payload_bytes())
    isfinite(tol) && tol>0 || throw(ArgumentError("certificate tolerance must be finite and positive"))
    no = (certified=false,method=:none,crossings_hz=Float64[])
    n = size(model.d,1)
    n>0 && size(model.d)==size(model.e)==(n,n) &&
        length(model.residues)==length(model.poles) &&
        all(isfinite,model.d) && all(isfinite,model.e) &&
        all(R -> size(R)==(n,n) && all(isfinite,R),model.residues) || return no
    all(p -> isfinite(p) && real(p)<0,model.poles) || return no
    _enforce_payload_limit(_checked_array_payload_bytes(Int,length(model.poles)),
        max_bytes,"positive-real certificate pole indexing","max_bytes")
    ci = _vf_pair_indices(model.poles)
    for k in eachindex(ci)
        if ci[k]==0
            all(x->iszero(imag(x)),model.residues[k]) || return no
            iszero(imag(model.poles[k])) || return no
        elseif ci[k]==1
            model.poles[k+1]==conj(model.poles[k]) &&
                all(i->model.residues[k+1][i]==conj(model.residues[k][i]),eachindex(model.residues[k])) || return no
        end
    end
    _vf_psd(model.e,tol;max_bytes,retained_bytes=_checked_array_payload_bytes(Int,length(ci))) || return no
    # Feedthrough Hermitian PSD is necessary at infinite frequency.
    reciprocal=model.d==transpose(model.d)
    _vf_psd(model.d,tol;hermitian=!reciprocal,max_bytes,retained_bytes=_checked_array_payload_bytes(Int,length(ci))) || return no
    # A stable real pole with PSD residue has nonnegative Hermitian energy,
    # and so has a conjugate pair with a residue in the matching cone.
    # Exact conjugate partners keep the complete model a real transfer.
    if (reciprocal || !isempty(model.poles)) && all(k -> ci[k]==2 || _vf_pole_pair_psd(model.poles[k],
            model.residues[k];max_bytes,retained_bytes=_checked_array_payload_bytes(Int,length(ci))),eachindex(model.poles))
        return (certified=true,method=:positive_residues,crossings_hz=Float64[])
    end
    # Constant real feedthrough can be nonreciprocal: only its Hermitian
    # part contributes real power. It needs no pole-frequency scale.
    isempty(model.poles) && return (certified=true,method=:uniform_bound,crossings_hz=Float64[])
    certified_bound=_vf_frobenius_bound(model;max_bytes,retained_bytes=_checked_array_payload_bytes(Int,length(ci)))
    if isfinite(certified_bound) && _vf_psd(model.d,tol;hermitian=true,diagonal_shift=certified_bound,
            max_bytes,retained_bytes=_checked_array_payload_bytes(Int,length(ci)))
        return (certified=true,method=:uniform_bound,crossings_hz=Float64[])
    end
    states = _checked_array_payload_bytes(Float64,length(model.poles),n)÷sizeof(Float64)
    dense_payload=_vf_hamiltonian_payload(states,n,length(model.poles))
    _enforce_payload_limit(dense_payload,max_bytes,"positive-real certificate","max_bytes")
    # Positive admittance and frequency scaling preserve positive-realness.
    # Keep the Hamiltonian in those dimensionless units, instead of mixing
    # reciprocal conductance and its square across the Float64 range.
    admittance_scale=maximum(abs,model.d;init=0.0)
    iszero(admittance_scale) && return no
    frequency_scale=maximum(p->max(abs(real(p)),abs(imag(p))),model.poles;init=0.0)
    iszero(frequency_scale) && return no
    d=model.d/admittance_scale
    # A lost feedthrough component can erase a negative energy direction;
    # such a normalized representation cannot certify the original model.
    all(i->iszero(model.d[i]) || !iszero(d[i]),eachindex(d)) || return no
    poles=ComplexF64[p/frequency_scale for p in model.poles]
    all(k->isfinite(poles[k]) && real(poles[k])<0 &&
        (iszero(imag(model.poles[k])) || !iszero(imag(poles[k]))),eachindex(poles)) || return no
    symmetric_d=(d+transpose(d))/2
    minimum_d=minimum(eigvals(LinearAlgebra.Symmetric(symmetric_d)))
    residue=Matrix{ComplexF64}(undef,n,n)
    for k in eachindex(poles)
        residue.=complex.(_vf_certificate_ratio.(real.(model.residues[k]),admittance_scale,frequency_scale),
            _vf_certificate_ratio.(imag.(model.residues[k]),admittance_scale,frequency_scale))
        all(isfinite,residue) || return no
        all(i->(iszero(real(model.residues[k][i])) || !iszero(real(residue[i]))) &&
            (iszero(imag(model.residues[k][i])) || !iszero(imag(residue[i]))),eachindex(residue)) || return no
        # Range validation above protects the Hamiltonian representation.
    end
    # Approximate eigenvalues/norms are not sufficient uniform proofs.
    minimum_d>tol*opnorm(symmetric_d,2) || return no
    A,B,C = zeros(Float64,states,states),zeros(Float64,states,n),zeros(Float64,n,states)
    k = 1
    while k<=length(model.poles)
        left = ((k-1)*n+1):(k*n)
        p = poles[k]
        if ci[k]==0
            A[left,left] .= real(p)*Matrix{Float64}(I,n,n)
            B[left,:] .= Matrix{Float64}(I,n,n)
            C[:,left] .= _vf_certificate_ratio.(real.(model.residues[k]),admittance_scale,frequency_scale)
            k+=1
        else
            right = (k*n+1):((k+1)*n)
            A[left,left] .= real(p)*Matrix{Float64}(I,n,n)
            A[right,right] .= real(p)*Matrix{Float64}(I,n,n)
            A[left,right] .= imag(p)*Matrix{Float64}(I,n,n)
            A[right,left] .= -imag(p)*Matrix{Float64}(I,n,n)
            B[left,:] .= Matrix{Float64}(I,n,n)
            C[:,left] .= 2 .* _vf_certificate_ratio.(real.(model.residues[k]),admittance_scale,frequency_scale)
            C[:,right] .= 2 .* _vf_certificate_ratio.(imag.(model.residues[k]),admittance_scale,frequency_scale)
            k+=2
        end
    end
    R = d+transpose(d)
    Abar = A-B*(R\C)
    G,Q = B*(R\transpose(B)),transpose(C)*(R\C)
    qnorm,gnorm=opnorm(Q,Inf),opnorm(G,Inf)
    isfinite(qnorm) && isfinite(gnorm) && qnorm>0 && gnorm>0 || return no
    qm,qe=frexp(qnorm);gm,ge=frexp(gnorm);difference=qe-ge
    balancing=ldexp(sqrt(ldexp(qm/gm,mod(difference,2))),fld(difference,2))
    isfinite(balancing) && balancing>0 || return no
    H = [Abar -G*balancing; Q/balancing -transpose(Abar)]
    all(isfinite,H) || return no
    values = eigvals(H)
    all(isfinite,values) || return no
    crossings = sort!(unique([_vf_certificate_product_ratio(abs(imag(value)),frequency_scale,2pi) for value in values
        if abs(real(value)) <= tol*abs(imag(value))]))
    verified=isempty(crossings) && try
        _vf_storage_witness(model,ci,H,balancing,admittance_scale,frequency_scale;max_bytes,retained_bytes=dense_payload)
    catch error
        # No storage matrix within the resolution of the dense solvers, as
        # for resonances with almost no loss: the proof is inconclusive.
        error isa LinearAlgebra.LAPACKException || rethrow()
        false
    end
    return (certified=verified,method=:hamiltonian,crossings_hz=crossings)
end

# Semidefinite part of a capacitance, off the boundary by its rounding error.
function _vf_semidefinite_part(e)
    values,vectors=eigen(LinearAlgebra.Symmetric((e+transpose(e))/2))
    floor=32eps(Float64)*max(maximum(abs,values),0)
    corrected=vectors*Diagonal(max.(values,floor))*transpose(vectors)
    return (corrected+transpose(corrected))/2
end

# Unconstrained least squares fit for given poles on the scaled axis.
function _vf_free_fit(s,Ys,poles)
    n,m = size(Ys[1],1),length(s)
    basis = _vf_basis(s,poles)
    Ar = vcat(real.(basis),imag.(basis))
    rhs = Matrix{Float64}(undef,2m,n*n)
    for e in 1:n*n,r in 1:m
        rhs[r,e],rhs[m+r,e] = real(Ys[r][e]),imag(Ys[r][e])
    end
    fitted = Ar \ rhs
    residues = [zeros(ComplexF64,n,n) for _ in poles]
    ci = _vf_pair_indices(poles)
    for k in eachindex(poles)
        if ci[k] == 0
            residues[k] .= reshape(view(fitted,k,:),n,n)
        elseif ci[k] == 1
            residues[k] .= reshape(view(fitted,k,:),n,n) + 1im*reshape(view(fitted,k+1,:),n,n)
            residues[k+1] .= conj.(residues[k])
        end
    end
    return residues,Matrix(reshape(fitted[end-1,:],n,n)),Matrix(reshape(fitted[end,:],n,n))
end

# Least squares fit for given poles whose pole terms are positive real one by
# one and whose conductance D and capacitance E are semidefinite. The unknowns
# are positive semidefinite matrices: R of a real pole, aA+bB and aA-bB of a
# pair -a+-ib with the residue A+iB, D and E. The fit without this condition
# is cut off as a start. Accelerated projected gradient steps then let the
# other terms make up for it, which matters when the residues of two poles
# nearly cancel.
function _vf_positive_fit(s,Ys,poles)
    n,m,terms=size(Ys[1],1),length(s),length(poles)+2
    amplitude=maximum(Y->maximum(y->max(abs(real(y)),abs(imag(y))),Y),Ys)
    basis=_vf_basis(s,poles)
    C=vcat(real.(basis),imag.(basis))
    data=Matrix{Float64}(undef,2m,n*n)
    for r in 1:m
        H=Ys[r]./amplitude
        H=(H+transpose(H))/2
        data[r,:].=real.(vec(H))
        data[m+r,:].=imag.(vec(H))
    end
    X=C\data
    ci=_vf_pair_indices(poles)
    for k in eachindex(poles)
        ci[k]==1 || continue
        a,b=-real(poles[k]),imag(poles[k])
        C[:,k],C[:,k+1]=C[:,k]/2a+C[:,k+1]/2b,C[:,k]/2a-C[:,k+1]/2b
        # A keeps its nonnegative eigenvalues and B is limited to |bB|<=aA.
        values,vectors=eigen(LinearAlgebra.Symmetric(reshape(X[k,:],n,n)))
        roots=sqrt.(max.(values,0.0).+1e-10max(last(values),1e-100))
        weight=Diagonal(inv.(roots))*transpose(vectors)
        ratios,turn=eigen(LinearAlgebra.Symmetric(weight*reshape(X[k+1,:],n,n)*transpose(weight)))
        factor=vectors*Diagonal(roots)*turn
        limited=clamp.(b.*ratios,-a,a)
        X[k,:].=vec(factor*Diagonal(a.+limited)*transpose(factor))
        X[k+1,:].=vec(factor*Diagonal(a.-limited)*transpose(factor))
    end
    # Columns of equal length make one step size suit all terms.
    lengths=[norm(view(C,:,j)) for j in 1:terms]
    C./=transpose(lengths)
    X.*=lengths
    factorization=LinearAlgebra.qr(C)
    R=Matrix(factorization.R)
    target=transpose(factorization.Q)*data
    rest=norm(view(target,terms+1:2m,:))
    target=target[1:terms,:]
    remaining(X)=hypot(norm(R*X-target),rest)/norm(data)
    function semidefinite!(X)
        for j in 1:terms
            values,vectors=eigen(LinearAlgebra.Symmetric(reshape(X[j,:],n,n)))
            X[j,:].=vec(vectors*Diagonal(max.(values,0.0))*transpose(vectors))
        end
        return X
    end
    semidefinite!(X)
    curvature=opnorm(R)^2
    V,momentum,previous=X,1.0,remaining(X)
    for step in 1:500
        next=semidefinite!(V-transpose(R)*(R*V-target)/curvature)
        move=next-X
        if dot(V-next,move)>0
            # The momentum points uphill: start it again.
            V,momentum=next,1.0
        else
            grown=(1+sqrt(1+4momentum^2))/2
            V,momentum=next+(momentum-1)/grown*move,grown
        end
        X=next
        if iszero(step%25)
            now=remaining(X)
            (now<1e-10 || now>0.99previous) && break
            previous=now
        end
    end
    parts=X./lengths
    # All terms stay off the boundary, so that rounding cannot decide the
    # exact test of the certificate.
    function inside(j,largest)
        M=reshape(parts[j,:],n,n)
        amplitude*((M+transpose(M))/2+1e-10largest*I)
    end
    residues=[zeros(ComplexF64,n,n) for _ in poles]
    for k in eachindex(poles)
        ci[k]==2 && continue
        largest=maximum(abs,view(parts,k:k+ci[k],:))
        if ci[k]==0
            residues[k].=inside(k,largest)
        else
            plus,minus=inside(k,largest),inside(k+1,largest)
            residues[k].=complex.((plus+minus)/(-2real(poles[k])),(plus-minus)/2imag(poles[k]))
            residues[k+1].=conj.(residues[k])
        end
    end
    d,e=(inside(j,maximum(abs,view(parts,j,:))) for j in (terms-1,terms))
    return residues,d,e
end

# Poles without the one that a new fit of all other terms misses least.
function _vf_fewer_poles(s,poles,residues)
    basis=_vf_basis(s,poles)
    C=vcat(real.(basis),imag.(basis))
    lengths=[norm(view(C,:,j)) for j in axes(C,2)]
    R=LinearAlgebra.qr(C./transpose(lengths)).R
    ci=_vf_pair_indices(poles)
    missed=map(eachindex(poles)) do k
        ci[k]==2 && return Inf
        own=k:k+ci[k]
        others=setdiff(axes(R,2),own)
        parts=hcat(vec(real.(residues[k])),vec(imag.(residues[k])))[:,1:length(own)]
        term=R[:,own]*(lengths[own].*transpose(parts))
        norm(term-R[:,others]*(R[:,others]\term))
    end
    k=argmin(missed)
    return deleteat!(copy(poles),k:k+ci[k])
end

# Passive model for a fit without a certificate: the closest one to the data
# of several. For given poles these are the fit itself if it has a
# certificate, else the fit with positive real pole terms and the fit with
# more conductance. Data with fewer resonances than poles leave a pole without
# a place of its own: it makes up for a small shift of another one by
# residues that nearly cancel, that rounding decides and that no passive model
# can keep. Hence fewer poles follow as long as they can fit the data better
# than the passive models found so far.
function _vf_passive_model(model,certificate,Ys,grid,tol,iterations;max_bytes)
    n,m,order=size(model.d,1),length(Ys),length(model.poles)
    kept=_checked_payload_sum("vector fit repair",_vf_sample_workspace(n),
        _checked_array_payload_bytes(ComplexF64,3,order,n,n),
        _checked_array_payload_bytes(Float64,8,n,n))
    _enforce_payload_limit(_checked_payload_sum("vector fit repair",kept,
        _checked_array_payload_bytes(Float64,8,m,n,n,order+2),
        _checked_array_payload_bytes(Float64,8,m,order+2)),
        max_bytes,"vector fit repair","max_bytes")
    limit=max_bytes-kept
    fs=model.frequencies;scale=2pi*last(fs)
    s=ComplexF64[2pi*1im*f/scale for f in fs]
    variant(poles,residues,d,e)=PlanarRationalModel(poles*scale,residues.*scale,d,e/scale,
        fs,NaN,NaN,false,false,:none,NaN,0.0,0.0)
    deviation(candidate)=first(_vf_fit_errors(candidate,fs,Ys;max_bytes=limit))
    least=max(tol,1e-12maximum(Y->maximum(abs,Y),Ys))
    best,smallest=model,Inf
    poles=model.poles/scale
    while true
        closest=variant(poles,_vf_positive_fit(s,Ys,poles)...)
        proof=planar_rational_certificate(closest;max_bytes=limit)
        error=proof.certified ? deviation(closest) : Inf
        error<smallest && ((best,certificate,smallest)=(closest,proof,error))
        fitted=deviation(model)
        margin=_vf_sampled_passivity(model,grid;tol,max_bytes=limit).margin
        extra=max(-margin,0.0)+least
        # The added conductance alone has the rms value extra/sqrt(n).
        while isfinite(extra) && extra/sqrt(n)-fitted<smallest
            trial=PlanarRationalModel(model.poles,model.residues,model.d+extra*I,model.e,
                fs,NaN,NaN,false,false,:none,NaN,0.0,0.0)
            proof=planar_rational_certificate(trial;max_bytes=limit)
            if proof.certified
                found=deviation(trial)
                found<error && (closest=trial)
                found<smallest && ((best,certificate,smallest)=(trial,proof,found))
                break
            end
            # The energy is negative between crossings; what lacks there is needed.
            crossings=proof.crossings_hz
            middle=[(crossings[k]+crossings[k+1])/2 for k in 1:length(crossings)-1]
            lack=isempty(middle) ? 0.0 : -_vf_sampled_passivity(trial,middle;tol,max_bytes=limit).margin
            extra=max(2extra,extra+lack)
        end
        # The closest passive model has no cancelling residues and shows which
        # pole is not needed.
        poles=_vf_fewer_poles(s,poles,closest.residues)
        isempty(poles) && break
        poles=_vf_relocate(s,Ys,poles,iterations)
        residues,d,e=_vf_free_fit(s,Ys,poles)
        deviation(variant(poles,residues,d,e))<smallest || break
        model=variant(poles,residues,d,_vf_semidefinite_part(e))
        proof=planar_rational_certificate(model;max_bytes=limit)
        if proof.certified
            deviation(model)<smallest && ((best,certificate)=(model,proof))
            break
        end
    end
    return best,certificate
end

"""Fit a real stable shared-pole N-port model from finite Y matrices
(`format=:y`, default) or S matrices (`format=:s`, reference `z0`). The
affine term models capacitance. Poles that lossless data put on the
imaginary axis get the smallest decay that Float64 resolves in the band.

`enforce_passivity=true` projects the affine term to PSD. If the fit then
has no global positive-real certificate, the closest one to the data of
several passive models is returned: the fitted residues with added
conductance, the best fit whose pole terms are positive real one by one, or
a model with fewer than `order` poles, when the data do not need all of
them. The model records the conductance and capacitance changes and the
resulting fit error. A warning tells when it is far above the error of the
fit alone; another `order` can then help. Native MNA S blocks are preferable
for ideal shorts/thrus whose Y conversion is singular. `max_bytes` bounds
fit workspace before converting input data or allocating fit matrices.

`order` is the number of poles and `iterations` that of the steps which move
them. The model records its passivity at `n_passivity` frequencies; there, the
smallest eigenvalue of the conductance may be negative by `passivity_tol` [S]."""
function planar_fit_rational(series::AbstractVector{<:AbstractMatrix},
        frequencies::AbstractVector{<:Real};format::Symbol=:y,z0=50.0,
        order::Integer=4,iterations::Integer=8,enforce_passivity::Bool=true,
        passivity_tol::Real=1e-9,n_passivity::Integer=max(257,8length(frequencies)),
        max_bytes::Integer=_default_max_dense_payload_bytes())
    m = length(series)
    m == length(frequencies) && m >= 3 || throw(ArgumentError("fit requires at least three matching samples"))
    order >= 1 && iterations >= 0 || throw(ArgumentError("order must be positive and iterations nonnegative"))
    order+2 < 2m || throw(ArgumentError("fit order exceeds the sample capacity"))
    isfinite(passivity_tol) && passivity_tol >= 0 && n_passivity >= 2 ||
        throw(ArgumentError("invalid passivity tolerance/grid"))
    format in (:y,:s) || throw(ArgumentError("fit format must be :y or :s"))
    n = size(series[1],1)
    n > 0 && all(Y -> size(Y)==(n,n) && all(isfinite,Y),series) ||
        throw(ArgumentError("fit matrices must be finite, square, and have equal sizes"))
    all(f -> isfinite(f) && f > 0,frequencies) || throw(ArgumentError("fit frequencies must be finite and positive"))
    # QR elimination avoids the giant sparse-in-structure shared solve.
    # Sorting and storing frequencies also own sample-sized arrays; reject
    # insufficient workspace before creating those arrays.
    _enforce_payload_limit(_checked_payload_sum("vector fit",
        _checked_array_payload_bytes(ComplexF64,m,n,n),
        _checked_array_payload_bytes(Float64,8,m,n,n,order+2),
        _checked_array_payload_bytes(Float64,8,m,order+2),
        _checked_array_payload_bytes(ComplexF64,2,order+2,n,n),
        _checked_array_payload_bytes(Float64,3,n_passivity),_vf_sample_workspace(n)),
        max_bytes,"vector fit","max_bytes")
    perm = sortperm(frequencies)
    fs = Float64.(frequencies[perm])
    all(diff(fs) .> 0) || throw(ArgumentError("fit frequencies must be distinct"))
    Ys = Matrix{ComplexF64}[]
    for index in perm
        # Preserve the same dense workspace while checking each stored
        # component before it can disappear or become nonfinite.
        H = Matrix{ComplexF64}(undef,n,n)
        for (entry,value) in enumerate(series[index])
            H[entry] = _planar_stored_phasor(value)
        end
        if format === :s
            references=_circuit_z0(z0,n;freq=frequencies[index])
            H = planar_s_to_y(H,references;max_bytes)
        end
        push!(Ys,H)
    end
    scale = 2pi*last(fs)
    s = ComplexF64[2pi*1im*f/scale for f in fs]
    poles = ComplexF64[]
    betas = order÷2 <= 1 ? [0.5*(first(fs)/last(fs)+1)] :
        collect(range(first(fs)/last(fs),1.0;length=order÷2))
    for beta in betas
        length(poles)+2 <= order || break
        push!(poles,complex(-beta/100,beta),complex(-beta/100,-beta))
    end
    isodd(order) && push!(poles,complex(-0.5,0.0))
    poles = _vf_relocate(s,Ys,_vf_sort(poles),iterations)
    residues,d,e = _vf_free_fit(s,Ys,poles)
    residues .*= scale
    e ./= scale
    poles .*= scale
    fitted_d,fitted_e = d,e
    capacitance_adjustment = 0.0
    if enforce_passivity
        e = _vf_semidefinite_part(e)
        capacitance_adjustment = norm(e-fitted_e)
    end
    # QR/relocation arrays are finished. Release them before sampled checks
    # and certificates, which share the same budget with the fitted model.
    perm=s=betas=nothing
    provisional = PlanarRationalModel(poles,residues,d,e,fs,NaN,NaN,false,false,:none,NaN,0,capacitance_adjustment)
    seen=Base.IdSet{Any}()
    retained=_checked_payload_sum("retained vector fit",
        (_subdivision_retained_payload(array,seen) for array in (fs,Ys,poles,residues,d,e,fitted_e))...)
    grid = collect(range(0.0,last(fs);length=n_passivity))
    check = _vf_sampled_passivity(provisional,grid;tol=passivity_tol,max_bytes=max_bytes-retained)
    margin,shift = check.margin,0.0
    check=nothing
    retained=_checked_payload_sum("retained vector fit sampling",retained,
        _subdivision_retained_payload(grid,seen))
    certificate = planar_rational_certificate(provisional;max_bytes=max_bytes-retained)
    retained=_checked_payload_sum("retained vector fit certificate",retained,
        _subdivision_retained_payload(certificate.crossings_hz,seen))
    rms,relative = _vf_fit_errors(provisional,fs,Ys;max_bytes=max_bytes-retained)
    if enforce_passivity && !certificate.certified
        model,certificate = _vf_passive_model(provisional,certificate,Ys,grid,
            passivity_tol,iterations;max_bytes=max_bytes-retained)
        poles,residues,d,e = model.poles,model.residues,model.d,model.e
        added = d-fitted_d
        shift = max(0.0,last(eigvals(LinearAlgebra.Symmetric((added+transpose(added))/2))))
        capacitance_adjustment = norm(e-fitted_e)
        retained=_checked_payload_sum("retained passive model",retained,
            (_subdivision_retained_payload(array,seen) for array in (poles,residues,d,e))...)
        margin = _vf_sampled_passivity(model,grid;tol=passivity_tol,max_bytes=max_bytes-retained).margin
        fit_error = relative
        rms,relative = _vf_fit_errors(model,fs,Ys;max_bytes=max_bytes-retained)
        relative > max(1e-2,10fit_error) && @warn "The passive model deviates from the data by " *
            "$(round(relative;sigdigits=2)) (relative rms), the fit alone by $(round(fit_error;sigdigits=2)). " *
            "Try another order; data that are not passive cannot be fitted better."
    end
    # The certificate covers all frequencies; sampling can only add rounding.
    return PlanarRationalModel(poles,residues,d,e,fs,rms,
        relative,certificate.certified || margin>=-passivity_tol,
        certificate.certified,certificate.method,margin,shift,capacitance_adjustment)
end

function _vf_spice_damping(io,node,alpha)
    resistance=inv(alpha)
    if isfinite(resistance)
        println(io,"R",node," ",node," 0 ",resistance)
    else
        # A finite decay rate can have an unrepresentable reciprocal.
        # The self-controlled current source is the same conductance,
        # retaining that stable pole with a finite SPICE coefficient.
        println(io,"Gdecay",node," ",node," 0 ",node," 0 ",alpha)
    end
    return nothing
end

"""Write an N-port SPICE `.subckt` realizing the fitted admittance
exactly with real R/C elements and controlled sources. Pole equations
and state voltages are scaled by their decay rate where representable;
the affine term uses copied input voltages and sensed
capacitor currents. The final `dm_ref` terminal is a floating reference.
Auxiliary state voltages use node `0` to avoid subtracting tiny state
voltages from a large reference voltage; all external current and voltage
couplings use the declared reference terminal.
Export preserves the
model's sampled passivity status and reported fit error in comments.
`subckt_name` names the subcircuit and `port_names` its ports, by default
`p1`, `p2` and so on."""
function planar_write_spice(model::PlanarRationalModel,path::AbstractString;
        subckt_name::AbstractString="diffmom_nport",port_names=nothing)
    n = size(model.d,1)
    size(model.d)==size(model.e)==(n,n) && length(model.residues)==length(model.poles) ||
        throw(ArgumentError("invalid rational model dimensions"))
    ports = port_names === nothing ? ["p$p" for p in 1:n] : String.(port_names)
    length(ports)==n && length(unique(lowercase.(ports)))==n &&
        all(p -> occursin(r"^[A-Za-z][A-Za-z0-9_]*$",p) &&
            lowercase(p)!="gnd" && !startswith(lowercase(p),"dm_"),ports) ||
        throw(ArgumentError("SPICE port names must be distinct identifiers outside the dm_ namespace"))
    occursin(r"^[A-Za-z][A-Za-z0-9_]*$",subckt_name) ||
        throw(ArgumentError("invalid SPICE subcircuit name"))
    all(p -> isfinite(p) && real(p)<0,model.poles) ||
        throw(ArgumentError("SPICE export requires stable finite poles"))
    ci = _vf_pair_indices(model.poles)
    all(isfinite,model.d) && all(isfinite,model.e) &&
        all(R -> size(R)==(n,n) && all(isfinite,R),model.residues) ||
        throw(ArgumentError("rational model coefficients are invalid"))
    # Real realization requires a real residue at every real pole and
    # conjugate residues at each complex pair.
    for k in eachindex(ci)
        if ci[k]==0
            iszero(imag(model.poles[k])) && all(x->iszero(imag(x)),model.residues[k]) ||
                throw(ArgumentError("real pole has a complex residue"))
        elseif ci[k]==1
            model.poles[k+1]==conj(model.poles[k]) &&
                all(i->model.residues[k+1][i]==conj(model.residues[k][i]),eachindex(model.residues[k])) ||
                throw(ArgumentError("pole residues are not conjugate pairs"))
        end
    end
    open(path,"w") do io
        println(io,"* DiffMoM real stable N-port admittance model")
        println(io,"* relative_rms_error: ",model.relative_rms_error)
        println(io,"* sampled_passive: ",model.sampled_passive,
            "  checked_margin: ",model.passivity_margin,"  conductance_shift: ",model.passivity_shift)
        println(io,"* globally_passive: ",model.globally_passive,
            "  certificate: ",model.passivity_method,"  capacitance_adjustment: ",model.capacitance_adjustment)
        println(io,".subckt ",subckt_name," ",join(ports," ")," dm_ref")
        for i in 1:n,j in 1:n
            iszero(model.d[i,j]) || println(io,"Gd",i,"_",j," ",ports[i],
                " dm_ref ",ports[j]," dm_ref ",model.d[i,j])
        end
        for j in 1:n
            any(!iszero,view(model.e,:,j)) || continue
            println(io,"Edm_copy",j," dm_v",j," 0 ",ports[j]," dm_ref 1")
            println(io,"Vdm_sense",j," dm_v",j," dm_c",j," 0")
            println(io,"Cdm_affine",j," dm_c",j," 0 1")
            for i in 1:n
                iszero(model.e[i,j]) || println(io,"Fdm_affine",i,"_",j,
                    " ",ports[i]," dm_ref Vdm_sense",j," ",model.e[i,j])
            end
        end
        state = 0
        k = 1
        while k <= length(model.poles)
            alpha = -real(model.poles[k])
            scale=max(1.0,alpha)
            for j in 1:n
                # Keep DC state voltages and output gains balanced together.
                # When a residue/alpha ratio cannot be stored, retain the
                # finite original residue scale for that input column.
                state_scale=all(r->isfinite(real(r)/alpha) && isfinite(imag(r)/alpha),
                    view(model.residues[k],:,j)) ? alpha : scale
                state += 1
                u = "dm_u$state"
                println(io,"C",u," ",u," 0 ",inv(scale))
                _vf_spice_damping(io,u,alpha/scale)
                # Paired states use twice the input drive and undoubled
                # residues. This retains finite coefficients even when
                # doubling a valid real/imaginary residue would overflow.
                println(io,"Gin",u," ",u," 0 ",ports[j]," dm_ref ",
                    (ci[k]==0 ? -1 : -2)*(state_scale/scale))
                if ci[k]==0
                    for i in 1:n
                        gain = real(model.residues[k][i,j])/state_scale
                        iszero(gain) || println(io,"Gs",u,"_",i," ",ports[i],
                            " dm_ref ",u," 0 ",gain)
                    end
                else
                    state += 1
                    v = "dm_u$state"
                    beta = imag(model.poles[k])/scale
                    println(io,"C",v," ",v," 0 ",inv(scale))
                    _vf_spice_damping(io,v,alpha/scale)
                    println(io,"Gx",u,"_",v," ",u," 0 ",v," 0 ",beta)
                    println(io,"Gx",v,"_",u," ",v," 0 ",u," 0 ",-beta)
                    for i in 1:n
                        residue = model.residues[k][i,j]
                        for (node,gain) in ((u,real(residue)/state_scale),(v,-imag(residue)/state_scale))
                            iszero(gain) || println(io,"Gs",node,"_",i," ",ports[i],
                                " dm_ref ",node," 0 ",gain)
                        end
                    end
                end
            end
            k += ci[k]==0 ? 1 : 2
        end
        println(io,".ends ",subckt_name)
    end
    return path
end
