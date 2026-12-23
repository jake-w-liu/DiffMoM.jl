export PlanarContractedResult, PlanarSourceResult, planar_contract_ports, solve_planar_contracted

"""A raw planar result with real voltage-contract matrix `contraction`.
Raw port voltages equal `contraction*voltages`; conjugate port currents
are `transpose(contraction)*raw_currents`. `currents,y,s` use the contracted
ports, and `raw` retains the complete source geometry and factor/operator.
`problem` may preserve an original problem's port metadata after refinement."""
struct PlanarContractedResult{R,T<:Complex}
    raw::R
    problem::PlanarProblem
    freq::ComplexF64
    omega::ComplexF64
    contraction::Matrix{Float64}
    z0::Vector{ComplexF64}
    currents::Matrix{T}
    y::Matrix{ComplexF64}
    s::Matrix{ComplexF64}
end

"""Apply original physical ports' per-frequency reference-plane
contracts to a contracted solution, preserving raw geometry and currents."""
function planar_reference_planes(raw::PlanarContractedResult;kw...)
    length(raw.problem.ports)==size(raw.y,1) || throw(ArgumentError(
        "contracted reference planes require original physical port metadata"))
    return _planar_reference_planes(raw;kw...)
end

"""Physical EM source solution driven by voltage contracts directly.
`currents,y,s` have one column/port per physical contract, while `problem`
retains the complete raw source geometry. A dense solve retains the
two-sided equilibrated factorization and `basis_scale`; an FFT solve
retains `operator`. `relative_residuals` are independently recomputed
voltage residuals after dividing Galerkin rows by their trace measure;
`galerkin_relative_residuals` also reports the unscaled residual. Dense
residuals are available for retained and compact dense solutions. At low
frequencies the coefficients can have the type `Complex{BigFloat}`, see
[`solve_planar`](@ref)."""
struct PlanarSourceResult{F,O,T<:Complex}
    problem::PlanarProblem
    freq::ComplexF64
    omega::ComplexF64
    contraction::Matrix{Float64}
    z0::Vector{ComplexF64}
    z_mom::Union{Nothing,Matrix{ComplexF64}}
    lu_fact::F
    operator::O
    basis_scale::Vector{Float64}
    currents::Matrix{T}
    y::Matrix{ComplexF64}
    s::Matrix{ComplexF64}
    iterations::Vector{Int}
    relative_residuals::Vector{Float64}
    galerkin_relative_residuals::Vector{Float64}
end

# Preserve the original explicit two-parameter constructor's ComplexF64
# current storage. Solvers infer their owned current type through the outer
# constructor; callers opting into a wider explicit type use all parameters.
PlanarSourceResult{F,O}(args...) where {F,O} = PlanarSourceResult{F,O,ComplexF64}(args...)

_planar_coefficient_columns(raw::Union{PlanarResult,PlanarUFFTResult,PlanarContractedResult,PlanarSourceResult})=raw.currents
_planar_coefficient_columns(raw::PlanarCalibratedResult)=_planar_current_product(raw.raw.currents,raw.gap_voltage_transfer)
_planar_raw_problem(raw::PlanarCalibratedResult)=raw.raw.problem
_planar_raw_problem(raw)=raw.problem
_planar_raw_frequency(raw::PlanarCalibratedResult)=raw.raw.freq
_planar_raw_frequency(raw)=raw.freq
_planar_raw_omega(raw::PlanarCalibratedResult)=raw.raw.omega
_planar_raw_omega(raw)=raw.omega

function _planar_contract_payload(nb,nraw,n)
    return _checked_payload_sum("planar port contraction",
        _checked_array_payload_bytes(Float64,nraw,n),
        _checked_array_payload_bytes(ComplexF64,nb,n),
        _checked_array_payload_bytes(ComplexF64,nraw,n),
        _checked_array_payload_bytes(ComplexF64,5,n,n),
        _checked_array_payload_bytes(Float64,2,n),
        _checked_array_payload_bytes(ComplexF64,n),
        _checked_array_payload_bytes(Int,n))
end

"""Contract physical raw port sources into original terminal contracts.
`C` must be finite, real, and have independent columns. `z0` supplies the
positive reference impedances of the contracted ports. Optional `problem`
retains original port geometry/metadata, as for axial refinement. The
returned coefficient columns are `raw.currents*C`, admittance is
`transpose(C)*raw.y*C`, and raw data are unchanged. `max_bytes` bounds the
new wrapper's array workspace; callers retaining raw solves should reserve
their payload separately."""
function planar_contract_ports(raw::Union{PlanarResult,PlanarUFFTResult,
        PlanarCalibratedResult,PlanarContractedResult,PlanarSourceResult},C::AbstractMatrix{<:Real};
        z0=50.0,problem::Union{Nothing,PlanarProblem}=nothing,
        max_bytes::Integer=_default_max_dense_payload_bytes())
    nraw,n=size(C)
    nraw==size(raw.y,1) && 1<=n<=nraw && all(isfinite,C) ||
        throw(ArgumentError("port contraction must be finite and match raw ports"))
    nb=size(raw isa PlanarCalibratedResult ? raw.raw.currents : raw.currents,1)
    source=raw isa PlanarCalibratedResult ? raw.raw.currents : raw.currents
    payload=_planar_contract_payload(nb,nraw,n)
    if eltype(source)!==ComplexF64
        bits=_planar_current_precision(source)
        payload=_checked_payload_sum("wide planar contraction",payload,
            _checked_array_payload_bytes(UInt8,_planar_wide_complex_payload(bits),nb,n),
            _checked_array_payload_bytes(UInt8,_planar_wide_scalar_payload(bits),4))
    end
    _enforce_payload_limit(payload,max_bytes,"planar port contraction","max_bytes")
    stored=Matrix{Float64}(C)
    all(isfinite,stored) || throw(ArgumentError("port contraction must fit finite Float64 values"))
    LinearAlgebra.rank(stored)==n || throw(ArgumentError("port voltage contracts must have independent columns"))
    refs=_circuit_z0(z0,n;freq=real(_planar_raw_frequency(raw)))
    problem===nothing || length(problem.ports)==n || throw(ArgumentError(
        "original problem port metadata must match contraction columns"))
    coefficients=if raw isa PlanarCalibratedResult
        _planar_current_product(raw.raw.currents,raw.gap_voltage_transfer*stored)
    else
        _planar_current_product(raw.currents,stored)
    end
    Y=Matrix{ComplexF64}(transpose(stored)*raw.y*stored)
    S=planar_y_to_s(Y,refs)
    return PlanarContractedResult(raw,problem===nothing ? _planar_raw_problem(raw) : problem,
        ComplexF64(_planar_raw_frequency(raw)),ComplexF64(_planar_raw_omega(raw)),stored,refs,
        coefficients,Y,S)
end

function _planar_contracted_rhs!(rhs,prob,C,q)
    fill!(rhs,0)
    for b in eachindex(prob.basis.kind)
        p=prob.basis.port[b]
        p==0 && continue
        rhs[b]=-_planar_port_sign(prob.ports[p])*_planar_port_weight(prob.basis,b)*C[p,q]
    end
    return rhs
end

function _planar_source_y(prob,C,X)
    n=size(C,2);Y=zeros(ComplexF64,n,n)
    if eltype(X)!==ComplexF64
        bits=_planar_current_precision(X)
        # Each terminal sum owns two accumulators and reuses one coefficient
        # and one product. Round only the complete terminal reaction.
        re,im,coefficient,product=_planar_wide_dot_scratch(bits)
        for q in 1:n,r in 1:n
            _planar_wide_set!(re,0.);_planar_wide_set!(im,0.)
            for b in eachindex(prob.basis.kind)
                p=prob.basis.port[b];p==0 && continue
                weight=_planar_port_sign(prob.ports[p])*_planar_port_weight(prob.basis,b)
                _planar_wide_set!(coefficient,C[p,r]*weight)
                _planar_wide_mul!(product,coefficient,real(X[b,q]));_planar_wide_add!(re,re,product)
                _planar_wide_mul!(product,coefficient,imag(X[b,q]));_planar_wide_add!(im,im,product)
            end
            Y[r,q]=_planar_stored_phasor(complex(re,im))
        end
        return Y
    end
    for b in eachindex(prob.basis.kind)
        p=prob.basis.port[b]
        p==0 && continue
        weight=_planar_port_sign(prob.ports[p])*_planar_port_weight(prob.basis,b)
        for q in 1:n,r in 1:n
            Y[r,q]+=C[p,r]*weight*X[b,q]
        end
    end
    return Y
end

@inline function _planar_source_residuals!(residual,rhs,weights,A,x)
    residual.=rhs./weights
    source_voltage_norm=norm(residual)
    mul!(residual,A,x);residual.-=rhs
    galerkin=norm(residual)/norm(rhs)
    residual./=weights
    return norm(residual)/source_voltage_norm,galerkin
end

"""Solve only the physical port combinations `Vraw=C*V`.
The real, finite, independent columns of `C` define voltage contracts;
terminal currents are the power-conjugate `transpose(C)*Iraw`.
This avoids allocating or solving independently driven raw layer sources.
Returns [`PlanarContractedResult`](@ref), whose `raw` source solution has
the physical coefficient columns and complete EM geometry/factor. `method`
has the values of [`solve_planar`](@ref).

Both solver paths equilibrate differing sheet-width and via-area measures.
Dense uniform trace measures use unit scaling: global rescaling cannot
improve conditioning and introduces avoidable rounding. The iteration has the
preconditioner and the `memory` and `max_memory` of [`solve_planar_ufft`](@ref).
Iterative FFT `rtol` gates
the independently recomputed voltage-normalized
full-operator residual; the unscaled Galerkin residual is also retained.
The latter mixes different sheet and via row units. Dense `retain_matrix`
controls retention of the original unscaled matrix. Both dense modes
check the original physical equations against `rtol`. Wider owned currents
and an original-matrix factorization recover cancellation-sensitive cases;
failure to meet the requested target raises an error. Compact dense assembly
reuses its real and imaginary reaction accumulators for physical checks. `z0`
gives the references of the combined ports. Optional `problem`
preserves original physical port metadata. `max_bytes` preflights owned
numeric payloads across assembly, factor/operator, Krylov work and results."""
function solve_planar_contracted(prob::PlanarProblem,freq::Number,C::AbstractMatrix{<:Real};
        z0=50.,problem::Union{Nothing,PlanarProblem}=nothing,method::Symbol=:auto,
        retain_matrix::Bool=true,rtol::Union{Nothing,Real}=nothing,maxiter::Integer=0,
        memory::Integer=50,restart::Bool=true,precondition::Bool=true,
        max_memory::Union{Nothing,Integer}=nothing,
        max_bytes::Integer=_default_max_dense_payload_bytes(),kw...)
    method in (:auto,:dense,:dense_fft,:ufft) || throw(ArgumentError("method must be :auto, :dense, :dense_fft or :ufft"))
    omega=2pi*ComplexF64(freq)
    isfinite(omega) && real(omega)>0 || throw(ArgumentError("frequency must be finite with Re>0"))
    nr,n=size(C);nb=planar_basis_count(prob.basis)
    nr==length(prob.ports) && 1<=n<=nr && all(isfinite,C) ||
        throw(ArgumentError("port contraction must be finite and match raw ports"))
    problem===nothing || length(problem.ports)==n || throw(ArgumentError(
        "original problem port metadata must match contraction columns"))
    declared=something(max_memory,0)
    tolerance=Float64(something(rtol,_PLANAR_UFFT_RTOL))
    0<tolerance<1 && 0<=maxiter<=typemax(Int) && 1<=memory<=typemax(Int) && declared>=0 ||
        throw(ArgumentError("invalid Krylov tolerance or iteration limits"))
    _planar_check_mode_counts(prob.grid;kw...)
    mem=restart ? min(BigInt(max(declared,memory)),BigInt(nb)) :
        max(BigInt(memory),iszero(maxiter) ? 2BigInt(nb) : BigInt(maxiter))
    common=_checked_payload_sum("contracted source solve",
        _checked_array_payload_bytes(Float64,4,nr,n), # contract validation/workspace
        _checked_array_payload_bytes(Float64,2,nb),
        _checked_array_payload_bytes(ComplexF64,nb,n),
        _checked_array_payload_bytes(ComplexF64,4,nb),
        _checked_array_payload_bytes(ComplexF64,5,n,n),
        _checked_array_payload_bytes(Float64,4,n),
        _checked_array_payload_bytes(ComplexF64,n),
        _checked_array_payload_bytes(Int,n))
    work=method!==:ufft ? _checked_dense_lu_work_bytes(ComplexF64,nb,
        2,common;label="contracted dense source solve") :
        _checked_payload_sum("contracted FFT source solve",common,_planar_krylov_bytes(nb,mem))
    _enforce_payload_limit(work,max_bytes,"contracted source solve","max_bytes")
    stored=Matrix{Float64}(C)
    all(isfinite,stored) && LinearAlgebra.rank(stored)==n ||
        throw(ArgumentError("port voltage contracts must have finite independent Float64 columns"))
    refs=_circuit_z0(z0,n;freq=real(freq))
    weights=Float64[_planar_port_weight(prob.basis,b) for b in 1:nb]
    all(w->isfinite(w) && w>0,weights) || throw(ArgumentError("source basis has invalid trace measure"))
    uniform=!isempty(weights) && all(==(weights[1]),weights)
    scale=precondition && (method===:ufft || !uniform) ? inv.(weights) : ones(Float64,nb)
    X=Matrix{ComplexF64}(undef,nb,n)
    rhs=zeros(ComplexF64,nb);residual=similar(rhs)
    iterations=zeros(Int,n);voltage_residuals=Float64[];galerkin_residuals=Float64[]
    Z=nothing;F=nothing;A=nothing
    method===:auto && (method=_planar_dense_method(prob,freq,BigInt(max_bytes)-common-
        _checked_array_payload_bytes(ComplexF64,nb,nb,2);kw...))
    if method!==:ufft
        compact_components=!retain_matrix && method===:dense
        assembly_reserve=_checked_payload_sum("contracted assembly reservation",common,
            _checked_array_payload_bytes(ComplexF64,nb,nb,compact_components ? 0 : 1))
        original=method===:dense_fft ?
            assemble_planar_z_ufft(prob,freq;max_bytes=max_bytes-assembly_reserve,kw...) :
            assemble_planar_z(prob.stack,prob.grid,prob.sheets,prob.basis,omega;
                vias=prob.vias,vols=prob.vols,bricks=prob.bricks,
                _retain_components=compact_components,
                max_bytes=max_bytes-assembly_reserve,kw...)
        all(isfinite,original) || throw(ArgumentError("nonfinite planar source matrix"))
        scaled=compact_components ? original.matrix : copy(original)
        if precondition && !uniform
            for q in 1:nb,p in 1:nb
                scaled[p,q]*=scale[p]*scale[q]
            end
        end
        F=lu!(scaled;check=false)     # the check below computes the currents anew after a zero pivot
        for q in 1:n
            _planar_contracted_rhs!(rhs,prob,stored,q)
            norm(rhs)>0 || throw(ArgumentError("physical port $q has no source excitation"))
            X[:,q].=scale.*rhs
        end
        ldiv!(F,X)
        X .*= scale
        X,voltage_residuals,galerkin_residuals=_planar_dense_checked_currents(X,original,F,prob,omega,
            work,max_bytes;contracts=stored,scale,rtol=tolerance,kw...)
        Z=retain_matrix ? original : nothing
    else
        A=planar_ufft_operator(prob,freq;max_bytes=max_bytes-work,kw...)
        spare=max_bytes-work-_planar_fft_layout(prob,false;kw...).payload
        M,(N,kept)=precondition ? (Diagonal(scale),
            _planar_ufft_preconditioner(prob,A,omega,weights,spare)) : (I,(I,0))
        ceiling=max_memory===nothing && restart ? _planar_krylov_ceiling(nb,Int(mem),spare-kept) : mem
        change=0.
        for q in 1:n
            _planar_contracted_rhs!(rhs,prob,stored,q)
            source_scale=maximum(abs,rhs)
            isfinite(source_scale) && source_scale>0 || throw(ArgumentError(
                "physical port $q must have finite nonzero source excitation"))
            # Normalize so that small voltage contracts retain the same
            # relative solve accuracy.
            rhs ./= source_scale
            x,_,_,count=_planar_ufft_gmres_adaptive(A,rhs,tolerance,Int(maxiter),
                memory,ceiling,restart,M,N,residual,weights)
            x .*= source_scale
            _planar_contracted_rhs!(rhs,prob,stored,q)
            vr,gr=_planar_source_residuals!(residual,rhs,weights,A,x)
            _planar_ufft_gate(A,x,weights,norm(rhs./weights),vr,rtol,"contracted FFT port $q",count)
            change=max(change,_planar_ufft_rounding_error(A,x,rhs,.-residual.*weights,M,N,weights))
            X[:,q].=x;iterations[q]=count
            push!(voltage_residuals,vr);push!(galerkin_residuals,gr)
        end
        _planar_warn_rounding(change,freq,_PLANAR_UFFT_REMEDY)
    end
    Y=_planar_source_y(prob,stored,X);S=planar_y_to_s(Y,refs)
    raw=PlanarSourceResult(prob,ComplexF64(freq),omega,stored,refs,Z,F,A,scale,
        X,Y,S,iterations,voltage_residuals,galerkin_residuals)
    return PlanarContractedResult(raw,problem===nothing ? prob : problem,
        ComplexF64(freq),omega,stored,refs,X,Y,S)
end

"""Reconstruct currents for contracted terminal voltages or incident
power waves. The default drives one contracted port at one volt. Sources
map through the retained voltage contraction into the raw physical solve."""
function planar_current_maps(result::PlanarContractedResult;port::Integer=1,
        voltages=nothing,incident_waves=nothing,kw...)
    n=length(result.z0)
    voltages!==nothing && incident_waves!==nothing && throw(ArgumentError(
        "provide voltages or incident_waves"))
    supplied=voltages===nothing ? incident_waves : voltages
    v=if supplied===nothing
        1<=port<=n || throw(ArgumentError("contracted port index is invalid"))
        a=zeros(ComplexF64,n);a[port]=1;a
    else
        supplied isa AbstractVector && length(supplied)==n && all(isfinite,supplied) ||
            throw(ArgumentError("contracted excitation must be finite and match ports"))
        _planar_stored_phasor.(supplied)
    end
    incident_waves===nothing || (v=_planar_wave_voltage(result.s,v,result.z0))
    if result.raw isa PlanarSourceResult && result.currents===result.raw.currents
        return planar_current_maps(result.raw;voltages=v,kw...)
    end
    return planar_current_maps(result.raw;voltages=result.contraction*v,kw...)
end

"""Reconstruct a directly driven source solution in its physical port
basis. `incident_waves` uses the stored physical reference impedances;
the raw source geometry is retained for every conductor map."""
function planar_current_maps(source::PlanarSourceResult;port::Integer=1,
        voltages=nothing,incident_waves=nothing,
        z_fraction::Real=.5,max_bytes::Integer=_default_max_dense_payload_bytes())
    n=length(source.z0)
    voltages!==nothing && incident_waves!==nothing && throw(ArgumentError(
        "provide voltages or incident_waves"))
    nb=size(source.currents,1)
    product_bytes=eltype(source.currents)===ComplexF64 ?
        _checked_array_payload_bytes(ComplexF64,nb) :
        _planar_owned_current_product_payload(_planar_current_precision(source.currents),nb)
    reserve=_checked_payload_sum("physical source current excitation",product_bytes,
        _checked_array_payload_bytes(ComplexF64,3,n))
    _enforce_payload_limit(reserve,max_bytes,"physical source current excitation","max_bytes")
    supplied=voltages===nothing ? incident_waves : voltages
    v=if supplied===nothing
        1<=port<=n || throw(ArgumentError("physical port index is invalid"))
        a=zeros(ComplexF64,n);a[port]=1;a
    else
        supplied isa AbstractVector && length(supplied)==n && all(isfinite,supplied) ||
            throw(ArgumentError("physical excitation must be finite and match ports"))
        _planar_stored_phasor.(supplied)
    end
    all(isfinite,v) || throw(ArgumentError("physical excitation must fit finite ComplexF64 values"))
    incident_waves===nothing || (v=_planar_wave_voltage(source.s,v,source.z0))
    return _planar_current_maps_from_coefficients(source.problem,_planar_current_product(source.currents,v);
        z_fraction,max_bytes=max_bytes-reserve)
end
