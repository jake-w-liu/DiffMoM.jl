# PlanarSolve.jl — Port excitation, solve, and network-parameter extraction
#
# Port model (Rautio & Harrington 1987 / co-calibrated port theory): a port
# is an infinitesimal gap-voltage source placed between the metal edge and
# the adjacent sidewall (wall port) or inside the sheet (internal port).
# The Galerkin RHS for a gap voltage V on basis b of lateral width w_b is
#     rhs_b = -s_q * w_b * V        (induced E cancels applied E on metal)
# where s_q = +1 for :west/:south ports and -1 for :east/:north ports so
# that positive V drives current *into* the network on every wall.  The
# port current into the network is I_p = s_p * sum_b w_b * i_b, hence
#     Y[p,q] = -s_p s_q * sum_{b in p, b' in q} w_b Z^{-1}[b,b'] w_b'.
# S-parameters follow from S = (I - Z0*Y)(I + Z0*Y)^{-1}.

export PlanarProblem, PlanarResult
export build_planar_problem, solve_planar, planar_sparams
export planar_y_to_s, write_touchstone

"""Assembled-ready planar problem: stackup, grid, sheets, ports, via
levels, and the rooftop basis built from them."""
struct PlanarProblem
    stack::PlanarStackup
    grid::CellGrid
    sheets::Vector{SheetLevel}
    ports::Vector{PlanarPort}
    vias::Vector{ViaLevel}
    basis::PlanarBasisSet
    vols::Vector{VolLevel}
    bricks::Vector{BrickLevel}
end

# convenience constructors: no via/volume/brick levels, or via only
PlanarProblem(stack::PlanarStackup, grid::CellGrid,
    sheets::Vector{SheetLevel}, ports::Vector{PlanarPort},
    basis::PlanarBasisSet) =
    PlanarProblem(stack, grid, sheets, ports, ViaLevel[], basis,
        VolLevel[], BrickLevel[])
PlanarProblem(stack::PlanarStackup, grid::CellGrid,
    sheets::Vector{SheetLevel}, ports::Vector{PlanarPort},
    vias::Vector{ViaLevel}, basis::PlanarBasisSet) =
    PlanarProblem(stack, grid, sheets, ports, vias, basis, VolLevel[],
        BrickLevel[])
PlanarProblem(stack::PlanarStackup, grid::CellGrid,
    sheets::Vector{SheetLevel}, ports::Vector{PlanarPort},
    vias::Vector{ViaLevel}, basis::PlanarBasisSet,
    vols::Vector{VolLevel}) =
    PlanarProblem(stack, grid, sheets, ports, vias, basis, vols,
        BrickLevel[])

"""Validate the stackup/ports and build the rooftop basis; every port must
claim at least one wall-connected edge.  `vias` adds z-directed via
columns on `ViaLevel`s (uniform and up-tapered profiles per cell);
`vols` adds thick-metal volume rooftops on `VolLevel`s (x- and
y-directed volume current distributed uniformly through each level's
layer).  `bricks` adds dielectric-brick polarization cells on
`BrickLevel`s (x/y/z-directed pulses through each level's layer).
Every level's `layer` must lie inside the stackup."""
function build_planar_problem(stack::PlanarStackup, grid::CellGrid,
        sheets::Vector{SheetLevel}, ports::Vector{PlanarPort};
        vias::Vector{ViaLevel}=ViaLevel[],
        vols::Vector{VolLevel}=VolLevel[],
        bricks::Vector{BrickLevel}=BrickLevel[])
    planar_validate(stack)
    stack.a == grid.a && stack.b == grid.b || throw(ArgumentError(
        "stackup box dimensions must match the cell grid"))
    isempty(ports) &&
        throw(ArgumentError("at least one port is required"))
    L = length(stack.layers)
    for (vl, vlvl) in enumerate(vias)
        1 <= vlvl.layer <= L || throw(ArgumentError(
            "vias[$vl] layer $(vlvl.layer) outside 1:$L"))
    end
    for (vl, vlvl) in enumerate(vols)
        1 <= vlvl.layer <= L || throw(ArgumentError(
            "vols[$vl] layer $(vlvl.layer) outside 1:$L"))
    end
    for (vl, brick) in enumerate(bricks)
        1 <= brick.layer <= L || throw(ArgumentError(
            "bricks[$vl] layer $(brick.layer) outside 1:$L"))
        size(brick.mask) == (grid.nx, grid.ny) || throw(DimensionMismatch(
            "bricks[$vl] mask must be $(grid.nx) x $(grid.ny)"))
        all(v->isfinite(v) && real(v)>0, brick.epsr) ||
            throw(ArgumentError(
                "bricks[$vl] permittivity must be finite with Re > 0"))
        any(brick.mask) || throw(ArgumentError(
            "bricks[$vl] marks no cells"))
        # A polarization axis without contrast is a singular VIE row; the
        # unknown is only meaningful when the brick differs from its host.
        host = stack.layers[brick.layer]
        for (axis, contrast) in enumerate(
                (brick.epsr[1]-host.epsr, brick.epsr[2]-host.epsr,
                 brick.epsr[3]-host.epsr_z))
            isfinite(contrast) && !iszero(contrast) || throw(ArgumentError(
                "bricks[$vl] has zero or non-finite permittivity contrast " *
                "on axis $(('x','y','z')[axis]) against host layer " *
                "$(brick.layer); a brick cell without contrast carries " *
                "no polarization current"))
        end
        # Conductor masks already occupying a brick cell make its
        # polarization unknowns physically meaningless: the metal EFIE
        # constrains E=0 where the VIE would still model dielectric.
        for (u, via) in enumerate(vias)
            via.layer == brick.layer || continue
            any(v -> v[1] & v[2], zip(brick.mask, via.uni .| via.tap)) &&
                throw(ArgumentError(
                    "bricks[$vl] overlaps vias[$u] cells on layer " *
                    "$(brick.layer); a cell cannot be both conductor " *
                    "and dielectric"))
        end
        for (u, vol) in enumerate(vols)
            vol.layer == brick.layer || continue
            any(v -> v[1] & v[2], zip(brick.mask, vol.mask)) &&
                throw(ArgumentError(
                    "bricks[$vl] overlaps vols[$u] cells on layer " *
                    "$(brick.layer); a cell cannot be both conductor " *
                    "and dielectric"))
        end
        for (u, other) in enumerate(bricks)
            u == vl && break
            other.layer == brick.layer || continue
            any(v -> v[1] & v[2], zip(brick.mask, other.mask)) &&
                throw(ArgumentError(
                    "bricks[$vl] overlaps bricks[$u] cells on layer " *
                    "$(brick.layer); merge them into one BrickLevel"))
        end
    end
    basis = build_planar_basis(grid, sheets, ports;
        vias=vias, vols=vols, bricks=bricks)
    planar_basis_count(basis) == 0 &&
        throw(ArgumentError("no basis functions: check masks/connections"))
    # The tangential field on a perfectly conducting cover is zero, which leaves
    # currents on it undetermined.
    for (name, cover, interface) in (("bottom", stack.bottom, 0), ("top", stack.top, L))
        cover.kind == TERM_PEC && any(eachindex(basis.kind)) do p
            basis.kind[p] <= _BASIS_Y_HI && sheets[basis.level[p]].interface == interface
        end && throw(ArgumentError(
            "a sheet has metal on interface $interface, the perfectly conducting $name cover; " *
            "it is part of the cover there. Add a layer between them or remove the metal"))
    end
    # every port must claim at least one basis
    claimed = falses(length(ports))
    @inbounds for p in eachindex(basis.port)
        basis.port[p] > 0 && (claimed[basis.port[p]] = true)
    end
    for (i, c) in enumerate(claimed)
        c || throw(ArgumentError(
            "port $i claimed no basis functions; check cells/edge/mask"))
    end
    return PlanarProblem(stack, grid, sheets, ports, vias, basis, vols,
        bricks)
end

"""Result of `solve_planar`: retained problem, MoM matrix and LU
factorization, per-port coefficient columns, short-circuit admittance `y`,
and S-parameters `s` normalized to the port reference impedances."""
struct PlanarResult{T<:Complex,F<:LinearAlgebra.LU}
    problem::PlanarProblem
    omega::ComplexF64              # complex (supports complex-step omega)
    freq::ComplexF64               # Hz
    z_mom::Union{Nothing,Matrix{ComplexF64}} # omitted with retain_matrix=false
    lu_fact::F
    currents::Matrix{T}   # checked physical coefficients, F64 or owned wide
    y::Matrix{ComplexF64}          # short-circuit port admittance [S]
    s::Matrix{ComplexF64}          # S-parameters normalized to port z0
    z0::Vector{ComplexF64}         # references evaluated at this frequency
    relative_residuals::Vector{Float64}
end

function PlanarResult(prob::PlanarProblem,omega,freq,Z,F,X,Y,S,z0)
    # Preserve the legacy ComplexF64 conversion for ordinary numeric
    # inputs. Only the solver's owned BigFloat extension retains its wider
    # representation; integer/Float32 complex arrays must not enter MPFR
    # consumer paths with non-BigFloat scalar components.
    supported=eltype(X) in (ComplexF64,Complex{BigFloat})
    stored=supported ? (X isa Matrix ? X : Matrix(X)) : ComplexF64.(X)
    PlanarResult(prob,omega,freq,Z,F,stored,Y,S,z0,Float64[])
end

# Preserve the original result constructor for callers retaining their
# own solved coefficients. New solver paths pass the evaluated refs directly.
PlanarResult(prob::PlanarProblem,omega,freq,Z,F,X,Y,S)=PlanarResult(prob,omega,freq,Z,F,X,Y,S,
    _planar_reference_values([p.z0 for p in prob.ports],length(prob.ports);freq=real(freq)))

"""Port-edge index lists from a basis set (basis.port marks port index)."""
function _port_basis_indices(basis::PlanarBasisSet, nports::Int)
    lists = [Int[] for _ in 1:nports]
    @inbounds for b in 1:planar_basis_count(basis)
        p = basis.port[b]
        p > 0 && push!(lists[p], b)
    end
    return lists
end

@inline _planar_port_sign(p::PlanarPort) =
    p.polarity * (p.wall in (:east,:north,:volume_east,:volume_north,
        :terminal_x_hi,:terminal_y_hi) ? -1.0 : 1.0)

# A distributed axial voltage V/h reacts with the average via profile:
# uniform = 1, up-taper = 1/2. Horizontal gap ports use the edge width.
@inline _planar_port_weight(basis::PlanarBasisSet, b::Int) =
    basis.width[b] * (basis.kind[b] == _BASIS_VIA_T ? 0.5 : 1.0)

using MPFR_jll: libmpfr
const _planar_mpfr_library=libmpfr
# MPFR_RNDN is the C API's round-to-nearest, ties-to-even value.
# The dependency-boundary tests confirm the loaded library's enum name.
const _planar_mpfr_nearest=Cint(0)
@inline function _planar_wide_set!(out::BigFloat,x::Float64)
    ccall((:mpfr_set_d,_planar_mpfr_library),Cint,(Ref{BigFloat},Cdouble,Cint),out,x,_planar_mpfr_nearest)
    out
end
@inline function _planar_wide_add!(out::BigFloat,a::BigFloat,b::BigFloat)
    ccall((:mpfr_add,_planar_mpfr_library),Cint,(Ref{BigFloat},Ref{BigFloat},Ref{BigFloat},Cint),out,a,b,_planar_mpfr_nearest)
    out
end
@inline function _planar_wide_sub!(out::BigFloat,a::BigFloat,b::BigFloat)
    ccall((:mpfr_sub,_planar_mpfr_library),Cint,(Ref{BigFloat},Ref{BigFloat},Ref{BigFloat},Cint),out,a,b,_planar_mpfr_nearest)
    out
end
@inline function _planar_wide_mul!(out::BigFloat,a::BigFloat,b::BigFloat)
    ccall((:mpfr_mul,_planar_mpfr_library),Cint,(Ref{BigFloat},Ref{BigFloat},Ref{BigFloat},Cint),out,a,b,_planar_mpfr_nearest)
    out
end
@inline function _planar_wide_div!(out::BigFloat,a::BigFloat,b::BigFloat)
    ccall((:mpfr_div,_planar_mpfr_library),Cint,(Ref{BigFloat},Ref{BigFloat},Ref{BigFloat},Cint),out,a,b,_planar_mpfr_nearest)
    out
end
_planar_wide_dot_scratch(bits)=ntuple(_->BigFloat(0.;precision=bits),4)
# Two Float64 significands cover a product; summation adds at most the
# binary digit count of similarly scaled terms. Round to complete machine limbs.
# This is an initial working precision, with acceptance checked independently
# against the original physical equation rather than inferred from bit count.
function _planar_dense_current_precision(nterms::Integer)
    nterms>=0 || throw(ArgumentError("current term count must be nonnegative"))
    limb_bits=8sizeof(UInt)
    required=2precision(Float64)+ndigits(max(nterms,1);base=2)
    cld(required,limb_bits)*limb_bits
end
const _PLANAR_DENSE_CURRENT_BITS=_planar_dense_current_precision(0)
const _PLANAR_DENSE_VOLTAGE_RTOL=1e-9
const _PLANAR_DENSE_CURRENT_RTOL=1e-6
# The MPFR custom interface reports significand storage for the loaded library.
# Derive the remaining object cost from Julia's public representation measure;
# no per-call BigFloat allocation is needed for a payload calculation.
# https://www.mpfr.org/mpfr-current/mpfr.html#Custom-Interface
function _planar_wide_significand_payload(bits::Integer)
    0<bits<=typemax(Clong) || throw(ArgumentError("wide precision must be positive and fit MPFR's precision type"))
    ccall((:mpfr_custom_get_size,_planar_mpfr_library),Csize_t,(Clong,),bits)
end
const _planar_wide_scalar_metadata_payload=let bits=precision(Float64)
    Base.summarysize(BigFloat(0.;precision=bits))-Int(_planar_wide_significand_payload(bits))
end
function _planar_wide_scalar_payload(bits::Integer)
    _checked_payload_sum("wide current scalar",
        _planar_wide_scalar_metadata_payload,_planar_wide_significand_payload(bits))
end
# Charge two scalar object bounds and the complex value's reference storage.
# This is a representation-derived upper bound, including boxed/inline cases.
function _planar_wide_complex_payload(bits)
    _checked_payload_sum("owned wide complex value",
        2*_planar_wide_scalar_payload(bits),sizeof(Complex{BigFloat}))
end
function _planar_dense_source_rhs!(rhs,prob)
    fill!(rhs,0)
    for b in axes(rhs,1)
        port=prob.basis.port[b];port==0 && continue
        rhs[b,port]=-_planar_port_sign(prob.ports[port])*_planar_port_weight(prob.basis,b)
    end
    rhs
end
# Sources, residual and weights of the check below
_planar_dense_check_bytes(nb,np)=_checked_payload_sum("dense physical workspace",
    _checked_array_payload_bytes(ComplexF64,nb,np),_checked_array_payload_bytes(ComplexF64,nb,4),
    _checked_array_payload_bytes(Float64,nb,2))
# LU factors of Z. Currents in vias and thick metal have other units than those in
# sheets, so that the pivots are chosen in the balanced matrix. The scales are
# powers of two, which add no rounding. A pivot may be zero, see below.
function _planar_balanced_lu!(Z,weights)
    scale=exp2.(round.(log2.(weights./first(weights))))
    all(isone,scale) && return lu!(Z;check=false)
    Z./=scale.*transpose(scale)
    F=lu!(Z;check=false);rows=scale[F.p]
    for j in axes(Z,2),i in axes(Z,1)
        F.factors[i,j]*=i<=j ? rows[i]*scale[j] : rows[i]/rows[j]
    end
    return F
end
# Relative change of the currents X by rounding errors of a matrix with the factors
# F, up to eps*|L|*|U| in size. At low frequencies it is large in loops, where a small
# voltage drives a large current. The voltages and the currents of the ports do not
# show it. The factors may belong to currents X./scale.
function _planar_rounding_error(F,X;weights=true,scale=true)
    A=F.factors;n=size(A,1);largest=0.
    work=Vector{ComplexF64}(undef,n);bound=Vector{Float64}(undef,n)
    magnitude(z)=abs(real(z))+abs(imag(z))
    for x in eachcol(X)
        work.=x./scale;fill!(bound,0)
        @inbounds for j in 1:n  # |U|*|x|
            current=abs(work[j])
            @simd for i in 1:j
                bound[i]+=magnitude(A[i,j])*current
            end
        end
        @inbounds for j in n:-1:1  # |L| times this
            voltage=bound[j]
            @simd for i in j+1:n
                bound[i]+=magnitude(A[i,j])*voltage
            end
        end
        for i in eachindex(work)  # signs without a pattern
            work[i]=isodd(count_ones(0x9e3779b97f4a7c15*i)) ? eps()*bound[i] : -eps()*bound[i]
        end
        ldiv!(LinearAlgebra.UnitLowerTriangular(A),work);ldiv!(LinearAlgebra.UpperTriangular(A),work)
        work.*=scale.*weights;change=norm(work)
        work.=x.*weights;largest=max(largest,change/norm(work))
    end
    return largest
end
# The factors of a matrix, its currents for the sources in X, which they replace, and
# whether rounding errors of the matrix change them too much. At very low frequencies,
# the small reactions of the loops vanish beside those of the charges. The last pivots
# are then rounding noise and, depending on the processor, sometimes exactly zero.
function _planar_dense_currents!(matrix,X)
    F=lu!(matrix;check=false)
    issuccess(F) || return F,true
    ldiv!(F,X)
    return F,_planar_rounding_error(F,X)>_PLANAR_DENSE_CURRENT_RTOL
end
# For the solvers that cannot compute the currents from the two parts of the matrix
function _planar_warn_rounding(change,freq,remedy)
    change<=1e-3 && return nothing
    limit=round(real(freq)*sqrt(change/1e-3);sigdigits=2)
    @warn "The cells are small for this frequency: rounding errors change the currents around loops, " *
        "and inductances, by a part of about $(round(change;sigdigits=1)). It falls with the square " *
        "of the frequency and is below 1e-3 above about $limit Hz. $remedy"
    return nothing
end
# The currents and their residuals, relative to the source: of the voltages and of
# the unweighted equations. Where the stored matrix Z has too few digits, the
# currents are computed anew from its two parts (see PlanarSplitReactions.jl).
# F holds the factors of Z, or of scale.*Z.*transpose(scale).
function _planar_dense_checked_currents(X,Z,F,prob,omega,reserved,max_bytes;
        contracts=nothing,scale=true,rtol=_PLANAR_DENSE_VOLTAGE_RTOL,options...)
    nb,np=size(X)
    reserved=_checked_payload_sum("dense physical solve",reserved,_planar_dense_check_bytes(nb,np))
    _enforce_payload_limit(reserved,max_bytes,"dense physical solve","max_bytes")
    rhs=similar(X)
    if contracts===nothing
        _planar_dense_source_rhs!(rhs,prob)
    else
        for q in axes(rhs,2)
            _planar_contracted_rhs!(view(rhs,:,q),prob,contracts,q)
        end
    end
    weights=Float64[_planar_port_weight(prob.basis,b) for b in 1:nb]
    all(w->isfinite(w) && w>0,weights) || throw(ArgumentError("source basis has invalid physical trace measures"))
    relative(r,q)=(norm(r[b]/weights[b] for b in 1:nb)/norm(rhs[b,q]/weights[b] for b in 1:nb),
        norm(r)/norm(view(rhs,:,q)))
    work=Vector{ComplexF64}(undef,nb);total=Matrix{Float64}(undef,nb,4)
    usable=issuccess(F)     # without a pivot that is exactly zero
    residuals=[usable ? relative(_planar_double_residual!(work,Z,view(X,:,q),view(rhs,:,q),total),q) : (Inf,Inf) for q in 1:np]
    if !(all(<=(rtol),first.(residuals)) && _planar_rounding_error(F,X;weights,scale)<=_PLANAR_DENSE_CURRENT_RTOL)
        split=_planar_split_reactions(prob,omega;max_bytes,options...,
            reserved=_checked_payload_sum("planar split solve",reserved,_planar_split_solve_bytes(nb,np)))
        X,left=_planar_split_currents(split,rhs,weights,rtol,_planar_dense_current_precision(nb))
        residuals=[relative(view(left,:,q),q) for q in 1:np]
    end
    return X,first.(residuals),last.(residuals)
end
function _planar_owned_current_product(currents,contracts,bits)
    rows,inner=size(currents)
    ndims(contracts) in (1,2) && size(contracts,1)==inner ||
        throw(DimensionMismatch("current contraction dimensions do not match"))
    columns=size(contracts,2)
    output=Matrix{Complex{BigFloat}}(undef,rows,columns)
    for i in eachindex(output)
        output[i]=complex(BigFloat(0.;precision=bits),BigFloat(0.;precision=bits))
    end
    # One real and one imaginary contract coefficient, plus two products,
    # suffice for both components of a complex multiply/accumulate.
    contract_re=BigFloat(0.;precision=bits)
    contract_im=BigFloat(0.;precision=bits)
    product=BigFloat(0.;precision=bits)
    temporary=BigFloat(0.;precision=bits)
    for column in 1:columns,row in 1:rows
        re=real(output[row,column]);im=imag(output[row,column])
        for q in 1:inner
            value=contracts[q,column]
            _planar_wide_set!(contract_re,Float64(real(value)))
            _planar_wide_set!(contract_im,Float64(imag(value)))
            source=currents[row,q]
            _planar_wide_mul!(product,real(source),contract_re)
            _planar_wide_mul!(temporary,imag(source),contract_im)
            _planar_wide_sub!(product,product,temporary)
            _planar_wide_add!(re,re,product)
            _planar_wide_mul!(product,real(source),contract_im)
            _planar_wide_mul!(temporary,imag(source),contract_re)
            _planar_wide_add!(product,product,temporary)
            _planar_wide_add!(im,im,product)
        end
    end
    ndims(contracts)==1 ? vec(output) : output
end
function _planar_owned_current_product_payload(bits,dimensions...)
    scalar=_planar_wide_scalar_payload(bits)
    # Each output owns two real MPFR scalars and their complex references.
    # The four scalar temporaries above are the only arithmetic workspace.
    _checked_payload_sum("owned current product",
        _checked_array_payload_bytes(UInt8,_planar_wide_complex_payload(bits),dimensions...),
        _checked_array_payload_bytes(UInt8,scalar,4))
end

function _planar_current_product(currents,contracts)
    eltype(currents)===ComplexF64 && return currents*contracts
    bits=_planar_current_precision(currents)
    setprecision(BigFloat,bits) do
        setrounding(BigFloat,RoundNearest) do
            eltype(contracts) in (Float64,ComplexF64) ?
                _planar_owned_current_product(currents,contracts,bits) : currents*contracts
        end
    end
end
function _planar_dense_port_y(prob,pbs,sgn,X)
    np=length(prob.ports);Y=Matrix{ComplexF64}(undef,np,np)
    evaluate()=begin
        for q in 1:np,p in 1:np
            acc=zero(eltype(X))
            for b in pbs[p]
                acc+=sgn[p]*_planar_port_weight(prob.basis,b)*X[b,q]
            end
            Y[p,q]=_planar_stored_phasor(acc)
        end
        Y
    end
    eltype(X)===ComplexF64 && return evaluate()
    setprecision(BigFloat,_planar_current_precision(X)) do
        setrounding(evaluate,BigFloat,RoundNearest)
    end
end

# A current that alternates from cell to cell is the mode nx (or ny). A sum
# that ends below it gives this current no field and a singular matrix.
function _planar_check_mode_counts(grid::CellGrid;
        mx::Integer=2grid.nx, my::Integer=2grid.ny, _...)
    mx > grid.nx && my > grid.ny || throw(ArgumentError(
        "mx=$mx, my=$my modes cannot resolve $(grid.nx) x $(grid.ny) cells; " *
        "use at least mx=$(grid.nx + 1), my=$(grid.ny + 1)"))
    return nothing
end

"""
    solve_planar(problem, freq; kw...) -> PlanarResult

Assemble the shielded planar MoM system at `freq` Hz, drive each port with
a unit gap voltage, and extract the short-circuit admittance and
S-parameters. The mode counts `mx`, `my` (default two per cell) must exceed
the cell counts. `method=:dense` sums the modes for every pair of unknowns and
`:dense_fft` evaluates the same sum with FFTs; the default `:auto` takes the
faster of the two that fits `max_bytes`. `:ufft` solves without a stored
matrix. `relative_residuals` holds the relative errors of the port voltages.

At low frequencies the reaction between charges exceeds that of the vector
potential by the square of the cell size in wavelengths, and their stored sum
loses the inductance of loops. If the voltages of the first solution are wrong
by more than 1e-9, or if rounding errors change its currents by more than about
1e-6, the currents are computed anew from the two separate parts. They then have
the type `Complex{BigFloat}`, and `relative_residuals` refers to the separate
parts, not to `z_mom`.

`retain_matrix=false` returns `z_mom=nothing`. The compact path of the modal
sum factors in place and reuses the assembly's real and imaginary accumulators
for the check, which saves a matrix. The solve needs two matrices at peak, and
up to three more at low frequencies, and retains only the factors afterwards.
`max_bytes` bounds the arrays of the operation and is checked before assembly.
"""
function solve_planar(prob::PlanarProblem, freq::Number;
        method::Symbol=:auto,
        retain_matrix::Bool=true,
        max_bytes::Integer=_default_max_dense_payload_bytes(), kw...)
    method === :ufft && return solve_planar_ufft(prob, freq;
        max_bytes=max_bytes, kw...)
    method in (:auto,:dense,:dense_fft) || throw(ArgumentError("method must be :auto, :dense, :dense_fft or :ufft"))
    _planar_check_mode_counts(prob.grid; kw...)
    omega = 2pi * ComplexF64(freq)
    isfinite(omega) && real(omega) > 0 ||
        throw(ArgumentError(
            "freq must be finite with Re > 0, got $freq"))
    nb = planar_basis_count(prob.basis)
    nports = length(prob.ports)

    base_est = _checked_dense_lu_work_bytes(ComplexF64, nb,
        2,
        _checked_array_payload_bytes(ComplexF64, nb, nports),
        # Y and the two buffers used by power-wave conversion.
        _checked_array_payload_bytes(ComplexF64, 3, nports, nports),
        _checked_array_payload_bytes(Int, nb), # port index lists
        _checked_array_payload_bytes(Int, nports), # conversion LU pivots
        _checked_array_payload_bytes(Float64, 3, nports),
        _checked_array_payload_bytes(ComplexF64, 2, nports);
        label="planar solve")
    est=_checked_payload_sum("dense checked solve",base_est,_planar_dense_check_bytes(nb,nports))
    _enforce_payload_limit(est, max_bytes, "planar solve", "max_bytes")
    # Validate reference impedances before an expensive assembly/solve.
    z0 = _planar_reference_values([p.z0 for p in prob.ports], nports;freq=real(freq))

    method===:auto && (method=_planar_dense_method(prob,freq,BigInt(max_bytes)-est;kw...))
    compact_components=!retain_matrix && method===:dense
    assembled = if method===:dense_fft
        matrix_bytes=_checked_array_payload_bytes(ComplexF64,nb,nb)
        assemble_planar_z_ufft(prob,freq;max_bytes=max_bytes-(est-matrix_bytes),kw...)
    else
        assemble_planar_z(prob.stack,prob.grid,prob.sheets,prob.basis,omega;
            vias=prob.vias,vols=prob.vols,bricks=prob.bricks,
            _retain_components=compact_components,max_bytes,kw...)
    end
    Z=compact_components ? assembled.matrix : assembled
    pbs = _port_basis_indices(prob.basis, nports)

    # a non-finite entry means an exact box resonance (infinite modal
    # voltage) -- LU would return silent garbage, so fail loudly
    all(isfinite, Z) || throw(ArgumentError(
        "planar impedance matrix is non-finite: frequency is at/near " *
        "a box resonance"))
    F = _planar_balanced_lu!(compact_components ? Z : copy(Z),
        [_planar_port_weight(prob.basis, b) for b in 1:nb])
    # s_p: +1 for :west/:south, -1 for :east/:north (into-network direction)
    sgn = [_planar_port_sign(p) for p in prob.ports]
    RHS = zeros(ComplexF64, nb, nports)
    @inbounds for q in 1:nports
        isempty(pbs[q]) && throw(ArgumentError(
            "port $q claimed no basis functions"))
        for b in pbs[q]
            RHS[b, q] = -sgn[q] * _planar_port_weight(prob.basis, b)
        end
    end
    X = ldiv!(F, RHS)   # solves in place over the RHS buffer
    X,relative_residuals,_=_planar_dense_checked_currents(X,assembled,F,prob,omega,base_est,max_bytes;kw...)

    Y = _planar_dense_port_y(prob,pbs,sgn,X)

    S = planar_y_to_s(Y, z0)
    return PlanarResult(prob, omega, ComplexF64(freq),
        retain_matrix ? Z : nothing, F, X, Y, S, z0, relative_residuals)
end

"""`planar_sparams(problem, freqs; kw...) -> (S vector of matrices)`.
Sweeps `freqs` (Hz) re-assembly per point."""
function planar_sparams(prob::PlanarProblem,
        freqs::AbstractVector{<:Number}; retain_matrix::Bool=false, kw...)
    return [solve_planar(prob, f; retain_matrix=retain_matrix, kw...).s
            for f in freqs]
end

function _planar_reference_roots(z0::AbstractVector)
    r = Vector{Float64}(undef, length(z0))
    for (p, z) in enumerate(z0)
        r[p] = sqrt(real(_planar_reference_number(z)))
    end
    return r
end

# A normalized Y coefficient may fit when either intermediate
# Y[p,q]*Z[q] or sqrt(R[p])/sqrt(R[q]) does not. Keep the powers
# of two separate until the full product has been formed.
@inline function _planar_normalized_term(x,y,left,right)
    xm,xe=frexp(x)
    ym,ye=frexp(y)
    lm,le=frexp(left)
    rm,re=frexp(right)
    return ldexp(xm*ym*lm/rm,xe+ye+le-re)
end

@noinline function _planar_normalized_entry(value,ref,left,right)
    a,b=reim(_planar_stored_phasor(value))
    c,d=reim(ref)
    term(x,y)=_planar_normalized_term(x,y,left,right)
    return complex(term(a,c)-term(b,d),term(a,d)+term(b,c))
end

"""
    planar_y_to_s(Y, z0) -> S

Convert short-circuit admittance matrix to S-parameters against per-port
reference impedances `z0` (finite, positive real parts). Kurokawa power
waves use `a=(V+Z0*I)/(2sqrt(real(Z0)))` and
`b=(V-conj(Z0)*I)/(2sqrt(real(Z0)))`. For complex references, an exact
short reflects as `-conj(Z0)/Z0` and conjugate matching gives zero reflection.
"""
function planar_y_to_s(Y::AbstractMatrix{<:Number},
        z0::AbstractVector)
    n = size(Y, 1)
    size(Y, 2) == n && length(z0) == n ||
        throw(DimensionMismatch("Y must be n x n with n = length(z0)"))
    n > 0 || throw(ArgumentError("Y must have at least one port"))
    all(isfinite, Y) || throw(ArgumentError("Y must be finite"))
    r = _planar_reference_roots(z0)
    K = Matrix{ComplexF64}(undef, n, n)
    @inbounds for q in 1:n, p in 1:n
        ref=ComplexF64(z0[q])
        product=Y[p,q]*ref
        ratio=r[p]/r[q]
        entry=product*ratio
        if !isfinite(entry) || issubnormal(ratio) ||
                (!iszero(Y[p,q]) && iszero(product)) ||
                _planar_metal_subnormal(product)
            entry=_planar_normalized_entry(Y[p,q],ref,r[p],r[q])
        end
        K[p,q]=entry
        p == q && (K[p, q] += 1)
    end
    all(isfinite,K) || throw(ArgumentError("power-wave admittance normalization exceeds finite ComplexF64 values"))
    # K = I + H*Q, H=√R Y√R, Q=Z0/ReZ0. Rewriting I-2K⁻¹H
    # as 2K⁻¹Q⁻¹-diag(conj(Z0)/Z0) preserves tiny transmission
    # entries near a short. The second buffer starts as the identity.
    S=Matrix{ComplexF64}(I,n,n)
    ldiv!(lu!(K), S)
    @inbounds for q in 1:n, p in 1:n
        ref=ComplexF64(z0[q])
        diagonal=p==q ? 1.0 : 0.0
        coefficient=isreal(ref) ? one(ref) : real(ref)/ref
        S[p, q] = diagonal+2*coefficient*(S[p,q]-diagonal)
    end
    all(isfinite,S) || throw(ArgumentError("power-wave scattering conversion is nonfinite"))
    return S
end

"""Write an `n`-port Touchstone (.sNp) file, S in real/imag pairs, Hz.
Two-port files list `S11 S21 S12 S22` on the frequency line; `n > 2`
files put the frequency on its own line followed by matrix rows in
row-major order, wrapping after every four pairs. Frequencies must be
strictly increasing in the stored Float64 units."""
function write_touchstone(path::AbstractString,
        freqs::AbstractVector{<:Real},
        S::AbstractVector{<:AbstractMatrix},
        z0::Real=50.0)
    length(freqs) == length(S) ||
        throw(DimensionMismatch("freqs and S lengths differ"))
    isempty(S) && throw(ArgumentError("at least one frequency is required"))
    z0=_circuit_stored_real(z0,"Touchstone reference")
    z0 > 0 || throw(ArgumentError(
        "reference impedance must be finite and positive"))
    n = size(S[1], 1)
    n > 0 || throw(ArgumentError("S must have at least one port"))
    # Validate the complete dataset before opening an existing file.
    previous=-Inf
    for k in eachindex(freqs)
        f=_circuit_stored_real(freqs[k],"Touchstone frequency")
        f>=0 && f>previous || throw(ArgumentError(
            "frequencies must be nonnegative and strictly increasing in Float64"))
        previous=f
        size(S[k]) == (n, n) || throw(DimensionMismatch(
            "S[$k] is $(size(S[k])), expected $n x $n"))
        foreach(_planar_stored_phasor,S[k])
    end
    open(path, "w") do io
        println(io, "! DiffMoM planar S-parameters")
        println(io, "# HZ S RI R ", Float64(z0))
        for k in eachindex(freqs)
            mat = S[k]
            if n <= 2
                print(io, Float64(freqs[k]))
                for q in 1:n, p in 1:n
                    value=ComplexF64(mat[p,q])
                    print(io, "  ", real(value), "  ", imag(value))
                end
                println(io)
            else
                println(io, Float64(freqs[k]))
                for p in 1:n
                    for q in 1:n
                        q>1 && (q-1)%4==0 && println(io)
                        value=ComplexF64(mat[p,q])
                        print(io, "  ", real(value), "  ", imag(value))
                    end
                    println(io)
                end
            end
        end
    end
    return path
end
