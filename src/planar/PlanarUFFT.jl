# Exact uniform-grid FFT application of the finite shielded-box modal sum.
# Each sin/cos product has four Fourier terms.  Modes beyond Nyquist are
# folded only after multiplication by their analytic pulse transforms and
# full modal kernels, preserving near-cell and wall interactions exactly.
# No quadrature or sampled Green function is used.

export PlanarUFFTOperator, PlanarUFFTResult
export planar_ufft_operator, solve_planar_ufft

struct _PlanarUFFTFamily
    element::Int
    kind::UInt8
    indices::Vector{Int}
    lattice::Vector{Int}
    xplus::Vector{ComplexF64}
    xminus::Vector{ComplexF64}
    yplus::Vector{ComplexF64}
    yminus::Vector{ComplexF64}
end

struct _PlanarUFFTSourceImages
    source::Int
    halfx::Bool
    halfy::Bool
    sinx::Bool
    siny::Bool
    shiftx::Bool
    shifty::Bool
    projection::UInt8
end

# Polarization currents of a brick have the shapes of the volume rooftops and
# of the uniform via in the same layer.
@inline _ufft_shape_kind(kind::UInt8) = kind == _BASIS_BZ ? _BASIS_VIA_U :
    _is_brick_xy_kind(kind) ? kind - (_BASIS_BXF - _BASIS_VX_FULL) : kind

@inline function _ufft_translated_half(kind,xi,yi,grid)
    k=_sheet_kind(kind)
    return (k in (_BASIS_X_LO,_BASIS_X_HI) && !(xi in (0,grid.nx))) ||
        (k in (_BASIS_Y_LO,_BASIS_Y_HI) && !(yi in (0,grid.ny)))
end

function _ufft_family_translated_half(source,grid)
    px=2grid.nx
    any(z->_ufft_translated_half(source.kind,rem(z-1,px),(z-1)÷px,grid),source.lattice)
end

function _ufft_source_images(source,grid,si,projection=0)
    k=_sheet_kind(source.kind);via=_is_via_kind(source.kind);xd=_is_xdir(source.kind)
    pec=grid.walls===WALL_PEC
    projectx=projection in (1,2);projecty=projection in (3,4)
    return _PlanarUFFTSourceImages(si,!projectx && k in (_BASIS_X_LO,_BASIS_X_HI),
        !projecty && k in (_BASIS_Y_LO,_BASIS_Y_HI),
        projectx ? projection==2 : via || !xd ? pec : !pec,
        projecty ? projection==4 : via || xd ? pec : !pec,
        via || !xd,via || xd,UInt8(projection))
end

function _ufft_source_images(families::Vector{_PlanarUFFTFamily},grid,
        nimages=length(families)+count(f->_ufft_family_translated_half(f,grid),families))
    images=Vector{_PlanarUFFTSourceImages}(undef,nimages);ci=0
    for (si,source) in enumerate(families)
        if _ufft_family_translated_half(source,grid)
            # A translated half ramp contains independent cosine and sine
            # transforms. Each has its own reflection parity; combining
            # the two coefficients is valid only on a box wall.
            firstprojection=_is_xdir(source.kind) ? 1 : 3
            for projection in firstprojection:firstprojection+1
                ci+=1;images[ci]=_ufft_source_images(source,grid,si,projection)
            end
        else
            ci+=1;images[ci]=_ufft_source_images(source,grid,si)
        end
    end
    ci==nimages || error("FFT source image count differs from preflight")
    return images
end

@inline _ufft_image_signs(half::Bool)=half ? (1,) : (1,-1)

@inline function _ufft_source_image(image,xs,ys,rx,ry)
    ix=rx==1 ? -xs : xs+image.shiftx
    iy=ry==1 ? -ys : ys+image.shifty
    sign=(rx==-1 && image.sinx ? -1 : 1)*(ry==-1 && image.siny ? -1 : 1)
    return ix,iy,sign
end

struct _PlanarUFFTFoldedWorkspace
    spectra::Array{ComplexF64,3}
    fields::Matrix{ComplexF64}
    images::Vector{_PlanarUFFTSourceImages}
    imaginary_modes::Bool
end

_PlanarUFFTFoldedWorkspace(spectra,fields,images)=
    _PlanarUFFTFoldedWorkspace(spectra,fields,images,false)

"""FFT operator for the same analytic Galerkin modal sum as
`assemble_planar_z`.  Supports sheets, wall half rooftops, uniform/tapered
vias, volume rooftops, dielectric bricks, multilayers, PEC/PMC sidewalls and
metal loss.
Its mutable FFT workspace belongs to this operator; simultaneous calls
require separate operators. Input/output vectors may alias each other,
but must not alias the operator's workspace arrays.
Storage has no dense basis-by-basis matrix."""
struct PlanarUFFTOperator{PF,PB} <: AbstractMatrix{ComplexF64}
    n::Int
    grid::CellGrid
    modes::PlanarModeGrid
    families::Vector{_PlanarUFFTFamily}
    k_te::Matrix{ComplexF64}
    k_tm::Matrix{ComplexF64}
    source_te::Matrix{ComplexF64}
    source_tm::Matrix{ComplexF64}
    field_te::Matrix{ComplexF64}
    field_tm::Matrix{ComplexF64}
    lattice::Matrix{ComplexF64}
    forward::PF
    backward::PB
    local_loss::SparseMatrixCSC{ComplexF64,Int}
    output::Vector{ComplexF64}
    folded::Union{Nothing,_PlanarUFFTFoldedWorkspace}
end

# Preserve construction with the former retained-workspace field list.
PlanarUFFTOperator(n,grid,modes,families,k_te,k_tm,source_te,source_tm,
    field_te,field_tm,lattice,forward,backward,local_loss,output)=
    PlanarUFFTOperator(n,grid,modes,families,k_te,k_tm,source_te,source_tm,
        field_te,field_tm,lattice,forward,backward,local_loss,output,nothing)

# Retained dense assembly uses the same finite modal kernels, without the
# four mode-by-element matvec buffers or the per-basis output vector.
struct _PlanarFFTAssemblyWorkspace{PB}
    n::Int
    ne::Int
    modes::PlanarModeGrid
    families::Vector{_PlanarUFFTFamily}
    k_te::Matrix{ComplexF64}
    k_tm::Matrix{ComplexF64}
    lattice::Matrix{ComplexF64}
    backward::PB
    local_loss::SparseMatrixCSC{ComplexF64,Int}
end

# High mode counts can be folded into the small family-pair lattices before
# allocating the dense matrix, retaining only a bounded modal kernel block.
struct _PlanarFFTBlockAssemblyWorkspace{PB}
    n::Int
    ne::Int
    modes::PlanarModeGrid
    families::Vector{_PlanarUFFTFamily}
    spectra::Array{ComplexF64,3}
    lattice::Matrix{ComplexF64}
    backward::PB
    local_loss::SparseMatrixCSC{ComplexF64,Int}
    imaginary_modes::Bool
end

Base.size(A::PlanarUFFTOperator) = (A.n, A.n)
Base.size(A::PlanarUFFTOperator, d::Integer) = d < 1 ?
    throw(ArgumentError("dimension must be positive")) : d <= 2 ? A.n : 1
Base.eltype(::Type{<:PlanarUFFTOperator}) = ComplexF64

function _ufft_family(grid, mg, basis, idx, element)
    kind = _ufft_shape_kind(basis.kind[first(idx)])
    k = _sheet_kind(kind)
    pec = grid.walls === WALL_PEC
    via = _is_via_kind(kind)
    xdir = _is_xdir(kind)
    lo_x = k == _BASIS_X_LO
    hi_x = k == _BASIS_X_HI
    lo_y = k == _BASIS_Y_LO
    hi_y = k == _BASIS_Y_HI
    half_x = lo_x || hi_x
    half_y = lo_y || hi_y
    xf = via || !xdir ? mg.tx_rect_sin : half_x ? mg.hx_cos : mg.tx_tri_cos
    yf = via || xdir ? mg.ty_rect_sin : half_y ? mg.hy_cos : mg.ty_tri_cos
    sinx = via || !xdir ? pec : !pec
    siny = via || xdir ? pec : !pec
    dxoff = via || !xdir ? 0.5 : 0.0
    dyoff = via || xdir ? 0.5 : 0.0
    # A translated half ramp is Hc*cos -/+ Hs*sin (PEC), or
    # Hc*sin +/- Hs*cos (PMC). Store the two Fourier coefficients so
    # its mixed sine/cosine component and diagonal cross term are exact.
    xp=Vector{ComplexF64}(undef,mg.mx);xm=similar(xp)
    yp=Vector{ComplexF64}(undef,mg.my);ym=similar(yp)
    for m in 0:mg.mx-1
        phase=cispi(m*dxoff/grid.nx)
        mix=half_x ? (pec ? (lo_x ? -1 : 1) : (lo_x ? 1 : -1))*mg.hx_sin[m+1] : 0.0
        xp[m+1]=phase*(xf[m+1]*_ufft_trig_coefficient(sinx,true)+mix*_ufft_trig_coefficient(!sinx,true))
        xm[m+1]=conj(phase)*(xf[m+1]*_ufft_trig_coefficient(sinx,false)+mix*_ufft_trig_coefficient(!sinx,false))
    end
    for n in 0:mg.my-1
        phase=cispi(n*dyoff/grid.ny)
        mix=half_y ? (pec ? (lo_y ? -1 : 1) : (lo_y ? 1 : -1))*mg.hy_sin[n+1] : 0.0
        yp[n+1]=phase*(yf[n+1]*_ufft_trig_coefficient(siny,true)+mix*_ufft_trig_coefficient(!siny,true))
        ym[n+1]=conj(phase)*(yf[n+1]*_ufft_trig_coefficient(siny,false)+mix*_ufft_trig_coefficient(!siny,false))
    end
    lattice = Vector{Int}(undef, length(idx))
    px = 2grid.nx
    for (q, p) in enumerate(idx)
        xi = via || !xdir ? basis.ei[p] - 1 : basis.ei[p]
        yi = via || xdir ? basis.ej[p] - 1 : basis.ej[p]
        lattice[q] = xi + 1 + px * yi
    end
    return _PlanarUFFTFamily(element, kind, idx, lattice,xp,xm,yp,ym)
end

"""`planar_ufft_operator(problem, freq; mx=2nx, my=2ny, ...)`
constructs the exact modal FFT operator.  The mode counts can exceed
Nyquist; every analytic high-mode contribution is retained by alias folding.
When smaller, bounded modal blocks are folded into family-pair spectra;
translated terminal halves retain separate cosine and sine source channels.
matvecs then use lattice convolutions without mode-by-element work arrays.
`max_bytes` bounds owned array payloads before FFT/kernel allocation."""
planar_ufft_operator(prob::PlanarProblem, freq::Number;kw...) =
    _planar_fft_workspace(prob,freq,Val(false);kw...)

# Basis groups (one per element and kind) of the lattice kernels and the array
# payload of their workspace, known before any kernel is allocated.
function _planar_fft_layout(prob::PlanarProblem, dense::Bool;
        mx::Integer=2prob.grid.nx, my::Integer=2prob.grid.ny,
        sheet_coupling_zs=nothing, block::Integer=512,
        _fold_dense::Bool=false, _fold_iterative::Bool=true, _...)
    nb = planar_basis_count(prob.basis)
    nmode = _checked_array_payload_bytes(UInt8, mx, my; label="FFT mode count")
    elements = [_basis_elem(prob.basis, p, prob.sheets, prob.vias, prob.vols,
        prob.bricks) for p in 1:nb]
    uniq = unique(elements)
    ne = length(uniq)
    group_keys = unique([(elements[p], prob.basis.kind[p]) for p in 1:nb])
    nf = length(group_keys)
    nimages=nf+count(group_keys) do key
        e,k=key
        any(p->elements[p]==e && prob.basis.kind[p]==k &&
            _ufft_translated_half(k,prob.basis.ei[p],prob.basis.ej[p],prob.grid),1:nb)
    end
    loss_links=sheet_coupling_zs===nothing ? 0 : maximum(
        sum(!iszero(sheet_coupling_zs[i,j]) for j in axes(sheet_coupling_zs,2))
        for i in axes(sheet_coupling_zs,1);init=0)
    L = length(prob.stack.layers)
    kernel_block=Int(min(BigInt(nmode),BigInt(block)))
    full_kernel_bytes=32BigInt(nmode)*ne*ne
    block_kernel_bytes=32BigInt(kernel_block)*ne*ne
    grid_spectrum_bytes=16BigInt(2)*prob.grid.nx*(2BigInt(prob.grid.ny))
    dense_folded_bytes=block_kernel_bytes+4BigInt(nf)*nf*grid_spectrum_bytes
    iterative_folded_bytes=block_kernel_bytes+BigInt(nf)*nimages*grid_spectrum_bytes+
        _checked_array_payload_bytes(_PlanarUFFTSourceImages,nimages)
    fold_dense=dense && _fold_dense && dense_folded_bytes<full_kernel_bytes
    modal_work_bytes=64BigInt(nmode)*ne
    folded_work_bytes=16BigInt(nf)*(2BigInt(prob.grid.nx))*(2BigInt(prob.grid.ny))
    fold_iterative=!dense && _fold_iterative &&
        iterative_folded_bytes+folded_work_bytes<full_kernel_bytes+modal_work_bytes
    payload = _checked_payload_sum("planar FFT",
        fold_dense ? dense_folded_bytes : fold_iterative ? iterative_folded_bytes : full_kernel_bytes,
        dense ? 0 : fold_iterative ? folded_work_bytes : modal_work_bytes,
        _checked_array_payload_bytes(ComplexF64, 2prob.grid.nx, 2prob.grid.ny),
        _checked_array_payload_bytes(ComplexF64, 2, nf, mx + my),
        _checked_array_payload_bytes(Float64, 7, mx + my),
        # Element/group discovery, retained family indices and lattice
        # locations, element-pair records and bounded mode-index blocks.
        _checked_array_payload_bytes(Int, 8, nb),
        _checked_array_payload_bytes(Int, 2, ne, ne),
        _checked_array_payload_bytes(Int, 2, kernel_block),
        dense ? 0 : _checked_array_payload_bytes(ComplexF64, nb),
        _checked_array_payload_bytes(ComplexF64, length(prob.vias) + length(prob.vols)),
        _checked_array_payload_bytes(ComplexF64, 50, L + 1),
        # local loss sparse triplets and CSC; each basis has <=3 entries
        _checked_array_payload_bytes(ComplexF64, 8, nb, 1+loss_links),
        _checked_array_payload_bytes(Int, 16, nb, 1+loss_links),
        # contrasts and rows of faces of the brick rooftops
        isempty(prob.bricks) ? 0 : _checked_array_payload_bytes(ComplexF64, 3, nb))
    return (; elements, uniq, group_keys, nimages, nmode, kernel_block,
        fold_dense, fold_iterative, payload)
end

function _planar_fft_workspace(prob::PlanarProblem, freq::Number,::Val{dense};
        mx::Integer=2prob.grid.nx, my::Integer=2prob.grid.ny,
        surface_zs=zero(ComplexF64), via_sigma=Inf, volume_sigma=Inf,
        sheet_coupling_zs=nothing,
        block::Integer=512,
        max_bytes::Integer=_default_max_dense_payload_bytes(),
        _fold_dense::Bool=false, _fold_iterative::Bool=true) where {dense}
    planar_validate(prob.stack)
    omega = 2pi * ComplexF64(freq)
    isfinite(omega) && real(omega) > 0 ||
        throw(ArgumentError("freq must be finite with Re > 0"))
    mx >= 1 && my >= 1 || throw(ArgumentError("mode counts must be >= 1"))
    block >= 1 || throw(ArgumentError("block must be >= 1"))
    nb = planar_basis_count(prob.basis)
    nb > 0 || throw(ArgumentError("FFT operator requires basis functions"))
    # Discovery alone owns linear element/group/index arrays. Reject an
    # insufficient budget before constructing those arrays; the complete
    # estimate below still includes this same payload exactly once.
    _enforce_payload_limit(_checked_array_payload_bytes(Int,8,nb),max_bytes,
        "planar FFT discovery","max_bytes")
    _validate_planar_surface_zs(surface_zs,length(prob.sheets),prob.grid)
    _validate_planar_sheet_coupling(sheet_coupling_zs,length(prob.sheets),prob.grid)
    (; elements, uniq, group_keys, nimages, nmode, kernel_block, fold_dense,
        fold_iterative, payload) = _planar_fft_layout(prob, dense; mx, my,
        sheet_coupling_zs, block, _fold_dense, _fold_iterative)
    _enforce_payload_limit(payload, max_bytes, "planar FFT", "max_bytes")
    nf, ne, L = length(group_keys), length(uniq), length(prob.stack.layers)
    fold_kernels=fold_dense || fold_iterative
    # Material conversion must reject invalid or nonrepresentable values
    # before allocating and filling the modal kernel arrays.
    vr = _planar_bulk_resistivities(via_sigma, length(prob.vias), "via_sigma")
    mr = _planar_bulk_resistivities(volume_sigma, length(prob.vols), "volume_sigma")
    mg = planar_mode_grid(prob.grid, mx, my)
    elem_index = Dict(e => j for (j, e) in enumerate(uniq))
    families = [_ufft_family(prob.grid, mg, prob.basis,
        findall(p -> elements[p] == e && prob.basis.kind[p] == k, 1:nb),
        elem_index[e]) for (e, k) in group_keys]
    pairs = [(f, s) for f in uniq for s in uniq]
    k_te = Matrix{ComplexF64}(undef, fold_kernels ? kernel_block : nmode, ne * ne)
    k_tm = similar(k_te)
    spectra=fold_kernels ? zeros(ComplexF64,2prob.grid.nx,2prob.grid.ny,
        nf*(fold_dense ? 4nf : nimages)) : nothing
    images=fold_iterative ? _ufft_source_images(families,prob.grid,nimages) : nothing
    bricklayers = Int[v.layer for v in prob.bricks]
    vlay = sort!(unique([Int[v.layer for v in prob.vias]; bricklayers]))
    volay = sort!(unique([Int[v.layer for v in prob.vols]; bricklayers]))
    cte, ctm, scratch, vsts, volsts = _planar_mode_workspace(L, !isempty(vlay), !isempty(volay))
    # Fill in modest blocks so mode-index vectors stay bounded.
    mb = Vector{Int}(undef, kernel_block)
    nbmode = similar(mb)
    firstmode = 1
    imaginary_modes = true
    while firstmode <= nmode
        count = min(length(mb), nmode - firstmode + 1)
        for q in 1:count
            t = firstmode + q - 2
            mb[q] = rem(t, Int(mx)) + 1
            nbmode[q] = t ÷ Int(mx) + 1
        end
        range=fold_kernels ? (1:count) : (firstmode:firstmode+count-1)
        te=view(k_te,range,:);tm=view(k_tm,range,:)
        _planar_mode_voltages!(te,tm, cte, ctm, scratch,
            prob.stack, omega, mg, view(mb, 1:count), view(nbmode, 1:count),
            pairs, vsts, vlay, volsts, volay)
        imaginary_modes &= all(z->iszero(real(z)),te) && all(z->iszero(real(z)),tm)
        if fold_kernels
            all(isfinite,te) && all(isfinite,tm) ||
                throw(ArgumentError("FFT modal kernel is non-finite at a box resonance"))
            if fold_dense
                _planar_fft_fold_dense_block!(spectra,families,ne,mg,te,tm,mb,nbmode,count)
            else
                _planar_fft_fold_images_block!(spectra,families,images,ne,mg,te,tm,mb,nbmode,count)
            end
        end
        firstmode += count
    end
    fold_kernels || (all(isfinite, k_te) && all(isfinite, k_tm)) ||
        throw(ArgumentError("FFT modal kernel is non-finite at a box resonance"))
    rows, cols, values = Int[], Int[], ComplexF64[]
    emit(p, q, v) = (push!(rows, p); push!(cols, q); push!(values, v); nothing)
    _planar_sheet_loss_entries(emit, prob.basis, prob.grid, surface_zs,sheet_coupling_zs)
    _planar_bulk_loss_entries(prob.basis, prob.grid, prob.stack,
        prob.vias, prob.vols, vr, mr) do p, q, value, layer, power
        emit(p, q, value)
    end
    _planar_brick_constitutive_entries(prob.basis, prob.grid, prob.stack,
        prob.bricks, omega) do p, q, value, power, axial
        emit(p, q, value)
    end
    loss = sparse(rows, cols, values, nb, nb)
    lattice = zeros(ComplexF64, 2prob.grid.nx, 2prob.grid.ny)
    # FFTW's supported plan API defaults to its inexpensive estimate.
    backward = FFTW.plan_bfft!(lattice)
    fold_dense && return _PlanarFFTBlockAssemblyWorkspace(nb,ne,mg,families,
        spectra,lattice,backward,loss,imaginary_modes)
    dense && return _PlanarFFTAssemblyWorkspace(nb,ne,mg,families,k_te,k_tm,
        lattice,backward,loss)
    forward = FFTW.plan_fft!(lattice)
    if fold_iterative
        folded=_PlanarUFFTFoldedWorkspace(spectra,zeros(ComplexF64,length(lattice),nf),images,imaginary_modes)
        empty_kernel=zeros(ComplexF64,0,ne*ne)
        empty_modes=zeros(ComplexF64,0,ne)
        return PlanarUFFTOperator(nb,prob.grid,mg,families,empty_kernel,empty_kernel,
            empty_modes,empty_modes,empty_modes,empty_modes,lattice,forward,backward,
            loss,zeros(ComplexF64,nb),folded)
    end
    src_te = zeros(ComplexF64, nmode, ne)
    src_tm = similar(src_te)
    dst_te, dst_tm = similar(src_te), similar(src_te)
    return PlanarUFFTOperator(nb, prob.grid, mg, families, k_te, k_tm,
        src_te, src_tm, dst_te, dst_tm, lattice, forward, backward,
        loss, zeros(ComplexF64, nb))
end

@inline _ufft_trig_coefficient(issin::Bool, positive::Bool) =
    issin ? (positive ? -0.5im : 0.5im) : (0.5 + 0im)

@inline function _ufft_family_sum(F, m, n, family, px, py)
    value = 0.0im
    for positive_y in (true, false), positive_x in (true, false)
        sx = positive_x ? 1 : -1
        sy = positive_y ? 1 : -1
        xp = positive_x ? family.xplus[m + 1] : family.xminus[m + 1]
        yp = positive_y ? family.yplus[n + 1] : family.yminus[n + 1]
        factor = xp * yp
        value += factor * F[mod(-sx * m, px) + 1, mod(-sy * n, py) + 1]
    end
    return value
end

@inline function _ufft_family_fold!(F, value, m, n, family, px, py)
    for positive_y in (true, false), positive_x in (true, false)
        sx = positive_x ? 1 : -1
        sy = positive_y ? 1 : -1
        xp = positive_x ? family.xplus[m + 1] : family.xminus[m + 1]
        yp = positive_y ? family.yplus[n + 1] : family.yminus[n + 1]
        factor = xp * yp
        F[mod(sx * m, px) + 1, mod(sy * n, py) + 1] += factor * value
    end
    return nothing
end

function _planar_ufft_workspace_alias(A,x)
    Base.mightalias(x,A.output)||Base.mightalias(x,A.lattice)||
        Base.mightalias(x,A.source_te)||Base.mightalias(x,A.source_tm)||
        Base.mightalias(x,A.field_te)||Base.mightalias(x,A.field_tm)||
        (A.folded!==nothing && (Base.mightalias(x,A.folded.fields)||
            Base.mightalias(x,A.folded.spectra)))
end

function LinearAlgebra.mul!(y::AbstractVector, A::PlanarUFFTOperator,
        x::AbstractVector, alpha::Number, beta::Number)
    length(y) == length(x) == A.n || throw(DimensionMismatch("FFT matvec vector size mismatch"))
    (_planar_ufft_workspace_alias(A,x)||_planar_ufft_workspace_alias(A,y)) &&
        throw(ArgumentError("FFT vectors must not alias operator workspaces"))
    if A.folded!==nothing
        _planar_ufft_folded_apply!(A,x,A.folded)
        for q in eachindex(y)
            y[q]=iszero(beta) ? alpha*A.output[q] : alpha*A.output[q]+beta*y[q]
        end
        return y
    end
    st, sm, ft, fm = A.source_te, A.source_tm, A.field_te, A.field_tm
    fill!(st, 0); fill!(sm, 0)
    F = A.lattice
    px, py = size(F)
    mg = A.modes
    for family in A.families
        fill!(F, 0)
        for q in eachindex(family.indices)
            F[family.lattice[q]] += x[family.indices[q]]
        end
        A.forward * F
        via = _is_via_kind(family.kind)
        xd = _is_xdir(family.kind)
        e = family.element
        for n in 0:mg.my-1, m in 0:mg.mx-1
            t = m + 1 + mg.mx * n
            f = _ufft_family_sum(F, m, n, family, px, py)
            st[t, e] += via ? 0.0im : (xd ? mg.ky[n+1] : -mg.kx[m+1]) * f
            sm[t, e] += (via ? 1.0 : xd ? mg.kx[m+1] : mg.ky[n+1]) * f
        end
    end
    fill!(ft, 0); fill!(fm, 0)
    ne = size(st, 2)
    for f in 1:ne, s in 1:ne
        pair = (f - 1) * ne + s
        for t in axes(st, 1)
            ft[t, f] -= A.k_te[t, pair] * st[t, s]
            fm[t, f] -= A.k_tm[t, pair] * sm[t, s]
        end
    end
    fill!(A.output, 0)
    for family in A.families
        fill!(F, 0)
        via = _is_via_kind(family.kind)
        xd = _is_xdir(family.kind)
        e = family.element
        for n in 0:mg.my-1, m in 0:mg.mx-1
            t = m + 1 + mg.mx * n
            wt = via ? 0.0 : xd ? mg.ky[n+1] : -mg.kx[m+1]
            wm = via ? 1.0 : xd ? mg.kx[m+1] : mg.ky[n+1]
            value = wt * ft[t, e] + wm * fm[t, e]
            _ufft_family_fold!(F, value, m, n, family, px, py)
        end
        A.backward * F
        for q in eachindex(family.indices)
            A.output[family.indices[q]] += F[family.lattice[q]]
        end
    end
    mul!(A.output, A.local_loss, x, 1.0, 1.0)
    for q in eachindex(y)
        y[q] = iszero(beta) ? alpha * A.output[q] : alpha * A.output[q] + beta * y[q]
    end
    return y
end

# The negative source Fourier coefficient equals its positive coefficient
# times sine/cosine parity and a phase for twice the half-cell offset.
# Put that parity and integer shift into reflected source images, so all
# four signed source terms share one spectrum and one forward FFT.
function _planar_ufft_folded_apply!(A,x,folded::_PlanarUFFTFoldedWorkspace)
    F=A.lattice;px,py=size(F);nf=length(A.families);fields=folded.fields
    fill!(fields,0)
    nc=length(folded.images)
    for (ci,image) in enumerate(folded.images)
        source=A.families[image.source];fill!(F,0)
        for q in eachindex(source.indices)
            z=source.lattice[q]-1;xs,ys=rem(z,px),z÷px
            for rx in _ufft_image_signs(image.halfx),ry in _ufft_image_signs(image.halfy)
                ix,iy,sign=_ufft_source_image(image,xs,ys,rx,ry)
                F[mod(ix,px)+1,mod(iy,py)+1]+=sign*x[source.indices[q]]
            end
        end
        A.forward*F
        for fi in 1:nf
            K=view(folded.spectra,:,:,(fi-1)*nc+ci)
            # Constructor-owned spectra share F's lattice dimensions;
            # fields has length(F) rows and one column per family.
            @inbounds for t in eachindex(F)
                fields[t,fi]+=K[t]*F[t]
            end
        end
    end
    fill!(A.output,0)
    for (fi,field) in enumerate(A.families)
        copyto!(F,view(fields,:,fi));A.backward*F
        for q in eachindex(field.indices)
            A.output[field.indices[q]]+=F[field.lattice[q]]
        end
    end
    mul!(A.output,A.local_loss,x,1.,1.)
    return nothing
end

LinearAlgebra.mul!(y::AbstractVector, A::PlanarUFFTOperator, x::AbstractVector) =
    mul!(y, A, x, 1.0, 0.0)

function Base.:*(A::PlanarUFFTOperator, x::AbstractVector)
    return mul!(zeros(ComplexF64, A.n), A, x)
end

# Exact operator diagonal by the nine Fourier terms of sin^2/cos^2.
# This remains O(number-of-families * modes + families * grid log grid)
# and scales the different sheet/via units without any dense probing.
function _planar_ufft_diagonal(A::PlanarUFFTOperator)
    A.folded===nothing || return _planar_ufft_folded_diagonal(A,A.folded)
    d = zeros(ComplexF64, A.n)
    F, mg = A.lattice, A.modes
    px, py = size(F)
    ne = size(A.source_te, 2)
    for family in A.families
        fill!(F, 0)
        via, xd = _is_via_kind(family.kind), _is_xdir(family.kind)
        e = family.element
        pair = (e - 1) * ne + e
        for n in 0:mg.my-1, m in 0:mg.mx-1
            t = m + 1 + mg.mx * n
            wt = via ? 0.0 : xd ? mg.ky[n+1] : -mg.kx[m+1]
            wm = via ? 1.0 : xd ? mg.kx[m+1] : mg.ky[n+1]
            value = -(wt^2 * A.k_te[t, pair] + wm^2 * A.k_tm[t, pair])
            for sy in (-2, 0, 2), sx in (-2, 0, 2)
                xp = sx == 0 ? 2*family.xplus[m+1]*family.xminus[m+1] :
                    sx > 0 ? family.xplus[m+1]^2 : family.xminus[m+1]^2
                yp = sy == 0 ? 2*family.yplus[n+1]*family.yminus[n+1] :
                    sy > 0 ? family.yplus[n+1]^2 : family.yminus[n+1]^2
                F[mod(sx*m,px)+1, mod(sy*n,py)+1] += value * xp * yp
            end
        end
        A.backward * F
        for q in eachindex(family.indices)
            p = family.indices[q]
            d[p] = F[family.lattice[q]] + A.local_loss[p, p]
        end
    end
    return d
end

function _planar_ufft_folded_diagonal(A,folded::_PlanarUFFTFoldedWorkspace)
    F=A.lattice;px,py=size(F);nc=length(folded.images)
    d=zeros(ComplexF64,A.n)
    for (ci,image) in enumerate(folded.images)
        fi=image.source;family=A.families[fi]
        copyto!(F,view(folded.spectra,:,:,(fi-1)*nc+ci));A.backward*F
        for q in eachindex(family.indices)
            z=family.lattice[q]-1;xs,ys=rem(z,px),z÷px
            for rx in _ufft_image_signs(image.halfx),ry in _ufft_image_signs(image.halfy)
                ix,iy,sign=_ufft_source_image(image,xs,ys,rx,ry)
                d[family.indices[q]]+=sign*F[mod(xs-ix,px)+1,mod(ys-iy,py)+1]
            end
        end
    end
    for p in eachindex(d)
        d[p]+=A.local_loss[p,p]
    end
    return d
end

"""Result of `solve_planar_ufft`, retaining the bounded FFT operator and
currents instead of a dense matrix/factorization.  Residuals are recomputed
from the full operator; unconverged ports raise an error."""
struct PlanarUFFTResult{O<:PlanarUFFTOperator}
    problem::PlanarProblem
    freq::ComplexF64
    omega::ComplexF64
    operator::O
    currents::Matrix{ComplexF64}
    y::Matrix{ComplexF64}
    s::Matrix{ComplexF64}
    iterations::Vector{Int}
    relative_residuals::Vector{Float64}
    z0::Vector{ComplexF64}
end
PlanarUFFTResult(prob::PlanarProblem,freq,omega,A,X,Y,S,iterations,residuals)=
    PlanarUFFTResult(prob,freq,omega,A,X,Y,S,iterations,residuals,
        _planar_reference_values([p.z0 for p in prob.ports],length(prob.ports);freq=real(freq)))

_planar_krylov_bytes(n::Integer, memory::Integer) = _checked_payload_sum("planar Krylov space",
    _checked_array_payload_bytes(ComplexF64, n, BigInt(memory) + 10),
    _checked_array_payload_bytes(ComplexF64, BigInt(memory) + 1, memory))

# Longest Krylov space up to the number of unknowns that needs at most `spare`
# bytes more than one of length `memory`.
function _planar_krylov_ceiling(n::Int, memory::Int, spare::Integer)
    entries = (BigInt(_planar_krylov_bytes(n, memory)) + max(spare, 0)) ÷ 16
    # The largest m with n*(m + 10) + (m + 1)*m <= entries
    m = (isqrt((BigInt(n) + 1)^2 + 4(entries - 10BigInt(n))) - n - 1) ÷ 2
    return Int(clamp(m, memory, n))
end

# GMRES for one port. Each solve starts from the recomputed residual of the
# last one, until it meets `rtol` or no longer halves. This removes the rounding
# errors of large loop currents that cancel within one solve. Small voltages
# drive such currents, so that a solve aims at a hundredth of `rtol`. A solve
# that does not converge doubles the restart subspace from `memory` up to
# `min(max_memory, n)`, without a restart as long as it can grow.
# `restart=false` disables this because the subspace is unused without
# restarts. `M` divides each equation by its trace measure in `weights`, so
# that iteration and gate both measure voltages. Returns
# (x, stats, relative_residual, total_iterations).
function _planar_ufft_gmres_adaptive(A, rhs, rtol, itmax, memory, max_memory,
        restart, M, N, residual, weights)
    mem = min(BigInt(memory), BigInt(A.n))
    ceiling = restart ? clamp(BigInt(max_memory), mem, BigInt(A.n)) : mem
    limit = iszero(itmax) ? 2BigInt(A.n) : BigInt(itmax)
    residual .= rhs ./ weights
    source_norm = norm(residual)
    x, rr, tot = zeros(ComplexF64, A.n), 1.0, 0
    residual .= rhs
    while true
        step, stats = Krylov.gmres(A, residual; rtol=min(rtol/100rr, 0.1), atol=0.0,
            itmax=Int(mem < ceiling ? min(limit, mem) : limit), memory=Int(mem),
            restart, reorthogonalization=true, M, N)
        tot += stats.niter
        x .+= step
        previous = rr
        mul!(residual, A, x)
        residual .= rhs .- residual
        rr = _planar_projection_voltage_residual(residual, weights, source_norm)
        isfinite(rr) && rr <= rtol && return x, stats, rr, tot
        isfinite(rr) && (stats.solved ? rr < previous / 2 : mem < ceiling) ||
            return x, stats, rr, tot
        stats.solved || (mem = min(2mem, ceiling))
    end
end

const _PLANAR_UFFT_RTOL = 1e-9

# Residual gate of one port. Currents stored in Float64 leave at least the
# voltage error eps times current times self reaction. At low frequencies the
# charges of single cells make this large although it hardly changes the port
# currents. The default tolerance `rtol=nothing` accepts it up to 1 uV per volt.
function _planar_ufft_gate(A, x, weights, source_norm, rr, rtol, label, iterations)
    tolerance = something(rtol, _PLANAR_UFFT_RTOL)
    isfinite(rr) && rr <= tolerance && return nothing
    rounding = eps() * norm(_planar_ufft_diagonal(A) .* x ./ weights) / source_norm
    at_limit = rr <= 4rounding
    rtol === nothing && at_limit && rr <= 1e-6 && return nothing
    throw(ErrorException("$label failed residual gate: $rr > $tolerance after $iterations iterations; " *
        (at_limit ? "Float64 currents cannot reach it at this frequency, use method=:dense_fft" :
            "use method=:dense_fft, or larger memory, max_memory, maxiter or max_bytes")))
end

# Rounding errors of the operator show in the voltages of 3x. The preconditioner N*M
# stands for the inverse and gives the change of the currents x. `residual` belongs to x.
function _planar_ufft_rounding_error(A, x, rhs, residual, M, N, weights)
    N === I && return 0.0
    noise = A * 3x ./ 3 .- (rhs .- residual)
    change = mul!(similar(noise), N, M * noise)
    return norm(change .* weights) / norm(x .* weights)
end
const _PLANAR_UFFT_REMEDY = "`method=:dense_fft` has no such error."

"""Solve the planar port problem by GMRES with the exact FFT operator.
The complex-symmetric Galerkin matrix is generally indefinite, so the
iteration uses GMRES rather than positive-definite CG.  `rtol` gates the
independently recomputed full residual for every port, in volts per volt of
excitation: the equations of sheets and vias are divided by their widths
and areas. The default is 1e-9, or up to 1e-6 where the rounding of Float64
currents permits no less, as in loops of cells much smaller than 1e-4
wavelengths; `method=:dense_fft` has more digits for these. A warning tells if
rounding errors can change the currents by more than about 1e-3.

The preconditioner treats the reactions of charges and the small reactions of
loop currents apart and solves a sparse nodal matrix. A few tens of iterations
then suffice for any number of cells and at low frequencies; more are needed
for circuits of several wavelengths or with less than about ten cells per
wavelength. The diagonal takes its place if its factors do not fit
`max_bytes`. `precondition=false` leaves out both.

GMRES restarts after `memory` iterations. A port that misses `rtol` doubles
this length, by default up to the number of unknowns as far as `max_bytes`
allows. A given `max_memory` is the largest length instead, and its workspace
is reserved in advance; `max_memory=0` keeps `memory`."""
function solve_planar_ufft(prob::PlanarProblem, freq::Number;
        rtol::Union{Nothing,Real}=nothing, maxiter::Integer=0, memory::Integer=50,
        restart::Bool=true, precondition::Bool=true,
        max_memory::Union{Nothing,Integer}=nothing,
        max_bytes::Integer=_default_max_dense_payload_bytes(), kw...)
    omega=2pi*ComplexF64(freq)
    isfinite(omega) && real(omega)>0 || throw(ArgumentError("FFT solve frequency must be finite with positive real part"))
    tolerance = Float64(something(rtol, _PLANAR_UFFT_RTOL))
    0 < tolerance < 1 || throw(ArgumentError("rtol must be positive and below one"))
    maxiter >= 0 && memory >= 1 || throw(ArgumentError("invalid Krylov iteration limits"))
    declared = something(max_memory, 0)
    declared >= 0 || throw(ArgumentError("invalid Krylov memory ceiling"))
    _planar_check_mode_counts(prob.grid; kw...)
    nb, np = planar_basis_count(prob.basis), length(prob.ports)
    memory <= typemax(Int) && maxiter <= typemax(Int) ||
        throw(ArgumentError("Krylov iteration limit overflows Int"))
    # A declared ceiling is reserved up front so that per-port escalation is
    # already paid for.
    mem = restart ? min(BigInt(max(declared, memory)), BigInt(nb)) :
        max(BigInt(memory), iszero(maxiter) ? 2BigInt(nb) : BigInt(maxiter))
    workbytes = _checked_payload_sum("planar FFT solve",
        _checked_array_payload_bytes(ComplexF64, nb, np),
        _planar_krylov_bytes(nb, mem),
        _checked_array_payload_bytes(ComplexF64, 4, np, np),
        _checked_array_payload_bytes(Float64, 2, np),
        _checked_array_payload_bytes(Float64, 2, nb),
        _checked_array_payload_bytes(ComplexF64, 2, np),
        _checked_array_payload_bytes(Int, nb + np))
    _enforce_payload_limit(workbytes, max_bytes, "planar FFT solve", "max_bytes")
    refs = _planar_reference_values([p.z0 for p in prob.ports],np;freq=real(freq))
    # Reserve the Krylov/results payload while constructing the operator.
    remaining = Int(BigInt(max_bytes) - workbytes)
    A = planar_ufft_operator(prob, freq; max_bytes=remaining, kw...)
    remaining -= _planar_fft_layout(prob, false; kw...).payload
    weights = [_planar_port_weight(prob.basis, b) for b in 1:nb]
    M = Diagonal(inv.(weights))
    N, kept = precondition ? _planar_ufft_preconditioner(prob, A, omega, weights, remaining) : (I, 0)
    ceiling = max_memory === nothing && restart ? _planar_krylov_ceiling(nb, Int(mem), remaining - kept) : mem
    X = Matrix{ComplexF64}(undef, A.n, np)
    Y = zeros(ComplexF64, np, np)
    its, residuals, change = zeros(Int, np), zeros(Float64, np), 0.0
    pbs = _port_basis_indices(prob.basis, np)
    rhs, residual = zeros(ComplexF64, A.n), zeros(ComplexF64, A.n)
    sgn = [_planar_port_sign(p) for p in prob.ports]
    for q in 1:np
        fill!(rhs, 0)
        for b in pbs[q]
            rhs[b] = -sgn[q] * weights[b]
        end
        norm(rhs) > 0 || throw(ArgumentError("port $q has no excitation"))
        xq, stats, rr, nits = _planar_ufft_gmres_adaptive(A, rhs, tolerance,
            Int(maxiter), memory, ceiling, restart, M, N, residual, weights)
        _planar_ufft_gate(A, xq, weights, norm(rhs ./ weights), rr, rtol, "FFT solve port $q", nits)
        change = max(change, _planar_ufft_rounding_error(A, xq, rhs, residual, M, N, weights))
        X[:, q] .= xq
        its[q], residuals[q] = nits, rr
        for p in 1:np
            acc = 0.0im
            for b in pbs[p]
                acc += sgn[p] * weights[b] * xq[b]
            end
            Y[p, q] = acc
        end
    end
    _planar_warn_rounding(change, freq, _PLANAR_UFFT_REMEDY)
    S = planar_y_to_s(Y, refs)
    return PlanarUFFTResult(prob, ComplexF64(freq), 2pi * ComplexF64(freq),
        A, X, Y, S, its, residuals, refs)
end
